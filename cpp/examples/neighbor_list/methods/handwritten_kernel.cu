/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_scan.cuh>
#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/hierarchy>
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/span>
#include <cuda/warp>

#include <cmath>
#include <cstdint>
#include <numbers>

/**
 * @file handwritten_kernel.cu
 */

namespace {

/**
 * @brief Minimum-image displacement along one axis of the periodic box
 *
 * @tparam T Position type, `float` or `double`
 * @param displacement Displacement along one axis
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @return Displacement in [-box / 2, box / 2]
 */
template <typename T>
__device__ T min_image(T displacement, T box, T inv_box)
{
  return displacement - box * cuda::std::rint(displacement * inv_box);
}

/**
 * @brief Single pass over the candidates: appends each pair kept exactly once within the cutoff
 * to (out_home, out_neighbor) and adds their LJ energy to `total_energy`
 *
 * Each warp reserves output slots with one atomic (warp-aggregated append), so the candidate
 * indices are read once and the kept pairs written once: the DRAM minimum. The output order is
 * unspecified. Pairs past the output capacity are counted but not written; the caller retries with
 * more room.
 *
 * @tparam T Position type, `float` or `double`
 * @tparam block_size Threads per block
 * @tparam items_per_lane Candidates per thread per tile
 * @param home_rows Home particle rows of the candidates
 * @param neighbor_rows Neighbor particle rows of the candidates
 * @param[out] out_home Home particle rows of the kept pairs
 * @param[out] out_neighbor Neighbor particle rows of the kept pairs
 * @param x Particle x positions
 * @param y Particle y positions
 * @param z Particle z positions
 * @param cell Particle cells
 * @param[in,out] kept_count Number of kept pairs, zero on entry
 * @param[in,out] total_energy Total energy of the kept pairs, zero on entry
 * @param box Box edge length
 * @param inv_box Inverse of `box`
 * @param rc2 Squared cutoff distance
 * @param half_shell Whether the candidates come from the half shell
 */
template <typename T, int block_size, int items_per_lane>
__global__ __launch_bounds__(block_size) void cutoff_energy_kernel(
  cuda::std::span<cudf::size_type const> home_rows,
  cuda::std::span<cudf::size_type const> neighbor_rows,
  cuda::std::span<cudf::size_type> out_home,
  cuda::std::span<cudf::size_type> out_neighbor,
  cuda::std::span<T const> x,
  cuda::std::span<T const> y,
  cuda::std::span<T const> z,
  cuda::std::span<int32_t const> cell,
  uint64_t* kept_count,
  double* total_energy,
  T box,
  T inv_box,
  T rc2,
  bool half_shell)
{
  constexpr int warp_size = cudf::detail::warp_size;
  constexpr int tile_size = warp_size * items_per_lane;
  using warp_scan         = cub::WarpScan<int>;
  using block_reduce      = cub::BlockReduce<double, block_size>;
  __shared__ typename warp_scan::TempStorage scan_storage[block_size / warp_size];
  __shared__ typename block_reduce::TempStorage reduce_storage;

  cuda::std::array<cuda::std::span<T const>, num_dimensions> const positions{x, y, z};
  auto const lane           = static_cast<int>(cuda::gpu_thread.rank(cuda::warp));
  auto const warp           = cuda::warp.rank(cuda::block);
  auto const num_candidates = home_rows.size();
  auto const tile_step      = cuda::warp.count(cuda::grid) * tile_size;
  double thread_energy      = 0;

  // Each warp takes tiles of `tile_size` consecutive candidates; lane loads are coalesced and each
  // lane issues the loads of all its items before using any of them, to hide gather latency.
  for (auto tile = cuda::warp.rank(cuda::grid) * tile_size; tile < num_candidates;
       tile += tile_step) {
    cuda::std::array<cudf::size_type, items_per_lane> home{}, neighbor{};
    cuda::std::array<bool, items_per_lane> keep{};
    for (int item = 0; item < items_per_lane; ++item) {
      auto const k = tile + item * warp_size + lane;
      if (k < num_candidates) {
        home[item]     = home_rows[k];
        neighbor[item] = neighbor_rows[k];
        keep[item]     = true;
      }
    }

    // Keep each pair once: i < j, or, with the half shell, any pair across two cells (each pair of
    // cells is visited once). Test the indices before loading positions: skips the loads of
    // duplicate candidates.
    for (int item = 0; item < items_per_lane; ++item) {
      keep[item] = keep[item] && (home[item] < neighbor[item] ||
                                  (half_shell && cell[home[item]] != cell[neighbor[item]]));
    }

    // Gather the position differences of the remaining candidates
    cuda::std::array<cuda::std::array<T, num_dimensions>, items_per_lane> diff{};
    for (int item = 0; item < items_per_lane; ++item) {
      if (keep[item]) {
        for (int d = 0; d < num_dimensions; ++d) {
          diff[item][d] = positions[d][home[item]] - positions[d][neighbor[item]];
        }
      }
    }

    // Squared minimum-image distance; keep the pairs within the cutoff and add their energy
    int kept = 0;
    for (int item = 0; item < items_per_lane; ++item) {
      if (!keep[item]) { continue; }
      T r2 = 0;
      for (auto const displacement : diff[item]) {
        auto const image = min_image(displacement, box, inv_box);
        r2 += image * image;
      }
      keep[item] = r2 < rc2;
      if (keep[item]) {
        auto const sr2 = static_cast<T>(lj_sigma * lj_sigma) / r2;
        auto const sr6 = sr2 * sr2 * sr2;
        thread_energy += static_cast<T>(4 * lj_eps) * (sr6 * sr6 - sr6);
        ++kept;
      }
    }

    // One atomic per warp and tile reserves the output slots
    int offset = 0, warp_kept = 0;
    warp_scan(scan_storage[warp]).ExclusiveSum(kept, offset, warp_kept);
    uint64_t slot = 0;
    if (lane == 0 && warp_kept > 0) {
      slot = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>{*kept_count}.fetch_add(
        warp_kept, cuda::memory_order_relaxed);
    }
    // Each lane writes its kept pairs from its offset in the warp's slots
    slot = cuda::device::warp_shuffle_idx(slot, 0).data + offset;
    for (int item = 0; item < items_per_lane; ++item) {
      if (keep[item]) {
        if (slot < out_home.size()) {
          out_home[slot]     = home[item];
          out_neighbor[slot] = neighbor[item];
        }
        ++slot;
      }
    }
  }

  // One atomic per block adds the block's energy
  auto const block_energy = block_reduce(reduce_storage).Sum(thread_energy);
  if (cuda::gpu_thread.rank(cuda::block) == 0) {
    cuda::atomic_ref<double, cuda::thread_scope_device>{*total_energy}.fetch_add(
      block_energy, cuda::memory_order_relaxed);
  }
}

/**
 * @brief Output of one `cutoff_energy_kernel` launch
 */
struct kernel_output {
  cuda::device_buffer<cudf::size_type> home;      ///< Home particle rows of the kept pairs
  cuda::device_buffer<cudf::size_type> neighbor;  ///< Neighbor particle rows of the kept pairs
  uint64_t kept;  ///< Kept pairs, including those past the buffer capacity
  double energy;  ///< Total energy of the kept pairs
};

/**
 * @brief Launches `cutoff_energy_kernel` and copies the kept pairs into output columns
 *
 * The output is sized from the expected pair count; on overflow the kernel is rerun once with the
 * exact count.
 *
 * @tparam T Position type, `float` or `double`
 * @param system Particles and their candidate pairs
 * @param params Box parameters
 * @param shell_kind Neighbor cell shell
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned pairs
 * @return Kept pairs and their total energy
 */
template <typename T>
result handwritten_kernel(particle_system const& system,
                          box_params const& params,
                          shell shell_kind,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  constexpr int block_size     = 256;
  constexpr int items_per_lane = 4;

  auto const particles      = system.particles->view();
  auto const& candidates    = system.candidates;
  auto const num_candidates = candidates.home->size();
  auto const num_particles  = static_cast<std::size_t>(particles.num_rows());

  if (num_candidates == 0) {
    auto const empty = [&] {
      return cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32});
    };
    return {empty(), empty(), 0.0};
  }

  // Enough blocks to cover every candidate once, `items_per_lane` per thread
  auto const grid = cudf::detail::grid_1d{num_candidates, block_size, items_per_lane};

  // Runs the kernel with room for `capacity` kept pairs, into temporary buffers
  auto const launch = [&](std::size_t capacity) {
    auto const temp_mr = mr.get_temporary_mr();
    auto output =
      kernel_output{cuda::device_buffer<cudf::size_type>(stream, temp_mr, capacity, cuda::no_init),
                    cuda::device_buffer<cudf::size_type>(stream, temp_mr, capacity, cuda::no_init),
                    0,
                    0.0};
    auto kept_count   = cuda::device_buffer<uint64_t>(stream, temp_mr, {uint64_t{0}});
    auto total_energy = cuda::device_buffer<double>(stream, temp_mr, {0.0});

    cutoff_energy_kernel<T, block_size, items_per_lane>
      <<<grid.num_blocks, grid.num_threads_per_block, 0, stream.get()>>>(
        {candidates.home->view().data<cudf::size_type>(), static_cast<std::size_t>(num_candidates)},
        {candidates.neighbor->view().data<cudf::size_type>(),
         static_cast<std::size_t>(num_candidates)},
        {output.home.data(), capacity},
        {output.neighbor.data(), capacity},
        {particles.column(0).data<T>(), num_particles},
        {particles.column(1).data<T>(), num_particles},
        {particles.column(2).data<T>(), num_particles},
        {particles.column(cell_column).data<int32_t>(), num_particles},
        kept_count.data(),
        total_energy.data(),
        static_cast<T>(params.box),
        static_cast<T>(params.inv_box),
        static_cast<T>(params.rc * params.rc),
        shell_kind == shell::half);
    CUDF_CHECK_CUDA(stream.get());

    // Read back the kept pair count and the energy
    cudf::detail::cuda_memcpy_async<uint64_t>(
      cudf::host_span<uint64_t>{&output.kept, 1}, {kept_count.data(), 1}, stream);
    cudf::detail::cuda_memcpy_async<double>(
      cudf::host_span<double>{&output.energy, 1}, {total_energy.data(), 1}, stream);
    stream.sync();
    return output;
  };

  // Expected pairs: N * (2 pi / 3) rho rc^3, plus headroom
  constexpr double capacity_headroom = 1.1;
  constexpr std::size_t min_capacity = 1024;
  auto const capacity =
    static_cast<std::size_t>(capacity_headroom * particles.num_rows() * 2.0 / 3.0 *
                             std::numbers::pi * density * std::pow(params.rc, num_dimensions)) +
    min_capacity;
  auto output = launch(capacity);
  // On overflow, rerun with the exact count
  if (output.kept > capacity) { output = launch(output.kept); }

  // Copy the kept pairs into output columns
  auto const to_column = [&](cuda::device_buffer<cudf::size_type> const& buffer) {
    return std::make_unique<cudf::column>(
      cudf::column_view{cudf::device_span<cudf::size_type const>{buffer.data(), output.kept}},
      stream,
      mr.get_output_mr());
  };
  return {to_column(output.home), to_column(output.neighbor), output.energy};
}

}  // namespace

/**
 * @brief Method D: one handwritten CUDA kernel
 */
template <>
result run_neighbor_list<method::handwritten_kernel>(particle_system const& system,
                                                     box_params const& params,
                                                     shell shell_kind,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  return dispatch_real(system.particles->get_column(0).type(), [&]<typename T>() {
    return handwritten_kernel<T>(system, params, shell_kind, stream, mr);
  });
}
