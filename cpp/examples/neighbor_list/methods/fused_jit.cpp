/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "common_utils.hpp"

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/join/join.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>

#include <neighbor_list_fragments.hpp>

#include <array>
#include <format>
#include <memory>
#include <string>
#include <utility>

/**
 * @file fused_jit.cpp
 */

namespace {

/**
 * @brief Returns the `geometry` fragment alone, for the runtime-compiled UDF that calls its helpers
 *
 * @return The `geometry` fragment
 */
cudf::lto_fragment geometry_fragment()
{
  return {cudf::lto_binary_type::FATBIN,
          neighbor_list_fragments::get(neighbor_list_fragments::geometry)};
}

/// Energy partial sums the predicate adds into, picked by pair, so that concurrent atomic adds
/// rarely hit the same address. One shared total is several times slower.
constexpr int num_energy_buckets = 4096;

/**
 * @brief CUDA source of the indexed join predicate UDF `nl_lj_within_cutoff_<f32|f64>`
 *
 * The predicate keeps each candidate pair within the cutoff exactly once and atomically adds the
 * Lennard-Jones energy of each kept pair to one of `num_energy_buckets` FP64 partial sums, which
 * its user data points to. The LJ parameters are
 * baked in as constants; the squared distance comes from the `geometry` fragment.
 *
 * @param real Position type, FLOAT32 or FLOAT64
 * @return CUDA source of the UDF
 */
std::string lj_source(cudf::data_type real)
{
  auto const is_f32 = real.id() == cudf::type_id::FLOAT32;
  return std::format(R"CUDA(
#include <cudf/udf_includes.hpp>
#include <cuda/atomic>
#pragma nv_hdrstop

using real = {0};

extern "C" __device__ real nl_dist2_{1}(real dx, real dy, real dz, real box, real inv_box);

extern "C" __device__ cudf::errc nl_lj_within_cutoff_{1}(cudf::size_type home,
                                                        cudf::size_type neighbor,
                                                        bool* keep,
                                                        int32_t home_cell,
                                                        int32_t neighbor_cell,
                                                        real box,
                                                        real inv_box,
                                                        real rc2,
                                                        bool half_shell,
                                                        void* x,
                                                        void* y,
                                                        void* z,
                                                        void* partial_energy)
{{
  constexpr real eps = {2:.9g}, sigma2 = {3:.9g};
  constexpr cudf::size_type num_buckets = {4};
  *keep = false;
  if (!(home < neighbor || (half_shell && home_cell != neighbor_cell))) {{
    return cudf::errc::SUCCESS;
  }}
  auto const* xs = static_cast<real const*>(x);
  auto const* ys = static_cast<real const*>(y);
  auto const* zs = static_cast<real const*>(z);
  auto const r2  = nl_dist2_{1}(
    xs[home] - xs[neighbor], ys[home] - ys[neighbor], zs[home] - zs[neighbor], box, inv_box);
  if (!(r2 < rc2)) {{ return cudf::errc::SUCCESS; }}
  *keep          = true;
  auto const sr2 = sigma2 / r2;
  auto const sr6 = sr2 * sr2 * sr2;
  cuda::atomic_ref<double, cuda::thread_scope_device>{{
    static_cast<double*>(partial_energy)[(home + neighbor) % num_buckets]}}
    .fetch_add(4 * eps * (sr6 * sr6 - sr6), cuda::memory_order_relaxed);
  return cudf::errc::SUCCESS;
}}
)CUDA",
                     is_f32 ? "float" : "double",
                     is_f32 ? "f32" : "f64",
                     lj_eps,
                     lj_sigma * lj_sigma,
                     num_energy_buckets);
}

}  // namespace

/**
 * @brief Method C: one fused JIT join predicate UDF (`filter_join_indices_jit`) that also sums the
 * energy
 */
template <>
result run_neighbor_list<method::fused_jit>(particle_system const& system,
                                            box_params const& params,
                                            shell shell_kind,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr    = mr.as_temporary();
  auto const particles  = system.particles->view();
  auto const real       = particles.column(0).type();
  auto const box        = real_scalar_column(params.box, real, stream, temp_mr);
  auto const inv_box    = real_scalar_column(params.inv_box, real, stream, temp_mr);
  auto const rc2        = real_scalar_column(params.rc * params.rc, real, stream, temp_mr);
  auto const half_shell = scalar_column(shell_kind == shell::half, stream, temp_mr);
  auto partial_energy =
    cuda::device_buffer<double>(stream, mr.get_temporary_mr(), num_energy_buckets, cuda::no_init);
  CUDF_CUDA_TRY(
    cudaMemsetAsync(partial_energy.data(), 0, num_energy_buckets * sizeof(double), stream.get()));

  // Extra predicate inputs: the box and cutoff as broadcast scalars, and the positions and the
  // energy partial sums as user data
  auto const [x, y, z]                = position_pointers(particles);
  cudf::transform_input const extra[] = {cudf::scalar_column_view{box->view()},
                                         cudf::scalar_column_view{inv_box->view()},
                                         cudf::scalar_column_view{rc2->view()},
                                         cudf::scalar_column_view{half_shell->view()},
                                         x,
                                         y,
                                         z,
                                         cudf::user_data{partial_energy.data()}};

  // Compile the predicate at runtime and link it with the precompiled geometry fragment
  auto const lj_ir = cudf::compile_cuda_to_lto_ir(lj_source(real).c_str(), {}, {}, {}, false);
  std::array const fragments{lj_ir.view(), geometry_fragment()};
  auto const symbol = real_symbol("nl_lj_within_cutoff", real);

  // Keep the candidate pairs within the cutoff and sum their energy in one predicate kernel
  auto const cells      = particles.select({cell_column});
  auto [home, neighbor] = cudf::filter_join_indices_jit(
    cells,
    cells,
    as_span(system.candidates.home->view()),
    as_span(system.candidates.neighbor->view()),
    cudf::transform_udf{symbol, fragments, cudf::null_aware::NO, true},
    cudf::join_kind::INNER_JOIN,
    extra,
    stream,
    mr.get_output_mr());

  // Sum the partial energies
  auto const energy = sum(cudf::column_view{cudf::device_span<double const>{partial_energy.data(),
                                                                            partial_energy.size()}},
                          stream,
                          mr);
  return {make_column(std::move(*home), stream, mr),
          make_column(std::move(*neighbor), stream, mr),
          energy};
}
