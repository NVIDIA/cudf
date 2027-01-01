/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <benchmarks/common/generate_input.hpp>
#include <benchmarks/common/memory_stats.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <nvtext/minhash.hpp>

#include <nvbench/nvbench.cuh>

#include <random>
#include <vector>

static void bench_minhash(nvbench::state& state)
{
  auto const num_rows   = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  auto const row_width  = static_cast<cudf::size_type>(state.get_int64("row_width"));
  auto const hash_width = static_cast<cudf::size_type>(state.get_int64("hash_width"));
  auto const parameters = static_cast<cudf::size_type>(state.get_int64("parameters"));
  auto const base64     = state.get_int64("hash_type") == 64;

  data_profile const strings_profile = data_profile_builder().distribution(
    cudf::type_id::STRING, distribution_id::NORMAL, 0, row_width);
  auto const strings_table =
    create_random_table({cudf::type_id::STRING}, row_count{num_rows}, strings_profile);
  cudf::strings_column_view input(strings_table->view().column(0));

  data_profile const param_profile = data_profile_builder().no_validity().distribution(
    cudf::type_to_id<cudf::hash_value_type>(),
    distribution_id::NORMAL,
    0u,
    std::numeric_limits<cudf::hash_value_type>::max());
  auto const param_type = base64 ? cudf::type_id::UINT64 : cudf::type_id::UINT32;
  auto const param_table =
    create_random_table({param_type, param_type}, row_count{parameters}, param_profile);
  auto const parameters_a = param_table->view().column(0);
  auto const parameters_b = param_table->view().column(1);

  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));

  state.add_global_memory_reads<nvbench::int8_t>(strings_table->alloc_size());
  // output is a hash value per parameter for each row
  auto const hash_size = base64 ? sizeof(uint64_t) : sizeof(uint32_t);
  state.add_global_memory_writes<nvbench::int8_t>(static_cast<std::size_t>(num_rows) * parameters *
                                                  hash_size);

  auto const mem_stats_logger = cudf::memory_stats_logger();
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    auto result = base64 ? nvtext::minhash64(input, 0, parameters_a, parameters_b, hash_width)
                         : nvtext::minhash(input, 0, parameters_a, parameters_b, hash_width);
  });

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

NVBENCH_BENCH(bench_minhash)
  .set_name("minhash")
  .add_int64_axis("num_rows", {15000, 30000, 60000})
  .add_int64_axis("row_width", {6000, 28000, 50000})
  .add_int64_axis("hash_width", {12, 24})
  .add_int64_axis("parameters", {26, 260})
  .add_int64_axis("hash_type", {32, 64});

// fewer rows with much longer strings
NVBENCH_BENCH(bench_minhash)
  .set_name("minhash_wide")
  .add_int64_axis("num_rows", {16, 256})
  .add_int64_axis("row_width", {1000000, 4000000})
  .add_int64_axis("hash_width", {24})
  .add_int64_axis("parameters", {26, 260})
  .add_int64_axis("hash_type", {32, 64});

static void bench_minhash_ngrams(nvbench::state& state)
{
  auto const num_rows   = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  auto const row_words  = static_cast<cudf::size_type>(state.get_int64("row_words"));
  auto const ngrams     = static_cast<cudf::size_type>(state.get_int64("ngrams"));
  auto const parameters = static_cast<cudf::size_type>(state.get_int64("parameters"));
  auto const base64     = state.get_int64("hash_type") == 64;
  auto const stream     = cudf::get_default_stream();

  // the number of words in each row is uniformly distributed in [0, 2*row_words]
  std::mt19937 engine(12345);
  std::uniform_int_distribution<int64_t> words_dist(0, 2 * static_cast<int64_t>(row_words));
  std::vector<cudf::size_type> h_offsets(num_rows + 1, 0);
  int64_t total_words = 0;
  for (cudf::size_type i = 0; i < num_rows; ++i) {
    total_words += words_dist(engine);
    if (total_words >= std::numeric_limits<cudf::size_type>::max()) {
      state.skip("Too many words for the list column");
      return;
    }
    h_offsets[i + 1] = static_cast<cudf::size_type>(total_words);
  }

  // words are 1 to 10 bytes long (mean ~5.5)
  data_profile const words_profile = data_profile_builder().no_validity().distribution(
    cudf::type_id::STRING, distribution_id::NORMAL, 1, 10);
  auto words = create_random_column(
    cudf::type_id::STRING, row_count{static_cast<cudf::size_type>(total_words)}, words_profile);

  auto offsets = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, num_rows + 1, cudf::mask_state::UNALLOCATED, stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(offsets->mutable_view().data<cudf::size_type>(),
                                h_offsets.data(),
                                h_offsets.size() * sizeof(cudf::size_type),
                                cudaMemcpyDefault,
                                stream.get()));
  auto const input_column =
    cudf::make_lists_column(num_rows,
                            std::move(offsets),
                            std::move(words),
                            0,
                            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  auto const input = cudf::lists_column_view(input_column->view());

  data_profile const param_profile = data_profile_builder().no_validity().distribution(
    cudf::type_to_id<cudf::hash_value_type>(),
    distribution_id::NORMAL,
    0u,
    std::numeric_limits<cudf::hash_value_type>::max());
  auto const param_type = base64 ? cudf::type_id::UINT64 : cudf::type_id::UINT32;
  auto const param_table =
    create_random_table({param_type, param_type}, row_count{parameters}, param_profile);
  auto const parameters_a = param_table->view().column(0);
  auto const parameters_b = param_table->view().column(1);

  state.set_cuda_stream(nvbench::make_cuda_stream_view(stream.get()));

  auto const chars_size = cudf::strings_column_view(input.child()).chars_size(stream);
  state.add_element_count(total_words, "words");
  state.add_global_memory_reads<nvbench::int8_t>(chars_size + (total_words + num_rows) *
                                                                sizeof(cudf::size_type));
  auto const hash_size = base64 ? sizeof(uint64_t) : sizeof(uint32_t);
  state.add_global_memory_writes<nvbench::int8_t>(static_cast<std::size_t>(num_rows) * parameters *
                                                  hash_size);

  auto const mem_stats_logger = cudf::memory_stats_logger();
  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    auto result = base64 ? nvtext::minhash64_ngrams(input, ngrams, 0, parameters_a, parameters_b)
                         : nvtext::minhash_ngrams(input, ngrams, 0, parameters_a, parameters_b);
  });

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

NVBENCH_BENCH(bench_minhash_ngrams)
  .set_name("minhash_ngrams")
  .add_int64_axis("num_rows", {10000, 50000})
  .add_int64_axis("row_words", {200, 2000})
  .add_int64_axis("ngrams", {2, 5})
  .add_int64_axis("parameters", {26, 260})
  .add_int64_axis("hash_type", {32, 64});

// fewer rows with many more words (above the wide-row threshold of 256K words)
NVBENCH_BENCH(bench_minhash_ngrams)
  .set_name("minhash_ngrams_wide")
  .add_int64_axis("num_rows", {16, 256})
  .add_int64_axis("row_words", {300000, 1000000})
  .add_int64_axis("ngrams", {5})
  .add_int64_axis("parameters", {26, 260})
  .add_int64_axis("hash_type", {32, 64});
