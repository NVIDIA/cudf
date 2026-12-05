/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/udf.hpp"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/random.hpp>
#include <cudf_test/table_utilities.hpp>
#include <cudf_test/testing_main.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/transform.hpp>
#include <cudf/udf.hpp>

#include <memory>
#include <utility>
#include <vector>

struct TransformLTOTest : public cudf::test::BaseFixture {};

template <typename T>
using column_wrapper = cudf::test::fixed_width_column_wrapper<T>;

TEST_F(TransformLTOTest, CompileUdfWithIncludes)
{
  constexpr char source[] = R"CUDA(
#include <cudf/udf_includes.hpp>
#include "scale.cuh"
extern "C" __device__ cudf::errc transform(float* output, float input)
{
  *output = scale * input;
  return cudf::errc::SUCCESS;
}
)CUDA";
  column_wrapper<float> input{{1, 2, 4}};
  cudf::transform_input inputs[]{input};
  cudf::transform_output outputs[]{
    {cudf::data_type{cudf::type_id::FLOAT32}, cudf::output_nullability::ALL_VALID}};
  struct test_case {
    char const* header;
    float factor;
  };
  test_case const cases[]{{"inline constexpr float scale = 3.0f;", 3},
                          {"inline constexpr float scale = 3.0f;", 3},
                          {"inline constexpr float scale = 5.0f;", 5}};
  for (auto const& test : cases) {
    SCOPED_TRACE(test.header);
    char const* names[]{"scale.cuh"};
    char const* headers[]{test.header};
    // Header contents change under the same include name, so disable PCH reuse.
    auto fragment   = cudf::compile_cuda_to_lto_ir(source, names, headers, {}, false);
    auto const view = fragment.view();
    auto result     = cudf::transform(cudf::transform_udf{"transform", {&view, 1}},
                                  inputs,
                                  outputs,
                                      {},
                                  std::nullopt,
                                  cudf::test::get_default_stream());
    column_wrapper<float> expected{{test.factor, 2 * test.factor, 4 * test.factor}};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected);
  }
}

TEST_F(TransformLTOTest, NullableDictionary)
{
  cudf::test::dictionary_column_wrapper<int32_t> input{{1, 2, 3}, {true, false, true}};
  cudf::transform_input inputs[]{input};
  cudf::transform_output outputs[]{
    {cudf::data_type{cudf::type_id::INT32}, cudf::output_nullability::PRESERVE}};
  auto result = cudf::transform(cudf::test::get_udf("nullable_int_identity", cudf::null_aware::YES),
                                inputs,
                                outputs,
                                {},
                                std::nullopt,
                                cudf::test::get_default_stream());
  column_wrapper<int32_t> expected{{1, 2, 3}, {true, false, true}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result->get_column(0), expected);
}

CUDF_TEST_PROGRAM_MAIN()
