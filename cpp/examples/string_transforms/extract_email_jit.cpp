/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/transform.hpp>
#include <cudf/udf.hpp>

#include <cuda/stream>

#include <array>
#include <utility>

std::tuple<std::unique_ptr<cudf::column>, std::vector<int32_t>> transform(
  cudf::table_view const& table)
{
  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  auto udf = R"***(
#include <cudf/udf_includes.hpp>
extern "C" __device__ cudf::errc email_provider(cudf::string_view* out,
                               cudf::string_view const email,
                               cudf::string_view const alt)
{
  auto at_pos = email.find('@');

  if (at_pos == cudf::string_view::npos) {
    // malformed email, return alt
    *out = alt;
    return cudf::errc::SUCCESS;
  }

  auto provider_begin = at_pos + 1;

  auto provider = email.substr(provider_begin, email.length() - provider_begin);

  // find the position of '.' in the provider
  auto dot_pos = provider.find('.');

  if (dot_pos == cudf::string_view::npos) {
    // malformed email, return alt
    *out = alt;
  } else {
    // return only the part before the dot
    *out = provider.substr(0, dot_pos);
  }
  return cudf::errc::SUCCESS;
}
  )***";

  auto compiled = cudf::compile_cuda_to_lto_ir(udf);
  auto fragment = compiled.view();

  auto alt = cudf::make_column_from_scalar(
    cudf::string_scalar(cudf::string_view{"(unknown)", 9}, true, stream, mr), 1, stream, mr);

  auto transformed               = std::vector<int32_t>{1};
  auto emails                    = table.column(1);
  cudf::transform_input inputs[] = {emails, cudf::scalar_column_view(*alt)};

  auto providers = std::move(
    cudf::transform(cudf::transform_udf{"email_provider", {&fragment, 1}},
                    inputs,
                    std::array{cudf::transform_output{cudf::data_type{cudf::type_id::STRING},
                                                      cudf::output_nullability::PRESERVE}},
                    {},
                    std::nullopt,
                    stream,
                    mr)
      ->release()
      .front());

  return {std::move(providers), std::move(transformed)};
}
