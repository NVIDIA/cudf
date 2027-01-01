/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf/optional.hpp>
#include <cudf/udf_includes.hpp>

extern "C" __device__ cudf::errc filter_project_predicate(
  bool* selected, int32_t shipdate, int32_t quantity, int32_t discount, int32_t shipmode)
{
  *selected = shipdate >= 8766 && shipdate < 9131 && quantity >= 1 && quantity < 24 &&
              discount >= 5 && discount <= 7 && (shipmode == 1 || shipmode == 2);
  return cudf::errc::SUCCESS;
}

extern "C" __device__ cudf::errc filter_project_projection(
  int64_t* charge, int32_t, int32_t, int32_t discount, int32_t, int32_t extendedprice, int32_t tax)
{
  *charge = int64_t{extendedprice} * (100 - discount) * (100 + tax);
  return cudf::errc::SUCCESS;
}

extern "C" __device__ cudf::errc filter_project_nullable(cudf::optional<int64_t>* charge,
                                                         cudf::optional<int32_t>,
                                                         cudf::optional<int32_t>,
                                                         cudf::optional<int32_t> discount,
                                                         cudf::optional<int32_t>,
                                                         cudf::optional<int32_t> extendedprice,
                                                         cudf::optional<int32_t> tax)
{
  if ((extendedprice.value() & 7) == 0) {
    *charge = cuda::std::nullopt;
  } else {
    *charge = int64_t{extendedprice.value()} * (100 - discount.value()) * (100 + tax.value());
  }
  return cudf::errc::SUCCESS;
}

extern "C" __device__ void filter_project_validity(
  int64_t, int32_t, void const*, int64_t, int64_t, void*, void* out)
{
  *static_cast<bool*>(out) = true;
}
