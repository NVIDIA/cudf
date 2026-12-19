/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudf_jni_apis.hpp"
#include "dtype_utils.hpp"
#include "error.hpp"
#include "jni_utils.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/experimental/variant.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <jni.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

[[nodiscard]] std::unique_ptr<cudf::column> make_status_column(cudf::size_type size,
                                                               bool initialize_to_success,
                                                               cuda::stream_ref stream,
                                                               cuda::mr::device_resource_ref mr)
{
  auto status_column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::UINT8}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  if (initialize_to_success && size > 0) {
    auto status_view = status_column->mutable_view();
    CUDF_CUDA_TRY(
      cudaMemsetAsync(status_view.data<uint8_t>(), 0, size * sizeof(uint8_t), stream.get()));
  }
  return status_column;
}

[[nodiscard]] jlongArray release_variant_result(JNIEnv* env,
                                                std::unique_ptr<cudf::column> value,
                                                std::unique_ptr<cudf::column> status)
{
  cudf::jni::native_jlongArray result(env, 2);
  // Complete all fallible JNI allocation/acquisition before transferring either column.
  auto handles = result.data();
  handles[0]   = cudf::jni::release_as_jlong(value);
  handles[1]   = cudf::jni::release_as_jlong(status);
  return result.get_jArray();
}

// The paths of a batch call as owned UTF-8 strings, and the views of them that libcudf takes. The
// views point into the strings, so the two are built and kept together and must not be modified
// after read_paths returns. Copying is disabled so that a copy cannot keep views into the
// original. Moving is safe: a vector move transfers its buffer, so the strings, and the views into
// them, do not move.
struct batch_paths {
  std::vector<std::string> strings;
  std::vector<std::string_view> views;

  batch_paths()                              = default;
  batch_paths(batch_paths&&)                 = default;
  batch_paths& operator=(batch_paths&&)      = default;
  batch_paths(batch_paths const&)            = delete;
  batch_paths& operator=(batch_paths const&) = delete;
};

// Copies each path into native memory and returns the strings with the views libcudf takes. Each
// path's local reference is released before the next path is read, so a call holds at most one
// path's local reference at a time, whatever the number of paths.
[[nodiscard]] batch_paths read_paths(JNIEnv* env, jobjectArray j_paths)
{
  auto const num_paths = env->GetArrayLength(j_paths);
  batch_paths paths;
  paths.strings.reserve(num_paths);
  for (jsize i = 0; i < num_paths; ++i) {
    auto const j_path = static_cast<jstring>(env->GetObjectArrayElement(j_paths, i));
    cudf::jni::check_java_exception(env);
    // Java rejects null paths first with a NullPointerException, so this is only a backstop.
    CUDF_EXPECTS(j_path != nullptr, "path is null", std::invalid_argument);
    {
      cudf::jni::native_jstring path(env, j_path);
      paths.strings.emplace_back(static_cast<std::string_view>(path));
    }
    env->DeleteLocalRef(j_path);
  }
  paths.views.assign(paths.strings.begin(), paths.strings.end());
  return paths;
}

// The status columns of a batch call and the views libcudf writes them through. Each path has its
// own column, so that each result can be closed on its own. The views alias the columns, so the
// two are built and kept together.
struct batch_statuses {
  std::vector<std::unique_ptr<cudf::column>> columns;
  std::vector<cudf::mutable_column_view> views;
};

// Empty when `with_status` is false, so that libcudf writes no statuses.
[[nodiscard]] batch_statuses make_batch_statuses(bool with_status,
                                                 std::size_t num_paths,
                                                 cudf::size_type size,
                                                 cuda::stream_ref stream,
                                                 cuda::mr::device_resource_ref mr)
{
  batch_statuses statuses;
  if (!with_status) { return statuses; }
  statuses.columns.reserve(num_paths);
  statuses.views.reserve(num_paths);
  for (std::size_t i = 0; i < num_paths; ++i) {
    statuses.columns.push_back(make_status_column(size, false, stream, mr));
    statuses.views.push_back(statuses.columns.back()->mutable_view());
  }
  return statuses;
}

// Reads one target type per path. The Java arrays are only read, so they are released with
// JNI_ABORT on every exit, normal or exceptional, before any GPU work starts.
[[nodiscard]] std::vector<cudf::data_type> read_target_types(JNIEnv* env,
                                                             std::size_t num_paths,
                                                             jintArray j_type_ids,
                                                             jintArray j_scales)
{
  cudf::jni::native_jintArray type_ids(env, j_type_ids);
  cudf::jni::native_jintArray scales(env, j_scales);
  // The constructors only read the lengths; the elements are pinned lazily inside the transform.
  // This guard is destroyed before the arrays, so neither is copied back, even if pinning the
  // second fails.
  struct abort_on_exit {
    cudf::jni::native_jintArray& type_ids;
    cudf::jni::native_jintArray& scales;
    ~abort_on_exit()
    {
      type_ids.cancel();
      scales.cancel();
    }
  } const release{type_ids, scales};
  // Java validates these lengths too; checking here fails before any device allocation.
  CUDF_EXPECTS(static_cast<std::size_t>(type_ids.size()) == num_paths &&
                 static_cast<std::size_t>(scales.size()) == num_paths,
               "type ids and scales must have one element per path",
               std::invalid_argument);
  std::vector<cudf::data_type> types;
  types.reserve(num_paths);
  std::transform(
    type_ids.begin(),
    type_ids.end(),
    scales.begin(),
    std::back_inserter(types),
    [](jint type_id, jint scale) { return cudf::jni::make_data_type(type_id, scale); });
  return types;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantFieldValue(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", 0);
  JNI_NULL_CHECK(env, j_path, "path is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    return cudf::jni::release_as_jlong(
      cudf::io::parquet::experimental::get_variant_field(variant_struct,
                                                         path,
                                                         std::nullopt,
                                                         cudf::get_default_stream(),
                                                         cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantTypeId(JNIEnv* env,
                                                                          jclass,
                                                                          jlong value_bytes_handle)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);
    return cudf::jni::release_as_jlong(cudf::io::parquet::experimental::get_variant_type_id(
      value_bytes, cudf::get_default_stream(), cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_castVariantValue(
  JNIEnv* env, jclass, jlong value_bytes_handle, jint cudf_type_id, jint scale)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);
    return cudf::jni::release_as_jlong(
      cudf::io::parquet::experimental::cast_variant(value_bytes,
                                                    cudf::jni::make_data_type(cudf_type_id, scale),
                                                    std::nullopt,
                                                    cudf::get_default_stream(),
                                                    cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_ai_rapids_cudf_VariantUtils_extractVariantField(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path, jint cudf_type_id, jint scale)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", 0);
  JNI_NULL_CHECK(env, j_path, "path is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    return cudf::jni::release_as_jlong(cudf::io::parquet::experimental::extract_variant_field(
      variant_struct,
      path,
      cudf::jni::make_data_type(cudf_type_id, scale),
      std::nullopt,
      cudf::get_default_stream(),
      cudf::get_current_device_resource_ref()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantFieldValueWithStatus(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_path, "path is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    auto status      = make_status_column(variant_struct.size(), false, stream, mr);
    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::get_variant_field(
      variant_struct, path, status_view, stream, mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_VariantUtils_castVariantValueWithStatus(JNIEnv* env,
                                                            jclass,
                                                            jlong value_bytes_handle,
                                                            jint cudf_type_id,
                                                            jint scale,
                                                            jlong prior_status_handle)
{
  JNI_NULL_CHECK(env, value_bytes_handle, "value bytes column is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream       = cudf::get_default_stream();
    auto const mr           = cudf::get_current_device_resource_ref();
    auto const& value_bytes = *reinterpret_cast<cudf::column_view const*>(value_bytes_handle);

    std::unique_ptr<cudf::column> status;
    if (prior_status_handle == 0) {
      status = make_status_column(value_bytes.size(), true, stream, mr);
    } else {
      auto const& prior_status = *reinterpret_cast<cudf::column_view const*>(prior_status_handle);
      status                   = std::make_unique<cudf::column>(prior_status, stream, mr);
    }

    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::cast_variant(
      value_bytes, cudf::jni::make_data_type(cudf_type_id, scale), status_view, stream, mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_extractVariantFieldWithStatus(
  JNIEnv* env, jclass, jlong variant_struct_handle, jstring j_path, jint cudf_type_id, jint scale)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_path, "path is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    cudf::jni::native_jstring path(env, j_path);
    auto status      = make_status_column(variant_struct.size(), false, stream, mr);
    auto status_view = status->mutable_view();
    auto value       = cudf::io::parquet::experimental::extract_variant_field(
      variant_struct,
      path,
      cudf::jni::make_data_type(cudf_type_id, scale),
      status_view,
      stream,
      mr);
    return release_variant_result(env, std::move(value), std::move(status));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_ai_rapids_cudf_VariantUtils_getVariantFieldValues(
  JNIEnv* env, jclass, jlong variant_struct_handle, jobjectArray j_paths, jboolean with_status)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_paths, "paths is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    auto const paths           = read_paths(env, j_paths);
    auto statuses =
      make_batch_statuses(with_status, paths.views.size(), variant_struct.size(), stream, mr);
    auto values = cudf::io::parquet::experimental::get_variant_fields(
      variant_struct, paths.views, statuses.views, stream, mr);
    // Returns the value handles in path order, followed by the status handles in path order.
    return cudf::jni::convert_table_for_return(env, values, std::move(statuses.columns));
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_VariantUtils_extractVariantFields(JNIEnv* env,
                                                      jclass,
                                                      jlong variant_struct_handle,
                                                      jobjectArray j_paths,
                                                      jintArray j_type_ids,
                                                      jintArray j_scales,
                                                      jboolean with_status)
{
  JNI_NULL_CHECK(env, variant_struct_handle, "variant struct column is null", nullptr);
  JNI_NULL_CHECK(env, j_paths, "paths is null", nullptr);
  JNI_NULL_CHECK(env, j_type_ids, "type ids is null", nullptr);
  JNI_NULL_CHECK(env, j_scales, "scales is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const stream          = cudf::get_default_stream();
    auto const mr              = cudf::get_current_device_resource_ref();
    auto const& variant_struct = *reinterpret_cast<cudf::column_view const*>(variant_struct_handle);
    auto const paths           = read_paths(env, j_paths);
    auto const types           = read_target_types(env, paths.views.size(), j_type_ids, j_scales);
    auto statuses =
      make_batch_statuses(with_status, paths.views.size(), variant_struct.size(), stream, mr);
    auto values = cudf::io::parquet::experimental::extract_variant_fields(
      variant_struct, paths.views, types, statuses.views, stream, mr);
    // Returns the value handles in path order, followed by the status handles in path order.
    return cudf::jni::convert_table_for_return(env, values, std::move(statuses.columns));
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
