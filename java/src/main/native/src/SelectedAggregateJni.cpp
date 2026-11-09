/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudf_jni_apis.hpp"

#include <cudf/groupby.hpp>
#include <cudf/selection.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cstdint>
#include <memory>
#include <vector>

extern "C" {

/**
 * Performs grouped aggregations over a row selection bound to source tables, returning the
 * distinct key rows followed by one partial result column per requested aggregation, in the
 * same dense layout as Table.groupByAggregate.
 *
 * The selection is transported zero-copy: each EXPLICIT axis names a device map buffer of
 * INT32 entries (optionally a presence bitmask buffer, where a clear bit marks an absent row)
 * by address and byte length; IDENTITY and STRIDED axes are described by their scalars. The
 * buffers must stay alive for the duration of the call.
 *
 * The measure and key columns are named by indices into the selected table's column bindings,
 * not into any single source. Aggregate instances must arrive already grouped by binding
 * index (ascending), mirroring Table.groupByAggregate.
 */
JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_Table_groupByAggregateSelected(JNIEnv* env,
                                                   jclass,
                                                   jlongArray j_sources,
                                                   jintArray j_binding_sources,
                                                   jintArray j_binding_columns,
                                                   jint j_num_rows,
                                                   jint j_num_axes,
                                                   jintArray j_axis_kinds,
                                                   jintArray j_axis_offsets,
                                                   jintArray j_axis_strides,
                                                   jlongArray j_map_addrs,
                                                   jintArray j_map_lens,
                                                   jlongArray j_presence_addrs,
                                                   jintArray j_presence_lens,
                                                   jbooleanArray j_axis_sorted,
                                                   jlong j_segments_addr,
                                                   jint j_segments_len,
                                                   jintArray j_key_columns,
                                                   jintArray j_aggregate_column_indices,
                                                   jlongArray j_agg_instances,
                                                   jboolean j_ignore_null_keys)
{
  JNI_NULL_CHECK(env, j_sources, "input sources are null", NULL);
  JNI_NULL_CHECK(env, j_binding_sources, "input binding_sources are null", NULL);
  JNI_NULL_CHECK(env, j_binding_columns, "input binding_columns are null", NULL);
  JNI_NULL_CHECK(env, j_axis_kinds, "input axis_kinds are null", NULL);
  JNI_NULL_CHECK(env, j_axis_offsets, "input axis_offsets are null", NULL);
  JNI_NULL_CHECK(env, j_axis_strides, "input axis_strides are null", NULL);
  JNI_NULL_CHECK(env, j_map_addrs, "input map_addrs are null", NULL);
  JNI_NULL_CHECK(env, j_map_lens, "input map_lens are null", NULL);
  JNI_NULL_CHECK(env, j_presence_addrs, "input presence_addrs are null", NULL);
  JNI_NULL_CHECK(env, j_presence_lens, "input presence_lens are null", NULL);
  JNI_NULL_CHECK(env, j_axis_sorted, "input axis_sorted are null", NULL);
  JNI_NULL_CHECK(env, j_key_columns, "input key_columns are null", NULL);
  JNI_NULL_CHECK(env, j_aggregate_column_indices, "input aggregate_column_indices are null", NULL);
  JNI_NULL_CHECK(env, j_agg_instances, "agg_instances are null", NULL);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf::jni::native_jlongArray n_sources(env, j_sources);
    cudf::jni::native_jintArray n_binding_sources(env, j_binding_sources);
    cudf::jni::native_jintArray n_binding_columns(env, j_binding_columns);
    cudf::jni::native_jintArray n_axis_kinds(env, j_axis_kinds);
    cudf::jni::native_jintArray n_axis_offsets(env, j_axis_offsets);
    cudf::jni::native_jintArray n_axis_strides(env, j_axis_strides);
    cudf::jni::native_jlongArray n_map_addrs(env, j_map_addrs);
    cudf::jni::native_jintArray n_map_lens(env, j_map_lens);
    cudf::jni::native_jlongArray n_presence_addrs(env, j_presence_addrs);
    cudf::jni::native_jintArray n_presence_lens(env, j_presence_lens);
    cudf::jni::native_jbooleanArray n_axis_sorted(env, j_axis_sorted);
    cudf::jni::native_jintArray n_keys(env, j_key_columns);
    cudf::jni::native_jintArray n_values(env, j_aggregate_column_indices);
    cudf::jni::native_jpointerArray<cudf::aggregation> n_agg_instances(env, j_agg_instances);

    int const num_axes = j_num_axes;
    JNI_ARG_CHECK(env, num_axes >= 0, "num_axes is negative", NULL);
    JNI_ARG_CHECK(
      env, num_axes == n_sources.size(), "selection axis count must match the source count", NULL);
    JNI_ARG_CHECK(env, num_axes == n_axis_kinds.size(), "axis_kinds length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_axis_offsets.size(), "axis_offsets length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_axis_strides.size(), "axis_strides length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_map_addrs.size(), "map_addrs length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_map_lens.size(), "map_lens length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_presence_addrs.size(), "presence_addrs length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_presence_lens.size(), "presence_lens length mismatch", NULL);
    JNI_ARG_CHECK(env, num_axes == n_axis_sorted.size(), "axis_sorted length mismatch", NULL);
    JNI_ARG_CHECK(env,
                  n_binding_sources.size() == n_binding_columns.size(),
                  "binding_sources and binding_columns lengths must match",
                  NULL);
    JNI_ARG_CHECK(env, j_num_rows >= 0, "num_rows is negative", NULL);
    JNI_ARG_CHECK(env, j_segments_len >= 0, "segments length is negative", NULL);
    JNI_ARG_CHECK(env,
                  j_segments_len == 0 || j_segments_len % sizeof(cudf::size_type) == 0,
                  "segments length must be a multiple of 4",
                  NULL);

    std::vector<cudf::table_view> source_tables;
    source_tables.reserve(num_axes);
    for (int i = 0; i < num_axes; i++) {
      JNI_ARG_CHECK(env, n_sources[i] != 0, "source table handle is null", NULL);
      source_tables.push_back(*reinterpret_cast<cudf::table_view const*>(n_sources[i]));
    }

    std::vector<cudf::column_binding> bindings;
    bindings.reserve(n_binding_sources.size());
    for (int i = 0; i < n_binding_sources.size(); i++) {
      bindings.push_back(cudf::column_binding{n_binding_sources[i], n_binding_columns[i]});
    }

    std::vector<cudf::row_map_view> maps;
    maps.reserve(num_axes);
    for (int i = 0; i < num_axes; i++) {
      cudf::row_map_view axis;
      axis.kind   = static_cast<cudf::row_map_kind>(n_axis_kinds[i]);
      axis.offset = n_axis_offsets[i];
      axis.stride = n_axis_strides[i];
      axis.sorted = n_axis_sorted[i] != 0;
      if (axis.kind == cudf::row_map_kind::EXPLICIT) {
        JNI_ARG_CHECK(
          env, n_map_addrs[i] != 0 || n_map_lens[i] == 0, "explicit axis map buffer is null", NULL);
        JNI_ARG_CHECK(env, n_map_lens[i] >= 0, "map length is negative", NULL);
        JNI_ARG_CHECK(env,
                      n_map_lens[i] % sizeof(cudf::size_type) == 0,
                      "map length must be a multiple of 4",
                      NULL);
        axis.map = cudf::device_span<cudf::size_type const>(
          reinterpret_cast<cudf::size_type const*>(n_map_addrs[i]),
          n_map_lens[i] / sizeof(cudf::size_type));
        JNI_ARG_CHECK(env,
                      n_presence_addrs[i] != 0 || n_presence_lens[i] == 0,
                      "presence buffer is null",
                      NULL);
        JNI_ARG_CHECK(env, n_presence_lens[i] >= 0, "presence length is negative", NULL);
        JNI_ARG_CHECK(env,
                      n_presence_lens[i] % sizeof(cudf::bitmask_type) == 0,
                      "presence length must be a multiple of 4",
                      NULL);
        if (n_presence_lens[i] > 0) {
          axis.presence = cudf::device_span<cudf::bitmask_type const>(
            reinterpret_cast<cudf::bitmask_type const*>(n_presence_addrs[i]),
            n_presence_lens[i] / sizeof(cudf::bitmask_type));
        }
      }
      maps.push_back(axis);
    }

    cudf::device_span<cudf::size_type const> segments;
    if (j_segments_len > 0) {
      JNI_ARG_CHECK(env, j_segments_addr != 0, "segments buffer is null", NULL);
      segments = cudf::device_span<cudf::size_type const>(
        reinterpret_cast<cudf::size_type const*>(j_segments_addr),
        j_segments_len / sizeof(cudf::size_type));
    }

    cudf::selection_view selection{j_num_rows, maps, segments};
    cudf::selected_table_view selected{source_tables, bindings, selection};

    std::vector<cudf::size_type> keys(n_keys.begin(), n_keys.end());

    // Aggregates are passed in already grouped by column, so we just need to fill it in
    // as we go.
    std::vector<cudf::groupby::selected_aggregation_request> requests;

    int previous_index = -1;
    for (int i = 0; i < n_values.size(); i++) {
      cudf::groupby::selected_aggregation_request req;
      int col_index = n_values[i];
      JNI_ARG_CHECK(env, col_index >= 0, "aggregation column index is negative", nullptr);

      cudf::groupby_aggregation* agg = dynamic_cast<cudf::groupby_aggregation*>(n_agg_instances[i]);
      JNI_ARG_CHECK(
        env, agg != nullptr, "aggregation is not an instance of groupby_aggregation", nullptr);
      std::unique_ptr<cudf::groupby_aggregation> cloned(
        dynamic_cast<cudf::groupby_aggregation*>(agg->clone().release()));

      if (col_index == previous_index) {
        requests.back().aggregations.push_back(std::move(cloned));
      } else {
        req.column = col_index;
        req.aggregations.push_back(std::move(cloned));
        requests.push_back(std::move(req));
      }
      previous_index = col_index;
    }

    std::pair<std::unique_ptr<cudf::table>, std::vector<cudf::groupby::aggregation_result>> result =
      cudf::groupby::groupby::aggregate_selected(
        selected,
        cudf::host_span<cudf::size_type const>(keys.data(), keys.size()),
        requests,
        j_ignore_null_keys ? cudf::null_policy::EXCLUDE : cudf::null_policy::INCLUDE);

    std::vector<std::unique_ptr<cudf::column>> result_columns;
    int agg_result_size = result.second.size();
    for (int agg_result_index = 0; agg_result_index < agg_result_size; agg_result_index++) {
      int col_agg_size = result.second[agg_result_index].results.size();
      for (int col_agg_index = 0; col_agg_index < col_agg_size; col_agg_index++) {
        result_columns.push_back(std::move(result.second[agg_result_index].results[col_agg_index]));
      }
    }
    return cudf::jni::convert_table_for_return(env, result.first, std::move(result_columns));
  }
  JNI_CATCH(env, NULL);
}

}  // extern "C"
