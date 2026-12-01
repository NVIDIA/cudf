/* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The packaged static archive contains optional weak tracing references. Hiding its definitions
// alone does not hide these references, so they could bind to callbacks in another loaded library.
// Hidden weak declarations keep our embedded copy private and resolve absent callbacks to null,
// disabling tracing without rebuilding Zstd.
extern "C" {
void ZSTD_trace_compress_begin() __attribute__((weak, visibility("hidden")));
void ZSTD_trace_compress_end() __attribute__((weak, visibility("hidden")));
void ZSTD_trace_decompress_begin() __attribute__((weak, visibility("hidden")));
void ZSTD_trace_decompress_end() __attribute__((weak, visibility("hidden")));
}

namespace {
// __attribute__((used)) preserves this otherwise-unused array so its weak symbol references reach
// the linker, which merges their hidden visibility with Zstd's tracing references.
__attribute__((used)) void (*const disabled_hooks[])() = {ZSTD_trace_compress_begin,
                                                          ZSTD_trace_compress_end,
                                                          ZSTD_trace_decompress_begin,
                                                          ZSTD_trace_decompress_end};
}  // namespace
