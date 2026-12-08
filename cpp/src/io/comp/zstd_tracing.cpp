/* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// cuDF statically embeds Zstd to avoid adding a Zstd runtime dependency. Its symbols
// must stay private so other libraries in the process can use their own Zstd copy.
// Zstandard is widely used, so pinning a shared runtime dependency to cuDF's required
// version could overly constrain environments where other libraries need a different
// version.
// --exclude-libs,libzstd.a hides the archive's definitions, but its optional tracing
// callbacks are undefined weak references, which can still appear in libcudf's
// dynamic symbol table and bind to callbacks supplied by another library.
//
// These declarations give those C-linkage symbols hidden visibility without
// providing callback implementations. ELF requires the linker to propagate the
// most restrictive visibility across references to the same symbol. A hidden
// reference must resolve within the shared object; if it is weak and has no local
// definition, it resolves to zero instead. Zstd therefore sees null callbacks and
// skips tracing, keeping cuDF's embedded copy isolated without rebuilding the archive.
//
// See ELF gABI, "Symbol Visibility":
// https://gabi.xinuos.com/elf/05-symtab.html#symbol-visibility
extern "C" {
void ZSTD_trace_compress_begin() __attribute__((weak, visibility("hidden")));
void ZSTD_trace_compress_end() __attribute__((weak, visibility("hidden")));
void ZSTD_trace_decompress_begin() __attribute__((weak, visibility("hidden")));
void ZSTD_trace_decompress_end() __attribute__((weak, visibility("hidden")));
}

namespace {
// Taking these addresses creates references carrying the hidden visibility above.
// Without __attribute__((used)), the compiler could prune this unused array and its
// symbol references before they reach the linker. Preserving them lets the linker
// combine the visibility constraints across declarations of the same symbols.
// https://gcc.gnu.org/onlinedocs/gcc/Common-Attributes.html
__attribute__((used)) void (*const disabled_hooks[])() = {ZSTD_trace_compress_begin,
                                                          ZSTD_trace_compress_end,
                                                          ZSTD_trace_decompress_begin,
                                                          ZSTD_trace_decompress_end};
}  // namespace
