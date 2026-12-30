/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#define CUDF_FOR_EACH_TILE_DIM(DEFINE, ...) \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 1024)   \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 512)    \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 256)    \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 128)    \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 64)     \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 32)     \
  DEFINE(__VA_ARGS__ __VA_OPT__(, ) 1)
