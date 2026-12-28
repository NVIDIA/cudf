/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/testing_main.hpp>

// NOTE: this file exists to define the parquet test's `main()` function.
// `main()` is kept in its own compilation unit to keep the compilation time for
// the Parquet tests at a minimum.
//
// Do not add any test definitions to this file.

CUDF_TEST_PROGRAM_MAIN()
