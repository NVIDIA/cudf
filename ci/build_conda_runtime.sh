#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Python-only PRs need native runtime packages but not C++ tests or benchmarks.
export BUILD_CPP_TESTS=false
source "$(dirname "${BASH_SOURCE[0]}")/build_conda.sh"
