# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pylibcudf.column cimport Column

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource


cpdef Column remove_unused_keys(
    Column dictionary_column,
    object stream = *,
    DeviceMemoryResource mr = *
)
