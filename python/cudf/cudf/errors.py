# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


class UnsupportedCUDAError(Exception):
    pass


class MixedTypeError(TypeError):
    pass


class _PandasArgumentError(ValueError):
    """An argument error that pandas raises independently of the input data."""
