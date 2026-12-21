#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Helpers for running CUDA Multi-Process Service (MPS) within a single CI job.
# MPS lets concurrent test processes (ctest -j, pytest -n) share one hardware
# GPU scheduling context, avoiding per-kernel hardware context-switch thrashing.

_CUDA_MPS_STARTED=0
_CUDA_MPS_SAVED_VISIBLE_DEVICES=""
_CUDA_MPS_HAD_VISIBLE_DEVICES=0

stop_cuda_mps() {
  if [[ "${_CUDA_MPS_STARTED}" == "1" ]]; then
    echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
    _CUDA_MPS_STARTED=0
  fi
  if [[ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
    rm -rf "${CUDA_MPS_PIPE_DIRECTORY}"
    unset CUDA_MPS_PIPE_DIRECTORY
  fi
  if [[ -n "${CUDA_MPS_LOG_DIRECTORY:-}" ]]; then
    rm -rf "${CUDA_MPS_LOG_DIRECTORY}"
    unset CUDA_MPS_LOG_DIRECTORY
  fi
  if [[ "${_CUDA_MPS_HAD_VISIBLE_DEVICES}" == "1" ]]; then
    export CUDA_VISIBLE_DEVICES="${_CUDA_MPS_SAVED_VISIBLE_DEVICES}"
    _CUDA_MPS_HAD_VISIBLE_DEVICES=0
    _CUDA_MPS_SAVED_VISIBLE_DEVICES=""
  fi
}

start_cuda_mps() {
  if [[ "${_CUDA_MPS_STARTED}" == "1" ]]; then
    return 0
  fi
  if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    rapids-logger "CUDA MPS unavailable (nvidia-cuda-mps-control not found); continuing without MPS"
    return 0
  fi

  CUDA_MPS_PIPE_DIRECTORY="$(mktemp -d -t cuda-mps-pipe.XXXXXX)"
  CUDA_MPS_LOG_DIRECTORY="$(mktemp -d -t cuda-mps-log.XXXXXX)"
  export CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY

  if nvidia-cuda-mps-control -d; then
    _CUDA_MPS_STARTED=1
    # MPS remaps its visible GPU(s) to 0-based indices for clients; if a single
    # non-zero numeric index was set, point clients at remapped index 0.
    if [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[1-9][0-9]*$ ]]; then
      _CUDA_MPS_HAD_VISIBLE_DEVICES=1
      _CUDA_MPS_SAVED_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
      export CUDA_VISIBLE_DEVICES=0
    fi
    trap stop_cuda_mps EXIT
    rapids-logger "Started CUDA MPS daemon (pipe=${CUDA_MPS_PIPE_DIRECTORY})"
  else
    rapids-logger "Failed to start CUDA MPS daemon; continuing without MPS"
    stop_cuda_mps
  fi
}
