# shellcheck shell=bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Helpers for running CUDA Multi-Process Service (MPS) within a single CI job.
# MPS lets concurrent test processes (ctest -j, pytest -n) share one hardware
# GPU scheduling context, avoiding per-kernel hardware context-switch thrashing.

_CUDA_MPS_STARTED=0
_CUDA_MPS_PIPE_DIR=""
_CUDA_MPS_LOG_DIR=""
_CUDA_MPS_SAVED_VISIBLE_DEVICES=""

stop_cuda_mps() {
  if [[ "${_CUDA_MPS_STARTED}" == "1" ]]; then
    echo quit | nvidia-cuda-mps-control >/dev/null || true
    _CUDA_MPS_STARTED=0
  fi
  if [[ -n "${_CUDA_MPS_PIPE_DIR}" ]]; then
    rm -rf "${_CUDA_MPS_PIPE_DIR}"
    unset CUDA_MPS_PIPE_DIRECTORY
    _CUDA_MPS_PIPE_DIR=""
  fi
  if [[ -n "${_CUDA_MPS_LOG_DIR}" ]]; then
    rm -rf "${_CUDA_MPS_LOG_DIR}"
    unset CUDA_MPS_LOG_DIRECTORY
    _CUDA_MPS_LOG_DIR=""
  fi
  if [[ -n "${_CUDA_MPS_SAVED_VISIBLE_DEVICES}" ]]; then
    export CUDA_VISIBLE_DEVICES="${_CUDA_MPS_SAVED_VISIBLE_DEVICES}"
    _CUDA_MPS_SAVED_VISIBLE_DEVICES=""
  fi
}

start_cuda_mps() {
  if [[ "${_CUDA_MPS_STARTED}" == "1" || -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]]; then
    return 0
  fi
  if ! command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    rapids-logger "CUDA MPS unavailable (nvidia-cuda-mps-control not found); continuing without MPS"
    return 0
  fi

  _CUDA_MPS_PIPE_DIR="$(mktemp -d -t cuda-mps-pipe.XXXXXX)"
  _CUDA_MPS_LOG_DIR="$(mktemp -d -t cuda-mps-log.XXXXXX)"
  export CUDA_MPS_PIPE_DIRECTORY="${_CUDA_MPS_PIPE_DIR}"
  export CUDA_MPS_LOG_DIRECTORY="${_CUDA_MPS_LOG_DIR}"

  if nvidia-cuda-mps-control -d && echo "start_server -uid $(id -u)" | nvidia-cuda-mps-control >/dev/null; then
    _CUDA_MPS_STARTED=1
    # MPS remaps its visible GPU to 0-based indices for clients (single-GPU CI runners).
    if [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[1-9][0-9]*$ ]]; then
      _CUDA_MPS_SAVED_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
      export CUDA_VISIBLE_DEVICES=0
    fi
    # Assumes the sourcing script does not already register an EXIT trap.
    trap stop_cuda_mps EXIT
    rapids-logger "Started CUDA MPS daemon (pipe=${CUDA_MPS_PIPE_DIRECTORY})"
  else
    rapids-logger "Failed to start CUDA MPS daemon; continuing without MPS"
    stop_cuda_mps
  fi
}
