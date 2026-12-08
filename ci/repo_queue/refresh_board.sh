#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Use the same private state directory for manual and scheduled refreshes.
set -euo pipefail
if [[ $# -ne 1 || $1 != /* ]]; then
    printf 'Usage: %s /absolute/private/state-directory\n' "$0" >&2
    exit 2
fi

umask 077
state="$1"
mkdir -p -- "$state"
if [[ ! -d "$state" || ! -O "$state" || -L "$state" ]]; then
    printf 'Board refresh state must be an owned directory, not a symlink.\n' >&2
    exit 2
fi
chmod 700 -- "$state"

# Keep overlapping invocations away from the shared checkpoint and diagnostic logs.
exec 9>"$state/board-refresh.lock"
if ! flock -n 9; then
    printf 'Another board refresh is running.\n'
    exit 0
fi

unset SLACK_BOT_TOKEN
export GH_PROMPT_DISABLED=1
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 "$script_dir/scheduled.py" --scope all-open-prs --mode refresh \
    --reuse-evidence --output-dir "$state"
