# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reruns copy successful jobs with new IDs and attempt numbers, but retain their
# execution times. Recover the original job for each latest execution so reports
# and artifacts still match; a genuinely rerun job supersedes earlier evidence.
[.[].jobs[]]
| group_by(.name)
| map(
    max_by(.id) as $latest
    | if $latest.started_at == null then $latest
      else map(select(.started_at == $latest.started_at
                      and .completed_at == $latest.completed_at))
           | min_by(.id)
      end
  )
