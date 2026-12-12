/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <format>
#include <iostream>

/**
 * @brief Light-weight timer for measuring elapsed time.
 *
 * A timer object constructed from std::chrono, instrumenting at microseconds
 * precision. Can display elapsed durations at milli and micro second
 * scales. The timer starts at object construction.
 */
class timer {
 public:
  using micros = std::chrono::microseconds;
  using millis = std::chrono::milliseconds;

  timer() { reset(); }
  void reset() { start_time = std::chrono::high_resolution_clock::now(); }
  auto elapsed() const { return (std::chrono::high_resolution_clock::now() - start_time); }
  void print_elapsed_micros() const
  {
    std::cout << std::format("Elapsed Time: {}us\n\n",
                             std::chrono::duration_cast<micros>(elapsed()).count());
  }
  void print_elapsed_millis() const
  {
    std::cout << std::format("Elapsed Time: {}ms\n\n",
                             std::chrono::duration_cast<millis>(elapsed()).count());
  }

 private:
  using time_point_t = std::chrono::time_point<std::chrono::high_resolution_clock>;
  time_point_t start_time;
};
