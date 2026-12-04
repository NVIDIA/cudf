/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "timer.hpp"

#include <cuda/iterator>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <format>
#include <iostream>

#pragma once

/**
 * @brief Times `f` over `iterations` runs, excluding the first run (warm-up) when
 * `iterations > 1`
 *
 * `f` must synchronize the work it times.
 *
 * @tparam F Callable with no arguments
 * @param f Work to time
 * @param iterations Number of runs
 * @param verbose Whether to print the time of each run and the average
 * @return Average time in ms
 */
template <std::invocable F>
double benchmark(F&& f, std::size_t iterations, bool verbose = true)
{
  auto total_time = double{0.0};

  std::for_each(
    cuda::counting_iterator<std::size_t>{0}, cuda::counting_iterator{iterations}, [&](auto iter) {
      timer timer;

      f();

      auto elapsed_time_ms =
        std::chrono::duration_cast<std::chrono::microseconds>(timer.elapsed()).count() /
        double{1000.0};

      if (verbose) {
        std::cout << std::format("Iteration: {}, time: {} ms\n", iter, elapsed_time_ms);
      }

      if (iterations == 1 or (iter != 0)) { total_time += elapsed_time_ms; }
    });

  auto const average = total_time / std::max<std::size_t>(1, iterations - 1);
  if (verbose) {
    std::cout << std::format("Average time (first iteration excluded if iterations > 1): {} ms\n\n",
                             average);
  }
  return average;
}
