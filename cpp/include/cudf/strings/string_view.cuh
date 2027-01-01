/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/strings/detail/utf8.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/utilities/export.hpp>

#ifndef __CUDA_ARCH__
#include <cudf/utilities/error.hpp>
#endif

// This is defined when compiling with NVRTC. NVRTC cannot include thrust headers at this time.
#ifndef __CUDACC_RTC__
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#endif

#include <cuda/std/algorithm.max.h>
#include <cuda/std/algorithm.min.h>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/cstring>
#include <cuda/std/memory>
#include <cuda/std/utility>

// This file should only include device code logic.
// Host-only or host/device code should be defined in the string_view.hpp header file.

namespace CUDF_EXPORT cudf {
namespace strings {
namespace detail {

/**
 * @brief Return the number of UTF-8 characters in this provided char array.
 *
 * @param str String with encoded char bytes.
 * @param bytes Number of bytes in str.
 * @return The number of characters in the array.
 */
__device__ inline string_view::size_type characters_in_string(char const* str,
                                                              string_view::size_type bytes)
{
  if ((str == nullptr) || (bytes == 0)) return 0;
  auto ptr = reinterpret_cast<uint8_t const*>(str);
#ifndef __CUDACC_RTC__
  return thrust::count_if(
    thrust::seq, ptr, ptr + bytes, [](uint8_t chr) { return is_begin_utf8_char(chr); });
#else
  string_view::size_type chars = 0;
  auto const end               = ptr + bytes;
  while (ptr < end) {
    chars += is_begin_utf8_char(*ptr++);
  }
  return chars;
#endif
}

/**
 * @brief Byte offset reached while locating a UTF-8 character position and the remaining count.
 */
struct character_position_result {
  string_view::size_type byte_offset = 0;  ///< Byte offset reached in the string.
  string_view::size_type remaining_characters =
    0;  ///< Characters still needed to reach the requested position.
};

/**
 * @brief Count the bytes to a specified character position
 *
 * Returns the number of bytes and any left over position value.
 * The returned position is > 0 if the given position would read past
 * the end of the input string.
 *
 * @param d_str Input string to count bytes within
 * @param pos Character position to count to
 * @return The number of bytes and the left over non-counted position value
 */
__device__ inline character_position_result bytes_to_character_position(string_view d_str,
                                                                        string_view::size_type pos)
{
  string_view::size_type bytes = 0;
  auto ptr                     = d_str.data();
  auto const end_ptr           = ptr + d_str.size_bytes();
  while ((pos > 0) && (ptr < end_ptr)) {
    auto const width = strings::detail::bytes_in_utf8_byte(static_cast<uint8_t>(*ptr));
    if (width) { --pos; }
    bytes += width;
    ++ptr;
  }
  return {bytes, pos};
}

/**
 * @brief string value for sentinel which is used in min, max reduction
 * operators
 *
 * This sentinel string value is the highest possible valid UTF-8 encoded
 * character. This serves as identity value for maximum operator on string
 * values. Also, this char pointer serves as valid device pointer of identity
 * value for minimum operator on string values.
 */
static __constant__ char max_string_sentinel[5]{"\xF7\xBF\xBF\xBF"};  // NOLINT
}  // namespace detail
}  // namespace strings

/**
 * @brief Return minimum value associated with the string type
 *
 * This function is needed to be host callable because it is called by a host
 * callable function DeviceMax::identity<string_view>()
 *
 * @return An empty string
 */
CUDF_HOST_DEVICE inline string_view string_view::min() { return {}; }

/**
 * @brief Return maximum value associated with the string type
 *
 * This function is needed to be host callable because it is called by a host
 * callable function DeviceMin::identity<string_view>()
 *
 * @return A string value which represents the highest possible valid UTF-8 encoded
 * character.
 */
CUDF_HOST_DEVICE inline string_view string_view::max()
{
  char const* psentinel{nullptr};
#if defined(__CUDA_ARCH__)
  psentinel = &cudf::strings::detail::max_string_sentinel[0];
#else
  CUDF_CUDA_TRY(
    cudaGetSymbolAddress((void**)&psentinel, cudf::strings::detail::max_string_sentinel));
#endif
  return {psentinel, 4};
}

__device__ inline string_view::size_type string_view::length() const
{
  if (_length == UNKNOWN_STRING_LENGTH)
    _length = strings::detail::characters_in_string(_data, _bytes);
  return _length;
}

// @cond
// this custom iterator knows about UTF8 encoding
__device__ inline string_view::const_iterator::const_iterator(string_view const& str, size_type pos)
  : p{str.data()}, bytes{str.size_bytes()}, char_pos{pos}, byte_pos{str.byte_offset(pos)}
{
}

__device__ inline string_view::const_iterator::const_iterator(string_view const& str,
                                                              size_type pos,
                                                              size_type offset)
  : p{str.data()}, bytes{str.size_bytes()}, char_pos{pos}, byte_pos{offset}
{
}

__device__ inline string_view::const_iterator& string_view::const_iterator::operator++()
{
  if (byte_pos < bytes) {
    // max is used to prevent an infinite loop on invalid UTF-8 data
    byte_pos +=
      cuda::std::max(1, strings::detail::bytes_in_utf8_byte(static_cast<uint8_t>(p[byte_pos])));
  }
  ++char_pos;
  return *this;
}

__device__ inline string_view::const_iterator string_view::const_iterator::operator++(int)
{
  string_view::const_iterator tmp(*this);
  operator++();
  return tmp;
}

__device__ inline string_view::const_iterator string_view::const_iterator::operator+(
  string_view::const_iterator::difference_type offset) const
{
  const_iterator tmp(*this);
  size_type adjust = abs(offset);
  while (adjust-- > 0)
    offset > 0 ? ++tmp : --tmp;
  return tmp;
}

__device__ inline string_view::const_iterator& string_view::const_iterator::operator+=(
  string_view::const_iterator::difference_type offset)
{
  size_type adjust = abs(offset);
  while (adjust-- > 0)
    offset > 0 ? operator++() : operator--();
  return *this;
}

__device__ inline string_view::const_iterator& string_view::const_iterator::operator--()
{
  if (byte_pos > 0) {
    if (byte_pos == char_pos) {
      --byte_pos;
    } else {
      while (strings::detail::bytes_in_utf8_byte(static_cast<uint8_t>(p[--byte_pos])) == 0)
        ;
    }
  }
  --char_pos;
  return *this;
}

__device__ inline string_view::const_iterator string_view::const_iterator::operator--(int)
{
  string_view::const_iterator tmp(*this);
  operator--();
  return tmp;
}

__device__ inline string_view::const_iterator& string_view::const_iterator::operator-=(
  string_view::const_iterator::difference_type offset)
{
  size_type adjust = abs(offset);
  while (adjust-- > 0)
    offset > 0 ? operator--() : operator++();
  return *this;
}

__device__ inline string_view::const_iterator string_view::const_iterator::operator-(
  string_view::const_iterator::difference_type offset) const
{
  const_iterator tmp(*this);
  size_type adjust = abs(offset);
  while (adjust-- > 0)
    offset > 0 ? --tmp : ++tmp;
  return tmp;
}

__device__ inline string_view::const_iterator& string_view::const_iterator::move_to(
  size_type new_pos)
{
  *this += (new_pos - char_pos);  // more efficient than recounting from the start
  return *this;
}

__device__ inline bool string_view::const_iterator::operator==(
  string_view::const_iterator const& rhs) const
{
  return (p == rhs.p) && (char_pos == rhs.char_pos);
}

__device__ inline bool string_view::const_iterator::operator!=(
  string_view::const_iterator const& rhs) const
{
  return (p != rhs.p) || (char_pos != rhs.char_pos);
}

__device__ inline bool string_view::const_iterator::operator<(
  string_view::const_iterator const& rhs) const
{
  return (p == rhs.p) && (char_pos < rhs.char_pos);
}

__device__ inline bool string_view::const_iterator::operator<=(
  string_view::const_iterator const& rhs) const
{
  return (p == rhs.p) && (char_pos <= rhs.char_pos);
}

__device__ inline bool string_view::const_iterator::operator>(
  string_view::const_iterator const& rhs) const
{
  return (p == rhs.p) && (char_pos > rhs.char_pos);
}

__device__ inline bool string_view::const_iterator::operator>=(
  string_view::const_iterator const& rhs) const
{
  return (p == rhs.p) && (char_pos >= rhs.char_pos);
}

__device__ inline char_utf8 string_view::const_iterator::operator*() const
{
  char_utf8 chr = 0;
  strings::detail::to_char_utf8(p + byte_offset(), chr);
  return chr;
}

__device__ inline string_view::size_type string_view::const_iterator::position() const
{
  return char_pos;
}

__device__ inline string_view::size_type string_view::const_iterator::byte_offset() const
{
  return byte_pos;
}

__device__ inline string_view::const_iterator string_view::begin() const { return {*this, 0, 0}; }

__device__ inline string_view::const_iterator string_view::end() const
{
  return {*this, length(), size_bytes()};
}
// @endcond

__device__ inline char_utf8 string_view::operator[](size_type pos) const
{
  size_type offset = byte_offset(pos);
  if (offset >= _bytes) return 0;
  char_utf8 chr = 0;
  strings::detail::to_char_utf8(data() + offset, chr);
  return chr;
}

__device__ inline string_view::size_type string_view::byte_offset(size_type pos) const
{
  if (length() == size_bytes()) return pos;
  return strings::detail::bytes_to_character_position(*this, pos).byte_offset;
}

__device__ inline int string_view::compare(string_view const& in) const
{
  return compare(in.data(), in.size_bytes());
}

__device__ inline int string_view::compare(char const* data, size_type bytes) const
{
  size_type const len1 = size_bytes();
  auto const* ptr1     = reinterpret_cast<unsigned char const*>(this->data());
  auto const* ptr2     = reinterpret_cast<unsigned char const*>(data);
  if ((ptr1 == ptr2) && (bytes == len1)) return 0;
  size_type idx = 0;
#if defined(__CUDACC__)
  // Compare 4 bytes at a time using aligned word loads, realigning misaligned strings with a
  // funnel shift. Loads never extend past the last byte of either string.
  constexpr size_type word_size      = sizeof(cuda::std::uint32_t);
  constexpr size_type min_word_bytes = 2 * word_size;      // shorter strings use the byte loop
  constexpr size_type tail_bytes     = 2 * word_size - 2;  // most bytes left after the word loop

  auto const n = cuda::std::min(len1, bytes);
  if (n >= min_word_bytes) {
    // <cuda/memory> (cuda::align_down, cuda::ptr_rebind) cannot be used here: this header is also
    // compiled with NVRTC
    auto const offset1 = reinterpret_cast<cuda::std::uintptr_t>(ptr1) % word_size;
    auto const offset2 = reinterpret_cast<cuda::std::uintptr_t>(ptr2) % word_size;
    auto const sh1     = static_cast<cuda::std::uint32_t>(offset1) * 8u;
    auto const sh2     = static_cast<cuda::std::uint32_t>(offset2) * 8u;
    auto const* w1     = reinterpret_cast<cuda::std::uint32_t const*>(ptr1 - offset1);
    auto const* w2     = reinterpret_cast<cuda::std::uint32_t const*>(ptr2 - offset2);
    // memcpy keeps the word loads alias-safe; it compiles to a single aligned load
    auto const load = [](cuda::std::uint32_t const* w) {
      cuda::std::uint32_t v;
      cuda::std::memcpy(&v, cuda::std::assume_aligned<word_size>(w), sizeof(v));
      return v;
    };
    // a misaligned string also reads the next word, so it must stop one word earlier
    auto const load_limit = [](size_type size, cuda::std::uint32_t shift) {
      return shift ? size - word_size + static_cast<size_type>(shift / 8u) : size;
    };
    auto const limit = cuda::std::min(load_limit(len1, sh1), load_limit(bytes, sh2));
    // limit >= word_size + 1 here since n >= min_word_bytes, so the subtraction cannot underflow
    for (; idx <= limit - word_size; idx += word_size, ++w1, ++w2) {
      auto const v1 = sh1 ? __funnelshift_r(load(w1), load(w1 + 1), sh1) : load(w1);
      auto const v2 = sh2 ? __funnelshift_r(load(w2), load(w2 + 1), sh2) : load(w2);
      if (v1 != v2) {
        // byte-swap the little-endian words so the unsigned compare is lexicographic
        return cuda::std::byteswap(v1) < cuda::std::byteswap(v2) ? -1 : 1;
      }
    }
    // Compare the last tail_bytes before n with fixed-offset loads instead of a divergent loop.
    // Any bytes overlapping the word loop are already known to be equal.
    auto const tail = [n](unsigned char const* p) {
      cuda::std::uint64_t v = 0;
      cuda::std::memcpy(&v, p + n - tail_bytes, tail_bytes);
      return cuda::std::byteswap(v);  // first byte most significant
    };
    auto const t1 = tail(ptr1);
    auto const t2 = tail(ptr2);
    if (t1 != t2) { return t1 < t2 ? -1 : 1; }
    idx = n;
  }
#endif
  for (; (idx < len1) && (idx < bytes); ++idx) {
    if (*ptr1 != *ptr2) return static_cast<int32_t>(*ptr1) - static_cast<int32_t>(*ptr2);
    ++ptr1;
    ++ptr2;
  }
  if (idx < len1) return 1;
  if (idx < bytes) return -1;
  return 0;
}

__device__ inline bool string_view::operator==(string_view const& rhs) const
{
  return (size_bytes() == rhs.size_bytes()) && (compare(rhs) == 0);
}

__device__ inline bool string_view::operator!=(string_view const& rhs) const
{
  return compare(rhs) != 0;
}

__device__ inline bool string_view::operator<(string_view const& rhs) const
{
  return compare(rhs) < 0;
}

__device__ inline bool string_view::operator>(string_view const& rhs) const
{
  return compare(rhs) > 0;
}

__device__ inline bool string_view::operator<=(string_view const& rhs) const
{
  int rc = compare(rhs);
  return (rc == 0) || (rc < 0);
}

__device__ inline bool string_view::operator>=(string_view const& rhs) const
{
  int rc = compare(rhs);
  return (rc == 0) || (rc > 0);
}

__device__ inline string_view::size_type string_view::find(string_view const& str,
                                                           size_type pos,
                                                           size_type count) const
{
  return find(str.data(), str.size_bytes(), pos, count);
}

template <bool forward>
__device__ inline string_view::size_type string_view::find_impl(char const* str,
                                                                size_type bytes,
                                                                size_type pos,
                                                                size_type count) const
{
  // An empty target may have a null data pointer, for example when it comes from
  // a strings column with no character data; it is still found at pos.
  if ((!str && bytes > 0) || pos < 0) { return npos; }
  if (pos > 0 && pos > length()) { return npos; }

  // use iterator to help reduce character/byte counting
  auto const itr  = begin() + pos;
  auto const spos = itr.byte_offset();
  auto const epos =
    (count >= 0) && ((pos + count) < length()) ? (itr + count).byte_offset() : size_bytes();

  auto const find_length = (epos - spos) - bytes + 1;
  auto const d_target    = string_view{str, bytes};

  auto ptr = data() + (forward ? spos : (epos - bytes));
  for (size_type idx = 0; idx < find_length; ++idx) {
    if (d_target.compare(ptr, bytes) == 0) {
      return forward ? pos : character_offset(epos - bytes - idx);
    }
    // use pos to record the current find position
    pos += strings::detail::is_begin_utf8_char(*ptr);
    forward ? ++ptr : --ptr;
  }
  return npos;
}

__device__ inline string_view::size_type string_view::find(char const* str,
                                                           size_type bytes,
                                                           size_type pos,
                                                           size_type count) const
{
  return find_impl<true>(str, bytes, pos, count);
}

__device__ inline string_view::size_type string_view::find(char_utf8 chr,
                                                           size_type pos,
                                                           size_type count) const
{
  char str[sizeof(char_utf8)];  // NOLINT
  size_type chwidth = strings::detail::from_char_utf8(chr, str);
  return find(str, chwidth, pos, count);
}

__device__ inline string_view::size_type string_view::rfind(string_view const& str,
                                                            size_type pos,
                                                            size_type count) const
{
  return rfind(str.data(), str.size_bytes(), pos, count);
}

__device__ inline string_view::size_type string_view::rfind(char const* str,
                                                            size_type bytes,
                                                            size_type pos,
                                                            size_type count) const
{
  return find_impl<false>(str, bytes, pos, count);
}

__device__ inline string_view::size_type string_view::rfind(char_utf8 chr,
                                                            size_type pos,
                                                            size_type count) const
{
  char str[sizeof(char_utf8)];  // NOLINT
  size_type chwidth = strings::detail::from_char_utf8(chr, str);
  return rfind(str, chwidth, pos, count);
}

// parameters are character position values
__device__ inline string_view string_view::substr(size_type pos, size_type count) const
{
  if (pos < 0 || pos >= length()) { return string_view{}; }
  auto const spos = begin() + pos;
  auto const epos = count >= 0 ? (spos + count) : const_iterator{*this, _length, size_bytes()};
  auto ss = string_view{data() + spos.byte_offset(), epos.byte_offset() - spos.byte_offset()};
  // this potentially saves redundant character counting downstream
  if (_length != UNKNOWN_STRING_LENGTH) { ss._length = epos.position() - spos.position(); }
  return ss;
}

__device__ inline string_view::size_type string_view::character_offset(size_type bytepos) const
{
  if (length() == size_bytes()) return bytepos;
  return strings::detail::characters_in_string(data(), bytepos);
}

}  // namespace CUDF_EXPORT cudf
