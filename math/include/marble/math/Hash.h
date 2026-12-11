#pragma once

// Structural hash and equality, written once per value type: a value type declares
//   auto fields() const { return std::tie(a, b, ...); }
// and both its operator== and structural_hash are derived from that one field list.

#include <concepts>
#include <cstdint>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cstdlib> // ankerl::unordered_dense calls abort() without including it, under -fno-exceptions

#include <ankerl/unordered_dense.h>

#include "marble/math/Ids.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {

template <class T>
concept HasFields = requires(const T &value) { value.fields(); };

// Combines a hash into a seed, then mixes every bit into every other (splitmix64's finalizer): no input, zero
// included, is absorbed.
inline std::uint64_t hash_mix(std::uint64_t seed, std::uint64_t value) {
  std::uint64_t x = seed ^ (value + 0x9E3779B97F4A7C15ULL + (seed << 6U) + (seed >> 2U));
  x ^= x >> 30U;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27U;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31U;
  return x;
}

template <class T> std::uint64_t structural_hash(const T &value);

namespace detail {

template <class T> std::uint64_t hash_one(const T &value) {
  if constexpr (std::is_enum_v<T>) {
    return hash_mix(0x1D, static_cast<std::uint64_t>(value));
  } else if constexpr (std::integral<T>) {
    return hash_mix(0x2B, static_cast<std::uint64_t>(value));
  } else if constexpr (std::same_as<T, std::string>) {
    return ankerl::unordered_dense::hash<std::string>()(value);
  } else if constexpr (std::same_as<T, Integer> || std::same_as<T, Rational>) {
    return value.hash();
  } else if constexpr (requires { value.value(); }) { // an Id
    return hash_mix(0x3F, value.value());
  } else {
    return structural_hash(value);
  }
}

template <class T> std::uint64_t hash_one(const std::vector<T> &values) {
  std::uint64_t seed = hash_mix(0x47, values.size());
  for (const T &value : values) {
    seed = hash_mix(seed, hash_one(value));
  }
  return seed;
}

} // namespace detail

// The hash of a value type, from its field list.
template <class T> std::uint64_t structural_hash(const T &value) {
  static_assert(HasFields<T>, "a value type declares fields()");
  return std::apply(
      [](const auto &...field) {
        std::uint64_t seed = 0x5A;
        ((seed = hash_mix(seed, detail::hash_one(field))), ...);
        return seed;
      },
      value.fields());
}

} // namespace marble::math
