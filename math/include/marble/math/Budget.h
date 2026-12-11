#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "marble/math/BudgetKnobs.h"

namespace marble::math {

// The operations in a step of the meter (the unit of the step limits; math/lib/Cost.h's model prices work in operations
// of about half a nanosecond, so a step is about half a microsecond).
inline constexpr std::uint64_t kStepOps = 1'024;

// A count for the meter or a budget (operations, a step being kStepOps of them, products of numbers, nodes, bits), kept
// exactly below 2^128 and saturated past it. Exact past 64 bits, a count keeps its value, so that a minimum or a
// scaling of counts is exact and 2^64 operations are still 2^54 steps. A saturated count gives no number and is more
// than every limit: past 2^128, it stays past 2^64 - 1, the largest budget, whatever the cost model divides it by
// afterwards (2^64 at most in all; Cost.h divides by 2^13 at most in a charge, and the meter by kStepOps). Built from a
// count the caller holds, as `SaturatingCount(adders) * limbs`, or as pastAnyBudget(); the meter's charges take it
// (Context::spend_ops, spend_products and the rest) and spend it exactly as its count allows.
class SaturatingCount {
public:
  constexpr explicit SaturatingCount(std::uint64_t count) : count_(count) {}
  // A count past every budget: one past 2^128.
  [[nodiscard]] static constexpr SaturatingCount pastAnyBudget() { return {kLargest, true}; }

  // Whether the count is more than `limit`; a saturated count is more than every limit.
  [[nodiscard]] constexpr bool exceeds(std::uint64_t limit) const { return saturated_ || count_ > limit; }
  // Whether the count is known to be more than `other`: a saturated one is more than every unsaturated one, and of
  // two saturated counts neither is known to be more.
  [[nodiscard]] constexpr bool exceeds(SaturatingCount other) const {
    return !other.saturated_ && (saturated_ || count_ > other.count_);
  }
  // The count, where it is at most `most`; none where it is more, and so none for a saturated count.
  [[nodiscard]] constexpr std::optional<std::uint64_t> atMost(std::uint64_t most) const {
    return exceeds(most) ? std::nullopt : std::optional(static_cast<std::uint64_t>(count_));
  }
  // The count over `divisor` >= 1, rounded down: saturated where this one is.
  [[nodiscard]] constexpr SaturatingCount dividedBy(std::uint64_t divisor) const {
    return {count_ / divisor, saturated_};
  }
  // The count modulo `divisor` >= 1, where it is not saturated.
  [[nodiscard]] constexpr std::optional<std::uint64_t> remainder(std::uint64_t divisor) const {
    return saturated_ ? std::nullopt : std::optional(static_cast<std::uint64_t>(count_ % divisor));
  }
  // The bits of the count (0 for 0), where it is not saturated.
  [[nodiscard]] constexpr std::optional<std::uint64_t> bitWidth() const {
    if (saturated_) {
      return std::nullopt;
    }
    const auto high = static_cast<std::uint64_t>(count_ >> 64U);
    const auto low = static_cast<std::uint64_t>(count_);
    return high != 0 ? 64 + static_cast<std::uint64_t>(std::bit_width(high))
                     : static_cast<std::uint64_t>(std::bit_width(low));
  }
  // The count in decimal, where it is not saturated.
  [[nodiscard]] std::optional<std::string> decimal() const {
    if (saturated_) {
      return std::nullopt;
    }
    std::string digits;
    Wide rest = count_;
    do {
      digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(rest % 10)));
      rest /= 10;
    } while (rest != 0);
    return digits;
  }

  // The lesser of two counts, saturated only where both are; the greater, saturated where either is.
  friend constexpr SaturatingCount lesser(SaturatingCount a, SaturatingCount b) {
    return a.saturated_ || (!b.saturated_ && b.count_ < a.count_) ? b : a;
  }
  friend constexpr SaturatingCount greater(SaturatingCount a, SaturatingCount b) {
    return a.saturated_ || (!b.saturated_ && a.count_ > b.count_) ? a : b;
  }
  friend constexpr SaturatingCount operator*(SaturatingCount a, SaturatingCount b) {
    if ((!a.saturated_ && a.count_ == 0) || (!b.saturated_ && b.count_ == 0)) {
      return SaturatingCount(0);
    }
    Wide product = 0;
    return a.saturated_ || b.saturated_ || __builtin_mul_overflow(a.count_, b.count_, &product)
               ? pastAnyBudget()
               : SaturatingCount(product, false);
  }
  friend constexpr SaturatingCount operator+(SaturatingCount a, SaturatingCount b) {
    Wide sum = 0;
    return a.saturated_ || b.saturated_ || __builtin_add_overflow(a.count_, b.count_, &sum)
               ? pastAnyBudget()
               : SaturatingCount(sum, false);
  }
  friend constexpr SaturatingCount operator*(SaturatingCount a, std::uint64_t b) { return a * SaturatingCount(b); }
  friend constexpr SaturatingCount operator+(SaturatingCount a, std::uint64_t b) { return a + SaturatingCount(b); }
  friend constexpr SaturatingCount operator*(std::uint64_t a, SaturatingCount b) { return SaturatingCount(a) * b; }
  friend constexpr SaturatingCount operator+(std::uint64_t a, SaturatingCount b) { return SaturatingCount(a) + b; }

private:
  using Wide = unsigned __int128;
  constexpr SaturatingCount(Wide count, bool saturated) : count_(count), saturated_(saturated) {}
  static constexpr Wide kLargest = ~Wide{0};
  Wide count_;
  bool saturated_ = false;
};

// The most bits of a number p^k a constant exponent becomes (power_of): past it the power stays a symbol, 2^(-2^100)
// as an atom, so that no exponent is refused for its size; below it the number, under the bits budget in force. The
// default bits budget, fixed so that a value's form does not depend on a budget.
inline constexpr std::uint64_t kMostNumberBits = std::uint64_t{1} << 24U;

// A text's size, counted on its value's graph before it is printed, so that a text past the budget is never printed.
// `tree` is its tree's nodes in the units its reader counts against `nodes` (a formula's nodes as written, a
// polynomial's terms), each of which prints at least one character, and a node more for each whole word (8 bytes, 64
// bits) a name or a number holds, so that it bounds the bytes printed: a count, since a graph of n nodes can make a
// tree of 2^n; `dag` is the distinct nodes that hold them. A formula's text within the text budget reads back under it.
// A polynomial's reader bounds each polynomial it builds by `nodes`, while its text's size sums the terms of every
// argument printed (a symbol's at each use), so the text budget bounds what is printed; a polynomial's text past it may
// still read back.
struct TextSize {
  SaturatingCount tree{0};
  std::uint64_t dag = 0;
};

// What a printer that cannot fail prints for a text past budget.text_size: a marker that no reader takes as a value,
// never a truncated text, which could read back as another value. Read, it is the refusal again: error.budget_exceeded.
std::string unprinted(const TextSize &size, const Budget &budget);

} // namespace marble::math
