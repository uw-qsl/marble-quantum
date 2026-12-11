#pragma once

// RealBall: a real number's enclosure, a value type over arb's ball (midpoint and radius, rounded outward), at the
// working precision each operation is given. For an independent numeric check of an exact computation (Construct's
// reduction by minors replays its rotations in balls): every operation's result contains the exact result of the exact
// operands the balls contain, so a ball that excludes a value proves the exact one is not it.

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include <flint/arb.h>

#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math {

class RealBall {
public:
  RealBall() { arb_init(value_); }
  ~RealBall() { arb_clear(value_); }
  RealBall(const RealBall &other) : RealBall() { arb_set(value_, other.value_); }
  RealBall(RealBall &&other) noexcept : RealBall() { arb_swap(value_, other.value_); }
  RealBall &operator=(const RealBall &other) {
    arb_set(value_, other.value_);
    return *this;
  }
  RealBall &operator=(RealBall &&other) noexcept {
    arb_swap(value_, other.value_);
    return *this;
  }

  // Enclose a printed decimal without constructing the power of ten in its exponent.
  static std::optional<RealBall> fromDecimal(std::string_view text);

  // q, rounded outward to `bits`.
  static RealBall of(const Rational &q, long bits);
  // π, enclosed at `bits`.
  static RealBall pi(long bits);
  // a + b·√δ, δ ≥ 1, within its precision relative to the value (not to |a| + |b|·√δ: no cancellation).
  static RealBall of(const Rational &a, const Rational &b, const Integer &delta, long bits);

  [[nodiscard]] RealBall add(const RealBall &o, long bits) const;
  [[nodiscard]] RealBall sub(const RealBall &o, long bits) const;
  [[nodiscard]] RealBall mul(const RealBall &o, long bits) const;
  // nullopt where o contains 0.
  [[nodiscard]] std::optional<RealBall> div(const RealBall &o, long bits) const;
  // √ of the ball's nonnegative part; nullopt where it is all negative.
  [[nodiscard]] std::optional<RealBall> sqrt(long bits) const;
  // arccos of every point, in [0, π]; nullopt where the ball is not within [−1, 1].
  [[nodiscard]] std::optional<RealBall> acos(long bits) const;
  [[nodiscard]] RealBall neg() const;
  // |x| over the ball (about |midpoint|, the same radius).
  [[nodiscard]] RealBall abs() const;
  // The ball times 2^e, exactly.
  [[nodiscard]] RealBall mul_2exp(long e) const;
  // The sine and the cosine of every point, enclosed at `bits`.
  [[nodiscard]] std::pair<RealBall, RealBall> sin_cos(long bits) const;
  // The ball less the floor of its midpoint: where the ball is narrow, an enclosure of the value's place past an
  // integer (about [0, 1), a little past either end where the ball holds an integer).
  [[nodiscard]] RealBall past_floor_of_mid(long bits) const;

  // The sign every point has: 1, −1, or nullopt where the ball contains 0.
  [[nodiscard]] std::optional<int> sign() const;
  // Whether the two balls share a point (the same exact value may lie in both).
  [[nodiscard]] bool overlaps(const RealBall &o) const;
  // Whether every point lies below every point of o, or above: a certified order (neither where they overlap).
  [[nodiscard]] bool below(const RealBall &o) const;
  [[nodiscard]] bool above(const RealBall &o) const;
  // Whether some integer lies in the ball.
  [[nodiscard]] bool holds_an_integer() const;
  // Whether the ball is finite.
  [[nodiscard]] bool finite() const;
  // The order of the two midpoints, exactly: a rank among balls (an order to sort by), never a proof of the values'.
  [[nodiscard]] int compare_mids(const RealBall &o) const;
  // The ball's ends as fractions, exactly (the midpoint less and plus the radius, rounded outward only where the radius
  // lies more than 64 bits below the midpoint's last bit): lo <= every point <= hi. nullopt where it is not finite or
  // an end, written as a
  // fraction, would take more than `mostBits` bits (Budget::number_bits).
  [[nodiscard]] std::optional<std::pair<Rational, Rational>> ends(std::uint64_t mostBits) const;
  // The least and the greatest |x| over the ball, exactly (the least 0 where the ball holds 0); nullopt as for ends.
  [[nodiscard]] std::optional<Rational> least_magnitude(std::uint64_t mostBits) const;
  [[nodiscard]] std::optional<Rational> greatest_magnitude(std::uint64_t mostBits) const;
  // Whether every point lies within [−2^e, 2^e].
  [[nodiscard]] bool within(long e) const;
  // The midpoint, rounded to a double: an output (a decimal to print), never a decision.
  [[nodiscard]] double mid() const;

  // arb's ball, for a computation in arb itself (a host's enclosure: ExactExprs::defined).
  [[nodiscard]] arb_srcptr raw() const { return value_; }
  arb_ptr raw() { return value_; }

private:
  arb_t value_;
};

} // namespace marble::math
