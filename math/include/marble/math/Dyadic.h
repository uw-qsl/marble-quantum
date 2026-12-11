#pragma once

// Dyadic: an exact dyadic rational m·2^e (any integer m, any exponent e), or −∞ or +∞: a value type over arb's arf,
// ordered exactly. The ends of a RealBall are dyadic, so a ball's enclosure is read as two of these with nothing
// rounded between; integers of any length are dyadic too. An index that orders values by such ends orders them as
// finely as the balls do, at every magnitude. Example: the ball of 1/3 at 64 bits has the ends
// 6148914691236517205·2^−64 and 6148914691236517206·2^−64.

#include <compare>
#include <cstdint>
#include <optional>

#include <flint/arf.h>

#include "marble/math/Integer.h"
#include "marble/math/Rational.h"
#include "marble/math/RealBall.h"

namespace marble::math {

class Dyadic {
public:
  Dyadic() { arf_init(value_); } // 0
  explicit Dyadic(std::int64_t v) : Dyadic() { arf_set_si(value_, v); }
  ~Dyadic() { arf_clear(value_); }
  Dyadic(const Dyadic &other) : Dyadic() { arf_set(value_, other.value_); }
  Dyadic(Dyadic &&other) noexcept : Dyadic() { arf_swap(value_, other.value_); }
  Dyadic &operator=(const Dyadic &other) {
    arf_set(value_, other.value_);
    return *this;
  }
  Dyadic &operator=(Dyadic &&other) noexcept {
    arf_swap(value_, other.value_);
    return *this;
  }

  static Dyadic of(const Integer &v); // exactly
  static Dyadic infinity();
  static Dyadic negative_infinity();
  // A ball's ends: lower_end ≤ every point ≤ upper_end (−∞ and +∞ where the ball is not finite), the midpoint less and
  // plus the radius exactly, rounded outward only where the radius lies more than 64 bits below the midpoint's last
  // bit.
  static Dyadic lower_end(const RealBall &ball);
  static Dyadic upper_end(const RealBall &ball);

  enum class Round : std::uint8_t { down, up };
  // The precision that rounds nothing: the result exactly, however many bits it takes (a sum of values whose exponents
  // lie far apart takes as many as their distance: for products, or sums of values of like size).
  static constexpr long kExact = 0;
  // a + b and a·b rounded `way` to `bits` significant bits (exact where they fit, or for kExact), so that a sum or a
  // product of lower ends stays a lower end. ∞ − ∞ and 0·∞ take the rounding's own infinity (−∞ down, +∞ up), so
  // that a bound read from them bounds nothing.
  [[nodiscard]] static Dyadic sum(const Dyadic &a, const Dyadic &b, long bits, Round way);
  [[nodiscard]] static Dyadic product(const Dyadic &a, const Dyadic &b, long bits, Round way);
  [[nodiscard]] Dyadic operator-() const; // exactly
  // The value rounded `way` to `bits` significant bits (itself where it fits): a short bound on the same side.
  [[nodiscard]] Dyadic rounded(long bits, Round way) const;

  [[nodiscard]] bool finite() const { return arf_is_finite(value_) != 0; }
  [[nodiscard]] int sign() const { return arf_sgn(value_); }
  // For a finite v ≠ 0: the exponent e with 2^(e−1) ≤ |v| < 2^e (as frexp's), where it fits 64 bits.
  [[nodiscard]] std::optional<std::int64_t> exponent() const;
  // For a finite v ≠ 0: the top `bits` bits of |v|'s significand, the leading one the first of them (bits ≤ 63), an
  // integer in [2^(bits − 1), 2^bits): |v| truncated to them, read as an integer (0 where bits is 0).
  [[nodiscard]] std::uint64_t leading_bits(unsigned bits) const;
  // The value as a fraction, exactly: nullopt for an infinity or where it would take more than `mostBits` bits.
  [[nodiscard]] std::optional<Rational> rational(std::uint64_t mostBits) const;
  // The nearest double, or the double rounded `way`: an output (a decimal to print), never a decision.
  [[nodiscard]] double to_double() const { return arf_get_d(value_, ARF_RND_NEAR); }
  [[nodiscard]] double to_double(Round way) const {
    return arf_get_d(value_, way == Round::down ? ARF_RND_FLOOR : ARF_RND_CEIL);
  }

  friend std::strong_ordering operator<=>(const Dyadic &a, const Dyadic &b) {
    const int order = arf_cmp(a.value_, b.value_);
    return order < 0 ? std::strong_ordering::less
                     : (order > 0 ? std::strong_ordering::greater : std::strong_ordering::equal);
  }
  friend bool operator==(const Dyadic &a, const Dyadic &b) { return arf_equal(a.value_, b.value_) != 0; }

  [[nodiscard]] arf_srcptr raw() const { return value_; }

private:
  arf_t value_;
};

} // namespace marble::math
