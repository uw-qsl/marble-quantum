// Range analysis (Interval.h): the bit operations & ^ and the shifts, each matching the front end's range analysis.

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "CanonicalRequests.h"
#include "Ranges.h"
#include "marble/math/Faults.h"

namespace marble::math::detail {

// & with an operand of range [0, h] gives [0, h]: with both nonnegative, the smaller h if decided, else the
// parameter-only operand's (the mask), else the right operand's.
Ranges::Step<Ranges::Range> Ranges::bitwise_and(const Formula &f) {
  struct Mask {
    ExprId operand;
    Interval range;
  };
  std::vector<Mask> masks;
  for (const ExprId operand : {f.args[1], f.args[0]}) {
    MARBLE_CO_TRY(r, (co_await range_of(operand)));
    if (r.has_value() && nonneg(r->lo) == Tri::true_) {
      masks.push_back(Mask{.operand = operand, .range = *r});
    }
  }
  if (masks.empty()) {
    co_return std::nullopt;
  }
  if (masks.size() == 2) {
    const std::array tops = {masks[0].range.hi, masks[1].range.hi};
    if (const std::optional<PolyId> low = extreme(tops, End::least); low.has_value()) {
      co_return Interval{.lo = PolyId(0), .hi = *low};
    }
    for (const Mask &mask : masks) {
      MARBLE_CO_TRY(fixed, (co_await parameters_only(mask.operand)));
      if (fixed.has_value()) {
        co_return Interval{.lo = PolyId(0), .hi = mask.range.hi};
      }
    }
  }
  co_return Interval{.lo = PolyId(0), .hi = masks[0].range.hi};
}

// xor of nonnegative operands: [0, hi_a + hi_b], since a xor b = a + b - 2 (a and b) <= a + b; and
// [0, 2^max(w1, w2) - 1] where both widths are known, which is the one taken when it is decided to be the smaller
// (the front end's range analysis takes the same two).
Ranges::Step<Ranges::Range> Ranges::bitwise_xor(const Formula &f) {
  std::array<PolyId, 2> tops{};
  std::array<std::optional<PolyId>, 2> widths{};
  for (std::size_t i = 0; i < 2; ++i) {
    MARBLE_CO_TRY(r, (co_await range_of(f.args[i])));
    if (!r.has_value() || nonneg(r->lo) != Tri::true_) {
      co_return std::nullopt;
    }
    tops.at(i) = r->hi;
    MARBLE_CO_TRY(count, add_within(ctx_, r->hi, ctx_.constant(Rational(1)), &meter_));
    MARBLE_CO_TRY(w, bits_of(ctx_, count, meter_));
    widths.at(i) = w;
  }
  MARBLE_CO_TRY(added, add_within(ctx_, tops[0], tops[1], &meter_));
  const auto [first, second] = widths;
  if (first.has_value() && second.has_value()) {
    const std::array both = {*first, *second};
    if (const std::optional<PolyId> w = extreme(both, End::greatest); w.has_value()) {
      MARBLE_CO_TRY(power, two_to(*w));
      const PolyId bits = less_one(power);
      const std::array candidates = {bits, added};
      const std::optional<PolyId> least = extreme(candidates, End::least);
      co_return Interval{.lo = PolyId(0), .hi = least.value_or(bits)};
    }
  }
  co_return Interval{.lo = PolyId(0), .hi = added};
}

// >> k and << k act on both ends, for an amount k >= 0; for a variable amount, by the signs of the ends. A shift by
// k <= 0 is the other shift by -k, as its canonical form is (Symbols.cpp).
Ranges::Step<Ranges::Range> Ranges::shift(const Formula &f) {
  MARBLE_CO_TRY(a, (co_await range_of(f.args[0])));
  MARBLE_CO_TRY(amount, (co_await range_of(f.args[1])));
  if (!a.has_value() || !amount.has_value()) {
    co_return std::nullopt;
  }
  bool right = f.op == FormulaOp::shr;
  std::optional<Interval> k = amount;
  if (nonneg(amount->lo) != Tri::true_) {
    if (nonneg(negated(amount->hi)) != Tri::true_) {
      co_return std::nullopt;
    }
    right = !right;
    k = Interval{.lo = negated(amount->hi), .hi = negated(amount->lo)};
  }
  const auto at = [&](PolyId x, PolyId s) -> std::expected<PolyId, Error> {
    MARBLE_TRY(scale, two_to(s));
    if (right) { // floor(x / 2^s), a floor the decider bounds (Floors.cpp)
      const std::array args = {x, scale};
      return opaque_within(ctx_, OpaqueOp::div, args, {}, meter_);
    }
    return mul(x, scale); // x 2^s
  };
  // Which amount gives each end: for >>, the larger lowers a negative end; for <<, it raises a nonnegative one.
  const auto side = [&](PolyId end) {
    return k->lo == k->hi ? Tri::true_ : nonneg(right ? less_one(negated(end)) : end);
  };
  const Tri lo_side = side(a->lo);
  const Tri hi_side = side(a->hi);
  if (lo_side == Tri::unknown || hi_side == Tri::unknown) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(lo, at(a->lo, lo_side == Tri::true_ ? k->lo : k->hi));
  MARBLE_CO_TRY(hi, at(a->hi, hi_side == Tri::true_ ? k->hi : k->lo));
  co_return Interval{.lo = lo, .hi = hi};
}

} // namespace marble::math::detail
