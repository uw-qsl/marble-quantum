// Range analysis (Interval.h): the rules of the arithmetic operations, each matching the front end's range analysis.

#include <algorithm>
#include <array>
#include <utility>
#include <vector>

#include "CanonicalRequests.h"
#include "Ranges.h"
#include "marble/math/FactorMultiplicities.h"
#include "marble/math/Faults.h"

namespace marble::math {

std::vector<std::pair<ExprId, std::uint32_t>> factor_multiplicities(std::span<const ExprId> factors) {
  std::vector<std::pair<ExprId, std::uint32_t>> powers;        // each factor once, in order, with its multiplicity
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> at; // by factor, so counting is linear, not quadratic
  for (const ExprId factor : factors) {
    const auto [found, fresh] = at.try_emplace(factor.value(), powers.size());
    if (fresh) {
      powers.emplace_back(factor, 1);
    } else {
      ++powers[found->second].second;
    }
  }
  return powers;
}

} // namespace marble::math

namespace marble::math::detail {

std::expected<std::optional<Interval>, Error> Ranges::times(const Interval &a, const Interval &b) {
  if (nonneg(a.lo) == Tri::true_ && nonneg(b.lo) == Tri::true_) {
    MARBLE_TRY(lo, mul(a.lo, b.lo));
    MARBLE_TRY(hi, mul(a.hi, b.hi));
    return Interval{.lo = lo,
                    .hi = hi,
                    .lo_form = join(FormulaOp::mul, {end_form(a, false), end_form(b, false)}),
                    .hi_form = join(FormulaOp::mul, {end_form(a, true), end_form(b, true)})};
  }
  std::array<PolyId, 4> corners{};
  std::array<Form, 4> written{}; // each corner's form, the one the minimum or maximum chooses is the end's
  std::size_t i = 0;
  for (const bool x : {false, true}) {
    for (const bool y : {false, true}) {
      MARBLE_ASSIGN_OR_RETURN(corners.at(i), mul(x ? a.hi : a.lo, y ? b.hi : b.lo));
      written.at(i++) = join(FormulaOp::mul, {end_form(a, x), end_form(b, y)});
    }
  }
  const std::optional<std::size_t> lo = extreme_at(corners, End::least);
  const std::optional<std::size_t> hi = extreme_at(corners, End::greatest);
  return lo.has_value() && hi.has_value() ? Range(Interval{.lo = corners.at(*lo),
                                                           .hi = corners.at(*hi),
                                                           .lo_form = written.at(*lo),
                                                           .hi_form = written.at(*hi)})
                                          : std::nullopt;
}

Ranges::Sign Ranges::sign_of(const Interval &r) {
  if (nonneg(r.lo) == Tri::true_) {
    return Sign::nonnegative;
  }
  if (nonneg(negated(r.hi)) == Tri::true_) {
    return Sign::nonpositive;
  }
  if (nonneg(negated(r.lo)) == Tri::true_ && nonneg(r.hi) == Tri::true_) {
    return Sign::across;
  }
  return Sign::undecided;
}

std::expected<std::optional<Interval>, Error> Ranges::times_by_signs(const Interval &a, Sign as, const Interval &b,
                                                                     Sign bs) {
  if (as == Sign::undecided || bs == Sign::undecided || (as == Sign::across && bs == Sign::across)) {
    return times(a, b);
  }
  // For a = [a0, a1] and b = [b0, b1], the corner of each end as (which end of a, which end of b), true for the high.
  struct Corners {
    bool loA, loB, hiA, hiB;
  };
  const auto corner = [](bool loA, bool loB, bool hiA, bool hiB) {
    return Corners{.loA = loA, .loB = loB, .hiA = hiA, .hiB = hiB};
  };
  const auto corners = [&]() -> Corners {
    switch (as) {
    case Sign::nonnegative:
      return bs == Sign::nonnegative   ? corner(false, false, true, true) // [a0 b0, a1 b1]
             : bs == Sign::nonpositive ? corner(true, false, false, true) // [a1 b0, a0 b1]
                                       : corner(true, false, true, true); // [a1 b0, a1 b1]
    case Sign::nonpositive:
      return bs == Sign::nonnegative   ? corner(false, true, true, false)   // [a0 b1, a1 b0]
             : bs == Sign::nonpositive ? corner(true, true, false, false)   // [a1 b1, a0 b0]
                                       : corner(false, true, false, false); // [a0 b1, a0 b0]
    case Sign::across:
    case Sign::undecided: // turned to times() above
      break;
    }
    return bs == Sign::nonnegative ? corner(false, true, true, true)    // [a0 b1, a1 b1]
                                   : corner(true, false, false, false); // [a1 b0, a0 b0]
  }();
  const auto end = [&](bool hiA, bool hiB) { return mul(hiA ? a.hi : a.lo, hiB ? b.hi : b.lo); };
  MARBLE_TRY(lo, end(corners.loA, corners.loB));
  MARBLE_TRY(hi, end(corners.hiA, corners.hiB));
  return Interval{.lo = lo,
                  .hi = hi,
                  .lo_form = join(FormulaOp::mul, {end_form(a, corners.loA), end_form(b, corners.loB)}),
                  .hi_form = join(FormulaOp::mul, {end_form(a, corners.hiA), end_form(b, corners.hiB)})};
}

// A factor that occurs k times is its k-th power (literal_power), whose range keeps the dependency that the product of
// k ranges loses: (i - j) (i - j) is at least 0. Each factor's sign is decided once, on its own range's ends, and the
// product so far keeps the sign its factors' signs give it (nonnegative times nonpositive is nonpositive, anything
// times across is across), so that no comparison is ever decided on the product so far: of k factors, where the
// corners of the product so far would be compared k times at degrees up to k.
Ranges::Step<Ranges::Range> Ranges::product(std::span<const ExprId> factors) {
  Range out;
  Sign outSign = Sign::undecided;
  for (const auto &[factor, k] : factor_multiplicities(factors)) {
    MARBLE_CO_TRY(base, (co_await range_of(factor)));
    Range next = base;
    if (k > 1) {
      MARBLE_CO_ASSIGN_OR_RETURN(next, literal_power(base, k));
    }
    if (!next.has_value()) {
      co_return std::nullopt;
    }
    const Sign nextSign = sign_of(*next);
    if (!out.has_value()) { // the first
      out = next;
      outSign = nextSign;
      continue;
    }
    MARBLE_CO_ASSIGN_OR_RETURN(out, times_by_signs(*out, outSign, *next, nextSign));
    if (!out.has_value()) {
      co_return std::nullopt;
    }
    // an undecided sign is decided again on the product it leaves (once for each such factor)
    outSign = outSign == Sign::undecided || nextSign == Sign::undecided ? sign_of(*out)
              : outSign == Sign::across || nextSign == Sign::across     ? Sign::across
              : outSign == nextSign                                     ? Sign::nonnegative
                                                                        : Sign::nonpositive;
  }
  co_return out;
}

// (-1)^e in [-1, 1]; c^e for a literal c >= 1 or a parameter of minimum at least 1, and e >= 0: [c^lo, c^hi], the
// index powers (index_power_within: a monomial where the end is in parameters and decided >= 0, else pow(c, end), each
// exact for an end >= 0, and nondecreasing in it for c >= 1); e^k for a positive literal k (literal_power).
Ranges::Step<Ranges::Range> Ranges::power(const Formula &f) {
  const Formula &base = node(formulas_, f.args[0]);
  if (base.op == FormulaOp::integer && base.number == Rational(-1)) {
    co_return Interval{.lo = ctx_.constant(Rational(-1)), .hi = ctx_.constant(Rational(1))};
  }
  std::optional<PolyId> c;
  if (base.op == FormulaOp::integer && base.number >= Rational(1)) {
    c = ctx_.constant(base.number);
  } else if (base.op == FormulaOp::param && ctx_.domain().minimum(base.name) >= Integer(1)) {
    c = ctx_.symbol(param_symbol(ctx_, base.name));
  }
  if (c.has_value()) {
    MARBLE_CO_TRY(r, (co_await range_of(f.args[1])));
    if (r.has_value() && nonneg(r->lo) == Tri::true_) {
      MARBLE_CO_TRY(lo, index_power_within(ctx_, *c, r->lo, meter_));
      MARBLE_CO_TRY(hi, index_power_within(ctx_, *c, r->hi, meter_));
      co_return Interval{.lo = lo,
                         .hi = hi,
                         .lo_form = join(FormulaOp::pow, {f.args[0], end_form(*r, false)}),
                         .hi_form = join(FormulaOp::pow, {f.args[0], end_form(*r, true)})};
    }
  }
  const Formula &exponent = node(formulas_, f.args[1]);
  const std::optional<std::uint64_t> k =
      exponent.op == FormulaOp::integer ? exponent.number.numerator().as_natural_at_most(kMaxExponent) : std::nullopt;
  if (k.has_value() && *k >= 1) {
    MARBLE_CO_TRY(r, (co_await range_of(f.args[0])));
    co_return literal_power(r, static_cast<std::uint32_t>(*k));
  }
  co_return std::nullopt;
}

// e^k for a positive literal k: [lo^k, hi^k] when k is odd or lo >= 0, [hi^k, lo^k] when k is even and
// hi <= 0, and [0, max(lo^k, hi^k)] when k is even and lo <= 0 <= hi; unknown when no case is proved.
std::expected<std::optional<Interval>, Error> Ranges::literal_power(const Range &base, std::uint32_t k) {
  if (!base.has_value()) {
    return std::nullopt;
  }
  MARBLE_TRY(lo, compact_power_within(ctx_, base->lo, k, meter_));
  MARBLE_TRY(hi, compact_power_within(ctx_, base->hi, k, meter_));
  const Form exponent = number(k);
  const Form lo_form = join(FormulaOp::pow, {end_form(*base, false), exponent}); // lo^k and hi^k as written
  const Form hi_form = join(FormulaOp::pow, {end_form(*base, true), exponent});
  if (k % 2 == 1 || nonneg(base->lo) == Tri::true_ || fault_on(Fault::interval_even_power)) {
    return Interval{.lo = lo, .hi = hi, .lo_form = lo_form, .hi_form = hi_form};
  }
  if (nonneg(negated(base->hi)) == Tri::true_) {
    return Interval{.lo = hi, .hi = lo, .lo_form = hi_form, .hi_form = lo_form};
  }
  if (nonneg(negated(base->lo)) == Tri::true_ && nonneg(base->hi) == Tri::true_) {
    const std::array<PolyId, 2> ends = {lo, hi};
    const std::optional<std::size_t> top = extreme_at(ends, End::greatest);
    return top.has_value()
               ? Range(Interval{.lo = PolyId(0), .hi = ends.at(*top), .hi_form = *top == 0 ? lo_form : hi_form})
               : std::nullopt;
  }
  return std::nullopt;
}

// mod M, with M parameter-only and positive: [0, M - 1], or the operand's own range when that already lies inside.
Ranges::Step<Ranges::Range> Ranges::modulo(const Formula &f) {
  MARBLE_CO_TRY(m, (co_await parameters_only(f.args[1])));
  if (!m.has_value()) {
    co_return std::nullopt;
  }
  const PolyId top = less_one(*m);
  if (nonneg(top) != Tri::true_) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(r, (co_await range_of(f.args[0])));
  if (r.has_value() && nonneg(r->lo) == Tri::true_ && nonneg(minus(top, r->hi)) == Tri::true_) {
    co_return r;
  }
  co_return Interval{.lo = PolyId(0), .hi = top};
}

// div d, with d parameter-only and positive: [lo div d, hi div d].
Ranges::Step<Ranges::Range> Ranges::quotient(const Formula &f) {
  if (sort(formulas_, f.args[1]) != Sort::index) { // a divisor's polynomial is an index one (parameters_only)
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(d, (co_await parameters_only(f.args[1])));
  if (!d.has_value() || nonneg(less_one(*d)) != Tri::true_) {
    co_return std::nullopt;
  }
  // (X / L) div d = X div (L·d) for integers L, d >= 1: floor(floor(X / L) / d) is floor(X / (L·d)), so j / 2 div 1 is
  // j div 2 (a number operand's floor: Formulas.cpp)
  ExprId numerator = f.args[0];
  PolyId divisor = *d;
  if (const Formula &q = node(formulas_, numerator); q.op == FormulaOp::quotient && integral(formulas_, q.args[0])) {
    if (sort(formulas_, q.args[1]) != Sort::index) {
      co_return std::nullopt;
    }
    MARBLE_CO_TRY(l, (co_await parameters_only(q.args[1])));
    if (!l.has_value() || nonneg(less_one(*l)) != Tri::true_) {
      co_return std::nullopt;
    }
    MARBLE_CO_ASSIGN_OR_RETURN(divisor, mul(*l, divisor));
    numerator = q.args[0];
  }
  if (!integral(formulas_, numerator)) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(r, (co_await range_of(numerator)));
  if (!r.has_value()) {
    co_return std::nullopt;
  }
  const std::array lo_args = {r->lo, divisor};
  const std::array hi_args = {r->hi, divisor};
  MARBLE_CO_TRY(lo, opaque_within(ctx_, OpaqueOp::div, lo_args, {}, meter_));
  MARBLE_CO_TRY(hi, opaque_within(ctx_, OpaqueOp::div, hi_args, {}, meter_));
  co_return Interval{.lo = lo, .hi = hi};
}

} // namespace marble::math::detail
