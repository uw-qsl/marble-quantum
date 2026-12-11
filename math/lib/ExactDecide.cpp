// Questions about closed exact expressions (ExactExpr.h): by their form and their rational value, then by enclosures
// (Arb) at rising precision, which prove that a value is not 0, or which side of 0 a real value lies on. An answer is
// yes or no only when proved; otherwise unknown, and the caller takes the safe branch.

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <ranges>
#include <unordered_map>
#include <utility>

#include <flint/arb.h>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "ExactDecider.h"
#include "ExactNumbers.h"
#include "Metered.h"
#include "marble/math/ExactValueQueries.h"
#include "marble/math/Faults.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/RealBall.h"

namespace marble::math {

namespace {

// The precision approx reads a value's ball at; encloses_positive_real asks that ball first, which a reader of both
// has made already.
constexpr std::int64_t kApproximationBits = kEnclosureBits[1];

// Whether a ball's ends are finite and within the bits budget, so its floor and ceiling made as integers are of that
// size at most: an angle of 2^(2^64) never asks FLINT for a 2^64-bit integer, which aborts.
bool holdsIntegers(const arb_struct *ball, std::uint64_t bits) {
  const auto most = static_cast<slong>(bits);
  return arb_is_finite(ball) != 0 && arf_cmpabs_2exp_si(arb_midref(ball), most) < 0 &&
         mag_cmp_2exp_si(arb_radref(ball), most) < 0;
}

// Whether every point of a finite real ball lies past 2^b in magnitude, b the finest of the decider's precisions: a
// value whose finest ball holds no integer exactly (decided at the ball's exact ends, nothing rounded).
bool widerThanTheFinestBall(const arb_struct *ball) {
  if (arb_is_finite(ball) == 0) {
    return false;
  }
  mag_t least;
  mag_init(least);
  arb_get_mag_lower(least, ball);
  const bool out = mag_cmp_2exp_si(least, kEnclosureBits.back()) >= 0;
  mag_clear(least);
  return out;
}

} // namespace

std::optional<IntegerEnds> integer_ends(const arb_struct *ball, std::int64_t bits, std::uint64_t most,
                                        arf_rnd_t lowerWay, arf_rnd_t upperWay) {
  if (!holdsIntegers(ball, most)) {
    return std::nullopt;
  }
  arf_t end;
  arf_init(end);
  IntegerEnds out;
  arb_get_lbound_arf(end, ball, bits);
  arf_get_fmpz(out.lower.raw(), end, lowerWay);
  arb_get_ubound_arf(end, ball, bits);
  arf_get_fmpz(out.upper.raw(), end, upperWay);
  arf_clear(end);
  return out;
}

ExactExprs::Decider::DecisionAnswer ExactExprs::Decider::decide(DecisionRequest request) {
  // what one decision asks of its divisors and reads as fractions is kept until the outermost decision returns
  struct Deciding {
    explicit Deciding(Decider &decider) : decider_(decider) { ++decider_.deciding; }
    Deciding(const Deciding &) = delete;
    Deciding &operator=(const Deciding &) = delete;
    ~Deciding() {
      if (--decider_.deciding == 0) {
        decider_.divisors.clear();
        decider_.fractions.clear();
      }
    }

  private:
    Decider &decider_;
  };
  const Deciding inThisDecision(*this);
  return DecisionFrame::run(request, [this](DecisionRequest child) {
    if (const auto *enclose = std::get_if<EnclosureRequest>(&child)) {
      return enclosure_frame(*enclose);
    }
    return zero_frame(std::get<ZeroRequest>(child));
  });
}

const Ball &ExactExprs::Decider::enclose(XId c, std::int64_t bits) {
  return *std::get<const Ball *>(decide(EnclosureRequest{.value = c, .bits = bits}));
}

Truth ExactExprs::Decider::zero(XId c) { return std::get<Truth>(decide(ZeroRequest{.value = c})); }

ExactExprs::Decider::DecisionFrame ExactExprs::Decider::enclosure_frame(EnclosureRequest request) {
  const auto [c, bits] = request;
  const EnclosureKey key{c.value, bits};
  if (const auto found = balls.find(key); found != balls.end()) {
    co_return &found->second;
  }
  if (enclosures_open == 0) { // a new request (cut_balls)
    ++enclosure_requests;
  }
  if (const auto found = cut_balls.find(key); found != cut_balls.end() && found->second.request == enclosure_requests) {
    detail::read_a_cut(exprs.context()); // its reader is under the cut that made it
    co_return &found->second.ball;
  }
  const auto cut = [&](Ball &&ball) -> const Ball & { // held until the next request
    CutBall &held = cut_balls[key];
    held.ball = std::move(ball);
    held.request = enclosure_requests;
    return held.ball;
  };
  const BudgetCuts cuts(exprs.context());
  ++made;
  // A ball's operation at `bits` is charged as building a number of that many bits, so that deciding by enclosures is
  // metered like any other work.
  exprs.charge(SaturatingCount(detail::kBuiltLimbOps) * detail::limbs(static_cast<std::uint64_t>(bits)));
  Ball out;
  acb_struct *z = out.get();
  if (detail::meter_of(exprs.context()).recipe_refused()) { // a candidate's own refusal: stops here, every value's
    acb_indeterminate(z);
    co_return &cut(std::move(out));
  }
  ++enclosures_open;
  const auto finish = [&]() -> const Ball * {
    --enclosures_open;
    // Kept unless a budget may have made it. A finite ball is a true enclosure of c at `bits` whatever a budget did
    // while it was made: each operation on true enclosures gives one, a convention's 0 is applied only where its
    // operand is decided 0, and no step reads the meter, so it is kept, under the compilation's refusal too, and the
    // requests after share it. An indeterminate ball is c's own only where no cut was seen while it was made (a
    // convention's operand undecided with room); else it is held for this request alone, and made again in the next.
    if (acb_is_finite(z) == 0 && cuts.seen()) {
      return &cut(std::move(out));
    }
    return &balls.emplace(key, std::move(out)).first->second;
  };

  const ExactExprs::Node &n = exprs.node(c);
  const auto arg = [&](std::size_t k) { return EnclosureRequest{.value = n.args[k], .bits = bits}; };
  const auto child = [](DecisionAnswer answer) { return std::get<const Ball *>(answer)->get(); };
  const auto k = n.op == XOp::pow ? exprs.rational(n.args[1]) : std::nullopt;
  std::optional<std::size_t> nonzero;
  if (n.op == XOp::quotient) {
    nonzero = 1;
  } else if (n.op == XOp::log || n.op == XOp::arg || (k && (!k->is_integer() || k->sign() < 0))) {
    nonzero = 0;
  }
  if (nonzero && acb_contains_zero(child(co_await arg(*nonzero))) != 0) {
    const auto zero = std::get<Truth>(co_await ZeroRequest{.value = n.args[*nonzero]});
    if (zero == Truth::yes) {
      acb_zero(z);
    } else {
      acb_indeterminate(z);
    }
    co_return finish();
  }
  switch (n.op) {
  case XOp::number:
    acb_set_fmpq(z, n.number.raw(), bits);
    break;
  case XOp::pi:
    acb_const_pi(z, bits);
    break;
  case XOp::root: { // exp(π·i·2r)
    Ball turns;
    acb_set_fmpq(turns.get(), (Rational(2) * n.number).raw(), bits);
    acb_exp_pi_i(z, turns.get(), bits);
    break;
  }
  case XOp::add:
  case XOp::mul:
    n.op == XOp::add ? acb_zero(z) : acb_one(z);
    for (std::size_t index = 0; index < n.args.size(); ++index) {
      const auto *operand = child(co_await arg(index));
      n.op == XOp::add ? acb_add(z, z, operand, bits) : acb_mul(z, z, operand, bits);
    }
    break;
  case XOp::quotient: {
    const auto *numerator = child(co_await arg(0));
    const auto *denominator = child(co_await arg(1));
    acb_div(z, numerator, denominator, bits);
    break;
  }
  case XOp::max: {
    bool real = true;
    for (std::size_t index = 0; index < n.args.size() && real; ++index) {
      real = arb_is_zero(acb_imagref(child(co_await arg(index)))) != 0;
    }
    if (!real) {
      acb_indeterminate(z);
      break;
    }
    acb_set(z, child(co_await arg(0)));
    for (std::size_t index = 1; index < n.args.size(); ++index) {
      arb_max(acb_realref(z), acb_realref(z), acb_realref(child(co_await arg(index))), bits);
    }
    break;
  }
  case XOp::abs:
    acb_abs(acb_realref(z), child(co_await arg(0)), bits);
    arb_zero(acb_imagref(z));
    break;
  case XOp::sqrt:
    acb_sqrt(z, child(co_await arg(0)), bits);
    break;
  case XOp::pow: {
    if (!k.has_value()) { // a number exponent: the principal power, 0 at a = 0 (but 0^0 = 1)
      const auto zeroExponent = std::get<Truth>(co_await ZeroRequest{.value = n.args[1]});
      if (zeroExponent == Truth::yes) {
        acb_one(z);
      } else if (!acb_contains_zero(child(co_await arg(0)))) {
        const auto *base = child(co_await arg(0));
        const auto *exponent = child(co_await arg(1));
        acb_pow(z, base, exponent, bits);
      } else if (std::get<Truth>(co_await ZeroRequest{.value = n.args[0]}) == Truth::yes) {
        if (zeroExponent == Truth::no) {
          acb_zero(z); // 0^t = 0 only where t is decided nonzero: 0^(log 4 − 2 log 2) is 0^0 = 1
        } else {
          // t undecided: 0^t is 1 or 0, so [0, 1] holds it at every precision, and a value that reads it there need
          // not decide t (max(17, 0^t) is 17)
          arb_unit_interval(acb_realref(z));
          arb_zero(acb_imagref(z));
        }
      } else {
        acb_indeterminate(z);
      }
      break;
    }
    if (!k->is_integer()) { // principal power exp(k·Log a), Log's cut on negative reals; 0 at a = 0
      Ball exponent;
      acb_set_fmpq(exponent.get(), k->raw(), bits);
      acb_pow(z, child(co_await arg(0)), exponent.get(), bits);
      break;
    }
    const Integer exponent = k->numerator();
    acb_pow_fmpz(z, child(co_await arg(0)), exponent.raw(), bits);
    break;
  }
  case XOp::acos:
    acb_acos(z, child(co_await arg(0)), bits);
    break;
  case XOp::atan:
    acb_atan(z, child(co_await arg(0)), bits);
    break;
  case XOp::cos:
    acb_cos(z, child(co_await arg(0)), bits);
    break;
  case XOp::sin:
    acb_sin(z, child(co_await arg(0)), bits);
    break;
  case XOp::exp:
    acb_exp(z, child(co_await arg(0)), bits);
    break;
  case XOp::log:
    acb_log(z, child(co_await arg(0)), bits);
    break;
  case XOp::conj:
    acb_conj(z, child(co_await arg(0)));
    break;
  case XOp::arg: // of a value decided nonzero; arg 0 = 0
    // On the negative reals the ball would straddle the cut and cover (−π, π]: π where the imaginary part is decided
    // 0 exactly, as the OpenQASM spelling decides it (ExactParts.cpp), so −½·g·conj(e^(iφ))·e^(iφ) keeps its sign.
    if (arb_contains_zero(acb_imagref(child(co_await arg(0)))) != 0 &&
        arb_is_negative(acb_realref(child(co_await arg(0)))) != 0) {
      const auto parts = exprs.parts(n.args[0]);
      if (parts && std::get<Truth>(co_await ZeroRequest{.value = parts->second}) == Truth::yes) {
        arb_const_pi(acb_realref(z), bits);
        arb_zero(acb_imagref(z));
        break;
      }
    }
    acb_arg(acb_realref(z), child(co_await arg(0)), bits);
    arb_zero(acb_imagref(z));
    break;
  case XOp::algebraic:
    exprs.algebraic().enclose(n.leaf, bits, z);
    break;
  case XOp::call: { // a defined real value's enclosure (ExactExprs::defined, walsh_angle's: ExactWalshAngles.cpp);
                    // an integer function's call did not fold
    std::optional<RealBall> b = exprs.defined_ball(c, bits);
    if (!b) {
      b = walsh_angle_ball(c, bits);
    }
    if (b) {
      arb_set(acb_realref(z), b->raw());
      arb_zero(acb_imagref(z));
    } else {
      acb_indeterminate(z);
    }
    break;
  }
  case XOp::size:
  case XOp::scalar:
  case XOp::found:
  case XOp::width:
  case XOp::tz:
  case XOp::mod:
  case XOp::popcount: // open, or a register function of a value that did not fold: no number here
  case XOp::tcount:
  case XOp::rcount:
  case XOp::positive:
    acb_indeterminate(z);
    break;
  }
  co_return finish();
}

// Σ c·log q = 0, the q positive rationals, exactly where Π q^(D·c) = 1 for D the c's common denominator (the logs
// are real): the product of rational powers, within the bits budget, with no factoring. It shows that
// 0^(log 4 − 2 log 2) is 0^0 = 1, not 0^t for a t ≠ 0; nullopt for any other value or a power past the budget.
std::optional<bool> ExactExprs::log_zero(XId c) {
  const std::optional<std::vector<std::pair<Rational, Rational>>> logs = logs_of(c);
  if (!logs.has_value()) {
    return std::nullopt;
  }
  Integer d(1);
  for (const auto &[q, k] : *logs) {
    d = lcm(d, k.denominator());
  }
  Rational product(1);
  for (const auto &[q, k] : *logs) {
    const std::optional<Rational> power = detail::power(q, k.numerator() * divexact(d, k.denominator()), ctx_.budget());
    if (!power.has_value()) {
      return std::nullopt;
    }
    product = product * *power;
  }
  return product == Rational(1);
}

Truth ExactExprs::is_zero(XId c) {
  if (c == XId{}) {
    return Truth::unknown;
  }
  if (const std::optional<Rational> r = rational(c)) {
    return r->is_zero() ? Truth::yes : Truth::no;
  }
  return closed(c) ? decider().zero(c) : Truth::unknown;
}

Truth ExactExprs::is_zero_on_domain(XId c) {
  if (c == XId{} || closed(c)) {
    return is_zero(c);
  }
  // range_by_form's ends hold at every point of the domain; √w is 0 where w is (√(1000000007·2^n): its radicand is at
  // least 1000000007)
  XId value = c;
  while (node(value).op == XOp::sqrt) {
    value = node(value).args[0];
  }
  const Range range = range_by_form(value);
  return (range.lo && range.lo->sign() > 0) || (range.hi && range.hi->sign() < 0) ? Truth::no : Truth::unknown;
}

ExactExprs::Decider::DecisionFrame ExactExprs::Decider::zero_frame(ZeroRequest request) {
  const XId c = request.value;
  if (const std::optional<Rational> r = exprs.rational(c)) {
    co_return r->is_zero() ? Truth::yes : Truth::no;
  }
  if (!exprs.closed(c)) {
    co_return Truth::unknown;
  }
  for (const std::int64_t bits : kEnclosureBits) {
    if (!acb_contains_zero(std::get<const Ball *>(co_await EnclosureRequest{.value = c, .bits = bits})->get())) {
      co_return Truth::no;
    }
  }
  // a value of open powers of one rational: by its expansion in that rational's small power, before any procedure
  // builds their numbers (ExactSmall.cpp)
  if (const std::optional<int> sign = exprs.small_sign(c)) {
    co_return *sign == 0 ? Truth::yes : Truth::no;
  }
  // a sum of products of square roots of rationals: 0 by its form over its radicands' coprime basis (ExactRadicals.cpp)
  if (const std::optional<bool> zero = exprs.radical_zero(c)) {
    co_return *zero ? Truth::yes : Truth::no;
  }
  // a sum of rational multiples of rationals' logs (log 4 − 2 log 2), by the product of their powers
  if (const std::optional<bool> zero = exprs.log_zero(c)) {
    co_return *zero ? Truth::yes : Truth::no;
  }
  // 0 by its expansion, a ring identity in its indeterminates once a monomial's powers of one base merge, asked after
  // the procedures above (an open power's number is what small_sign never builds, and the expansion would)
  // (ExactFormal.cpp: (π + e²)(π − e²) − (π² − e⁴), (2^(1/3) + 1)³ − 3·2^(2/3) − 3·2^(1/3) − 3); an expansion that is
  // not 0 says nothing
  if (exprs.formally_equal(c, exprs.number(Rational(0)))) {
    co_return Truth::yes;
  }
  // 0 as a fraction of two expansions, its quotients cross-multiplied where the divisor is decided not 0: (π² − 1)/
  // (π − 1) − (π + 1); a geometric sum's closed form against its terms. Each divisor is asked once for the decision
  // (`divisors`), the innermost first, so that a divisor's own are answered when it is asked.
  {
    const std::vector<XId> unasked = exprs.formal_divisors(c);
    for (const XId divisor : unasked) {
      if (divisors.contains(divisor.value)) {
        continue; // asked meanwhile, under a divisor that holds it
      }
      const Truth divisorIsZero = std::get<Truth>(co_await ZeroRequest{.value = divisor});
      divisors.insert_or_assign(divisor.value, divisorIsZero);
    }
    if (exprs.formally_zero_as_fraction(c)) {
      co_return Truth::yes;
    }
  }
  // A value that is 0 exactly where a part of it is, decided by the part where the part's question decides it: √w, |w|,
  // conj w, and w^t for a rational t ≠ 0 (0^t = 0, a negative power of 0 included), where w is; a product or a quotient
  // (a / 0 = 0) where an operand is, and none where no operand is. √((2^(1/3) + 1)³ − 3·2^(2/3) − 3·2^(1/3) − 3) is 0
  // by its radicand's expansion.
  {
    const Node &n = exprs.node(c);
    const XOp op = n.op;
    const std::vector<XId> operands = n.args; // a copy: a part's question may build nodes
    const std::optional<Rational> exponent = op == XOp::pow ? exprs.rational(operands[1]) : std::nullopt;
    if (op == XOp::sqrt || op == XOp::abs || op == XOp::conj || (exponent.has_value() && !exponent->is_zero())) {
      if (const Truth zero = std::get<Truth>(co_await ZeroRequest{.value = operands[0]}); zero != Truth::unknown) {
        co_return zero;
      }
    }
    if (op == XOp::mul || op == XOp::quotient) {
      bool noneZero = true;
      for (const XId operand : operands) {
        const Truth zero = std::get<Truth>(co_await ZeroRequest{.value = operand});
        if (zero == Truth::yes) {
          co_return Truth::yes;
        }
        noneZero = noneZero && zero == Truth::no;
      }
      if (noneZero) {
        co_return Truth::no;
      }
    }
  }
  // a value that reads an algebraic number, exactly in qqbar (ExactAlgebraic.h)
  if (const std::optional<bool> zero = exprs.algebraic().is_zero(c)) {
    co_return *zero ? Truth::yes : Truth::no;
  }
  // A complex value is 0 where both its parts are (1 + ω + ω², whose cosines and sines fold), and not where either is
  // not: its parts are exact (ExactParts.cpp), so a part the real procedures decide decides it. (√(1/(1 + ε)) − 1)·
  // (1 + i) at ε past the enclosures' bits is a value no enclosure separates from 0, decided only through its parts.
  if (real_by_form(c) != Truth::yes) { // parts that are c itself are no progress
    if (const std::optional<std::pair<XId, XId>> p = exprs.parts(c); p.has_value() && p->first != c) {
      const Truth re = std::get<Truth>(co_await ZeroRequest{.value = p->first});
      if (re == Truth::no) {
        co_return Truth::no;
      }
      const Truth im = std::get<Truth>(co_await ZeroRequest{.value = p->second});
      if (im == Truth::no || (re == Truth::yes && im == Truth::yes)) {
        co_return im == Truth::no ? Truth::no : Truth::yes;
      }
    }
  }
  co_return Truth::unknown; // not 0 by its form or its parts', and no ball separates it from 0
}

ExactExprs::PiMultiple ExactExprs::pi_multiple_of(XId c) {
  for (;;) {
    if (const std::optional<Rational> multiple = multiple_of_pi(c)) {
      return {.holds = Truth::yes, .multiple = *multiple};
    }
    if (const std::optional<Rational> value = rational(c)) { // π is irrational: only 0 is both
      return value->is_zero() ? PiMultiple{.holds = Truth::yes} : PiMultiple{.holds = Truth::no};
    }
    if (!closed(c) || decider().real_by_form(c) != Truth::yes) {
      return {};
    }
    const XId read = algebraic().prepared(c);
    if (read == c) {
      break;
    }
    c = read; // its radicals' contents out: its form may now decide
  }
  const std::optional<Algebraic::ScaledTurn> scaled = algebraic().rational_turn(c);
  if (!scaled) {
    return {};
  }
  if (!scaled->turn) {
    return {.holds = Truth::no};
  }
  if (scaled->unit.is_zero()) { // every angle a rational multiple of π alone
    return {.holds = Truth::yes, .multiple = scaled->pi};
  }
  // c = π(k₀ + u(s + j)): j is the one integer in the ball of (c/π − k₀)/u − s, which holds it, at the finest
  // precision.
  const std::int64_t bits = kEnclosureBits.back();
  arb_t turns;
  arb_init(turns);
  arb_const_pi(turns, bits);
  arb_div(turns, acb_realref(decider().enclose(c, bits).get()), turns, bits);
  arb_t s;
  arb_init(s);
  const Rational shift = scaled->pi + scaled->unit * *scaled->turn; // c/π − k₀ − us = uj
  arb_set_fmpq(s, shift.raw(), bits);
  arb_sub(turns, turns, s, bits);
  const Rational &step = scaled->unit;
  arb_set_fmpq(s, step.raw(), bits);
  arb_div(turns, turns, s, bits);
  PiMultiple out;
  if (holdsIntegers(turns, ctx_.budget().number_bits)) {
    Integer j;
    arf_get_fmpz(j.raw(), arb_midref(turns), ARF_RND_NEAR);
    arb_sub_fmpz(s, turns, j.raw(), bits);
    arf_t top;
    arf_init(top);
    arb_get_abs_ubound_arf(top, s, bits);
    if (arf_cmp_2exp_si(top, -1) < 0) { // within half of j: no other integer
      out = {.holds = Truth::yes, .multiple = shift + step * Rational(j)};
    }
    arf_clear(top);
  }
  arb_clear(s);
  arb_clear(turns);
  return out;
}

std::optional<Integer> ExactExprs::whole_turns(XId c) {
  const PiMultiple exact = pi_multiple_of(c);
  const Rational turns = exact.multiple * *Rational::fraction(Integer(1), Integer(2));
  if (exact.holds != Truth::yes || !turns.is_integer()) {
    return std::nullopt;
  }
  return turns.numerator();
}

// Two closed values whose enclosures (the decider's, memoized by value) are disjoint differ: decided without building
// their difference, whose canonical form folds the radicals of both (selection compares candidates' α at a target
// pairwise, most of them far apart). Only where the balls overlap at every precision is the difference built and
// decided exactly. Two numbers are one node exactly where they are one value (make interns a number by its value), so
// two numbers of two ids differ, decided with nothing built or memoized.
Truth ExactExprs::equals(XId a, XId b) {
  if (a == XId{} || b == XId{}) {
    return Truth::unknown;
  }
  if (a == b) {
    return Truth::yes;
  }
  if (nodes_[a.value].op == XOp::number && nodes_[b.value].op == XOp::number) {
    return Truth::no;
  }
  const std::pair key = a < b ? std::pair{a.value, b.value} : std::pair{b.value, a.value};
  if (const auto found = decider().equal.find(key); found != decider().equal.end()) {
    return found->second;
  }
  const BudgetCuts cuts(ctx_);
  const Truth out = equalsOnce(a, b);
  if (out != Truth::unknown || !cuts.seen()) { // an unknown a budget cut short is asked again
    decider().equal.emplace(key, out);
  }
  return out;
}

Truth ExactExprs::equalsOnce(XId a, XId b) {
  // balls disjoint at a precision of the ladder: two values, decided with no difference built (a number beside
  // another value is read by its form first: a power of it is compared by exponents, with no ball made)
  const bool closedBoth = closed(a) && closed(b);
  const auto apart = [&](std::int64_t bits) {
    return acb_overlaps(decider().enclose(a, bits).get(), decider().enclose(b, bits).get()) == 0;
  };
  if (closedBoth && !rational(a).has_value() && !rational(b).has_value() && apart(kEnclosureBits.front())) {
    return Truth::no;
  }
  // two products of powers by their exponents, before any expansion (the formal one multiplies a power out too)
  if (const std::optional<bool> same = power_products_equal(a, b)) {
    return *same ? Truth::yes : Truth::no;
  }
  if (formally_equal(a, b)) {
    return Truth::yes;
  }
  // two values close at the first precision, the finer ones before their difference is built (whose own balls read
  // theirs)
  if (closedBoth && std::ranges::any_of(kEnclosureBits | std::views::drop(1), apart)) {
    return Truth::no;
  }
  return is_zero(sub(a, b));
}

Truth ExactExprs::is_real(XId c) {
  if (c == XId{}) {
    return Truth::unknown;
  }
  if (rational(c).has_value()) {
    return Truth::yes;
  }
  Decider &d = decider();
  if (const Truth form = d.real_by_form(c); form != Truth::unknown) {
    return form;
  }
  // a complex form of a real value: its imaginary part, by its parts, decided 0 (z + conj z, e^(πi/3) + e^(5πi/3))
  if (const std::optional<std::pair<XId, XId>> p = parts(c); p.has_value() && is_zero(p->second) == Truth::yes) {
    return Truth::yes;
  }
  for (const std::int64_t bits : kEnclosureBits) {
    if (!arb_contains_zero(acb_imagref(d.enclose(c, bits).get()))) {
      return Truth::no;
    }
  }
  // Real if its real form (real_form: an arg and |·| by their parts, a complex form of a real value by its real part)
  // is real by its form: the form the angles' writer decides and writes (QasmAngle.cpp), so an angle written is one the
  // circuit's reader takes (arccos of (ω₈³ − ω₈)^k/16, real by its parts inside an arccos, which parts does not
  // read).
  if (const std::expected<XId, Error> real = real_form(c);
      real.has_value() && *real != c && d.real_by_form(*real) == Truth::yes) {
    return Truth::yes;
  }
  return Truth::unknown;
}

Truth ExactExprs::less(XId a, XId b) {
  if (a == XId{} || b == XId{}) {
    return Truth::unknown;
  }
  if (a == b) {
    return Truth::no;
  }
  // two numbers by their values, compared as rationals: their difference, which sub would intern as one more number,
  // is never built
  if (const Node &x = nodes_[a.value], &y = nodes_[b.value]; x.op == XOp::number && y.op == XOp::number) {
    charge(detail::compare_ops(x.number, y.number));
    return x.number < y.number ? Truth::yes : Truth::no;
  }
  const std::pair key{a.value, b.value};
  if (const auto found = decider().lessThan.find(key); found != decider().lessThan.end()) {
    return found->second;
  }
  const BudgetCuts cuts(ctx_);
  const Truth out = lessOnce(a, b);
  if (out != Truth::unknown || !cuts.seen()) { // an unknown a budget cut short is asked again
    decider().lessThan.emplace(key, out);
  }
  return out;
}

Truth ExactExprs::lessOnce(XId a, XId b) {
  // x / max(…, x, …) <= 1 for an x at least 0 by its form: the per-value loader's angles arccos(|u| / max|u|), where
  // another item may equal x in another form (|−3 − ω| and |−3 + ω³|), a tie no enclosure separates, which would
  // otherwise leave the loader without a circuit.
  if (rational(a) == std::optional(Rational(1)) && nodes_[b.value].op == XOp::quotient) {
    const Node &q = nodes_[b.value];
    const Node &m = nodes_[q.args[1].value];
    if (m.op == XOp::max && std::ranges::contains(m.args, q.args[0]) &&
        decider().nonnegative_by_form(q.args[0]) == Truth::yes) {
      return Truth::no;
    }
  }
  bool wide = false; // a value past 2^1024, where the finest ball holds no integer exactly
  Decider &d = decider();
  if (closed(a) && closed(b)) {
    // Compare the enclosures before building their difference. An exactly zero imaginary part proves
    // reality without asking for the signs of the bases of any roots within the two values.
    for (const std::int64_t bits : kEnclosureBits) {
      charge(SaturatingCount(detail::kBuiltLimbOps) * detail::limbs(static_cast<std::uint64_t>(bits)));
      const acb_struct *first = d.enclose(a, bits).get();
      const acb_struct *second = d.enclose(b, bits).get();
      if (!arb_is_zero(acb_imagref(first)) || !arb_is_zero(acb_imagref(second))) {
        continue;
      }
      const arb_struct *x = acb_realref(first);
      const arb_struct *y = acb_realref(second);
      if (arb_lt(x, y) != 0) {
        return Truth::yes;
      }
      if (arb_ge(x, y) != 0) {
        return Truth::no;
      }
      wide = wide || widerThanTheFinestBall(x);
    }
  }
  // two products of powers no enclosure told apart, equal by their exponents: not less, and no difference is formed
  // (an open power beside the same value written out would be multiplied out to find the difference 0)
  if (power_products_equal(a, b) == std::optional(true)) {
    return Truth::no;
  }
  const XId gap = sub(b, a); // a < b exactly when b − a > 0
  if (gap == XId{} || ctx_.meter_refused()) {
    return Truth::unknown;
  }
  if (const std::optional<Rational> r = rational(gap)) {
    return r->sign() > 0 ? Truth::yes : Truth::no;
  }
  if (!closed(gap)) {
    return Truth::unknown;
  }
  bool realInEnclosure = false;
  for (const std::int64_t bits : kEnclosureBits) {
    const acb_struct *ball = d.enclose(gap, bits).get();
    if (arb_is_zero(acb_imagref(ball))) {
      realInEnclosure = true;
      if (arb_is_positive(acb_realref(ball)) != 0) {
        return Truth::yes;
      }
      if (arb_is_nonpositive(acb_realref(ball)) != 0) {
        return Truth::no;
      }
    }
  }
  // A gap of open powers of one rational by its expansion, before any procedure builds their numbers, as is_zero
  // asks it (ExactSmall.cpp): (2^N − 1)² against 1 − 2^(N + 1) + 2^(2N) is a question of forms, not of N's digits.
  if (const std::optional<int> sign = small_sign(gap)) {
    return *sign > 0 ? Truth::yes : Truth::no;
  }
  // Overlapping wide values may still be cheap to compare algebraically, for example a compact power
  // of a small rational beside its expanded form. Trigonometric factors can carry
  // high algebraic degrees and their powers must not materialize here.
  if (wide && algebraic().reads(gap, Algebraic::Feature::rational_power) &&
      !algebraic().reads(gap, Algebraic::Feature::sine_or_cosine) &&
      !algebraic().reads(gap, Algebraic::Feature::root_of_unity)) {
    if (const auto sign = algebraic().sign(gap)) {
      return *sign > 0 ? Truth::yes : Truth::no;
    }
  }
  if (!realInEnclosure && d.real_by_form(gap) != Truth::yes) {
    return Truth::unknown;
  }
  if (algebraic().reads(gap)) {
    if (const std::optional<int> sign = algebraic().sign(gap)) { // a gap that reads an algebraic number, exactly
      return *sign > 0 ? Truth::yes : Truth::no;
    }
  }
  // A gap 0 by its form, which no ball separates: not below, as is_zero says (√ of (√2 + √3)² − 5 − 2√6 is real
  // neither by its form nor by its own parts).
  return is_zero(gap) == Truth::yes ? Truth::no : Truth::unknown;
}

std::optional<std::strong_ordering> ExactExprs::order_by_balls(XId a, XId b) {
  if (a == XId{} || b == XId{} || !closed(a) || !closed(b)) {
    return std::nullopt;
  }
  Decider &d = decider();
  const auto real = [&](XId c) { return nodes_[c.value].op == XOp::number || d.real_by_form(c) == Truth::yes; };
  if (!real(a) || !real(b)) {
    return std::nullopt;
  }
  const acb_struct *x = d.enclose(a, kEnclosureBits.front()).get();
  const acb_struct *y = d.enclose(b, kEnclosureBits.front()).get();
  charge(SaturatingCount(2)); // the two balls' ends compared
  if (arb_is_zero(acb_imagref(x)) == 0 || arb_is_zero(acb_imagref(y)) == 0) {
    return std::nullopt;
  }
  if (arb_lt(acb_realref(x), acb_realref(y)) != 0) {
    return std::strong_ordering::less;
  }
  if (arb_gt(acb_realref(x), acb_realref(y)) != 0) {
    return std::strong_ordering::greater;
  }
  return std::nullopt;
}

bool ExactExprs::encloses_positive_real(XId c) {
  if (c == XId{} || !closed(c)) {
    return false;
  }
  Decider &d = decider();
  for (const std::int64_t bits : kEnclosureBits) {
    if (bits < kApproximationBits) {
      continue; // approx's ball first, made already; a coarser one is not asked
    }
    const acb_struct *ball = d.enclose(c, bits).get();
    // its real part positive and its imaginary part holding 0: the caller knows c real, and a form of a real value
    // may pass through complex numbers (a cubic's real root by its formula), so that no ball of it has an imaginary
    // part of exactly 0
    if (arb_is_positive(acb_realref(ball)) && arb_contains_zero(acb_imagref(ball))) {
      return true;
    }
    if (arb_is_nonpositive(acb_realref(ball)) || !arb_contains_zero(acb_imagref(ball))) {
      return false;
    }
  }
  return false;
}

std::optional<RealBall> ExactExprs::real_ball(XId c) {
  if (c == XId{}) {
    return std::nullopt;
  }
  if (const std::optional<Rational> r = rational(c)) {
    return RealBall::of(*r, kEnclosureBits.front());
  }
  if (!closed(c) || decider().real_by_form(c) != Truth::yes) {
    return std::nullopt;
  }
  for (const std::int64_t bits : kEnclosureBits) { // the first finite ball: an ill-conditioned value (a dense block's
                                                   // cancelling radicals) is finite only past the first precision
    const arb_struct *re = acb_realref(decider().enclose(c, bits).get());
    if (arb_is_finite(re) != 0) {
      RealBall out;
      arb_set(out.raw(), re);
      return out;
    }
  }
  return std::nullopt;
}

std::optional<RealBall> ExactExprs::real_ball(XId c, long bits) {
  if (c == XId{}) {
    return std::nullopt;
  }
  if (const std::optional<Rational> r = rational(c)) {
    return RealBall::of(*r, bits);
  }
  if (!closed(c) || decider().real_by_form(c) != Truth::yes) {
    return std::nullopt;
  }
  const arb_struct *re = acb_realref(decider().enclose(c, bits).get());
  if (arb_is_finite(re) == 0) {
    return std::nullopt;
  }
  RealBall out;
  arb_set(out.raw(), re);
  return out;
}

std::optional<RealBall> ExactExprs::ratio_ball(XId a, XId b) {
  if (!closed(a) || !closed(b) || decider().real_by_form(a) != Truth::yes || decider().real_by_form(b) != Truth::yes) {
    return std::nullopt;
  }
  // the quotient of the two balls at the first precision where it is finite: no quotient made
  for (const std::int64_t bits : kEnclosureBits) {
    RealBall q;
    arb_div(q.raw(), acb_realref(decider().enclose(a, bits).get()), acb_realref(decider().enclose(b, bits).get()),
            bits);
    if (q.finite()) {
      return q;
    }
  }
  return std::nullopt;
}

std::optional<double> ExactExprs::nearest(XId c) {
  if (c == XId{}) {
    return std::nullopt;
  }
  // every answer finite, a zero +0: a ball across 0 has a −0.0 end, a value past the largest double rounds to inf
  const auto nearestOf = [](double d) { return std::isfinite(d) ? std::optional(d == 0.0 ? 0.0 : d) : std::nullopt; };
  TraversalStack<XId> pending;
  pending.push(c);
  while (!pending.empty()) {
    c = pending.top();
    pending.pop();
    if (const std::optional<Rational> r = rational(c)) {
      return nearestOf(r->to_double());
    }
    if (!closed(c)) {
      return std::nullopt;
    }
    if (decider().real_by_form(c) == Truth::yes) { // a complex form of a real value: its real part, real by its form
      break;
    }
    const std::optional<std::pair<XId, XId>> p = parts(c);
    if (!p || p->first == c || is_zero(p->second) != Truth::yes) {
      return std::nullopt;
    }
    pending.push(p->first);
  }
  for (const std::int64_t bits : kEnclosureBits) {
    const arb_struct *re = acb_realref(decider().enclose(c, bits).get());
    if (arb_is_finite(re) == 0) {
      continue;
    }
    arf_t end;
    arf_init(end);
    arb_get_lbound_arf(end, re, bits);
    const double low = arf_get_d(end, ARF_RND_NEAR);
    arb_get_ubound_arf(end, re, bits);
    const double high = arf_get_d(end, ARF_RND_NEAR);
    arf_clear(end);
    if (low == high) { // rounding is monotone: every value of the ball rounds to it
      return nearestOf(low);
    }
    if (std::nextafter(low, high) != high) {
      continue; // the ball spans more than one double's gap yet
    }
    // one midpoint between the two candidates, which the value is compared with exactly
    const std::optional<Rational> a = Rational::of_double(low);
    const std::optional<Rational> b = Rational::of_double(high);
    if (!a || !b) {
      return std::nullopt;
    }
    const XId mid = number((*a + *b) * Rational(*Rational::fraction(Integer(1), Integer(2))));
    if (less(c, mid) == Truth::yes) {
      return nearestOf(low);
    }
    if (less(mid, c) == Truth::yes) {
      return nearestOf(high);
    }
    if (equals(c, mid) == Truth::yes) { // a tie: the one whose stored significand is even (its last bit, subnormal too)
      return nearestOf((std::bit_cast<std::uint64_t>(low) & 1U) == 0 ? low : high);
    }
    return std::nullopt; // undecided
  }
  // a ball that holds 0 at every precision: a value decided 0 exactly is the double 0
  return is_zero(c) == Truth::yes ? std::optional(0.0) : std::nullopt;
}

std::optional<Integer> ExactExprs::floor_of(XId c) {
  if (const std::optional<Rational> r = rational(c)) {
    return floor(*r);
  }
  if (!closed(c) || decider().real_by_form(c) != Truth::yes) {
    return std::nullopt;
  }
  for (const std::int64_t bits : kEnclosureBits) {
    const std::optional<IntegerEnds> floors = integer_ends(acb_realref(decider().enclose(c, bits).get()), bits,
                                                           ctx_.budget().number_bits, ARF_RND_FLOOR, ARF_RND_FLOOR);
    if (!floors.has_value()) {
      continue;
    }
    if (floors->lower == floors->upper) {
      return floors->lower;
    }
    if (floors->upper != floors->lower + Integer(1)) {
      continue; // the ball spans more than one integer yet
    }
    // the one integer inside the ball, compared with the value exactly
    const Truth below = less(c, number(Rational(floors->upper)));
    if (below == Truth::yes) {
      return floors->lower;
    }
    if (below == Truth::no) {
      return floors->upper;
    }
  }
  return std::nullopt;
}

namespace {

// A decimal coefficient times 10^place; the exponent stays an Integer even for 2^(2^100).
struct DecimalDigits {
  Integer coefficient;
  Integer place;
};

// Arb's decimal enclosure endpoints are already integer coefficients. Keep their leading digits
// and inspect the tail for directed rounding or a nearest-even tie, without scaling a rational.
std::optional<DecimalDigits> roundInteger(const Context &ctx, const Integer &value, int digits, DecimalRounding way) {
  if (value.is_zero()) {
    return DecimalDigits{};
  }
  const SaturatingCount bits = SaturatingCount(value.bits()) + SaturatingCount(static_cast<std::uint64_t>(digits)) * 4;
  if (!detail::meter_of(ctx).spend_ops(detail::kDigitOps * bits, "rounding an exact decimal")) {
    return std::nullopt;
  }
  const bool negative = value.sign() < 0;
  std::string text = abs(value).text();
  const auto kept = static_cast<std::size_t>(digits);
  const auto place = static_cast<std::int64_t>(text.size()) - digits;
  bool advance = false;
  if (place > 0) {
    const std::string_view tail = std::string_view(text).substr(kept);
    const auto nonzero = [](char digit) { return digit != '0'; };
    if (way == DecimalRounding::nearest) {
      advance =
          tail.front() > '5' ||
          (tail.front() == '5' && ((text[kept - 1] - '0') % 2 != 0 || std::ranges::any_of(tail.substr(1), nonzero)));
    } else if ((way == DecimalRounding::down) == negative) {
      advance = std::ranges::any_of(tail, nonzero);
    }
  }
  text.resize(kept, '0');
  Integer coefficient;
  // The prefix consists only of digits from Integer::text and zero padding.
  (void)fmpz_set_str(coefficient.raw(), text.c_str(), 10);
  if (advance) {
    coefficient += Integer(1);
  }
  return DecimalDigits{.coefficient = negative ? -coefficient : std::move(coefficient), .place = Integer(place)};
}

// Round the singleton rational enclosure exactly. Powers of ten here are bounded by the bits of the existing
// numerator and denominator plus the requested digits, never by an expression's symbolic exponent. As for Arb's
// enclosure mantissas, display precision is set by the requested digits, not the exact-value bit limit.
std::optional<DecimalDigits> roundRational(const Context &ctx, const Rational &value, int digits, DecimalRounding way) {
  if (value.is_integer()) {
    return roundInteger(ctx, value.numerator(), digits, way);
  }
  const SaturatingCount bits = SaturatingCount(std::max(value.numerator_bits(), value.denominator_bits())) +
                               SaturatingCount(static_cast<std::uint64_t>(digits)) * 4;
  if (!detail::meter_of(ctx).spend_ops(detail::power_ops(bits) + detail::kDigitOps * bits,
                                       "rounding an exact decimal")) {
    return std::nullopt;
  }
  Integer numerator = abs(value.numerator());
  Integer denominator = value.denominator();
  // sizeinbase may overestimate by one, so normalize the resulting ratio into [1,10).
  auto exponent = static_cast<std::int64_t>(fmpz_sizeinbase(numerator.raw(), 10)) -
                  static_cast<std::int64_t>(fmpz_sizeinbase(denominator.raw(), 10));
  Integer power;
  fmpz_pow_ui(power.raw(), Integer(10).raw(), static_cast<ulong>(std::abs(exponent)));
  (exponent < 0 ? numerator : denominator) *= power;
  while (numerator < denominator) {
    numerator *= Integer(10);
    --exponent;
  }
  while (numerator >= Integer(10) * denominator) {
    denominator *= Integer(10);
    ++exponent;
  }
  Integer places;
  fmpz_pow_ui(places.raw(), Integer(10).raw(), static_cast<ulong>(digits - 1));
  numerator *= places;
  if (value.sign() < 0) {
    numerator = -numerator;
  }
  if (!detail::meter_of(ctx).spend_ops(
          detail::division_ops(detail::limbs(numerator.bits()), detail::limbs(denominator.bits())),
          "rounding an exact decimal")) {
    return std::nullopt;
  }
  Integer coefficient;
  Integer remainder;
  fmpz_fdiv_qr(coefficient.raw(), remainder.raw(), numerator.raw(), denominator.raw());
  const Integer twice = Integer(2) * remainder;
  const bool advance = way == DecimalRounding::up
                           ? !remainder.is_zero()
                           : way == DecimalRounding::nearest &&
                                 (twice > denominator || (twice == denominator && fmpz_is_odd(coefficient.raw()) != 0));
  if (advance) {
    coefficient += Integer(1);
  }
  return DecimalDigits{.coefficient = std::move(coefficient), .place = Integer(exponent - digits + 1)};
}

// Keep Arb's established fixed/scientific spelling, including trailing significant zeros. Its fixed range starts
// at 10^-4 and stops when all the requested digits would be before the point.
std::string decimalText(DecimalDigits value, int digits) {
  if (value.coefficient.is_zero()) {
    return "0";
  }
  const std::string sign = value.coefficient.sign() < 0 ? "-" : "";
  std::string coefficient = abs(value.coefficient).text();
  if (coefficient.size() > static_cast<std::size_t>(digits)) { // carry at the rounding boundary
    coefficient.pop_back();
    value.place += Integer(1);
  }
  const Integer exponent = value.place + Integer(digits - 1);
  const std::optional<std::int64_t> fixed = exponent.as_int64_safe_to_add();
  constexpr int kLeastFixedDecimalExponent = -4;
  if (fixed && *fixed >= kLeastFixedDecimalExponent && *fixed < digits - 1) {
    if (*fixed < 0) {
      return sign + "0." + std::string(static_cast<std::size_t>(-*fixed - 1), '0') + coefficient;
    }
    coefficient.insert(static_cast<std::size_t>(*fixed + 1), ".");
    return sign + coefficient;
  }
  if (digits > 1) {
    coefficient.insert(1, ".");
  }
  return sign + coefficient + "e" + (exponent.sign() >= 0 ? "+" : "") + exponent.text();
}

// Whether 0 lies inside a ball, its ends of opposite signs: no decimal of one end is the other's or its neighbour's.
bool holdsZeroInside(const arb_struct *ball) {
  return arb_contains_negative(ball) != 0 && arb_contains_positive(ball) != 0;
}

// The refusal of a decimal whose place, its exponent of ten, has at least `placeBits` bits, past the bits budget: no
// precision makes it a number within the budget.
std::nullopt_t refuseDecimalPlace(detail::Meter &meter, SaturatingCount placeBits) {
  (void)meter.over(
      "math.value-bits", knobName(Knob::number_bits), placeBits, meter.budget().number_bits,
      std::format("a decimal whose exponent of ten has more than {} bits (the budget)", meter.budget().number_bits));
  return std::nullopt;
}

// The binary exponents of the least and the greatest |x| in a real ball that excludes 0, rounded outward at the first
// enclosure precision: 2^(lower − 1) ≤ |x| < 2^upper.
struct MagnitudeExponents {
  Integer lower;
  Integer upper;
};
std::optional<MagnitudeExponents> magnitudeExponents(const arb_struct *ball) {
  if (arb_is_finite(ball) == 0 || arb_contains_zero(ball) != 0) {
    return std::nullopt;
  }
  arf_t end;
  arf_init(end);
  MagnitudeExponents out;
  arb_get_abs_lbound_arf(end, ball, kEnclosureBits.front());
  fmpz_set(out.lower.raw(), ARF_EXPREF(end));
  arb_get_abs_ubound_arf(end, ball, kEnclosureBits.front());
  fmpz_set(out.upper.raw(), ARF_EXPREF(end));
  arf_clear(end);
  return out;
}

// The same of |log₁₀ |c||, from a ball of log |c| (its real part): its least exponent is a count of bits the decimal's
// exponent of ten has at least, since that exponent's magnitude is ⌊|log₁₀ |c||⌋ or one more, at least 2^(lower − 1).
std::optional<MagnitudeExponents> decimalLogarithmExponents(const arb_struct *logarithm) {
  arb_t ten;
  arb_t quotient;
  arb_init(ten);
  arb_init(quotient);
  arb_log_ui(ten, 10, kEnclosureBits.front());
  arb_div(quotient, logarithm, ten, kEnclosureBits.front());
  std::optional<MagnitudeExponents> out = magnitudeExponents(quotient);
  arb_clear(quotient);
  arb_clear(ten);
  return out;
}

// Arb supplies a decimal enclosure (mid +/- radius) * 10^place. Round both rational endpoints independently;
// monotonicity certifies every value between them. A ball with 0 inside earns no digits, and its ends are not made.
// The place has the bits of the midpoint's binary exponent: past the bits budget it is refused, since no precision
// makes that decimal a number within the budget (with number_bits = 64, (10^6)^(2^62) is a finite ball whose
// midpoint's exponent has 67 bits, and its place, 6·2^62, has 65).
std::optional<std::pair<DecimalDigits, DecimalDigits>> roundedEnds(const Context &ctx, const arb_struct *ball,
                                                                   int digits, DecimalRounding way, std::int64_t bits) {
  if (arb_is_finite(ball) == 0) {
    return std::nullopt;
  }
  if (arb_is_zero(ball) != 0) {
    return std::pair(DecimalDigits{}, DecimalDigits{});
  }
  if (holdsZeroInside(ball)) { // (1/2)^(2^(2^60)) at p bits is [0 ± 2^−E], E of 2p bits: its logarithm places it
    return std::nullopt;
  }
  // 0 outside, the midpoint sets the place: |place| ≥ |e|/4 for its binary exponent e (|e| ≥ 6), of bits(e) − 2 bits
  detail::Meter &meter = detail::meter_of(ctx);
  if (const std::uint64_t exponentBits = fmpz_bits(ARF_EXPREF(arb_midref(ball)));
      exponentBits > meter.budget().number_bits + 2) {
    return refuseDecimalPlace(meter, SaturatingCount(exponentBits - 2));
  }
  if (!meter.spend_ops(SaturatingCount(detail::kDigitOps) * static_cast<std::uint64_t>(bits),
                       "enclosing decimal digits")) {
    return std::nullopt;
  }
  Integer midpoint;
  Integer radius;
  Integer place;
  // Four binary bits per decimal digit is a conservative conversion; the enclosure retains its radius.
  arb_get_fmpz_mid_rad_10exp(midpoint.raw(), radius.raw(), place.raw(), ball, bits / 4);
  std::optional<DecimalDigits> low = roundInteger(ctx, midpoint - radius, digits, way);
  std::optional<DecimalDigits> high = roundInteger(ctx, midpoint + radius, digits, way);
  if (!low || !high) {
    return std::nullopt;
  }
  low->place += place;
  high->place += place;
  return std::pair(*std::move(low), *std::move(high));
}

// Square products and quotients through their factors, each shared operand once. Existing product forms then
// expose identities such as exp(t)^2 / sqrt(exp(2t))^2 = 1 without evaluating a transcendental value.
std::optional<XId> squareByFactors(ExactExprs &x, XId value) {
  std::unordered_map<std::uint32_t, XId> squared;
  std::vector<std::pair<XId, std::size_t>> stack{{value, 0}};
  while (!stack.empty()) {
    const XId at = stack.back().first;
    if (squared.contains(at.value)) {
      stack.pop_back();
      continue;
    }
    const auto &node = x.node(at);
    const bool hasFactors = node.op == XOp::mul || node.op == XOp::quotient;
    if (hasFactors && stack.back().second < node.args.size()) {
      stack.emplace_back(node.args[stack.back().second++], 0);
      continue;
    }
    XId result;
    if (node.op == XOp::quotient) {
      result = x.quotient(squared.at(node.args[0].value), squared.at(node.args[1].value));
    } else if (node.op == XOp::mul) {
      std::vector<XId> factors;
      factors.reserve(node.args.size());
      for (const XId arg : node.args) {
        factors.push_back(squared.at(arg.value));
      }
      result = x.mul(factors);
    } else {
      result = x.mul(at, at);
    }
    if (detail::meter_of(x.context()).exhausted()) {
      return std::nullopt;
    }
    squared.emplace(at.value, result);
    stack.pop_back();
  }
  return squared.at(value.value);
}

// The order of ∏ base^power relative to one, for integer bases above one and integer powers, by enclosures of its
// logarithm Σ power·log(base), refined until they exclude 0 or the meter stops them. The caller has proved the
// product is not 1, so a fine enough enclosure excludes 0: e.g. (5·2^9998 + 1) · 2^-9998 · 5^-1, which is
// 1 + 2^-9998/5, needs about 10,000 bits, and no number of 10,000 bits is built.
std::optional<std::strong_ordering>
enclosedProductOrderRelativeToOneIfDecided(const Context &ctx, const std::map<Integer, Integer> &powers) {
  auto &meter = detail::meter_of(ctx);
  for (std::int64_t bits = kEnclosureBits.front();; bits *= 2) {
    // Each factor is a base read at `bits`, its logarithm, a product by its power and a sum: charged as the decider
    // charges a ball's operation, as building a number of that many bits.
    constexpr std::uint64_t kBallOperationsPerFactor = 3;
    const SaturatingCount precisionLimbs(detail::limbs(static_cast<std::uint64_t>(bits)));
    SaturatingCount ops(0);
    for (const auto &[base, power] : powers) {
      ops = ops + (((precisionLimbs * kBallOperationsPerFactor) + detail::limbs(base.bits())) * detail::kBuiltLimbOps) +
            detail::product_ops(precisionLimbs, SaturatingCount(detail::limbs(power.bits())));
    }
    if (!meter.spend_ops(ops, "enclosing a product's logarithm")) {
      return std::nullopt;
    }
    RealBall logarithm;
    RealBall term;
    for (const auto &[base, power] : powers) {
      arb_log_fmpz(term.raw(), base.raw(), bits);
      arb_mul_fmpz(term.raw(), term.raw(), power.raw(), bits);
      arb_add(logarithm.raw(), logarithm.raw(), term.raw(), bits);
    }
    if (const std::optional<int> sign = logarithm.sign()) {
      return *sign > 0 ? std::strong_ordering::greater : std::strong_ordering::less;
    }
    if (bits > std::numeric_limits<std::int64_t>::max() / 2) {
      (void)meter.work_refusal("refining a product's logarithm beyond representable precision");
      return std::nullopt;
    }
  }
}

// The order of a product of positive rational powers relative to one, where its factors decide it. Split only the two
// primes of the decimal scale: e.g. (3/100)^k contributes k to 3 and -2k to both 2 and 5. No general factorization is
// needed, and no power of a decimal scale is built: 100^k against 10^(2k) cancels in its exponents alone.
std::optional<std::strong_ordering>
productOrderRelativeToOneIfDecided(ExactExprs &x, const std::vector<std::pair<XId, Rational>> &factors) {
  auto &meter = detail::meter_of(x.context());
  std::map<Integer, Rational> exponents;
  const auto collect = [&](const Integer &base, const Rational &power, const Rational &multiplicity) {
    if (!meter.spend_ops(detail::kExponentMergeOps + (detail::limbs(base.bits()) * detail::kBuiltLimbOps) +
                             detail::product_ops(power, multiplicity) + detail::built_ops(power) +
                             detail::built_ops(multiplicity),
                         "collecting rational powers")) {
      return false;
    }
    const Rational exponent = power * multiplicity;
    Rational &total = exponents[base];
    if (!meter.spend_ops(detail::sum_ops(total, exponent) + detail::built_ops(total) + detail::built_ops(exponent),
                         "adding factor exponents")) {
      return false;
    }
    total += exponent;
    return true;
  };
  const auto collectInteger = [&](Integer rest, const Rational &power) {
    for (const Integer &prime : {Integer(2), Integer(5)}) {
      if (rest == Integer(1)) {
        return true;
      }
      const auto bits = rest.bits();
      const auto limbs = detail::limbs(bits);
      // The multiplicity cannot exceed the bits of this literal factor.
      if (!meter.spend_ops(detail::prime_test_ops(limbs, 1) + detail::prime_removal_ops(limbs, bits),
                           "separating a decimal scale")) {
        return false;
      }
      Valuation part = remove_prime(rest, prime);
      if (part.exponent != 0 && !collect(prime, power, Rational(Integer(static_cast<std::int64_t>(part.exponent))))) {
        return false;
      }
      rest = std::move(part.rest);
    }
    return rest == Integer(1) || collect(rest, power, Rational(1));
  };
  for (const auto &[base, exponent] : factors) {
    const Rational &q = x.node(base).number;
    if (!collectInteger(q.numerator(), exponent) || !collectInteger(q.denominator(), -exponent)) {
      return std::nullopt;
    }
  }

  // All bases exceed one. A common positive power preserves their product's order relative to one:
  // e.g. 101^(-k) * 10201^(k/2) needs only 101^2 compared with 10201, whatever k is.
  Rational common;
  bool increases = false;
  bool decreases = false;
  for (const auto &[base, exponent] : exponents) {
    if (exponent.is_zero()) {
      continue;
    }
    increases |= exponent.sign() > 0;
    decreases |= exponent.sign() < 0;
    if (!meter.spend_ops(
            detail::gcd_ops(detail::limbs(common.numerator_bits()), detail::limbs(exponent.numerator_bits())) +
                detail::gcd_ops(detail::limbs(common.denominator_bits()), detail::limbs(exponent.denominator_bits())) +
                detail::product_ops(detail::limbs(common.denominator_bits()),
                                    detail::limbs(exponent.denominator_bits())) +
                detail::built_ops(common) + detail::built_ops(exponent),
            "finding a common factor of exponents")) {
      return std::nullopt;
    }
    fmpq_gcd(common.raw(), common.raw(), exponent.raw());
  }
  if (!decreases) {
    return increases ? std::strong_ordering::greater : std::strong_ordering::equal;
  }
  if (!increases) {
    return std::strong_ordering::less;
  }
  // Divided by their common factor the exponents are integers. The product is that common power of the residual
  // ∏ base^(exponent / common), so on the same side of one.
  std::map<Integer, Integer> residual;
  for (const auto &[base, exponent] : exponents) {
    if (exponent.is_zero()) {
      continue;
    }
    if (!meter.spend_ops(detail::product_ops(exponent, common) + detail::built_ops(exponent) +
                             detail::built_ops(common),
                         "dividing factor exponents")) {
      return std::nullopt;
    }
    residual.emplace(base, divide(exponent, common)->numerator());
  }
  // A residual of buildable numbers is compared exactly; the open-power owner keeps a larger power symbolic.
  Rational ratio(1);
  bool built = true;
  for (const auto &[base, power] : residual) {
    const auto factor = x.rational(x.pow_open(x.number(Rational(base)), x.number(Rational(abs(power)))));
    if (!factor) {
      built = false;
      break;
    }
    if (!meter.spend_ops(detail::product_ops(ratio, *factor) + detail::built_ops(ratio) + detail::built_ops(*factor),
                         "comparing rational factors")) {
      return std::nullopt;
    }
    ratio = power.sign() > 0 ? ratio * *factor : *divide(ratio, *factor);
  }
  if (built) {
    return ratio <=> Rational(1);
  }
  // Every other base is coprime to 2 and 5, so a power of 2 or 5 left in the residual is its 2-adic or 5-adic
  // valuation: the residual is not 1, and its logarithm's enclosures decide its side. A long coefficient times a
  // decimal scale leaves such a residual, of about the coefficient's size whatever the scale's exponent.
  if (residual.contains(Integer(2)) || residual.contains(Integer(5))) {
    return enclosedProductOrderRelativeToOneIfDecided(x.context(), residual);
  }
  return std::nullopt;
}

// Compare the magnitudes of two values already enclosed strictly on the same side of zero. In their
// quotient each product adds its factors' exponents and each rational power multiplies them: for nonzero
// complex z and real q, |z^q| = |z|^q even on the principal branch. A nonzero quotient also proves its
// divisor nonzero under the language's division-by-zero convention. Shared powers cancel regardless of their exponents.
std::optional<std::strong_ordering> magnitudeOrderIfDecidedByFactors(ExactExprs &x, XId value, XId boundary) {
  if (value == boundary) {
    return std::strong_ordering::equal;
  }
  // Every operand is older than its parent. Visiting the greatest id first collects all contributions
  // to a shared factor before opening it, including ones that cancel it altogether.
  std::map<XId, Rational, std::greater<>> pending{{value, Rational(1)}, {boundary, Rational(-1)}};
  auto &meter = detail::meter_of(x.context());
  const auto addExponent = [&](XId factor, const Rational &exponent) {
    if (!meter.spend_ops(detail::kExponentMergeOps, "collecting a magnitude's factors")) {
      return false;
    }
    Rational &total = pending[factor];
    if (!meter.spend_ops(detail::sum_ops(total, exponent) + detail::built_ops(exponent), "adding factor exponents")) {
      return false;
    }
    total += exponent;
    return true;
  };
  std::vector<std::pair<XId, Rational>> rationalFactors;
  bool aboveOne = false;
  bool belowOne = false;
  while (!pending.empty()) {
    const auto entry = pending.extract(pending.begin());
    const Rational &exponent = entry.mapped();
    if (exponent.is_zero()) {
      continue;
    }
    const auto &n = x.node(entry.key());
    if (n.op == XOp::mul) {
      for (const XId factor : n.args) {
        if (!addExponent(factor, exponent)) {
          return std::nullopt;
        }
      }
    } else if (n.op == XOp::quotient) {
      if (!addExponent(n.args[0], exponent) || !addExponent(n.args[1], -exponent)) {
        return std::nullopt;
      }
    } else if (n.op == XOp::sqrt || n.op == XOp::pow) {
      const auto power = n.op == XOp::sqrt ? *Rational::fraction(Integer(1), Integer(2)) : x.rational(n.args[1]);
      if (!power ||
          !meter.spend_ops(detail::product_ops(exponent, *power) + detail::built_ops(exponent) +
                               detail::built_ops(*power),
                           "multiplying factor exponents") ||
          !addExponent(n.args[0], exponent * *power)) {
        return std::nullopt;
      }
    } else if (n.op == XOp::abs || n.op == XOp::conj) {
      if (!addExponent(n.args[0], exponent)) {
        return std::nullopt;
      }
    } else if (n.op == XOp::number) {
      if (!meter.spend_ops(detail::built_ops(n.number) + detail::built_ops(exponent), "comparing a factor with one")) {
        return std::nullopt;
      }
      const XId magnitude = n.number.sign() < 0 ? x.abs(entry.key()) : entry.key();
      const auto order = x.node(magnitude).number <=> Rational(1);
      if (order != 0) {
        const bool increases = (order > 0) == (exponent.sign() > 0);
        aboveOne |= increases;
        belowOne |= !increases;
        rationalFactors.emplace_back(magnitude, exponent);
      }
    } else if (n.op != XOp::root) {
      return std::nullopt; // an unmatched factor of unknown magnitude
    }
  }
  // Each factor is positive. When they all lie on the same side of one, their product lies there
  // too, even if a base differs from one only beyond the enclosure's precision.
  if (!belowOne) {
    return aboveOne ? std::strong_ordering::greater : std::strong_ordering::equal;
  }
  if (!aboveOne) {
    return std::strong_ordering::less;
  }
  return productOrderRelativeToOneIfDecided(x, rationalFactors);
}

// Four bits cover a decimal digit, with room for rounding the enclosure's endpoints.
std::int64_t decimalEnclosureBits(int digits) { return static_cast<std::int64_t>(digits) * 4 + 16; }

// Adjacent decimals align with at most one shift, including at a power of ten (9.9 beside 10).
bool adjacentDecimals(DecimalDigits &low, DecimalDigits &high, int digits) {
  for (DecimalDigits *end : {&low, &high}) {
    if (abs(end->coefficient).text().size() > static_cast<std::size_t>(digits)) {
      end->coefficient = divexact(end->coefficient, Integer(10));
      end->place += Integer(1);
    }
  }
  if (low.place == high.place + Integer(1)) {
    low.coefficient *= Integer(10);
    low.place = high.place;
  } else if (high.place == low.place + Integer(1)) {
    high.coefficient *= Integer(10);
    high.place = low.place;
  }
  return low.place == high.place && high.coefficient - low.coefficient == Integer(1);
}

// If the rounded endpoints are neighbours, there is one rounding boundary to compare exactly.
std::optional<std::string> roundAtBoundary(ExactExprs &x, XId value, DecimalDigits low, DecimalDigits high, int digits,
                                           DecimalRounding way) {
  if (!adjacentDecimals(low, high, digits)) {
    return std::nullopt;
  }
  const Rational coefficient = way == DecimalRounding::down ? Rational(high.coefficient)
                               : way == DecimalRounding::up
                                   ? Rational(low.coefficient)
                                   : *Rational::fraction(low.coefficient + high.coefficient, Integer(2));
  const bool boundaryRoundsHigh =
      way == DecimalRounding::down || (way == DecimalRounding::nearest && fmpz_is_odd(low.coefficient.raw()) != 0);
  if (const auto rational = x.rational(value)) {
    // Compare the stored numerator and denominator with the single adjacent decimal boundary.
    // Its exponent can also be large, so use this path only when its scale fits the existing rational.
    const auto place = low.place.as_int64_safe_to_add();
    const auto size = std::max(rational->numerator_bits(), rational->denominator_bits());
    if (place && std::cmp_less_equal(std::abs(*place), size)) {
      const auto scaleBits = SaturatingCount(static_cast<std::uint64_t>(std::abs(*place))) * 4 +
                             SaturatingCount(static_cast<std::uint64_t>(digits)) * 4;
      if (!detail::meter_of(x.context())
               .spend_ops(detail::power_ops(scaleBits) +
                              detail::product_ops(SaturatingCount(detail::limbs(size)), detail::limbs(scaleBits)),
                          "comparing an exact decimal boundary")) {
        return std::nullopt;
      }
      Integer scale;
      fmpz_pow_ui(scale.raw(), Integer(10).raw(), static_cast<ulong>(std::abs(*place)));
      const auto order =
          *rational <=> (*place < 0 ? *Rational::fraction(coefficient.numerator(), coefficient.denominator() * scale)
                                    : coefficient * Rational(scale));
      return decimalText(order > 0 || (order == 0 && boundaryRoundsHigh) ? high : low, digits);
    }
  }
  // A decimal exponent can be enormous even for a short expression. Leave its scale symbolic.
  const XId boundary = x.mul(x.number(coefficient), x.pow_open(x.number(Rational(10)), x.number(Rational(low.place))));
  if (detail::meter_of(x.context()).exhausted()) {
    return std::nullopt;
  }
  const bool sameNonzeroSign = low.coefficient.sign() != 0 && low.coefficient.sign() == high.coefficient.sign();
  if (sameNonzeroSign && x.algebraic().reads(value, ExactExprs::Algebraic::Feature::rational_power)) {
    if (const auto order = magnitudeOrderIfDecidedByFactors(x, value, boundary)) {
      const bool chooseHigh = *order == 0 ? boundaryRoundsHigh : (*order > 0) == (low.coefficient.sign() > 0);
      return decimalText(chooseHigh ? high : low, digits);
    }
  }
  if (x.equals(value, boundary) == Truth::yes) {
    return decimalText(boundaryRoundsHigh ? high : low, digits);
  }
  if (x.less(value, boundary) == Truth::yes) {
    return decimalText(low, digits);
  }
  if (x.less(boundary, value) == Truth::yes) {
    return decimalText(high, digits);
  }
  // A quotient can hide an equality behind its denominator. Equal squares and the enclosure's common nonzero
  // sign prove equality to this boundary, excluding the opposite square root.
  if (sameNonzeroSign && x.algebraic().reads(value, ExactExprs::Algebraic::Feature::quotient) &&
      detail::decided_within(x.context(), [&] {
        const auto squaredValue = squareByFactors(x, value);
        const auto squaredBoundary = squareByFactors(x, boundary);
        return squaredValue && squaredBoundary && x.equals(*squaredValue, *squaredBoundary) == Truth::yes;
      })) {
    return decimalText(boundaryRoundsHigh ? high : low, digits);
  }
  // A displayed boundary may need the algebraic value of a trigonometric expression. This exact-value calculation
  // belongs here; selection's sign questions retain their existing forms and enclosure work.
  if (const auto sign = x.algebraic().sign(x.sub(value, boundary))) {
    const bool chooseHigh = *sign > 0 || (*sign == 0 && boundaryRoundsHigh);
    return decimalText(chooseHigh ? high : low, digits);
  }
  return std::nullopt;
}

std::optional<std::string> roundPart(ExactExprs &x, const arb_struct *ball, int digits, DecimalRounding way,
                                     std::int64_t bits, FunctionRef<std::optional<XId>()> exactPart) {
  const auto ends = roundedEnds(x.context(), ball, digits, way, bits);
  if (ends) {
    std::string text = decimalText(ends->first, digits);
    if (text == decimalText(ends->second, digits)) {
      return text;
    }
  } else if (!holdsZeroInside(ball) || detail::meter_of(x.context()).exhausted()) {
    return std::nullopt;
  }
  // ends that differ, or none made for a ball with 0 inside: the value is asked whether it is 0, then compared with the
  // one rounding boundary between neighbouring ends
  if (const std::optional<XId> value = exactPart()) {
    if (arb_contains_zero(ball) != 0) {
      if (x.equals(*value, x.number(Rational(0))) == Truth::yes) {
        return "0";
      }
      // Equality already handles radicals. Ask the algebraic value only for its additional classes, so ordinary
      // cancellation never pays for a second radical evaluation.
      if ((x.algebraic().reads(*value, ExactExprs::Algebraic::Feature::sine_or_cosine) ||
           x.algebraic().reads(*value, ExactExprs::Algebraic::Feature::fractional_power)) &&
          x.algebraic().sign(*value) == std::optional(0)) {
        return "0";
      }
    }
    if (ends) {
      return roundAtBoundary(x, *value, ends->first, ends->second, digits, way);
    }
  }
  return std::nullopt;
}

// Whether a ball places its value to `bits` bits: each part exact, or its radius below 2^−bits of its midpoint's
// size. A part that holds 0 is placed by no precision reached (it has no size to measure against).
bool placedTo(const acb_struct *ball, std::int64_t bits) {
  const auto placed = [bits](const arb_struct *part) {
    return arb_is_exact(part) != 0 || arb_rel_accuracy_bits(part) >= bits;
  };
  return acb_is_finite(ball) != 0 && placed(acb_realref(ball)) && placed(acb_imagref(ball));
}

} // namespace

std::optional<XId> ExactExprs::with_exact_zeros(XId c) {
  if (closed(c) && rational(c).has_value()) {
    return c;
  }
  // An operation of no arithmetic reads its operands' values: an operand 0 by its expansion is written 0 there, so that
  // 2·max(√z, |1 + √z|) for a z that expands to 0 is 2·max(0, 1), the number 2 (a sum, a product or a quotient is read
  // by the expansion itself).
  const auto readsItsOperandsValues = [](XOp op) {
    static constexpr std::array kReadValues{XOp::sqrt, XOp::abs, XOp::max,  XOp::pow,  XOp::exp, XOp::log,
                                            XOp::conj, XOp::arg, XOp::acos, XOp::atan, XOp::cos, XOp::sin};
    return std::ranges::contains(kReadValues, op);
  };
  const bool logarithms = algebraic().reads(c, Algebraic::Feature::logarithm);
  return detail::decided_within(ctx_, [&]() -> std::optional<XId> {
    std::unordered_map<std::uint32_t, XId> values;
    std::vector<std::pair<XId, std::size_t>> stack{{c, 0}};
    const XId zero = number(Rational(0));
    while (!stack.empty()) {
      const XId at = stack.back().first;
      if (values.contains(at.value)) {
        stack.pop_back();
        continue;
      }
      const Node &n = node(at);
      if (stack.back().second < n.args.size()) {
        stack.emplace_back(n.args[stack.back().second++], 0);
        continue;
      }
      charge(SaturatingCount(detail::kIdInsertOps));
      std::vector<XId> args;
      args.reserve(n.args.size());
      const bool readsValues = readsItsOperandsValues(n.op);
      for (const XId a : n.args) {
        const XId value = values.at(a.value);
        args.push_back(
            readsValues && closed(value) && !rational(value).has_value() && formally_equal(value, zero) ? zero : value);
      }
      XId value = at;
      if (args != n.args) {
        const std::expected<XId, Error> made = rebuilt(n, args, at);
        if (!made) { // undecided here; a host function's fault kept for the compiler to report (host_fault)
          if (implementation_fault(made.error().code) && !host_fault_) {
            host_fault_ = made.error();
          }
          return std::nullopt;
        }
        value = *made;
      }
      // log(exp(q)) may already be the rational q. Retain that constant as exp(q) in the product comparison.
      Rational constant(0);
      std::vector<XId> logarithmTerms;
      const Node &v = node(value);
      if (logarithms && v.op == XOp::add) {
        logarithmTerms.reserve(v.args.size());
        for (const XId a : v.args) {
          if (const auto q = rational(a)) {
            constant = constant + *q;
          } else {
            logarithmTerms.push_back(a);
          }
        }
      }
      if (const auto terms = logarithms ? log_terms(constant.is_zero() ? value : add(logarithmTerms)) : std::nullopt) {
        std::vector<XId> numerator;
        std::vector<XId> denominator;
        numerator.reserve(terms->size() + 1);
        denominator.reserve(terms->size() + 1);
        if (!constant.is_zero()) {
          const bool negative = constant.sign() < 0;
          (negative ? denominator : numerator).push_back(exp(number(negative ? -constant : constant)));
        }
        bool positive = true;
        for (const auto &[argument, coefficient] : *terms) {
          if (!positive_form(argument) && less(zero, argument) != Truth::yes) {
            positive = false;
            break;
          }
          const bool negative = coefficient.sign() < 0;
          (negative ? denominator : numerator).push_back(pow(argument, number(negative ? -coefficient : coefficient)));
        }
        // These logs are real: exp is injective, so sum(c*log(a))=0 exactly when the positive and negative terms'
        // products agree. Keep them symbolic and let the existing equality owner compare them; no expansion of
        // the logarithms' arguments, and no change to the expression used by selection or angle emission.
        if (positive) {
          const XId top = mul(numerator);
          const XId bottom = mul(denominator);
          bool equal = equals(top, bottom) == Truth::yes;
          if (!equal) {
            // Both products are positive. Their squares may expose a modulus, such as sqrt(pi*pi), without a
            // logarithm identity crossing the principal branch at a negative argument.
            const auto topSquared = squareByFactors(*this, top);
            const auto bottomSquared = squareByFactors(*this, bottom);
            equal = topSquared && bottomSquared && equals(*topSquared, *bottomSquared) == Truth::yes;
          }
          if (equal) {
            value = zero;
          }
        }
      }
      if (detail::meter_of(ctx_).exhausted()) {
        return std::nullopt;
      }
      values.emplace(at.value, value);
      stack.pop_back();
    }
    return values.at(c.value);
  });
}

std::optional<std::string> scaled_decimal_from_bounds(const Context &ctx, std::pair<double, double> bounds,
                                                      const Integer &scale, int digits) {
  if (digits <= 0 || digits > std::numeric_limits<double>::digits10 ||
      scale.bits() > static_cast<std::uint64_t>(std::numeric_limits<double>::max_exponent)) {
    return std::nullopt;
  }
  // Building the word-sized endpoints and printing both uses work proportional
  // to the number of digits and the limbs of the already priced scale.
  const auto output = SaturatingCount(static_cast<std::uint64_t>(digits)) * 2;
  if (!ctx.spend_ops((output + detail::limbs(scale.bits())) * detail::kBuiltLimbOps, "rounding a priced enclosure")) {
    return std::nullopt;
  }
  const double factor = scale.to_double();
  constexpr double infinity = std::numeric_limits<double>::infinity();
  if (!std::isfinite(factor)) {
    return std::nullopt;
  }
  const bool exact = scale.bits() <= static_cast<std::uint64_t>(std::numeric_limits<double>::digits);
  const double factorLo = exact ? factor : std::nextafter(factor, -infinity);
  const double factorHi = exact ? factor : std::nextafter(factor, infinity);
  const std::array products{bounds.first * factorLo, bounds.first * factorHi, bounds.second * factorLo,
                            bounds.second * factorHi};
  if (!std::ranges::all_of(products, [](double value) { return std::isfinite(value); })) {
    return std::nullopt;
  }
  const auto [first, last] = std::ranges::minmax(products);
  const double low = std::nextafter(first, -infinity);
  const double high = std::nextafter(last, infinity);
  if (!std::isfinite(low) || !std::isfinite(high)) {
    return std::nullopt;
  }
  const auto scientific = [digits](double endpoint) { return std::format("{:.{}e}", endpoint, digits - 1); };
  const std::string rounded = scientific(low);
  if (rounded != scientific(high)) {
    return std::nullopt;
  }
  const std::size_t split = rounded.find('e');
  if (split == std::string::npos) {
    return std::nullopt;
  }
  const char *const end = rounded.data() + rounded.size();
  int exponent = 0;
  const char *exponentText = rounded.data() + split + 1;
  if (*exponentText == '+') {
    ++exponentText;
  }
  if (std::from_chars(exponentText, end, exponent).ptr != end) {
    return std::nullopt;
  }
  std::string coefficient = rounded.substr(0, split);
  std::erase(coefficient, '.');
  std::int64_t integer = 0;
  const char *const coefficientEnd = coefficient.data() + coefficient.size();
  if (std::from_chars(coefficient.data(), coefficientEnd, integer).ptr != coefficientEnd) {
    return std::nullopt;
  }
  return decimalText(DecimalDigits{.coefficient = Integer(integer), .place = Integer(exponent - digits + 1)}, digits);
}

Truth sqrt_largest_root_bounded_by(ExactExprs &x, std::span<const PolyId> coefficients, const Names &names, XId limit,
                                   RootBoundary boundary) {
  const XId zero = x.number(Rational(0));
  if (coefficients.size() < 2 || x.less(limit, zero) != Truth::no) {
    return Truth::unknown;
  }
  const XId shift = x.mul(limit, limit);
  std::vector<XId> shifted;
  shifted.reserve(coefficients.size());
  for (const PolyId coefficient : coefficients) {
    const auto value = x.at(x.size(coefficient), names, Powers::open);
    if (!value || !x.closed(*value) || x.context().meter_refused()) {
      return Truth::unknown;
    }
    shifted.push_back(*value);
  }
  const bool positiveLead = x.less(zero, shifted.back()) == Truth::yes;
  if (!positiveLead && x.less(shifted.back(), zero) != Truth::yes) {
    return Truth::unknown;
  }
  for (std::size_t i = 1; i < shifted.size(); ++i) {
    for (std::size_t j = shifted.size() - 1; j >= i; --j) {
      shifted[j - 1] = x.add(shifted[j - 1], x.mul(shifted[j], shift));
    }
  }
  // Normalize the leading sign. For a real-rooted polynomial, positive coefficients
  // characterize strictly negative roots; nonnegative coefficients allow zero roots too.
  const bool allowsZero = boundary == RootBoundary::inclusive;
  const bool askPositive = positiveLead != allowsZero;
  const Truth desired = allowsZero ? Truth::no : Truth::yes;
  bool every = true;
  for (auto it = shifted.rbegin() + 1; it != shifted.rend(); ++it) {
    const Truth sign = askPositive ? x.less(zero, *it) : x.less(*it, zero);
    if (x.context().meter_refused()) {
      return Truth::unknown;
    }
    if (sign != Truth::unknown && sign != desired) {
      return Truth::no;
    }
    every = every && sign == desired;
  }
  return every ? Truth::yes : Truth::unknown;
}

std::optional<RoundedDecimal> ExactExprs::rounded_decimal_sqrt_largest_root(XId c, std::span<const PolyId> coefficients,
                                                                            XId scale, const Names &names, int digits) {
  if (digits <= 0 || !closed(c) || coefficients.size() < 2) {
    return std::nullopt;
  }
  Decider &d = decider();
  const auto key = std::tuple(c.value, digits, Round::down);
  if (const auto found = d.rounded.find(key); found != d.rounded.end()) {
    return found->second;
  }
  const BudgetCuts cuts(ctx_);
  const auto remember = [&](std::string text) {
    RoundedDecimal out(std::move(text), digits, Round::down);
    if (!cuts.seen() && !host_fault_) {
      d.rounded.emplace(key, out);
    }
    return out;
  };
  for (const std::int64_t precision : kEnclosureBits) {
    const auto bits = std::max(precision, decimalEnclosureBits(digits));
    const Ball &ball = d.enclose(c, bits);
    // The polynomial certificate gives a real root. Even when arithmetic temporarily encloses it in the complex
    // plane, the real part encloses the root as long as the imaginary part contains zero.
    if (arb_contains_zero(acb_imagref(ball.get())) == 0) {
      continue;
    }
    const auto ends = roundedEnds(ctx_, acb_realref(ball.get()), digits, Round::down, bits);
    if (!ends) {
      continue;
    }
    const std::string low = decimalText(ends->first, digits);
    const std::string high = decimalText(ends->second, digits);
    if (low == high) {
      return remember(low);
    }
    auto [lower, upper] = *ends;
    if (upper.coefficient.sign() <= 0 || !adjacentDecimals(lower, upper, digits)) {
      continue;
    }
    const XId boundary =
        mul(number(Rational(upper.coefficient)), pow_open(number(Rational(10)), number(Rational(upper.place))));
    const Truth below =
        sqrt_largest_root_bounded_by(*this, coefficients, names, quotient(boundary, scale), RootBoundary::exclusive);
    if (below == Truth::unknown) {
      return std::nullopt;
    }
    return remember(below == Truth::yes ? low : high);
  }
  return std::nullopt;
}

std::optional<RoundedDecimal> ExactExprs::rounded_decimal_scaled(XId c, const Integer &scale, int digits) {
  if (digits <= 0 || !closed(c)) {
    return std::nullopt;
  }
  const auto decimal = [&](const DecimalDigits &rounded) {
    return RoundedDecimal(decimalText(rounded, digits), digits, Round::nearest);
  };
  const auto wanted = decimalEnclosureBits(digits);
  if (const auto value = rational(c);
      value && std::max(value->numerator_bits(), value->denominator_bits()) + scale.bits() <=
                   static_cast<std::uint64_t>(wanted)) {
    const Rational factor(scale);
    if (!ctx_.spend_ops(detail::product_ops(*value, factor), "scaling a priced rational")) {
      return std::nullopt;
    }
    const auto rounded = roundRational(ctx_, *value * factor, digits, Round::nearest);
    return rounded ? std::optional(decimal(*rounded)) : std::nullopt;
  }
  Decider &d = decider();
  for (const std::int64_t precision : kEnclosureBits) {
    const auto bits = std::max(precision, wanted);
    const Ball &ball = d.enclose(c, bits);
    if (arb_is_zero(acb_imagref(ball.get())) == 0) {
      break;
    }
    if (!ctx_.spend_ops(
            detail::product_ops(detail::limbs(static_cast<std::uint64_t>(bits)), detail::limbs(scale.bits())),
            "scaling a priced enclosure")) {
      return std::nullopt;
    }
    RealBall scaled;
    arb_mul_fmpz(scaled.raw(), acb_realref(ball.get()), scale.raw(), bits);
    if (const auto ends = roundedEnds(ctx_, scaled.raw(), digits, Round::nearest, bits);
        ends && decimalText(ends->first, digits) == decimalText(ends->second, digits)) {
      return decimal(ends->first);
    }
  }
  // A rounding boundary inside the enclosure needs the exact comparison.
  return ctx_.meter_refused() ? std::nullopt : rounded_decimal(mul(c, number(Rational(scale))), digits);
}

std::optional<RoundedDecimal> ExactExprs::rounded_decimal(XId c, int digits, Round way) {
  if (digits <= 0 || c == XId{}) {
    return std::nullopt;
  }
  Decider &d = decider();
  const auto key = std::tuple(c.value, digits, way);
  if (const auto found = d.rounded.find(key); found != d.rounded.end()) {
    return found->second;
  }
  const BudgetCuts cuts(ctx_);
  const auto remember = [&](std::string text) {
    RoundedDecimal result(std::move(text), digits, way);
    if (!cuts.seen() && !host_fault_) {
      d.rounded.emplace(key, result);
    }
    return result;
  };
  const auto wanted = decimalEnclosureBits(digits);
  if (const std::optional<Rational> value = rational(c)) {
    // For wide rationals, first round the enclosure. It needs only the requested significant digits and avoids
    // building a power of ten as wide as the rational. A tie or an unresolved endpoint uses exact rounding below.
    // An exact value that fits within the first working precision can be
    // rounded directly. A much wider value is cheaper to round through its enclosure.
    if (std::cmp_greater(std::max(value->numerator_bits(), value->denominator_bits()),
                         wanted + kEnclosureBits.front())) {
      const auto bits = std::max(kEnclosureBits.front(), wanted);
      const Ball &ball = d.enclose(c, bits);
      if (const auto rounded = roundPart(*this, acb_realref(ball.get()), digits, way, bits, [&] { return c; })) {
        return remember(*rounded);
      }
    }
    const std::optional<DecimalDigits> rounded = roundRational(ctx_, *value, digits, way);
    return rounded ? std::optional(remember(decimalText(*rounded, digits))) : std::nullopt;
  }
  if (!closed(c)) {
    return std::nullopt;
  }
  // Selection may already have enclosed this value. A cached ball that settles every
  // digit supplies the display without refining the value again.
  const auto first = kEnclosureBits.front();
  if (const auto cached = d.balls.find({c.value, first});
      first >= wanted && cached != d.balls.end() && arb_is_zero(acb_imagref(cached->second.get()))) {
    if (const auto ends = roundedEnds(ctx_, acb_realref(cached->second.get()), digits, way, first);
        ends && decimalText(ends->first, digits) == decimalText(ends->second, digits)) {
      return remember(decimalText(ends->first, digits));
    }
  }
  bool comparisonRequested = false;
  std::optional<XId> comparison;
  const auto comparisonValue = [&]() -> std::optional<XId> {
    if (!comparisonRequested) {
      comparison = with_exact_zeros(c);
      comparisonRequested = true;
    }
    return comparison;
  };
  XId enclosed = c;
  bool zeroAsked = false;
  // Cancellation sets the necessary precision, not the number of digits requested. Each doubling is charged by
  // enclose and roundedEnds. Refinement ends where the digits are decided, or where more digits decide nothing
  // (placedTo, below).
  // A host function's fault met deciding (host_fault) ends the refinement too: no more precision decides it.
  bool placed = false;
  for (std::int64_t bits = wanted + 64; !detail::meter_of(ctx_).exhausted() && !host_fault_; bits *= 2) {
    const Ball &ball = d.enclose(enclosed, bits);
    // A value whose ball holds 0 is asked once whether it is 0, before its parts are: an exact zero is "0" at once,
    // where no precision separates it from 0 and its parts need not be 0 by their forms one by one (((−2)^(1/3) + 1)³ −
    // 3·(−2)^(2/3) − 3·(−2)^(1/3) + 1, a complex value 0 by its expansion).
    if (!zeroAsked && acb_contains_zero(ball.get()) != 0) {
      zeroAsked = true;
      if (is_zero(c) == Truth::yes) {
        return remember("0");
      }
    }
    // A value past the range its first ball reaches is placed by its logarithm's form, once: Arb encloses
    // (1/2)^(2^(2^60)) as [0 ± 2^−E] at every precision (E of twice the precision's bits), while log of it is
    // −2^(2^60)·log 2 at 64 bits. The decimal's exponent of ten has at least the least exponent of |log₁₀ |c||'s bits:
    // past the bits budget its decimal place is refused at once, asking for those bits. |log₂ |c|| < 2^(upper + 1): the
    // precision that places it, not the digits' doubled up to it.
    if (!placed && (acb_is_finite(ball.get()) == 0 || acb_contains_zero(ball.get()) != 0)) {
      placed = true;
      const Ball &logarithm = d.enclose(log(c), kEnclosureBits.front());
      if (const std::optional<MagnitudeExponents> exponents = magnitudeExponents(acb_realref(logarithm.get()))) {
        detail::Meter &meter = detail::meter_of(ctx_);
        if (const std::optional<MagnitudeExponents> place = decimalLogarithmExponents(acb_realref(logarithm.get()));
            place && place->lower > Integer::from_natural(meter.budget().number_bits)) {
          return refuseDecimalPlace(meter, count_of(place->lower));
        }
        if (const std::optional<std::int64_t> placing =
                (exponents->upper + Integer(1) + Integer(wanted)).as_int64_safe_to_add();
            placing && *placing > 2 * bits) {
          bits = *placing / 2; // doubled at the loop's end
          continue;
        }
      }
    }
    enum class Component : std::uint8_t { real, imaginary };
    const auto exactPart = [&](Component component) -> std::optional<XId> {
      const bool imaginary = component == Component::imaginary;
      const auto value = comparisonValue();
      if (!value) {
        return std::nullopt;
      }
      if (d.real_by_form(*value) == Truth::yes) {
        return imaginary ? number(Rational(0)) : *value;
      }
      // A power or product on an axis has an exactly zero component. Ask for its factors' turns
      // before expanding its Cartesian parts: the turn of z^k needs only the turn of z.
      const XOp op = node(*value).op;
      const arb_struct *part = imaginary ? acb_imagref(ball.get()) : acb_realref(ball.get());
      if ((op == XOp::mul || op == XOp::pow) && arb_contains_zero(part) != 0 &&
          algebraic().reads(*value, Algebraic::Feature::rational_power)) {
        if (const auto angle = angle_of(*value, true);
            angle && rational(angle->rest) == Rational(0) && angle->turn.denominator() == Integer(imaginary ? 1 : 2)) {
          return number(Rational(0));
        }
      }
      const auto separated = parts(*value);
      return separated ? with_exact_zeros(imaginary ? separated->second : separated->first) : std::nullopt;
    };
    const std::optional<std::string> real =
        roundPart(*this, acb_realref(ball.get()), digits, way, bits, [&] { return exactPart(Component::real); });
    if (real && arb_is_zero(acb_imagref(ball.get())) != 0) {
      return remember(*real);
    }
    if (real) {
      const auto imaginary =
          roundPart(*this, acb_imagref(ball.get()), digits, way, bits, [&] { return exactPart(Component::imaginary); });
      if (imaginary && *imaginary == "0") {
        return remember(*real);
      }
      if (imaginary && way == Round::nearest) {
        return remember(std::format("{} + {}*I", *real, *imaginary));
      }
      if (imaginary) {
        return std::nullopt; // directed rounding is defined only for a real value
      }
    }
    // A zero at a logarithm, divisor or negative power can leave the original enclosure nonfinite. The proved
    // equivalent value still has its enclosure, even when roundedEnds could not produce endpoints to compare.
    if (const auto value = comparisonValue()) {
      enclosed = *value;
      if (acb_is_finite(ball.get()) == 0) {
        if (const auto exact = algebraic().as_exact_expression(enclosed)) {
          enclosed = *exact;
        }
      }
    }
    // Digits not settled by a ball that places the value this far past them: the value is on a rounding boundary and
    // no exact question above decided on which side. No precision settles an equality, so the decimal is not known,
    // as the decider leaves a zero that no ball of its last precision separates from 0 (kEnclosureBits). A part that
    // holds 0 is not placed and is refined on: it may be a small value that operands' cancelling hid
    // (√(2^10000 + 1) − 2^5000 is 2^−5001; the real part of log(−1 + 10^−400·i) is 5·10^−801), and a value that IS 0
    // by no form the decider reads still climbs to the allowance.
    if (placedTo(ball.get(), wanted + kEnclosureBits.back())) {
      return std::nullopt;
    }
    if (bits > std::numeric_limits<std::int64_t>::max() / 2) {
      (void)detail::meter_of(ctx_).work_refusal("refining decimal digits beyond representable precision");
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::string ExactExprs::decimal(XId c, int digits) { return decimal(c, digits, Round::nearest); }

std::string ExactExprs::decimal(XId c, int digits, Round way) {
  const std::optional<RoundedDecimal> result = rounded_decimal(c, digits, way);
  return result ? result->text() : "unknown";
}

// Fault `angle-by-tolerance`: an angle within kQuarterTolerance (doubles' reach) of k·π/4 taken to be it.
constexpr double kQuarterTolerance = 1e-12;
bool near_quarter(ExactExprs &x, XId angle, const Integer &k) {
  if (!fault_on(Fault::angle_by_tolerance)) {
    return false;
  }
  const std::optional<std::int64_t> quarters = k.as_int64_safe_to_add();
  return quarters.has_value() &&
         std::abs(x.approx(angle).real() - static_cast<double>(*quarters) * std::numbers::pi / 4) < kQuarterTolerance;
}

// The angle's quarters of π enclosed in a ball, at rising precision, until at most two integers lie in it; the angle
// is then compared exactly with each, since rounding in a double would be wrong past 2^53 quarters.
RotationClass ExactExprs::rotation_by_enclosure(XId angle) {
  Decider &d = decider();
  for (const std::int64_t bits : kEnclosureBits) {
    const Ball &ball = d.enclose(angle, bits);
    arb_t quarter;
    arb_t quarters;
    arb_init(quarter);
    arb_init(quarters);
    arb_const_pi(quarter, bits);
    arb_mul_2exp_si(quarter, quarter, -2);
    arb_div(quarters, acb_realref(ball.get()), quarter, bits);
    // the integers inside the ball; none where it is not finite (undecided: R)
    const std::optional<IntegerEnds> inside =
        integer_ends(quarters, bits, ctx_.budget().number_bits, ARF_RND_CEIL, ARF_RND_FLOOR);
    arb_clear(quarter);
    arb_clear(quarters);
    if (!inside.has_value() || Integer(1) < inside->upper - inside->lower) {
      continue; // the ball is too wide yet
    }
    const Integer &low = inside->lower;
    const Integer &high = inside->upper;
    // Refine a shared sum before proving equality with a possible quarter. The finer enclosures reuse the
    // Walsh butterflies and can exclude zero at every output without expanding any of the sums.
    if (low <= high && shared_sum(angle) && bits != kEnclosureBits.back() && !fault_on(Fault::angle_by_tolerance)) {
      continue;
    }
    bool unknown = false;
    for (Integer k = low; !(high < k); k += Integer(1)) {
      const Truth is = equals(angle, mul(number(*Rational::fraction(k, Integer(4))), pi()));
      if (is == Truth::yes || (is == Truth::no && near_quarter(*this, angle, k))) {
        return {.rotation = fmpz_is_even(k.raw()) != 0 ? Rotation::clifford : Rotation::t,
                .decided = true,
                .quarters = is == Truth::yes ? std::optional(k) : std::nullopt,
                .pi_multiple = is == Truth::yes ? std::optional(*Rational::fraction(k, Integer(4))) : std::nullopt};
      }
      unknown = unknown || is == Truth::unknown;
    }
    return {.rotation = Rotation::r, .decided = !unknown}; // no integer in the ball: no multiple of π/4
  }
  return {.rotation = Rotation::r, .decided = false};
}

bool ExactExprs::evaluable(XId c) { return acb_is_finite(decider().enclose(c, kEnclosureBits[1]).get()) != 0; }

std::uint64_t ExactExprs::enclosures_made() { return decider().made; }

std::optional<std::pair<RealBall, RealBall>> ExactExprs::complex_ball(XId c) {
  const Ball &b = decider().enclose(c, kApproximationBits);
  if (acb_is_finite(b.get()) == 0) {
    return std::nullopt;
  }
  std::pair<RealBall, RealBall> out;
  arb_set(out.first.raw(), acb_realref(b.get()));
  arb_set(out.second.raw(), acb_imagref(b.get()));
  return out;
}

std::complex<double> ExactExprs::approx(XId c) {
  const Ball &b = decider().enclose(c, kApproximationBits);
  return {arf_get_d(arb_midref(acb_realref(b.get())), ARF_RND_NEAR),
          arf_get_d(arb_midref(acb_imagref(b.get())), ARF_RND_NEAR)};
}

} // namespace marble::math
