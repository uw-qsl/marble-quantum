// The forms of a binder's body on a piece of its range (ExactBinders.h): one rule per operation, each proving its
// node's form at every k of the piece [lo, hi) from its operands' forms and facts it decides exactly, or answering none
// and naming the cuts that would let it prove one. A node that reads no k has its value, the Denoter's (fixedValue).
//
// An index node's form is h·2^(k + e) + s·k + c (IndexForm), e an integer kept apart from h. The rules that read bits
// rest on one fact: a natural c below 2^b has c >> m = 0 for every m ≥ b, and the bits of h·2^(k + e) (h natural)
// begin at k + e + v, 2^v the largest power of 2 dividing h, so that where k + e + v ≥ bits(c) the xor, the and and
// the parity of c + h·2^(k + e) act on c and on h·2^(k + e) apart. Each such rule checks its bound at the piece's first
// point lo, which every k of the piece then passes since the bound only grows with k, and names lo's least value as a
// cut where it does not hold. A comparison of k-linear sides holds on the whole piece where it holds at both ends (an
// affine function is monotone; for = and ≠, where both ends have one strict sign); one of a side h·2^(k + e) + s·k + c
// with h ≠ 0 has h's sign at every k ≥ L where |h|·2^(L + e) ≥ |s| and |h|·2^(L + e) > |s|·L + |c| (then
// |h|·2^(k + e) − |s|·k − |c| is positive at L and does not fall after it). A residue of a k-linear x by m free of k
// is x − q·m where floor(x/m) is q at both ends (it is monotone in k). A rule never writes a power whose size follows a
// value: a shift stays an integer beside h, and a pattern of bits wider than a power is written out to (ExactExprs::
// open_power_bits) is no form.

#include <algorithm>
#include <array>
#include <span>
#include <vector>

#include <flint/fmpz.h>

#include "ExactBinders.h"
#include "FormulaArena.h"
#include "Metered.h"
#include "marble/math/Denotation.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

// The exponent of 2 in a nonzero dyadic r (an odd numerator or denominator times 2^v), or nullopt for another r.
std::optional<std::int64_t> two_adic_order(const Rational &r) {
  if (r.is_zero()) {
    return std::nullopt;
  }
  const Integer top = abs(r.numerator());
  const Integer bottom = r.denominator();
  if (popcount(bottom) != 1) {
    return std::nullopt; // not dyadic
  }
  return static_cast<std::int64_t>(trailing_zeros(top)) - static_cast<std::int64_t>(trailing_zeros(bottom));
}

bool is_comparison(FormulaOp op) {
  return op == FormulaOp::eq || op == FormulaOp::ne || op == FormulaOp::lt || op == FormulaOp::le ||
         op == FormulaOp::gt || op == FormulaOp::ge;
}

} // namespace

BinderForms::Step<std::optional<BinderForms::IndexForm>> BinderForms::indexFormStep(ExprId e) {
  if (!reads(e, 1)) {
    MARBLE_CO_TRY(value, (co_await fixedValue(e)));
    co_return fixedForm(value);
  }
  if (const auto found = indexMemo_.find(e.value()); found != indexMemo_.end()) {
    co_return found->second;
  }
  MARBLE_CO_RETURN_IF_ERROR(detail::meter_of(denoter_.exprs_.context()).spend(1, "a binder's form"));
  std::optional<IndexForm> form;
  MARBLE_CO_ASSIGN_OR_RETURN(form, (co_await visit(&BinderForms::indexRuleStep, this, e)));
  indexMemo_.emplace(e.value(), form);
  co_return form;
}

BinderForms::Step<std::optional<BinderForms::Waves>> BinderForms::wavesStep(ExprId e) {
  if (!reads(e, 1)) {
    MARBLE_CO_TRY(value, (co_await fixedValue(e)));
    co_return fixedWaves(value);
  }
  if (const auto found = waveMemo_.find(e.value()); found != waveMemo_.end()) {
    co_return found->second;
  }
  MARBLE_CO_RETURN_IF_ERROR(detail::meter_of(denoter_.exprs_.context()).spend(1, "a binder's form"));
  std::optional<Waves> form;
  MARBLE_CO_ASSIGN_OR_RETURN(form, (co_await visit(&BinderForms::waveRuleStep, this, e)));
  waveMemo_.emplace(e.value(), form);
  co_return form;
}

BinderForms::IndexForm BinderForms::fixedForm(XId v) const {
  return IndexForm{.high = Rational(0), .shift = Integer(0), .slope = Integer(0), .rest = v};
}

namespace {

// The terms' signed sum's high part, high·b^(k + shift), on the least shift, the others' highs scaled by b^gap where
// the gap is within `widest` bits (a longer number is not written): high, shift and b; nullopt past it, or for highs of
// two bases.
struct High {
  Rational high;
  Integer shift;
  Integer base;
};
std::optional<High> summed_highs(std::span<const std::pair<int, BinderForms::IndexForm>> terms, std::uint64_t widest,
                                 const Budget &budget) {
  std::optional<Integer> least;
  std::optional<Integer> base;
  for (const auto &[sign, f] : terms) {
    if (f.high.is_zero()) {
      continue;
    }
    if (base && *base != f.base) {
      return std::nullopt;
    }
    base = f.base;
    least = least && *least < f.shift ? *least : f.shift;
  }
  if (!least.has_value() || !base.has_value()) { // the two are set together, by the first term with a high part
    return High{.high = Rational(0), .shift = Integer(0), .base = Integer(2)};
  }
  Rational high(0);
  for (const auto &[sign, f] : terms) {
    if (f.high.is_zero()) {
      continue;
    }
    const std::optional<std::uint64_t> gap = (f.shift - *least).as_natural_at_most(widest);
    const std::expected<Rational, Error> scale =
        gap ? pow(Rational(*base), *gap, budget) : std::expected<Rational, Error>();
    if (!gap.has_value() || !scale.has_value()) {
      return std::nullopt;
    }
    high += Rational(sign) * f.high * *scale;
  }
  if (high.is_zero()) {
    return High{.high = Rational(0), .shift = Integer(0), .base = Integer(2)};
  }
  return High{.high = high, .shift = *least, .base = *base};
}

} // namespace

BinderForms::Step<std::optional<BinderForms::IndexForm>> BinderForms::indexRuleStep(ExprId e) {
  ExactExprs &x = denoter_.exprs_;
  const Formula &f = node(x.formulas(), e);
  const FormulaOp op = f.op;
  if (op == FormulaOp::variable) { // the binder's own variable: k (a binder read in pieces has one axis)
    if (f.bound != 1 || !f.path.empty()) {
      co_return std::nullopt;
    }
    if (point_.has_value()) {
      co_return fixedForm(*point_);
    }
    co_return IndexForm{.high = Rational(0), .shift = Integer(0), .slope = Integer(1), .rest = number(Rational(0))};
  }
  const std::vector<ExprId> args = f.args;
  if (op == FormulaOp::conditional) { // the branch its condition takes on the piece; none while that is not proved
    MARBLE_CO_TRY(condition, (co_await waves(args[0])));
    const std::optional<XId> holds = condition ? fixedOf(*condition) : std::nullopt;
    const std::optional<Rational> r = holds ? x.rational(*holds) : std::nullopt;
    if (!r.has_value()) {
      co_return std::nullopt;
    }
    co_return (co_await indexForm(args[r->is_zero() ? 2 : 1]));
  }
  static constexpr std::array kRead{FormulaOp::add,     FormulaOp::sub, FormulaOp::neg, FormulaOp::mul,
                                    FormulaOp::shl,     FormulaOp::shr, FormulaOp::pow, FormulaOp::bit_and,
                                    FormulaOp::bit_xor, FormulaOp::mod, FormulaOp::div, FormulaOp::parity};
  if (!std::ranges::contains(kRead, op)) {
    co_return std::nullopt; // a lookup, a tuple, a binder reading k: no rule
  }
  // a digit of a natural free of k: (c >> s) & 1, (c div b^s) mod b, by c's runs (ExactBinderDigits.cpp)
  if (op == FormulaOp::bit_and || op == FormulaOp::mod) {
    for (std::size_t side = 0; side < 2; ++side) {
      const ExprId other = args[1 - side];
      if ((op == FormulaOp::mod && side == 1) || reads(other, 1)) {
        continue; // a residue's modulus is its second operand
      }
      MARBLE_CO_TRY(constant, (co_await fixedValue(other)));
      const std::optional<Rational> b = x.rational(constant);
      const bool fits = op == FormulaOp::bit_and ? b == Rational(1) : b && b->is_integer() && Rational(2) <= *b;
      if (fits) {
        std::optional<IndexForm> read;
        MARBLE_CO_ASSIGN_OR_RETURN(read, (co_await visit(&BinderForms::digitStep, this, args[side],
                                                         op == FormulaOp::bit_and ? Integer(2) : b->numerator())));
        if (read.has_value()) {
          co_return read;
        }
      }
    }
  }
  if ((op == FormulaOp::div || op == FormulaOp::mod) && node(x.formulas(), args[1]).op == FormulaOp::pow &&
      reads(args[1], 1)) {
    std::optional<IndexForm> byPower;
    MARBLE_CO_ASSIGN_OR_RETURN(byPower,
                               (co_await visit(&BinderForms::byGrowingPowerStep, this, e, op == FormulaOp::mod)));
    if (byPower.has_value()) {
      co_return byPower;
    }
  }
  std::vector<std::optional<IndexForm>> forms; // every operand read, so that one reading names every cut
  for (const ExprId a : args) {
    std::optional<IndexForm> form;
    MARBLE_CO_ASSIGN_OR_RETURN(form, (co_await indexForm(a)));
    forms.push_back(std::move(form));
  }
  const auto isZero = [&](const std::optional<IndexForm> &g) {
    const std::optional<Rational> r = g && g->fixed() ? x.rational(g->rest) : std::nullopt;
    return r && r->is_zero();
  };
  if ((op == FormulaOp::mul || op == FormulaOp::bit_and) && std::ranges::any_of(forms, isZero)) {
    co_return fixedForm(number(Rational(0))); // 0·v = 0 & v = 0, any v
  }
  if (op == FormulaOp::shl && isZero(forms[0])) {
    co_return forms[0];
  }
  std::vector<IndexForm> proved; // the operands' forms, where every one is proved
  proved.reserve(forms.size());
  for (std::optional<IndexForm> &form : forms) {
    if (!form.has_value()) {
      co_return std::nullopt;
    }
    proved.push_back(std::move(*form));
  }
  if (op == FormulaOp::add || op == FormulaOp::sub || op == FormulaOp::neg) {
    std::vector<std::pair<int, IndexForm>> terms;
    terms.reserve(proved.size());
    for (std::size_t i = 0; i < proved.size(); ++i) {
      terms.emplace_back(op == FormulaOp::neg || (op == FormulaOp::sub && i > 0) ? -1 : 1, proved[i]);
    }
    const std::optional<High> high = summed_highs(terms, x.open_power_bits(), x.context().budget());
    if (!high.has_value()) {
      co_return std::nullopt;
    }
    IndexForm out{
        .high = high->high, .shift = high->shift, .slope = Integer(0), .rest = number(Rational(0)), .base = high->base};
    std::vector<XId> rests;
    for (const auto &[sign, g] : terms) {
      out.slope += Integer(sign) * g.slope;
      rests.push_back(sign < 0 ? x.neg(g.rest) : g.rest);
    }
    out.rest = x.add(rests);
    co_return out;
  }
  if (op == FormulaOp::mul) { // a k-reading factor times numbers alone
    std::vector<XId> fixedRests;
    std::optional<IndexForm> moving;
    for (const IndexForm &g : proved) {
      if (g.fixed()) {
        fixedRests.push_back(g.rest);
      } else if (moving.has_value()) {
        co_return std::nullopt; // k², k·2^k: no index form
      } else {
        moving = g;
      }
    }
    const XId scale = x.mul(fixedRests);
    if (!moving.has_value()) {
      co_return fixedForm(scale);
    }
    const std::optional<Rational> c = x.rational(scale);
    if (!c.has_value() || !c->is_integer()) {
      co_return std::nullopt;
    }
    co_return IndexForm{.high = moving->high * *c,
                        .shift = c->is_zero() ? Integer(0) : moving->shift,
                        .slope = moving->slope * c->numerator(),
                        .rest = x.mul(moving->rest, scale),
                        .base = moving->base};
  }
  if (op == FormulaOp::pow) {
    co_return power(proved[0], proved[1]);
  }
  // The integer operations: each operand proved whole (every one asked, so that one reading names every cut), or no
  // form here and the points are visited, by the evaluator's own floors.
  std::vector<std::optional<WholeForm>> asked;
  asked.reserve(proved.size());
  for (const IndexForm &g : proved) {
    asked.push_back(whole(g));
  }
  std::vector<WholeForm> operands;
  operands.reserve(asked.size());
  for (const std::optional<WholeForm> &operand : asked) {
    if (!operand.has_value()) {
      co_return std::nullopt;
    }
    operands.push_back(*operand);
  }
  if (op == FormulaOp::shl || op == FormulaOp::shr) {
    co_return op == FormulaOp::shl ? shiftedLeft(operands[0], operands[1]) : shiftedRight(operands[0], operands[1]);
  }
  if (op == FormulaOp::bit_and || op == FormulaOp::bit_xor) {
    co_return bitwise(op, operands[0], operands[1]);
  }
  if (op == FormulaOp::mod || op == FormulaOp::div) {
    co_return quotient(operands[0], operands[1], op == FormulaOp::mod);
  }
  co_return parityOf(operands[0]);
}

std::optional<BinderForms::WholeForm> BinderForms::whole(const IndexForm &g) {
  const ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> rest = x.rational(g.rest);
  if (rest.has_value() ? !rest->is_integer() : !integerByForm(g.rest)) {
    return std::nullopt;
  }
  if (!g.high.is_zero()) {
    // h·b^(k + e) is whole where k + e + v ≥ 0, b^v the power of b in h: v of a dyadic h for b = 2, 0 for a whole h
    const std::optional<std::int64_t> order = g.base == Integer(2)  ? two_adic_order(g.high)
                                              : g.high.is_integer() ? std::optional<std::int64_t>(0)
                                                                    : std::nullopt;
    if (!order.has_value()) {
      return std::nullopt;
    }
    const XId from = number(Rational(Integer(0) - g.shift - Integer(*order)));
    if (atMost(from, piece_.lo) != true) {
      cut(from);
      return std::nullopt;
    }
  }
  return WholeForm(g);
}

BinderForms::WholeForm BinderForms::wholeNumber(const Integer &v) { return WholeForm(fixedForm(number(Rational(v)))); }

namespace {

// The number of base-b digits of a natural c (0 for 0): the least K with b^K > c, for b ≥ 2.
Integer digit_count(const Integer &c, const Integer &b) {
  if (c.is_zero()) {
    return Integer(0);
  }
  return Integer(static_cast<std::int64_t>(fmpz_flog(c.raw(), b.raw()))) + Integer(1);
}

} // namespace

BinderForms::Step<std::optional<BinderForms::IndexForm>> BinderForms::byGrowingPowerStep(ExprId e, bool residue) {
  const ExactExprs &x = denoter_.exprs_;
  const std::vector<ExprId> args = node(x.formulas(), e).args;
  const std::vector<ExprId> power = node(x.formulas(), args[1]).args;
  if (reads(power[0], 1)) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(value, (co_await indexForm(args[0])));
  MARBLE_CO_TRY(base, (co_await fixedValue(power[0])));
  MARBLE_CO_TRY(exponent, (co_await indexForm(power[1])));
  const std::optional<Rational> c = value && value->fixed() ? x.rational(value->rest) : std::nullopt;
  const std::optional<Rational> b = x.rational(base);
  const std::optional<Rational> a =
      exponent && exponent->high.is_zero() && exponent->slope == Integer(1) ? x.rational(exponent->rest) : std::nullopt;
  if (!c || !c->is_integer() || c->sign() < 0 || !b || !b->is_integer() || b->numerator() < Integer(2) || !a ||
      !a->is_integer()) {
    co_return std::nullopt;
  }
  // the least K with b^K > c: b^(k + a) ≥ b^(lo + a) > c at every k of the piece where lo + a ≥ K. It is c's number
  // of digits in base b, by a logarithm, not by a power of b for each digit; and it is this piece's: the dividend c is
  // the left operand's value HERE (((19 >> k) & 1) is 1 on one piece and 0 on the next), so nothing of it is kept.
  const Integer least = digit_count(c->numerator(), b->numerator());
  const XId from = number(Rational(least) - *a);
  if (atMost(from, piece_.lo) != true) {
    cut(from);
    co_return std::nullopt;
  }
  co_return fixedForm(number(residue ? *c : Rational(0)));
}

std::optional<BinderForms::IndexForm> BinderForms::power(const IndexForm &base, const IndexForm &exponent) {
  const ExactExprs &x = denoter_.exprs_;
  if (base.fixed() && exponent.fixed()) { // both fixed on the piece: the index power of their values
    const std::optional<Rational> k = x.rational(exponent.rest);
    if (!k || !k->is_integer() || k->sign() < 0) {
      return std::nullopt; // an index power below 0 has the index's conventions: no rule here
    }
    return fixedForm(denoter_.power(base.rest, exponent.rest));
  }
  // b^(k + a) for an integer b ≥ 2, at every k of the piece where k + a ≥ 0
  const std::optional<Rational> b = base.fixed() ? x.rational(base.rest) : std::nullopt;
  const std::optional<Rational> a =
      exponent.high.is_zero() && exponent.slope == Integer(1) ? x.rational(exponent.rest) : std::nullopt;
  if (!b || !b->is_integer() || *b < Rational(2) || !a || !a->is_integer()) {
    return std::nullopt;
  }
  if (atMost(number(-*a), piece_.lo) != true) {
    cut(number(-*a));
    return std::nullopt;
  }
  return IndexForm{.high = Rational(1),
                   .shift = a->numerator(),
                   .slope = Integer(0),
                   .rest = number(Rational(0)),
                   .base = b->numerator()};
}

std::optional<BinderForms::IndexForm> BinderForms::shiftedLeft(const WholeForm &value, const WholeForm &count) {
  const ExactExprs &x = denoter_.exprs_;
  if (count.fixed()) { // by a fixed m: times 2^m, or a shift right by −m
    const std::optional<Rational> m = x.rational(count.rest);
    if (!m || !m->is_integer()) {
      return std::nullopt;
    }
    return m->sign() < 0 ? shiftedRightBy(value, wholeNumber((-*m).numerator())) : shiftedLeftBy(value, count);
  }
  // c << (k + a) = c·2^(k + a) at every k of the piece where k + a ≥ 0
  const std::optional<Rational> c = value.fixed() ? x.rational(value.rest) : std::nullopt;
  const std::optional<Rational> a =
      count.high.is_zero() && count.slope == Integer(1) ? x.rational(count.rest) : std::nullopt;
  if (!c || !c->is_integer() || !a || !a->is_integer()) {
    return std::nullopt;
  }
  if (atMost(number(-*a), piece_.lo) != true) {
    cut(number(-*a));
    return std::nullopt;
  }
  return IndexForm{.high = *c,
                   .shift = c->is_zero() ? Integer(0) : a->numerator(),
                   .slope = Integer(0),
                   .rest = number(Rational(0))};
}

std::optional<BinderForms::IndexForm> BinderForms::shiftedRight(const WholeForm &value, const WholeForm &count) {
  ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> c = x.rational(value.rest);
  if (count.fixed()) { // by a fixed m: a shift right by m ≥ 0, or times 2^−m
    const std::optional<Rational> m = x.rational(count.rest);
    if (!m || !m->is_integer()) {
      return std::nullopt;
    }
    return m->sign() < 0 ? shiftedLeftBy(value, wholeNumber((-*m).numerator())) : shiftedRightBy(value, count);
  }
  if (!count.high.is_zero() || (count.slope != Integer(1) && count.slope != Integer(-1))) {
    return std::nullopt;
  }
  // c >> (±k + a) for c free of k: 0 (−1 for c < 0) at every k whose count is at least c's bits b: from the k where
  // the count is b on, upward for +k and downward for −k
  if (value.fixed()) {
    std::optional<Integer> bits;
    int filled = 0;
    if (c && c->is_integer() && c->sign() < 0) {
      bits = Integer(static_cast<std::int64_t>((-c->numerator() - Integer(1)).bits()));
      filled = -1;
    } else {
      bits = bitLength(value.rest);
    }
    if (!bits.has_value()) {
      return std::nullopt;
    }
    const bool up = count.slope == Integer(1);
    const XId least = at(count, up ? piece_.lo : x.sub(piece_.hi, number(Rational(1))));
    if (atMost(number(Rational(*bits)), least) == true) {
      return fixedForm(number(Rational(filled)));
    }
    const XId edge = x.sub(number(Rational(*bits)), count.rest); // the k where +k + a = b
    cut(up ? edge : x.add(x.neg(edge), number(Rational(1))));
    return std::nullopt;
  }
  // (h·2^(k + e) + c) >> (k + a) = h·2^(e − a) where that is an integer and 0 ≤ c < 2^(k + a)
  const std::optional<Rational> a = x.rational(count.rest);
  if (count.slope != Integer(1) || !value.slope.is_zero() || value.high.sign() < 0 || value.base != Integer(2) || !a ||
      !a->is_integer() || !c || !c->is_integer() || c->sign() < 0) {
    return std::nullopt;
  }
  const Integer gap = value.shift - a->numerator();
  const std::optional<std::int64_t> small = gap.as_int64_safe_to_add();
  if (!small || abs(gap) > Integer(static_cast<std::int64_t>(x.open_power_bits()))) {
    return std::nullopt;
  }
  const Rational top = times_prime_power(value.high, Integer(2), *small);
  if (!top.is_integer()) {
    return std::nullopt;
  }
  const Rational least = Rational(static_cast<std::int64_t>(c->numerator().bits())) - *a;
  if (atMost(number(least), piece_.lo) != true) {
    cut(number(least));
    return std::nullopt;
  }
  return fixedForm(number(top));
}

std::optional<BinderForms::IndexForm> BinderForms::shiftedLeftBy(const WholeForm &value, const WholeForm &count) {
  ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> m = x.rational(count.rest); // a whole number ≥ 0
  if (!m.has_value()) {
    return std::nullopt;
  }
  const XId scale = denoter_.power(number(Rational(2)), count.rest);
  const std::optional<Rational> factor = x.rational(scale);
  if (value.high.is_zero() || value.base == Integer(2)) {
    if (!value.slope.is_zero() && !factor.has_value()) {
      return std::nullopt;
    }
    return IndexForm{.high = value.high,
                     .shift = value.high.is_zero() ? Integer(0) : value.shift + m->numerator(),
                     .slope = value.slope.is_zero() ? Integer(0) : value.slope * factor->numerator(),
                     .rest = x.mul(value.rest, scale)};
  }
  if (!factor.has_value()) {
    return std::nullopt;
  }
  return IndexForm{.high = value.high * *factor,
                   .shift = value.shift,
                   .slope = value.slope * factor->numerator(),
                   .rest = x.mul(value.rest, scale),
                   .base = value.base};
}

// a number's floor, or h·2^(k + e) + c's, h·2^(k + e − m) + (c >> m)
std::optional<BinderForms::IndexForm> BinderForms::shiftedRightBy(const WholeForm &value, const WholeForm &count) {
  ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> c = x.rational(value.rest);
  const std::optional<Rational> m = x.rational(count.rest); // a whole number ≥ 0
  if (!m.has_value()) {
    return std::nullopt;
  }
  if (value.fixed() && !c.has_value()) { // an open natural's runs, moved down by m
    const std::optional<std::vector<DigitRun>> &runs = digitRuns(value.rest, Integer(2));
    if (!runs.has_value()) {
      return std::nullopt;
    }
    std::vector<DigitRun> moved;
    for (const DigitRun &run : *runs) {
      if (m->numerator() < run.high) {
        moved.push_back(DigitRun{.low = std::max(run.low, m->numerator()) - m->numerator(),
                                 .high = run.high - m->numerator(),
                                 .digit = run.digit});
      }
    }
    return fixedForm(ofRuns(moved));
  }
  if (!c || !c->is_integer()) {
    return std::nullopt;
  }
  const auto floored = [&](const Integer &v) -> std::optional<Integer> {
    if (m->numerator() > Integer(static_cast<std::int64_t>(v.bits()))) { // past its bits: 0, or −1 below 0
      return Integer(v.sign() < 0 ? -1 : 0);
    }
    const std::expected<Integer, Error> shifted = denotation::shr(v, m->numerator(), x.context().budget());
    return shifted ? std::optional(*shifted) : std::nullopt;
  };
  const std::optional<Integer> low = floored(c->numerator());
  if (!low.has_value()) {
    return std::nullopt;
  }
  if (value.fixed()) {
    return fixedForm(number(Rational(*low)));
  }
  const std::optional<std::int64_t> v = two_adic_order(value.high);
  if (!value.slope.is_zero() || value.high.sign() < 0 || value.base != Integer(2) || !v || c->sign() < 0) {
    return std::nullopt;
  }
  const Integer least = m->numerator() - value.shift - Integer(*v); // h·2^(k + e − m) an integer from it
  if (atMost(number(Rational(least)), piece_.lo) != true) {
    cut(number(Rational(least)));
    return std::nullopt;
  }
  return IndexForm{
      .high = value.high, .shift = value.shift - m->numerator(), .slope = Integer(0), .rest = number(Rational(*low))};
}

std::optional<BinderForms::IndexForm> BinderForms::bitwise(FormulaOp op, const WholeForm &a, const WholeForm &b) {
  ExactExprs &x = denoter_.exprs_;
  const auto natural = [&](const IndexForm &g) -> std::optional<Integer> { // its rest, a natural number; bits of 2^k
    const std::optional<Rational> r = x.rational(g.rest);
    if (!g.slope.is_zero() || g.high.sign() < 0 || (!g.high.is_zero() && g.base != Integer(2)) || !r ||
        !r->is_integer() || r->sign() < 0) {
      return std::nullopt;
    }
    return r->numerator();
  };
  if (op == FormulaOp::bit_xor) { // x xor 0 = x
    if (a.fixed() && x.rational(a.rest) == Rational(0)) {
      return b;
    }
    if (b.fixed() && x.rational(b.rest) == Rational(0)) {
      return a;
    }
  }
  const auto apply = [&](const Integer &p, const Integer &q) {
    return op == FormulaOp::bit_and ? denotation::bit_and(p, q) : denotation::bit_xor(p, q);
  };
  // a natural free of k and a pattern of bits P·2^(k + w): by its runs at P's positions (ExactBinderDigits.cpp)
  if (a.fixed() != b.fixed()) {
    if (std::optional<IndexForm> read = a.fixed() ? withPattern(op, a, b) : withPattern(op, b, a)) {
      return read;
    }
  }
  if (a.fixed() && b.fixed()) {
    const std::optional<Rational> ra = x.rational(a.rest);
    const std::optional<Rational> rb = x.rational(b.rest);
    if (ra && rb && ra->is_integer() && rb->is_integer()) {
      return fixedForm(number(Rational(apply(ra->numerator(), rb->numerator()))));
    }
    // a natural kept open (2^n − 1, j + 2^(n − 1)): by the runs of both, never their digits
    const std::optional<std::vector<DigitRun>> &ru = digitRuns(a.rest, Integer(2));
    const std::optional<std::vector<DigitRun>> &rv = digitRuns(b.rest, Integer(2));
    if (!ru || !rv) {
      return std::nullopt;
    }
    std::vector<std::pair<Integer, int>> edges; // each run's ends: +1 at low, −1 at high, of either operand
    for (const auto *runs : {&*ru, &*rv}) {
      for (const DigitRun &run : *runs) {
        edges.emplace_back(run.low, 1);
        edges.emplace_back(run.high, -1);
      }
    }
    marble::sort(edges, [](const auto &p, const auto &q) { return p.first < q.first; });
    std::vector<DigitRun> out; // where one operand's bit is set (xor) or both (and)
    int depth = 0;
    std::optional<Integer> open;
    for (std::size_t i = 0; i < edges.size();) {
      const Integer at = edges[i].first;
      for (; i < edges.size() && edges[i].first == at; ++i) {
        depth += edges[i].second;
      }
      const bool set = op == FormulaOp::bit_and ? depth == 2 : depth == 1;
      if (set && !open) {
        open = at;
      } else if (!set && open) {
        out.push_back(DigitRun{.low = *open, .high = at, .digit = Integer(1)});
        open.reset();
      }
    }
    return fixedForm(ofRuns(out));
  }
  const std::optional<Integer> ca = natural(a);
  const std::optional<Integer> cb = natural(b);
  if (!ca || !cb) {
    return std::nullopt;
  }
  // h·2^(k + e) + c with every c below the lowest bit w of the h·2^(k + e): the operation on their bit patterns at w
  // and on the c's apart
  std::optional<Integer> lowest;
  for (const IndexForm *g : {&a, &b}) {
    if (g->high.is_zero()) {
      continue;
    }
    const std::optional<std::int64_t> v = two_adic_order(g->high);
    if (!v.has_value()) {
      return std::nullopt;
    }
    const Integer w = g->shift + Integer(*v);
    lowest = lowest && *lowest < w ? *lowest : w;
  }
  if (!lowest.has_value()) {
    return std::nullopt; // not reached: one of a and b reads k with slope 0, so its high part is not 0
  }
  const auto pattern = [&](const IndexForm &g) -> std::optional<Integer> { // h·2^(e − w), an integer
    if (g.high.is_zero()) {
      return Integer(0);
    }
    const std::optional<std::uint64_t> gap = (g.shift - *lowest).as_natural_at_most(x.open_power_bits());
    if (!gap.has_value()) {
      return std::nullopt; // a pattern longer than a power is written out to
    }
    return times_prime_power(g.high, Integer(2), static_cast<std::int64_t>(*gap)).numerator();
  };
  const std::optional<Integer> pa = pattern(a);
  const std::optional<Integer> pb = pattern(b);
  if (!pa || !pb) {
    return std::nullopt;
  }
  const Integer lows(static_cast<std::int64_t>(std::max(ca->bits(), cb->bits())));
  const XId from = number(Rational(lows - *lowest)); // k + w ≥ the c's bits (≥ 0)
  if (atMost(from, piece_.lo) != true) {
    cut(from);
    return std::nullopt;
  }
  const Integer high = apply(*pa, *pb);
  return IndexForm{.high = Rational(high),
                   .shift = high.is_zero() ? Integer(0) : *lowest,
                   .slope = Integer(0),
                   .rest = number(Rational(apply(*ca, *cb)))};
}

std::optional<BinderForms::IndexForm> BinderForms::parityOf(const WholeForm &value) {
  const ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> c = x.rational(value.rest);
  if (!c || !c->is_integer() || !value.slope.is_zero()) {
    return std::nullopt;
  }
  if (value.fixed()) {
    return fixedForm(number(Rational(denotation::parity(c->numerator()))));
  }
  // the ones of h·2^(k + e) + c, c below h·2^(k + e)'s lowest bit: h's and c's
  const std::optional<std::int64_t> v = two_adic_order(value.high);
  if (!v || value.high.sign() < 0 || value.base != Integer(2) || c->sign() < 0) {
    return std::nullopt;
  }
  const XId from =
      number(Rational(Integer(static_cast<std::int64_t>(c->numerator().bits())) - value.shift - Integer(*v)));
  if (atMost(from, piece_.lo) != true) {
    cut(from);
    return std::nullopt;
  }
  const std::uint64_t ones = popcount(value.high.numerator()) + popcount(c->numerator());
  return fixedForm(number(Rational(static_cast<std::int64_t>(ones % 2))));
}

std::optional<BinderForms::IndexForm> BinderForms::quotient(const WholeForm &value, const WholeForm &modulus,
                                                            bool residue) {
  ExactExprs &x = denoter_.exprs_;
  if (!modulus.fixed()) {
    return std::nullopt;
  }
  const XId m = modulus.rest;
  const Truth zero = x.is_zero(m);
  if (zero == Truth::unknown) {
    return std::nullopt;
  }
  if (zero == Truth::yes) { // a mod 0 = a, a div 0 = 0
    return residue ? IndexForm(value) : fixedForm(number(Rational(0)));
  }
  const auto floorAt = [&](XId v) -> std::optional<Integer> {
    const std::optional<Rational> a = x.rational(v);
    const std::optional<Rational> b = x.rational(m);
    if (a && b && a->is_integer() && b->is_integer()) {
      return denotation::div(a->numerator(), b->numerator());
    }
    return x.floor_of(x.quotient(v, m));
  };
  if (value.high.is_zero()) { // fixed, or s·k + t: floor((s·k + t)/m) at both ends
    // a piece over which s·k + t passes more than kResidueTurns multiples of m names no cut: none, before a floor of
    // an end is asked for (an end may be open: (2^n − 1) div 3)
    if (!value.fixed()) {
      const XId span = x.mul(number(Rational(abs(value.slope))), x.sub(piece_.hi, piece_.lo));
      if (below(x.mul(number(Rational(kResidueTurns + 2)), x.abs(m)), span) == true) {
        return std::nullopt;
      }
    }
    const std::optional<Integer> first = floorAt(at(value, piece_.lo));
    const std::optional<Integer> last =
        value.fixed() ? first : floorAt(at(value, x.sub(piece_.hi, number(Rational(1)))));
    if (!first || !last) {
      return std::nullopt;
    }
    if (*first != *last) {
      cutAtTurns(value, m, *first, *last);
      return std::nullopt;
    }
    if (!residue) {
      return fixedForm(number(Rational(*first)));
    }
    return IndexForm{.high = Rational(0),
                     .shift = Integer(0),
                     .slope = value.slope,
                     .rest = x.sub(value.rest, x.mul(number(Rational(*first)), m))};
  }
  // h·2^(k + e) + c by 2^p: c's residue where h·2^(k + e) is a multiple of 2^p; the quotient a shift right by p
  const std::optional<std::optional<Integer>> p = x.two_power(m);
  if (!p || !*p || !value.slope.is_zero() || value.base != Integer(2)) {
    return std::nullopt;
  }
  if (!residue) {
    return shiftedRight(value, wholeNumber(**p));
  }
  const std::optional<std::int64_t> v = two_adic_order(value.high);
  if (!v.has_value()) {
    return std::nullopt;
  }
  const XId from = number(Rational(**p - value.shift - Integer(*v)));
  if (atMost(from, piece_.lo) != true) {
    cut(from);
    return std::nullopt;
  }
  return fixedForm(x.mod(value.rest, m));
}

std::optional<bool> BinderForms::holdsOnPiece(FormulaOp op, const IndexForm &g) {
  ExactExprs &x = denoter_.exprs_;
  const XId zero = number(Rational(0));
  // op on g's value v: by v's sign
  const auto holds = [&](int sign) {
    return op == FormulaOp::eq   ? sign == 0
           : op == FormulaOp::ne ? sign != 0
           : op == FormulaOp::lt ? sign < 0
           : op == FormulaOp::le ? sign <= 0
           : op == FormulaOp::gt ? sign > 0
                                 : sign >= 0;
  };
  const auto signOf = [&](XId v) -> std::optional<int> {
    if (const std::optional<Rational> r = x.rational(v)) {
      return r->sign();
    }
    if (x.is_zero(v) == Truth::yes) {
      return 0;
    }
    if (x.less(v, zero) == Truth::yes) {
      return -1;
    }
    if (x.less(zero, v) == Truth::yes) {
      return 1;
    }
    return std::nullopt;
  };
  if (g.fixed()) {
    const std::optional<int> s = signOf(g.rest);
    return s ? std::optional(holds(*s)) : std::nullopt;
  }
  if (g.high.is_zero()) { // s·k + t, monotone: as at both ends where they agree
    const XId last = x.sub(piece_.hi, number(Rational(1)));
    const std::optional<int> first = signOf(at(g, piece_.lo));
    const std::optional<int> final = signOf(at(g, last));
    if (!first || !final) {
      return std::nullopt;
    }
    const bool one = below(piece_.lo, last) == false; // a single point
    const bool equality = op == FormulaOp::eq || op == FormulaOp::ne;
    if (one || (!equality && holds(*first) == holds(*final)) || (equality && *first == *final && *first != 0)) {
      return holds(*first); // for = and ≠: one strict sign throughout, never 0
    }
    cutAtRoot(g);
    return std::nullopt;
  }
  // h·b^(k + e) + s·k + t with s of h's sign or 0 is strictly monotone in k: as at both ends where they agree, its
  // rest free of k kept open (2^L − 1 − 3·2^k on [0, L − 1) is positive at both ends, so at every k)
  if (g.slope.is_zero() || g.slope.sign() == g.high.sign()) {
    const XId last = x.sub(piece_.hi, number(Rational(1)));
    const std::optional<int> first = signOf(at(g, piece_.lo));
    const std::optional<int> final = signOf(at(g, last));
    const bool equality = op == FormulaOp::eq || op == FormulaOp::ne;
    if (first && final &&
        (below(piece_.lo, last) == false || (!equality && holds(*first) == holds(*final)) ||
         (equality && *first == *final && *first != 0))) {
      return holds(*first);
    }
  }
  // h·b^(k + e) + s·k + t has h's sign at every k ≥ L where, with U = L + e, |h|·b^U ≥ |s| and |h|·b^U > |s|·L + |t|
  // (|h|·b^(k + e)·(b − 1) ≥ |h|·b^(k + e) ≥ |s| after L): a U searched from a bound by the bits of t, s and e, never
  // a power of a value's size
  const std::optional<Rational> t = x.rational(g.rest);
  if (!t.has_value()) {
    return std::nullopt;
  }
  const Rational h = abs(g.high);
  const Rational s = abs(Rational(g.slope));
  const Rational c = abs(*t);
  const auto dominates = [&](std::int64_t U) {
    const std::expected<Rational, Error> power =
        pow(Rational(g.base), static_cast<std::uint64_t>(U), x.context().budget());
    if (!power.has_value()) {
      return false;
    }
    const Rational scaled = h * *power;
    const Rational L = std::max(Rational(Integer(U) - g.shift), Rational(0));
    return s <= scaled && s * L + c < scaled;
  };
  const std::int64_t widest = static_cast<std::int64_t>(
      std::max<std::uint64_t>(c.numerator_bits(), s.numerator_bits() + abs(g.shift).bits() + 2));
  std::int64_t U = std::max<std::int64_t>(0, widest + static_cast<std::int64_t>(h.denominator_bits()) -
                                                 static_cast<std::int64_t>(h.numerator_bits()));
  for (int tries = 0; tries < 256 && !dominates(U); ++tries) {
    ++U;
  }
  if (!dominates(U)) {
    return std::nullopt;
  }
  const Integer least = std::max(Integer(U) - g.shift, Integer(0));
  if (atMost(number(Rational(least)), piece_.lo) != true) {
    cut(number(Rational(least)));
    return std::nullopt;
  }
  return holds(g.high.sign());
}

BinderForms::Step<std::optional<BinderForms::Waves>> BinderForms::comparisonStep(FormulaOp op, ExprId a, ExprId b) {
  ExactExprs &x = denoter_.exprs_;
  const Formulas &formulas = x.formulas();
  if (sort(formulas, a) == Sort::scalar || sort(formulas, b) == Sort::scalar) {
    co_return std::nullopt; // of numbers reading k: no rule
  }
  const Formula &left = node(formulas, a);
  const Formula &right = node(formulas, b);
  if (left.op == FormulaOp::tuple || right.op == FormulaOp::tuple) { // componentwise: = is all of theirs
    if (left.op != right.op || left.args.size() != right.args.size() || (op != FormulaOp::eq && op != FormulaOp::ne)) {
      co_return std::nullopt;
    }
    const std::vector<ExprId> ls = left.args;
    const std::vector<ExprId> rs = right.args;
    // componentwise only where each written operand is one coordinate: a variable of several axes among them moves
    // the coordinates that follow it (($i, 1, k) against (1, 0, $i), i of two axes, compares 0 with k, not 1 with 0)
    if (!std::ranges::all_of(ls, [&](ExprId side) { return oneCoordinate(side); }) ||
        !std::ranges::all_of(rs, [&](ExprId side) { return oneCoordinate(side); })) {
      co_return std::nullopt;
    }
    std::vector<std::optional<Waves>> parts;
    for (std::size_t i = 0; i < ls.size(); ++i) {
      std::optional<Waves> part;
      MARBLE_CO_ASSIGN_OR_RETURN(part,
                                 (co_await visit(&BinderForms::comparisonStep, this, FormulaOp::eq, ls[i], rs[i])));
      parts.push_back(std::move(part));
    }
    std::optional<Waves> all = fixedWaves(number(Rational(1)));
    for (const auto &part : parts) {
      if (part && isZero(*part)) {
        all = fixedWaves(number(Rational(0)));
        break;
      }
      if (!part || !all) {
        all = std::nullopt;
        continue;
      }
      MARBLE_CO_ASSIGN_OR_RETURN(all, multiplied(*all, *part));
    }
    if (!all.has_value()) {
      co_return std::nullopt;
    }
    co_return op == FormulaOp::eq ? *all : added(fixedWaves(number(Rational(1))), scaled(*all, number(Rational(-1))));
  }
  // a side whose value is a tuple (a variable of several axes) has no index form
  if (!oneCoordinate(a) || !oneCoordinate(b)) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(fa, (co_await indexForm(a)));
  MARBLE_CO_TRY(fb, (co_await indexForm(b)));
  if (!fa || !fb) {
    co_return std::nullopt;
  }
  const std::vector<std::pair<int, IndexForm>> terms{{1, *fa}, {-1, *fb}};
  const std::optional<High> high = summed_highs(terms, x.open_power_bits(), x.context().budget());
  if (!high.has_value()) {
    co_return std::nullopt;
  }
  const IndexForm g{.high = high->high,
                    .shift = high->shift,
                    .slope = fa->slope - fb->slope,
                    .rest = x.sub(fa->rest, fb->rest),
                    .base = high->base};
  const std::optional<bool> holds = holdsOnPiece(op, g);
  if (!holds.has_value()) {
    co_return std::nullopt;
  }
  co_return fixedWaves(number(Rational(*holds ? 1 : 0)));
}

bool BinderForms::oneCoordinate(ExprId side) {
  const Formula &g = node(denoter_.exprs_.formulas(), side);
  if (g.op == FormulaOp::tuple) {
    return false;
  }
  if (g.op != FormulaOp::variable || g.bound == 1 || !g.path.empty()) {
    return true;
  }
  if (g.bound != 0) {
    return g.bound - 1 <= frame_.bound.size() && frame_.bound[frame_.bound.size() - (g.bound - 1)].size() == 1;
  }
  const auto found = frame_.variables->find(g.name);
  return found != frame_.variables->end() && found->second.size() == 1;
}

BinderForms::Step<std::optional<BinderForms::Waves>> BinderForms::geometricStep(ExprId e) {
  ExactExprs &x = denoter_.exprs_;
  const Formula &f = node(x.formulas(), e);
  const FormulaOp op = f.op;
  const std::vector<ExprId> args = f.args;
  MARBLE_CO_TRY(base, (co_await indexForm(args[0])));
  MARBLE_CO_TRY(count, (co_await indexForm(args[1])));
  if (!base || !count || !base->fixed() || count->slope.is_zero() || !count->high.is_zero()) {
    co_return std::nullopt;
  }
  // an index count must be at least 0 on the piece (below 0 a shift goes the other way, a power has the index's
  // conventions): at both ends, the count being monotone
  const XId first = at(*count, piece_.lo);
  const XId last = at(*count, x.sub(piece_.hi, number(Rational(1))));
  const XId zero = number(Rational(0));
  if (atMost(zero, first) != true || atMost(zero, last) != true) {
    cutAtRoot(*count);
    co_return std::nullopt;
  }
  // c << (s·k + a) = (c·2^a)·(2^s)^k; b^(s·k + a) = b^a·(b^s)^k, b ≠ 0
  const XId two = number(Rational(2));
  const XId slope = number(Rational(count->slope));
  if (op == FormulaOp::shl) {
    if (!whole(*base).has_value() || !whole(*count).has_value()) {
      co_return std::nullopt; // a shift floors a value or a count that is not whole
    }
    co_return Waves{Wave{.ratio = denoter_.power(two, slope),
                         .coefficients = {x.mul(base->rest, denoter_.power(two, count->rest))}}};
  }
  if (x.is_zero(base->rest) != Truth::no) {
    co_return std::nullopt;
  }
  co_return Waves{
      Wave{.ratio = denoter_.power(base->rest, slope), .coefficients = {denoter_.power(base->rest, count->rest)}}};
}

BinderForms::Step<std::optional<BinderForms::Waves>> BinderForms::waveRuleStep(ExprId e) {
  ExactExprs &x = denoter_.exprs_;
  const Formula &f = node(x.formulas(), e);
  const FormulaOp op = f.op;
  const std::vector<ExprId> args = f.args;
  const bool index = sort(x.formulas(), e) == Sort::index;
  if (op == FormulaOp::add || op == FormulaOp::sub || op == FormulaOp::neg || op == FormulaOp::mul) {
    // a polynomial in k, of an index or a value
    std::vector<std::optional<Waves>> parts; // every operand read, so that one reading names every cut
    for (const ExprId a : args) {
      std::optional<Waves> part;
      MARBLE_CO_ASSIGN_OR_RETURN(part, (co_await waves(a)));
      parts.push_back(std::move(part));
    }
    if (op == FormulaOp::mul && std::ranges::any_of(parts, [&](const auto &p) { return p && isZero(*p); })) {
      co_return Waves{}; // 0·v = 0, any v
    }
    std::vector<Waves> proved; // the operands' forms, where every one is proved
    proved.reserve(parts.size());
    for (std::optional<Waves> &part : parts) {
      if (!part.has_value()) {
        co_return std::nullopt;
      }
      proved.push_back(*std::move(part));
    }
    if (op == FormulaOp::neg) {
      co_return scaled(proved[0], number(Rational(-1)));
    }
    if (op == FormulaOp::sub) {
      co_return added(proved[0], scaled(proved[1], number(Rational(-1))));
    }
    Waves out = op == FormulaOp::mul ? fixedWaves(number(Rational(1))) : Waves{};
    for (const Waves &part : proved) {
      if (op == FormulaOp::add) {
        out = added(out, part);
        continue;
      }
      std::optional<Waves> product;
      MARBLE_CO_ASSIGN_OR_RETURN(product, multiplied(out, part));
      if (!product.has_value()) {
        co_return std::nullopt;
      }
      out = *std::move(product);
    }
    co_return out;
  }
  if (op == FormulaOp::conditional) {
    MARBLE_CO_TRY(condition, (co_await waves(args[0])));
    const std::optional<XId> holds = condition ? fixedOf(*condition) : std::nullopt;
    const std::optional<Rational> r = holds ? x.rational(*holds) : std::nullopt;
    if (!r.has_value()) {
      co_return std::nullopt; // its branches read once the condition is proved on a piece
    }
    co_return (co_await waves(args[r->is_zero() ? 2 : 1]));
  }
  if (index) {
    if (op == FormulaOp::shl || op == FormulaOp::pow) {
      std::optional<Waves> wave;
      MARBLE_CO_ASSIGN_OR_RETURN(wave, (co_await visit(&BinderForms::geometricStep, this, e)));
      if (wave.has_value()) {
        co_return wave;
      }
    }
    if (op == FormulaOp::pow) { // k^2
      MARBLE_CO_TRY(base, (co_await waves(args[0])));
      MARBLE_CO_TRY(exponent, (co_await indexForm(args[1])));
      const std::optional<Rational> m = exponent && exponent->fixed() ? x.rational(exponent->rest) : std::nullopt;
      if (base && m) {
        std::optional<Waves> out;
        MARBLE_CO_ASSIGN_OR_RETURN(out, raised(*base, *m));
        if (out.has_value()) {
          co_return out;
        }
      }
    }
    MARBLE_CO_TRY(form, (co_await indexForm(e)));
    if (!form.has_value()) {
      co_return std::nullopt;
    }
    co_return indexWaves(*form);
  }
  if (is_comparison(op)) {
    co_return (co_await visit(&BinderForms::comparisonStep, this, op, args[0], args[1]));
  }
  if (op == FormulaOp::logical_not || op == FormulaOp::logical_and || op == FormulaOp::logical_or) {
    std::vector<std::optional<Rational>> holds; // each bracket's 0 or 1, where it is fixed on the piece
    for (const ExprId a : args) {
      MARBLE_CO_TRY(part, (co_await waves(a)));
      const std::optional<XId> v = part ? fixedOf(*part) : std::nullopt;
      holds.push_back(v ? x.rational(*v) : std::nullopt);
    }
    const auto one = [&](bool b) { return fixedWaves(number(Rational(b ? 1 : 0))); };
    const auto is = [&](std::size_t i, bool b) { return holds[i] && holds[i]->is_zero() != b; };
    if (op == FormulaOp::logical_not) {
      const std::optional<Rational> &operand = holds[0];
      co_return operand ? std::optional(one(operand->is_zero())) : std::nullopt;
    }
    const bool conjunction = op == FormulaOp::logical_and;
    if (is(0, !conjunction) || is(1, !conjunction)) {
      co_return one(!conjunction); // a false operand of and, a true one of or, decides it
    }
    if (holds[0] && holds[1]) {
      co_return one(conjunction);
    }
    co_return std::nullopt;
  }
  if (op == FormulaOp::quotient) { // by a value free of k proved nonzero
    MARBLE_CO_TRY(top, (co_await waves(args[0])));
    MARBLE_CO_TRY(bottom, (co_await waves(args[1])));
    const std::optional<XId> d = bottom ? fixedOf(*bottom) : std::nullopt;
    if (!top || !d || x.is_zero(*d) != Truth::no) {
      co_return std::nullopt;
    }
    co_return scaled(*top, x.quotient(number(Rational(1)), *d));
  }
  if (op == FormulaOp::pow) {
    MARBLE_CO_TRY(base, (co_await waves(args[0])));
    const bool integerExponent = sort(x.formulas(), args[1]) == Sort::index;
    std::optional<std::pair<XId, XId>> linear; // the exponent's s·k + t: t and s
    std::optional<XId> fixedExponent;
    if (integerExponent) {
      MARBLE_CO_TRY(exponent, (co_await indexForm(args[1])));
      if (exponent && exponent->high.is_zero()) {
        if (exponent->slope.is_zero()) {
          fixedExponent = exponent->rest;
        } else {
          linear = std::pair(exponent->rest, number(Rational(exponent->slope)));
        }
      }
    } else {
      MARBLE_CO_TRY(exponent, (co_await waves(args[1])));
      const std::optional<XId> v = exponent ? fixedOf(*exponent) : std::nullopt;
      if (v.has_value()) {
        fixedExponent = v;
      } else if (exponent && exponent->size() == 1 && x.rational(exponent->front().ratio) == Rational(1) &&
                 exponent->front().coefficients.size() == 2) {
        linear = std::pair(exponent->front().coefficients[0], exponent->front().coefficients[1]);
      }
    }
    const std::optional<XId> b = base ? fixedOf(*base) : std::nullopt;
    if (b && linear && x.is_zero(*b) == Truth::no) { // b^(s·k + t) = b^t·(b^s)^k, b ≠ 0
      co_return Waves{
          Wave{.ratio = denoter_.power(*b, linear->second), .coefficients = {denoter_.power(*b, linear->first)}}};
    }
    if (b && fixedExponent) {
      co_return fixedWaves(denoter_.power(*b, *fixedExponent));
    }
    const std::optional<Rational> m = fixedExponent ? x.rational(*fixedExponent) : std::nullopt;
    if (base && m) {
      co_return raised(*base, *m);
    }
    co_return std::nullopt;
  }
  co_return std::nullopt; // exp, log, a lookup, a phase reading k: no rule
}

} // namespace marble::math
