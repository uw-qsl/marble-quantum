// The digits of a natural free of a binder's variable k, read by its runs (ExactBinders.h): the certificate's columns
// are structured (all ones 2^L − 1, a single bit, 0), and a digit of such a value at a position k + a is constant on
// each run of its digits, so a body reading it is cut at the runs' ends, a piece for each run, never at its length.
//
// A run's digit is proved, not sampled: the runs are the value's exact base-b expansion, made from its form by carries
// and borrows (a term c·b^e adds c at position e, a carry passes a gap as 0s, a borrow as (b − 1)s), and a position
// that stays inside one run, or one gap between runs, on the whole piece reads that run's digit (or 0) at every k of
// it.

#include <algorithm>
#include <vector>

#include "ExactBinders.h"
#include "FormulaArena.h"
#include "marble/math/Denotation.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

// The exponent of b that B^E is, B and b integers at least 2: E·p where B = b^p, E/q where b = B^q (q dividing E), or
// through powers of 2 for both; nullopt for another pair.
std::optional<Integer> exponent_in(const Integer &B, const Integer &E, const Integer &b) {
  if (B == b) {
    return E;
  }
  const auto log = [](Integer x, const Integer &by) -> std::optional<Integer> { // p with x = by^p, p ≥ 1
    Integer p(0);
    while (Integer(1) < x && denotation::mod(x, by).is_zero()) {
      x = denotation::div(x, by);
      p += Integer(1);
    }
    return x == Integer(1) && p.sign() > 0 ? std::optional(p) : std::nullopt;
  };
  if (const std::optional<Integer> p = log(B, b)) {
    return E * *p;
  }
  if (const std::optional<Integer> q = log(b, B); q && denotation::mod(E, *q).is_zero()) {
    return denotation::div(E, *q);
  }
  if (popcount(B) == 1 && popcount(b) == 1) {
    const Integer p(static_cast<std::int64_t>(trailing_zeros(B)));
    const Integer q(static_cast<std::int64_t>(trailing_zeros(b)));
    if (denotation::mod(E * p, q).is_zero()) {
      return denotation::div(E * p, q);
    }
  }
  return std::nullopt;
}

} // namespace

const std::optional<std::vector<BinderForms::DigitRun>> &BinderForms::digitRuns(XId c, const Integer &base) {
  const std::pair<std::uint32_t, Integer> key{c.value, base};
  if (const auto found = digits_.find(key); found != digits_.end()) {
    return found->second;
  }
  ExactExprs &x = denoter_.exprs_;
  // c as Σ coefficient·base^exponent, by its terms
  std::vector<std::pair<Integer, Integer>> terms; // exponent, coefficient
  const auto term = [&](XId t) {
    const ExactExprs::Node &n = x.node(t);
    std::optional<Rational> coefficient(Rational(1));
    XId power = t;
    if (n.op == XOp::mul && n.args.size() == 2) {
      coefficient = x.rational(n.args[0]);
      power = n.args[1];
    }
    if (const std::optional<Rational> r = x.rational(power)) { // a number: at position 0
      if (!coefficient || !(*coefficient * *r).is_integer()) {
        return false;
      }
      terms.emplace_back(Integer(0), (*coefficient * *r).numerator());
      return true;
    }
    const ExactExprs::Node &p = x.node(power);
    const std::optional<Rational> b = p.op == XOp::pow ? x.rational(p.args[0]) : std::nullopt;
    const std::optional<Rational> e = p.op == XOp::pow ? x.rational(p.args[1]) : std::nullopt;
    if (!coefficient || !coefficient->is_integer() || !b || !b->is_integer() || b->numerator() < Integer(2) || !e ||
        !e->is_integer() || e->sign() < 0) {
      return false;
    }
    const std::optional<Integer> at = exponent_in(b->numerator(), e->numerator(), base);
    if (!at.has_value()) {
      return false;
    }
    terms.emplace_back(*at, coefficient->numerator());
    return true;
  };
  bool read = true;
  if (x.node(c).op == XOp::add) {
    const std::vector<XId> args = x.node(c).args;
    for (const XId t : args) {
      read = read && term(t);
    }
  } else {
    read = term(c);
  }
  std::optional<std::vector<DigitRun>> out;
  if (read) {
    marble::sort(terms, [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<DigitRun> runs;
    const auto emit = [&](const Integer &low, const Integer &high, const Integer &digit) {
      if (digit.is_zero() || !(low < high)) {
        return;
      }
      if (!runs.empty() && runs.back().high == low && runs.back().digit == digit) {
        runs.back().high = high;
      } else {
        runs.push_back(DigitRun{.low = low, .high = high, .digit = digit});
      }
    };
    // carries pass a gap a digit at a time until they are 0 or −1, which repeat: 0s, or (b − 1)s for a borrow
    Integer carry(0);
    Integer position(0);
    const auto passUpTo = [&](const std::optional<Integer> &end) {
      while ((!end || position < *end) && !carry.is_zero() && carry != Integer(-1)) {
        emit(position, position + Integer(1), denotation::mod(carry, base));
        carry = denotation::div(carry, base);
        position += Integer(1);
      }
      if (end && position < *end) {
        emit(position, *end, carry.is_zero() ? Integer(0) : base - Integer(1));
        position = *end;
      }
    };
    for (std::size_t i = 0; i < terms.size();) {
      const Integer at = terms[i].first;
      Integer coefficient(0);
      for (; i < terms.size() && terms[i].first == at; ++i) {
        coefficient += terms[i].second;
      }
      passUpTo(at);
      const Integer value = coefficient + carry;
      emit(at, at + Integer(1), denotation::mod(value, base));
      carry = denotation::div(value, base);
      position = at + Integer(1);
    }
    passUpTo(std::nullopt);
    if (carry.is_zero()) { // −1: a borrow past the top, a negative value
      out = std::move(runs);
    }
  }
  return digits_.emplace(key, std::move(out)).first->second;
}

std::optional<Integer> BinderForms::digitOver(const std::vector<DigitRun> &runs, XId first, XId last,
                                              FunctionRef<XId(const Integer &)> cutAt) {
  const std::optional<bool> ordered = atMost(first, last);
  if (!ordered.has_value()) {
    return std::nullopt;
  }
  const XId low = *ordered ? first : last;
  const XId high = *ordered ? last : first;
  // The first run that ends past the lowest position, found by halving (the runs are in order, and one reading may
  // have as many as its number has digits): the position is in it or in the gap before it. A comparison not decided
  // leaves the digit unread.
  std::size_t from = 0;
  std::size_t to = runs.size();
  while (from < to) {
    const std::size_t middle = from + ((to - from) / 2);
    const std::optional<bool> ends = below(low, number(Rational(runs[middle].high)));
    if (!ends.has_value()) {
      return std::nullopt;
    }
    if (*ends) {
      to = middle;
    } else {
      from = middle + 1;
    }
  }
  if (from < runs.size()) {
    const DigitRun &run = runs[from];
    const XId start = number(Rational(run.low));
    const XId end = number(Rational(run.high));
    const std::optional<bool> beforeRun = below(low, start);
    if (!beforeRun.has_value()) {
      return std::nullopt; // not decided on which side of the run's start: neither the gap's 0 nor the run's digit
    }
    if (*beforeRun) { // in the gap before the run
      if (below(high, start) == true) {
        return Integer(0);
      }
      cut(cutAt(run.low));
      return std::nullopt;
    }
    if (below(high, end) == true) { // in the run: at or past its start and before its end, both proved
      return run.digit;
    }
    cut(cutAt(run.high));
    return std::nullopt;
  }
  return Integer(0); // past the last run: 0s
}

BinderForms::Step<std::optional<BinderForms::IndexForm>> BinderForms::digitStep(ExprId x, const Integer &base) {
  ExactExprs &exprs = denoter_.exprs_;
  const Formula &f = node(exprs.formulas(), x);
  if (f.args.size() != 2 || reads(f.args[0], 1) || !reads(f.args[1], 1)) {
    co_return std::nullopt;
  }
  const std::vector<ExprId> args = f.args;
  std::optional<ExprId> position;
  if (f.op == FormulaOp::shr && base == Integer(2)) {
    position = args[1];
  } else if (f.op == FormulaOp::div && node(exprs.formulas(), args[1]).op == FormulaOp::pow) {
    const std::vector<ExprId> power = node(exprs.formulas(), args[1]).args;
    if (!reads(power[0], 1)) {
      MARBLE_CO_TRY(b, (co_await fixedValue(power[0])));
      if (exprs.rational(b) == Rational(base)) {
        position = power[1];
      }
    }
  }
  if (!position.has_value()) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(value, (co_await fixedValue(args[0])));
  MARBLE_CO_TRY(at, (co_await indexForm(*position)));
  if (!at || !at->high.is_zero() || (at->slope != Integer(1) && at->slope != Integer(-1))) {
    co_return std::nullopt;
  }
  if (!whole(*at).has_value()) {
    co_return std::nullopt; // a position k + 1/2 is no digit's: the shift and the division floor it
  }
  const std::optional<std::vector<DigitRun>> &runs = digitRuns(value, base);
  if (!runs.has_value()) {
    co_return std::nullopt;
  }
  const bool up = at->slope == Integer(1);
  const XId first = this->at(*at, piece_.lo);
  const XId last = this->at(*at, exprs.sub(piece_.hi, number(Rational(1))));
  // the position at least 0 on the piece (a shift by less than 0 goes up, a power below 0 has the index's conventions)
  const XId least = up ? first : last;
  if (atMost(number(Rational(0)), least) != true) {
    cut(up ? exprs.neg(at->rest) : exprs.add(at->rest, number(Rational(1))));
    co_return std::nullopt;
  }
  // the k at which the position s·k + a reaches a run's end β: β − a going up, a − β + 1 going down
  const std::optional<Integer> d = digitOver(*runs, first, last, [&](const Integer &end) {
    const XId edge = exprs.sub(number(Rational(end)), at->rest);
    return up ? edge : exprs.add(exprs.neg(edge), number(Rational(1)));
  });
  if (!d.has_value()) {
    co_return std::nullopt;
  }
  co_return fixedForm(number(Rational(*d)));
}

std::optional<BinderForms::IndexForm> BinderForms::withPattern(FormulaOp op, const WholeForm &fixed,
                                                               const WholeForm &pattern) {
  ExactExprs &x = denoter_.exprs_;
  if (!fixed.fixed() || !pattern.slope.is_zero() || pattern.base != Integer(2) || pattern.high.sign() <= 0 ||
      x.rational(pattern.rest) != Rational(0)) {
    return std::nullopt;
  }
  // P·2^(k + w), P odd: w = shift + v₂(high), P high's odd part, a short pattern
  const Integer top = pattern.high.numerator();
  const Integer bottom = pattern.high.denominator();
  if (popcount(bottom) != 1 || top.bits() > x.open_power_bits()) {
    return std::nullopt;
  }
  const std::uint64_t zeros = trailing_zeros(top);
  const Integer w = pattern.shift + Integer(static_cast<std::int64_t>(zeros)) -
                    Integer(static_cast<std::int64_t>(trailing_zeros(bottom)));
  const Integer odd = denotation::div(top, power2(zeros));
  const std::optional<std::vector<DigitRun>> &runs = digitRuns(fixed.rest, Integer(2));
  if (!runs.has_value()) {
    return std::nullopt;
  }
  if (atMost(x.neg(number(Rational(w))), piece_.lo) != true) { // k + w ≥ 0: P·2^(k + w) an integer
    cut(x.neg(number(Rational(w))));
    return std::nullopt;
  }
  Rational high(0);
  const XId last = x.sub(piece_.hi, number(Rational(1)));
  for (std::uint64_t j = 0; j < odd.bits(); ++j) {
    if (!bit(odd, j)) {
      continue;
    }
    const XId offset = number(Rational(w + Integer(static_cast<std::int64_t>(j))));
    const std::optional<Integer> d =
        digitOver(*runs, x.add(piece_.lo, offset), x.add(last, offset),
                  [&](const Integer &end) { return x.sub(number(Rational(end)), offset); });
    if (!d.has_value()) {
      return std::nullopt;
    }
    const Rational place = times_prime_power(Rational(1), Integer(2), static_cast<std::int64_t>(j));
    high += op == FormulaOp::bit_xor ? (d->is_zero() ? place : -place) : (d->is_zero() ? Rational(0) : place);
  }
  const XId rest = op == FormulaOp::bit_xor ? fixed.rest : number(Rational(0));
  if (high.is_zero()) {
    return fixedForm(rest);
  }
  return IndexForm{.high = high, .shift = w, .slope = Integer(0), .rest = rest, .base = Integer(2)};
}

} // namespace marble::math
