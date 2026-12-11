// Range analysis (Interval.h) on polynomial ends, each rule matching the front end's range analysis. This is the
// driver; the arithmetic rules are RangeRules.cpp's and the bit rules RangeBits.cpp's, variables, sums and lookups
// RangeBinders.cpp's, the written forms IntervalForms.cpp's.

#include <algorithm>
#include <array>
#include <format>

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "FormulaArena.h"
#include "Predicates.h"
#include "marble/math/Faults.h"

namespace marble::math {
namespace detail {

void Ranges::enter(std::vector<PolyId> shape) {
  binders_.push_back(std::move(shape));
  frames_.push_back(next_frame_++);
}

void Ranges::leave() {
  binders_.pop_back();
  frames_.pop_back();
}

// A decision refused by the budget or a broken rule is the meter's refusal, which of() returns (and memoizes nothing
// once the meter is exhausted); another error is the question's own answer, unknown.
Tri Ranges::nonneg(PolyId e) {
  const std::expected<Tri, Error> answer = nonneg_within(ctx_, e, meter_);
  return recorded_on(meter_, answer).value_or(Tri::unknown);
}

std::optional<std::size_t> Ranges::extreme_at(std::span<const PolyId> xs, End end) {
  const auto before = [&](PolyId a, PolyId b) { // a <= b for the least, a >= b for the greatest, decided
    return meter_.spend(1, "a comparison").has_value() &&
           nonneg(end == End::least ? minus(b, a) : minus(a, b)) == Tri::true_;
  };
  if (xs.empty()) {
    return std::nullopt;
  }
  std::size_t best = 0; // one pass to a candidate, one to check it: linear, where pairwise would be quadratic
  for (std::size_t i = 1; i < xs.size(); ++i) {
    if (before(xs[i], xs[best])) {
      best = i;
    }
  }
  if (std::ranges::all_of(xs, [&](PolyId x) { return x == xs[best] || before(xs[best], x); })) {
    return best;
  }
  return std::nullopt;
}

std::expected<std::optional<Interval>, Error> Ranges::of(ExprId e) { return answerOf(range_of(e)); }

Ranges::Step<Ranges::Range> Ranges::computed_range(ExprId e, FormulaUnderBinders key) {
  MARBLE_CO_RETURN_IF_ERROR(meter_.spend(1, "a range"));
  MARBLE_CO_TRY(range, (co_await visit(&Ranges::compute, this, e)));
  if (meter_.exhausted()) { // a comparison the meter cut short left the range unknown: the budget's, so refused
    co_return meter_.work_refusal("a range");
  }
  memo_.emplace(key, range);
  co_return range;
}

// An integral formula's range by its operation's rule; of() turned away the others, and an operation of a number that
// is no integer by its form (a quotient's floor) has no rule.
Ranges::Step<Ranges::Range> Ranges::compute(ExprId e) {
  const Formula &f = node(formulas_, e); // the arena never moves what it holds
  if (is_bracket(f.op)) {
    co_return Interval{.lo = PolyId(0), .hi = ctx_.constant(Rational(1))};
  }
  // a div m reads its numbers by its own rule (quotient)
  if (f.op != FormulaOp::div && std::ranges::any_of(f.args, [&](ExprId a) {
        return sort(formulas_, a) == Sort::scalar && !integral(formulas_, a); // a tuple is a projection's
      })) {
    co_return std::nullopt;
  }
  switch (f.op) {
  case FormulaOp::variable:
    co_return variable(f);
  case FormulaOp::integer:
  case FormulaOp::param: {
    const PolyId value = f.op == FormulaOp::integer ? ctx_.constant(f.number) : ctx_.symbol(param_symbol(ctx_, f.name));
    co_return Interval{.lo = value, .hi = value, .lo_form = e, .hi_form = e};
  }
  case FormulaOp::rational: // an integer one (integral), 1.0
    co_return Interval{.lo = ctx_.constant(f.number), .hi = ctx_.constant(f.number)};
  case FormulaOp::conditional: { // the hull of its branches, where their ends are ordered
    MARBLE_CO_TRY(a, (co_await range_of(f.args[1])));
    MARBLE_CO_TRY(b, (co_await range_of(f.args[2])));
    if (!a.has_value() || !b.has_value()) {
      co_return std::nullopt;
    }
    const std::array lows = {a->lo, b->lo};
    const std::array highs = {a->hi, b->hi};
    const std::optional<std::size_t> low = extreme_at(lows, End::least);
    const std::optional<std::size_t> high = extreme_at(highs, End::greatest);
    if (!low.has_value() || !high.has_value()) {
      co_return std::nullopt;
    }
    co_return Interval{.lo = lows.at(*low), .hi = highs.at(*high)};
  }
  case FormulaOp::add: { // each end one sum, built at once: adding a summand at a time would be quadratic
    std::vector<PolyId> lo;
    std::vector<PolyId> hi;
    Formula lo_form{.op = FormulaOp::add};
    Formula hi_form{.op = FormulaOp::add};
    bool written = forms_kept_;
    for (const ExprId arg : f.args) {
      MARBLE_CO_TRY(r, (co_await range_of(arg)));
      if (!r.has_value()) {
        co_return std::nullopt;
      }
      lo.push_back(r->lo);
      hi.push_back(r->hi);
      const Form l = end_form(*r, false);
      const Form h = end_form(*r, true);
      written = written && l.has_value() && h.has_value();
      if (written) {
        lo_form.args.push_back(*l);
        hi_form.args.push_back(*h);
      }
    }
    MARBLE_CO_TRY(low, sum_within(ctx_, lo, &meter_));
    MARBLE_CO_TRY(high, sum_within(ctx_, hi, &meter_));
    Interval out{.lo = low, .hi = high};
    if (written) {
      if (fault_on(Fault::interval_form_drift)) { // the fault: the low end's form is one more than its polynomial
        if (const Form one = number(1); one.has_value()) {
          lo_form.args.push_back(*one);
        }
      }
      out.lo_form = make(std::move(lo_form));
      out.hi_form = make(std::move(hi_form));
    }
    co_return out;
  }
  case FormulaOp::sub:
  case FormulaOp::neg: { // a - b, and -b as 0 - b
    MARBLE_CO_TRY(b, (co_await range_of(f.args.back())));
    std::optional<Interval> a = Interval{.lo = PolyId(0), .hi = PolyId(0)};
    if (f.op == FormulaOp::sub) {
      MARBLE_CO_ASSIGN_OR_RETURN(a, (co_await range_of(f.args[0])));
    }
    if (!a.has_value() || !b.has_value()) {
      co_return std::nullopt;
    }
    Interval out{.lo = minus(a->lo, b->hi), .hi = minus(a->hi, b->lo)};
    if (f.op == FormulaOp::neg) {
      out.lo_form = join(FormulaOp::neg, {end_form(*b, true)});
      out.hi_form = join(FormulaOp::neg, {end_form(*b, false)});
    } else {
      out.lo_form = join(FormulaOp::sub, {end_form(*a, false), end_form(*b, true)});
      out.hi_form = join(FormulaOp::sub, {end_form(*a, true), end_form(*b, false)});
    }
    co_return out;
  }
  case FormulaOp::mul:
    co_return (co_await visit(&Ranges::product, this, std::span<const ExprId>(f.args)));
  case FormulaOp::pow:
    co_return (co_await visit(&Ranges::power, this, f));
  case FormulaOp::mod:
    co_return (co_await visit(&Ranges::modulo, this, f));
  case FormulaOp::div:
    co_return (co_await visit(&Ranges::quotient, this, f));
  case FormulaOp::parity:
    co_return Interval{.lo = PolyId(0), .hi = ctx_.constant(Rational(1))};
  case FormulaOp::sum:
    co_return (co_await visit(&Ranges::sum, this, f));
  case FormulaOp::bit_and:
    co_return (co_await visit(&Ranges::bitwise_and, this, f));
  case FormulaOp::bit_xor:
    co_return (co_await visit(&Ranges::bitwise_xor, this, f));
  case FormulaOp::shr:
  case FormulaOp::shl:
    co_return (co_await visit(&Ranges::shift, this, f));
  case FormulaOp::lookup:
    co_return (co_await visit(&Ranges::lookup, this, f));
  case FormulaOp::project:
    co_return (co_await range_of(node(formulas_, f.args[0]).args[f.path[0] - 1]));
  case FormulaOp::prod: // an index product has no rule
    co_return std::nullopt;
  case FormulaOp::conj: // of an integer (integral), that integer
    co_return (co_await range_of(f.args[0]));
  case FormulaOp::tuple:
  case FormulaOp::constant:
  case FormulaOp::scalar_lookup:
  case FormulaOp::eq:
  case FormulaOp::lt:
  case FormulaOp::quotient:
  case FormulaOp::exp:
  case FormulaOp::log:
  case FormulaOp::sqrt:
  case FormulaOp::le:
  case FormulaOp::ne:
  case FormulaOp::gt:
  case FormulaOp::ge:
  case FormulaOp::logical_not:
  case FormulaOp::logical_and:
  case FormulaOp::logical_or:
  case FormulaOp::im:
  case FormulaOp::pi:
  case FormulaOp::phase:
    break;
  }
  co_return internal_error(std::format("Ranges: {} is not an index operation", name(f.op)));
}

} // namespace detail

bool integral(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).integral; }

// Both read from e's node, set as it is interned (Formulas.cpp built): O(1).
bool index_up_to_conj(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).index_up_to_conj; }

bool integer_polynomial(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).integer_polynomial; }

std::expected<std::optional<Interval>, Error> interval(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  return detail::metered(ctx, [&]() -> std::expected<std::optional<Interval>, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
    // A range reads the extents of the axes e names alone, as its canonical form does (Canonical.cpp): memoized under
    // the scope, and under the scope narrowed to those axes, where that is another.
    auto &store = ctx.store();
    MARBLE_TRY(scope_id, detail::intern_scope(ctx, sized->scope));
    const std::uint64_t in_scope = detail::pair_key(e.value(), scope_id);
    if (const auto found = store.interval_memo.find(in_scope); found != store.interval_memo.end()) {
      return found->second;
    }
    const std::optional<std::uint32_t> narrowed = detail::narrowed_scope(ctx, formulas, e, sized->scope);
    const std::optional<std::uint64_t> in_narrowed =
        narrowed ? std::optional(detail::pair_key(e.value(), *narrowed)) : std::nullopt;
    if (in_narrowed) {
      if (const auto found = store.narrowed_interval_memo.find(*in_narrowed);
          found != store.narrowed_interval_memo.end()) {
        std::optional<Interval> range = found->second;
        store.interval_memo.memoize(in_scope, range);
        return range;
      }
    }
    detail::Meter &meter = detail::meter_of(ctx);
    detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &meter);
    canonicalizer.ranges().keep_forms();
    MARBLE_TRY(range, canonicalizer.ranges().of(e));
    if (!meter.exhausted()) { // a range some decision gave up on depends on the budget: never memoized
      store.interval_memo.memoize(in_scope, range);
      if (in_narrowed) {
        store.narrowed_interval_memo.memoize(*in_narrowed, range);
      }
    }
    return range;
  });
}

std::expected<std::optional<PolyId>, Error> width(Context &ctx, const Interval &range) {
  return detail::metered(ctx, [&]() -> std::expected<std::optional<PolyId>, Error> {
    detail::Meter &meter = detail::meter_of(ctx);
    MARBLE_TRY(from_zero, detail::proved_nonneg(ctx, range.lo, meter));
    PolyId spread = range.hi;
    if (!from_zero) {
      MARBLE_ASSIGN_OR_RETURN(spread, detail::sub_within(ctx, range.hi, range.lo, &meter));
    }
    MARBLE_TRY(count, detail::add_within(ctx, spread, ctx.constant(Rational(1)), &meter));
    return detail::bits_of(ctx, count, meter);
  });
}

} // namespace marble::math
