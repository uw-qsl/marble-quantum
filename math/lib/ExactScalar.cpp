// The scalar half of the exact denotation (ExactEval.h): closed exact expressions, which carry the conventions
// s / 0 = 0, log 0 = 0 and the negative powers of 0 themselves (ExactExpr.h); brackets as 0 and 1.

#include <algorithm>
#include <format>

#include "ExactEvalRequests.h"
#include "FormulaArena.h"
#include "Metered.h"
#include "marble/math/ExactEval.h"

namespace marble::math {

Denoter::Step<XId> Denoter::bracketStep(const Formula &f, Frame &frame) {
  const FormulaOp op = f.op;
  const auto value = [&](bool holds) { return exprs_.number(Rational(holds ? 1 : 0)); };
  const bool numbers =
      std::ranges::any_of(f.args, [&](ExprId a) { return sort(exprs_.formulas(), a) == Sort::scalar; });
  if (numbers && op != FormulaOp::logical_not && op != FormulaOp::logical_and && op != FormulaOp::logical_or) {
    // of numbers, decided exactly
    MARBLE_CO_TRY(holds, (co_await visit(&Denoter::comparedStep, this, op, f.args[0], f.args[1], frame)));
    co_return value(holds);
  }
  // Of the index values (openIndex): digits compared as integers, a value kept open by its form, decided exactly
  // (OpenIntegers), so that [i == (j + 2^n − 1) mod 2^n] at n = 2^20 writes no number of 2^20 bits.
  OpenIntegers counts(exprs_);
  if (op == FormulaOp::eq || op == FormulaOp::ne) { // tuples componentwise
    MARBLE_CO_TRY(a, (co_await openIndex(f.args[0], frame)));
    MARBLE_CO_TRY(b, (co_await openIndex(f.args[1], frame)));
    // a component proved different settles it, whatever another leaves open; where none is and one is not decided
    // from the forms, the tuples are compared by their digits, as numbers are (refused past the bits of a number)
    bool equal = a.size() == b.size();
    bool decided = true;
    for (std::size_t k = 0; equal && k < a.size(); ++k) {
      const Truth same = counts.equal(a[k], b[k]);
      equal = same != Truth::no;
      decided = decided && same != Truth::unknown;
    }
    if (equal && !decided) {
      MARBLE_CO_TRY(left, (co_await index(f.args[0], frame)));
      MARBLE_CO_TRY(right, (co_await index(f.args[1], frame)));
      equal = left == right;
    }
    co_return value(equal == (op == FormulaOp::eq));
  }
  if (op == FormulaOp::lt || op == FormulaOp::le || op == FormulaOp::gt || op == FormulaOp::ge) {
    MARBLE_CO_TRY(a, (co_await openInteger(f.args[0], frame)));
    MARBLE_CO_TRY(b, (co_await openInteger(f.args[1], frame)));
    const bool swapped = op == FormulaOp::gt || op == FormulaOp::le; // a > b is b < a, a <= b is not b < a
    const Truth below = swapped ? counts.less(b, a) : counts.less(a, b);
    bool holds = below == Truth::yes;
    if (below == Truth::unknown) { // not decided from the forms: by the digits, as numbers are ordered
      MARBLE_CO_TRY(left, (co_await integer(f.args[0], frame)));
      MARBLE_CO_TRY(right, (co_await integer(f.args[1], frame)));
      holds = swapped ? right < left : left < right;
    }
    co_return value(op == FormulaOp::lt || op == FormulaOp::gt ? holds : !holds);
  }
  std::vector<bool> holds; // the connectives, on brackets, whose values are the numbers 0 and 1
  for (const ExprId a : f.args) {
    MARBLE_CO_TRY(v, (co_await scalar(a, frame)));
    const std::optional<Rational> r = exprs_.rational(v);
    if (!r.has_value()) {
      co_return internal_error("a bracket whose value is not a number");
    }
    holds.push_back(!r->is_zero());
  }
  if (op == FormulaOp::logical_not) {
    co_return value(!holds[0]);
  }
  co_return value(op == FormulaOp::logical_and ? holds[0] && holds[1] : holds[0] || holds[1]);
}

Denoter::Step<XId> Denoter::indexPhaseStep(ExprId e, ExprId m, Frame &frame) {
  const auto turning = [&](const Rational &turns) { // exp(2πi·turns), a root of unity
    return turns.is_zero() ? exprs_.number(Rational(1))
                           : exprs_.exp(exprs_.mul(
                                 std::vector<XId>{exprs_.number(Rational(2) * turns), exprs_.pi(), exprs_.imag()}));
  };
  MARBLE_CO_TRY(modulus, (co_await indexAsValue(m, frame))); // a power past the bits budget stays open
  if (const std::optional<Rational> number = exprs_.rational(modulus)) {
    if (number->is_zero()) {
      co_return exprs_.number(Rational(1));
    }
    MARBLE_CO_TRY(left, (co_await visit(&Denoter::residueStep, this, e, number->numerator(), frame)));
    MARBLE_CO_TRY(turns, Rational::fraction(left, number->numerator()));
    co_return turning(turns);
  }
  // m = 2^k: e = 2^s·u with u odd turns by (u mod 2^(k − s)) / 2^(k − s), whole turns where s ≥ k
  if (const std::optional<std::optional<Integer>> power = exprs_.two_power(modulus); power && *power) {
    MARBLE_CO_TRY(numerator, (co_await indexAsValue(e, frame)));
    if (exprs_.is_zero(numerator) == Truth::yes) {
      co_return exprs_.number(Rational(1));
    }
    if (const std::optional<ExactExprs::TwoAdic> head = exprs_.two_adic(numerator, 1)) {
      const Integer bits = **power - head->valuation;
      if (bits.sign() <= 0) {
        co_return exprs_.number(Rational(1));
      }
      if (const std::optional<std::uint64_t> width = bits.as_natural_at_most(exprs_.context().budget().number_bits)) {
        if (const std::optional<ExactExprs::TwoAdic> read = exprs_.two_adic(numerator, *width)) {
          MARBLE_CO_TRY(turns, Rational::fraction(read->unit, power2(*width)));
          co_return turning(turns);
        }
      } else if (exprs_.less(exprs_.number(Rational(-1)), numerator) == Truth::yes &&
                 exprs_.less(numerator, modulus) == Truth::yes) {
        // turns of more bits than the budget, already below one whole turn: e/m kept open
        const XId angle =
            exprs_.mul(std::vector<XId>{exprs_.number(Rational(2)), exprs_.pi(), exprs_.imag(), numerator});
        co_return exprs_.exp(exprs_.quotient(angle, modulus));
      }
    }
  }
  MARBLE_CO_TRY(numerator,
                (co_await integer(e, frame))); // past these readings: by the values, refused past the bits budget
  MARBLE_CO_TRY(denominator, (co_await integer(m, frame)));
  if (denominator.is_zero()) {
    co_return exprs_.number(Rational(1));
  }
  MARBLE_CO_TRY(turns, Rational::fraction(numerator, denominator));
  co_return turning(turns);
}

Denoter::Step<std::optional<Denoter::PowerParts>> Denoter::powerPartsStep(ExprId e, Frame &frame) {
  const Formula &f = node(exprs_.formulas(), e);
  if (f.op != FormulaOp::pow) {
    co_return std::nullopt;
  }
  const bool index = sort(exprs_.formulas(), e) == Sort::index;
  if (index || sort(exprs_.formulas(), f.args[1]) == Sort::index) {
    MARBLE_CO_TRY(exponent, (co_await integer(f.args[1], frame)));
    if (index && exponent.sign() < 0) {
      co_return std::nullopt;
    }
    std::expected<XId, Error> base =
        index ? co_await indexAsValue(f.args[0], frame) : co_await scalar(f.args[0], frame);
    MARBLE_CO_TRY(baseValue, std::move(base));
    co_return PowerParts{.base = baseValue, .exponent = exprs_.number(Rational(exponent))};
  }
  MARBLE_CO_TRY(base, (co_await scalar(f.args[0], frame)));
  MARBLE_CO_TRY(exponent, (co_await scalar(f.args[1], frame)));
  co_return PowerParts{.base = base, .exponent = exponent};
}

std::optional<std::expected<XId, Error>> Denoter::leafScalar(ExprId e, const Frame &frame) {
  if (sort(exprs_.formulas(), e) == Sort::index) { // an Index used as a Value
    std::optional<std::expected<OpenIndex, Error>> leaf = leafIndex(e, frame);
    if (!leaf.has_value()) {
      return std::nullopt;
    }
    std::expected<OpenInteger, Error> one = oneInteger(*std::move(leaf));
    if (!one.has_value()) {
      return std::unexpected(std::move(one).error());
    }
    return OpenIntegers(exprs_).expression(*one);
  }
  const Formula &f = node(exprs_.formulas(), e);
  const FormulaOp op = f.op;
  if (op == FormulaOp::rational || op == FormulaOp::integer) {
    return exprs_.number(f.number);
  }
  if (op == FormulaOp::im) {
    return exprs_.imag();
  }
  if (op == FormulaOp::pi) {
    return exprs_.pi();
  }
  if (op == FormulaOp::constant) {
    const auto found = names_.consts.find(f.name);
    if (found == names_.consts.end()) {
      return fail(ErrorCode::misuse, std::format("the const {} has no value at the point", f.name));
    }
    return found->second;
  }
  return std::nullopt;
}

Denoter::Step<XId> Denoter::scalarStep(ExprId e, Frame &frame) {
  const ValuesRead values(digitsAsked_);           // a value is read as it is, whatever reader of digits waits above
  if (sort(exprs_.formulas(), e) == Sort::index) { // an Index used as a Value
    co_return (co_await indexAsValue(e, frame));
  }
  if (std::optional<std::expected<XId, Error>> leaf = leafScalar(e, frame)) {
    co_return *std::move(leaf); // a number, i, π, a const
  }
  const Formula &f = node(exprs_.formulas(), e);
  const FormulaOp op = f.op;
  if (is_bracket(op)) {
    co_return (co_await visit(&Denoter::bracketStep, this, f, frame));
  }
  if (op == FormulaOp::add || op == FormulaOp::mul) {
    std::vector<XId> items;
    for (const ExprId a : f.args) {
      MARBLE_CO_TRY(value, (co_await scalar(a, frame)));
      items.push_back(value);
    }
    co_return op == FormulaOp::add ? exprs_.add(items) : exprs_.mul(items);
  }
  if (op == FormulaOp::sum || op == FormulaOp::prod) {
    // its closed form where it has one (ExactBinders.cpp)
    MARBLE_CO_TRY(closed, (co_await visit(&Denoter::closedBinderStep, this, e, frame)));
    if (closed.has_value()) {
      co_return *closed;
    }
    std::vector<XId> items;
    MARBLE_CO_TRY(extents, (co_await visit(&Denoter::pointsStep, this, f, frame)));
    if (extents.has_value()) {
      detail::Meter &meter = detail::meter_of(exprs_.context());
      IndexValue at(extents->size(), Integer(0));
      do {
        MARBLE_CO_RETURN_IF_ERROR(meter.spend(1, "an exact binder's point"));
        frame.bound.push_back(at);
        std::expected<XId, Error> read = co_await scalar(f.args[0], frame);
        frame.bound.pop_back();
        MARBLE_CO_TRY(value, std::move(read));
        items.push_back(value);
      } while (nextPoint(at, *extents));
    }
    co_return op == FormulaOp::sum ? exprs_.add(items) : exprs_.mul(items);
  }
  if (op == FormulaOp::pow) { // a number power: an integer exponent's, else the principal one
    MARBLE_CO_TRY(parts, (co_await visit(&Denoter::powerPartsStep, this, e, frame)));
    if (!parts.has_value()) {
      co_return internal_error("a number power with no base and exponent"); // only an index's power has none
    }
    co_return power(parts->base, parts->exponent);
  }
  if (op == FormulaOp::log) { // of a power, t·log b where the form allows it, before the power is a number
    MARBLE_CO_TRY(parts, (co_await visit(&Denoter::powerPartsStep, this, f.args[0], frame)));
    if (parts.has_value()) {
      const std::optional<XId> scaled = exprs_.log_power(parts->base, parts->exponent);
      co_return scaled.has_value() ? *scaled : exprs_.log(power(parts->base, parts->exponent));
    }
  }
  if (op == FormulaOp::mod) { // of numbers: a - m (a div m)
    co_return (co_await visit(&Denoter::remainderStep, this, f.args[0], f.args[1], frame));
  }
  if (op == FormulaOp::phase) { // exp(2·π·i·e/m), 1 when m = 0
    if (sort(exprs_.formulas(), f.args[0]) == Sort::index && sort(exprs_.formulas(), f.args[1]) == Sort::index) {
      co_return (co_await visit(&Denoter::indexPhaseStep, this, f.args[0], f.args[1], frame));
    }
    MARBLE_CO_TRY(numerator, (co_await scalar(f.args[0], frame)));
    MARBLE_CO_TRY(modulus, (co_await scalar(f.args[1], frame)));
    const Truth zero = exprs_.is_zero(modulus);
    if (zero == Truth::unknown) {
      co_return refuse_undecided("math.undecided-number",
                                 std::format("whether phase's modulus {} is 0 is not decided", exprs_.text(modulus)));
    }
    if (zero == Truth::yes) {
      co_return exprs_.number(Rational(1));
    }
    const XId angle = exprs_.mul(std::vector<XId>{exprs_.number(Rational(2)), exprs_.pi(), exprs_.imag(), numerator});
    co_return exprs_.exp(exprs_.quotient(angle, modulus));
  }
  if (op == FormulaOp::conditional) {
    MARBLE_CO_TRY(condition, (co_await scalar(f.args[0], frame)));
    const std::optional<Rational> holds = exprs_.rational(condition);
    if (!holds.has_value()) {
      co_return internal_error("a condition whose value is not a number");
    }
    co_return (co_await scalar(f.args[holds->is_zero() ? 2 : 1], frame));
  }
  if (op == FormulaOp::lookup) { // an index table's entry at numbers: 0 at a number that is no integer
    MARBLE_CO_TRY(at, (co_await visit(&Denoter::subscriptsStep, this, std::span<const ExprId>(f.args), frame)));
    if (!at.has_value()) {
      co_return exprs_.number(Rational(0));
    }
    MARBLE_CO_TRY(slot, entry(f.name, *at));
    if (slot == nullptr) {
      co_return exprs_.number(Rational(0));
    }
    const ReadEntry read{.slot = slot, .scalar = false};
    if (std::optional<Error> cycle = readsItself(read)) {
      co_return std::unexpected(*std::move(cycle));
    }
    const EntryRead reading(*this, read);
    Frame tableFrame{.variables = frame.variables, .bound = {}};
    MARBLE_CO_TRY(value, (co_await index(*slot, tableFrame)));
    co_return exprs_.number(Rational(value.front()));
  }
  if (op == FormulaOp::scalar_lookup) {
    MARBLE_CO_TRY(at, (co_await visit(&Denoter::subscriptsStep, this, std::span<const ExprId>(f.args), frame)));
    if (!at.has_value()) {
      co_return exprs_.number(Rational(0)); // at a number that is no integer
    }
    MARBLE_CO_TRY(slot, entry(f.name, *at));
    if (slot == nullptr) {
      co_return exprs_.number(Rational(0));
    }
    const ReadEntry read{.slot = slot, .scalar = true};
    if (std::optional<Error> cycle = readsItself(read)) {
      co_return std::unexpected(*std::move(cycle));
    }
    const EntryRead reading(*this, read);
    Frame tableFrame{.variables = frame.variables, .bound = {}}; // an entry is a literal
    co_return (co_await scalar(*slot, tableFrame));
  }
  if (f.args.empty()) {
    co_return fail(ErrorCode::misuse, std::format("{} is not a scalar formula", name(op)));
  }
  MARBLE_CO_TRY(a, (co_await scalar(f.args[0], frame)));
  if (op == FormulaOp::neg) {
    co_return exprs_.neg(a);
  }
  if (op == FormulaOp::exp) {
    co_return exprs_.exp(a);
  }
  if (op == FormulaOp::log) {
    co_return exprs_.log(a);
  }
  if (op == FormulaOp::sqrt) {
    co_return exprs_.sqrt(a);
  }
  if (op == FormulaOp::conj) {
    co_return exprs_.conj(a);
  }
  if (f.args.size() == 2 && (op == FormulaOp::sub || op == FormulaOp::quotient)) {
    MARBLE_CO_TRY(b, (co_await scalar(f.args[1], frame)));
    co_return op == FormulaOp::sub ? exprs_.sub(a, b) : exprs_.quotient(a, b);
  }
  co_return fail(ErrorCode::misuse, std::format("{} is not a scalar formula", name(op)));
}

} // namespace marble::math
