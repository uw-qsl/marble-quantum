// The definitions of the defined formula forms (Formula.h's unfold()): each unfolds one level into simpler forms, such
// as a - b into a + (-1) b, so that unfolding repeatedly ends in primitives.

#include <format>

#include "FormulaArena.h"

namespace marble::math {

std::expected<ExprId, Error> unfold(Formulas &formulas, ExprId e) {
  const Formula &f = node(formulas, e); // the arena is a deque: interning moves nothing
  if (!is_defined(f.op)) {
    return e; // a primitive is its own definition
  }
  const auto make = [&](FormulaOp op, std::vector<ExprId> args) {
    return formula(formulas, Formula{.op = op, .args = std::move(args)});
  };
  const auto literal = [&](const Rational &n) { return formula(formulas, Formula{.number = n}); };
  MARBLE_TRY(minus_one, literal(Rational(-1)));
  const auto negated = [&](ExprId x) { return make(FormulaOp::mul, {minus_one, x}); };
  const auto complement = [&](ExprId bracket) -> std::expected<ExprId, Error> { // 1 - [b]
    MARBLE_TRY(one, literal(Rational(1)));
    MARBLE_TRY(minus, negated(bracket));
    return make(FormulaOp::add, {one, minus});
  };
  const std::vector<ExprId> &a = f.args;
  switch (f.op) { // the defined forms; each primitive returned above
  case FormulaOp::neg:
    return negated(a[0]);
  case FormulaOp::sub: {
    MARBLE_TRY(minus, negated(a[1]));
    return make(FormulaOp::add, {a[0], minus});
  }
  case FormulaOp::mod: {
    MARBLE_TRY(quotient, make(FormulaOp::div, {a[0], a[1]}));
    MARBLE_TRY(times, make(FormulaOp::mul, {minus_one, a[1], quotient}));
    return make(FormulaOp::add, {a[0], times});
  }
  case FormulaOp::bit_xor: { // x + y - 2 (x and y), on integers: a number operand is floored, as x div 1, when built
    MARBLE_TRY(both, make(FormulaOp::bit_and, {a[0], a[1]}));
    MARBLE_TRY(minus_two, literal(Rational(-2)));
    MARBLE_TRY(twice, make(FormulaOp::mul, {minus_two, both}));
    return make(FormulaOp::add, {a[0], a[1], twice});
  }
  case FormulaOp::le:
    return make(FormulaOp::lt, {a[1], a[0]}).and_then(complement);
  case FormulaOp::ne:
    return make(FormulaOp::eq, {a[0], a[1]}).and_then(complement);
  case FormulaOp::gt:
    return make(FormulaOp::lt, {a[1], a[0]});
  case FormulaOp::ge:
    return make(FormulaOp::lt, {a[0], a[1]}).and_then(complement);
  case FormulaOp::logical_not:
    return complement(a[0]);
  case FormulaOp::logical_and:
    return make(FormulaOp::mul, {a[0], a[1]});
  case FormulaOp::logical_or: {
    MARBLE_TRY(both, make(FormulaOp::mul, {minus_one, a[0], a[1]}));
    return make(FormulaOp::add, {a[0], a[1], both});
  }
  case FormulaOp::rational: {
    MARBLE_TRY(numerator, literal(Rational(f.number.numerator())));
    MARBLE_TRY(denominator, literal(Rational(f.number.denominator())));
    return make(FormulaOp::quotient, {numerator, denominator});
  }
  case FormulaOp::im:
    return make(FormulaOp::sqrt, {minus_one});
  case FormulaOp::pi: {
    MARBLE_TRY(i, make(FormulaOp::im, {}));
    MARBLE_TRY(logarithm, make(FormulaOp::log, {minus_one}));
    return make(FormulaOp::mul, {minus_one, i, logarithm});
  }
  case FormulaOp::phase: {
    MARBLE_TRY(two, literal(Rational(2)));
    MARBLE_TRY(p, make(FormulaOp::pi, {}));
    MARBLE_TRY(i, make(FormulaOp::im, {}));
    MARBLE_TRY(angle, make(FormulaOp::mul, {two, p, i, a[0]}));
    MARBLE_TRY(turn, make(FormulaOp::quotient, {angle, a[1]}));
    return make(FormulaOp::exp, {turn});
  }
  case FormulaOp::conditional: {
    MARBLE_TRY(then, make(FormulaOp::mul, {a[0], a[1]}));
    MARBLE_TRY(otherwise, complement(a[0]));
    MARBLE_TRY(other, make(FormulaOp::mul, {otherwise, a[2]}));
    return make(FormulaOp::add, {then, other});
  }
  // The primitives, returned above: listed from the table, so that -Wswitch-enum sees every enumerator.
#define MARBLE_CASE_primitive(op) case FormulaOp::op:
#define MARBLE_CASE_defined(op)
#define MARBLE_FORMULA_OP(op, syntax, spelling, level, low, high, operands, result, form, opaque) MARBLE_CASE_##form(op)
#include "marble/math/FormulaOps.def"
#undef MARBLE_CASE_primitive
#undef MARBLE_CASE_defined
  break;
  }
  return internal_error(std::format("unfold: {} has no definition", name(f.op)));
}

} // namespace marble::math
