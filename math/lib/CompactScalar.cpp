#include "marble/math/CompactScalar.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "FormulaPowers.h"
#include "ProductFactors.h"
#include "marble/math/Interval.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::math {

std::expected<std::optional<ExprId>, Error> compact_literal_product(const Context &ctx, Formulas &formulas,
                                                                    ExprId expression) {
  const FormulaOp op = node(formulas, expression).op;
  if (op != FormulaOp::mul && op != FormulaOp::quotient && op != FormulaOp::pow && op != FormulaOp::neg) {
    return std::nullopt;
  }
  const Budget &budget = ctx.budget();
  const auto integer = [&](const Integer &value) {
    return formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(value)}, budget);
  };
  MARBLE_TRY(minusOne, integer(Integer(-1)));
  MARBLE_TRY(factors, detail::signed_written_factors(ctx, formulas, expression, minusOne));
  struct Base {
    Integer magnitude;
    Integer exponent;
  };
  struct Hash {
    std::size_t operator()(const Integer &value) const { return value.hash(); }
  };
  ankerl::unordered_dense::map<Integer, std::size_t, Hash> positions;
  std::vector<Base> bases;
  const auto add = [&](const Integer &part, const Integer &exponent) {
    if (part == Integer(1)) {
      return;
    }
    const auto [where, inserted] = positions.try_emplace(part, bases.size());
    if (inserted) {
      bases.push_back({.magnitude = part, .exponent = exponent});
    } else {
      bases[where->second].exponent += exponent;
    }
  };
  bool negative = false;
  bool zero = false;
  for (const auto &factor : factors) {
    const Formula *literal = &node(formulas, factor.base);
    bool negated = false;
    while (literal->op == FormulaOp::neg) {
      MARBLE_RETURN_IF_ERROR(ctx.spend_ops(SaturatingCount(1), "reading a literal power's sign"));
      negated = !negated;
      literal = &node(formulas, literal->args.front());
    }
    if (literal->op != FormulaOp::integer && literal->op != FormulaOp::rational) {
      return std::nullopt;
    }
    zero = zero || literal->number.is_zero();
    const Integer exponent = (factor.up - factor.down) * factor.count;
    negative ^= ((literal->number.sign() < 0) != negated) && !exponent.is_zero() && trailing_zeros(abs(exponent)) == 0;
    add(abs(literal->number.numerator()), exponent);
    add(literal->number.denominator(), -exponent);
  }
  if (zero) {
    const auto literalSort = sort(formulas, expression) == Sort::index ? FormulaOp::integer : FormulaOp::rational;
    return formula(formulas, Formula{.op = literalSort, .number = Rational(0)}, budget);
  }
  if (!std::ranges::any_of(bases, [](const Base &base) { return abs(base.exponent) > Integer(1); })) {
    return std::nullopt;
  }
  std::vector<ExprId> numerator, denominator;
  if (negative) {
    MARBLE_ASSIGN_OR_RETURN(numerator.emplace_back(), integer(Integer(-1)));
  }
  for (const Base &base : bases) {
    if (base.exponent.is_zero()) {
      continue;
    }
    ExprId value;
    MARBLE_ASSIGN_OR_RETURN(value, integer(base.magnitude));
    const Integer magnitude = abs(base.exponent);
    if (magnitude > Integer(1)) {
      MARBLE_TRY(power, integer(magnitude));
      MARBLE_ASSIGN_OR_RETURN(value, formula(formulas, Formula{.op = FormulaOp::pow, .args = {value, power}}, budget));
    }
    (base.exponent.sign() > 0 ? numerator : denominator).push_back(value);
  }
  const auto product = [&](std::vector<ExprId> values) -> std::expected<ExprId, Error> {
    if (values.empty()) {
      return integer(Integer(1));
    }
    if (values.size() == 1) {
      return values.front();
    }
    return formula(formulas, Formula{.op = FormulaOp::mul, .args = std::move(values)}, budget);
  };
  MARBLE_TRY(top, product(std::move(numerator)));
  if (!denominator.empty()) {
    MARBLE_TRY(bottom, product(std::move(denominator)));
    return formula(formulas, Formula{.op = FormulaOp::quotient, .args = {top, bottom}}, budget);
  }
  if (sort(formulas, expression) == Sort::scalar) {
    MARBLE_TRY(one, formula(formulas, Formula{.op = FormulaOp::rational, .number = Rational(1)}, budget));
    return formula(formulas, Formula{.op = FormulaOp::mul, .args = {top, one}}, budget);
  }
  return top;
}

XId factored_scalar(ExactExprs &exact, ExprId expression) {
  Formulas &formulas = exact.formulas();
  if (reads_free(formulas, expression) || free_bound(formulas, expression) != 0) {
    return exact.scalar(expression);
  }
  using Read = TraversalFrame<ExprId, XId>;
  llvm::DenseMap<std::uint32_t, XId> read;
  return Read::run(expression, [&](ExprId id) -> Read {
    if (const auto known = read.find(id.value()); known != read.end()) {
      co_return known->second;
    }
    const auto &written = node(formulas, id);
    XId value;
    if (written.op == FormulaOp::mul) {
      llvm::SmallVector<XId> factors;
      factors.reserve(written.args.size());
      for (const ExprId factor : written.args) {
        factors.push_back(co_await factor);
      }
      value = exact.mul_open(factors);
      const auto &product = exact.node(value);
      if (product.op == XOp::mul && product.args.size() == 2 && integer_polynomial(formulas, id)) {
        const auto multiplier = exact.rational(product.args.front());
        const auto &polynomial = exact.node(product.args.back());
        if (multiplier && polynomial.op == XOp::size) {
          // A numeric multiple of a single polynomial only rescales its terms. Keep its canonical
          // polynomial so decisions on its sign see the same coefficients as with the ordinary reader.
          if (const auto scaled = exact.context().scale(PolyId(polynomial.leaf), *multiplier)) {
            value = exact.size(*scaled);
          }
        }
      }
    } else if (written.op == FormulaOp::neg) {
      value = exact.neg(co_await written.args.front());
    } else if (written.op == FormulaOp::quotient) {
      const XId top = co_await written.args[0];
      const XId bottom = co_await written.args[1];
      const auto &divisor = exact.node(bottom);
      value = XId{};
      if (divisor.op == XOp::pow) {
        const auto base = exact.rational(divisor.args[0]);
        if (base && base->sign() > 0) {
          const auto inverse = *Rational::fraction(base->denominator(), base->numerator());
          value = exact.mul_open(top, exact.pow_open(exact.number(inverse), divisor.args[1]));
        }
      }
      if (value == XId{}) {
        value = exact.quotient(top, bottom);
      }
    } else if (written.op == FormulaOp::pow) {
      const auto &power = node(formulas, written.args[1]);
      if (power.op == FormulaOp::integer && power.number.sign() > 0) {
        const XId base = co_await written.args[0];
        value = exact.pow_open(base, exact.number(power.number));
      } else {
        value = exact.scalar(id);
      }
    } else {
      value = exact.scalar(id);
    }
    co_return read.try_emplace(id.value(), value).first->second;
  });
}

} // namespace marble::math
