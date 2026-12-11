// The entry total read by a pair of uniform test vectors.

#include "Certify/UniformSum.h"

#include <utility>

#include "Certify/Decided.h"
#include "Certify/EntryPolys.h"
#include "Certify/Ring.h"
#include "Certify/SharedAnswers.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::certify {

using math::ExprId;
using math::Formula;
using math::FormulaOp;
using math::Rational;
using math::XId;

namespace {

bool isLiteral(const Formula &formula, std::int64_t value) {
  return formula.op == FormulaOp::integer && formula.number == Rational(value);
}

} // namespace

std::optional<std::size_t> UniformSum::axis(ExprId expression) const {
  const auto &formulas = queries_.formulas();
  if (math::is_free_variable(formulas, expression, term_.row)) {
    return 0;
  }
  if (math::is_free_variable(formulas, expression, term_.col)) {
    return diagonal_ ? 0 : 1;
  }
  return std::nullopt;
}

XId UniformSum::copies(std::size_t axis) { return diagonal_ ? x_.number(Rational(1)) : extents_[1 - axis]; }

XId UniformSum::count() { return x_.mul(extents_[0], copies(0)); }

XId UniformSum::chooseTwo(XId n) {
  XId predecessor;
  auto &context = x_.context();
  const auto &extent = x_.node(n);
  if (extent.op == math::XOp::size) {
    const Ring ring(context, failures_);
    if (const auto previous = ring.sub(math::PolyId(extent.leaf), context.constant(Rational(1)))) {
      predecessor = x_.size(*previous);
    }
  }
  if (predecessor == XId{}) {
    predecessor = x_.sub(n, x_.number(Rational(1)));
  }
  return x_.quotient(x_.mul(n, predecessor), x_.number(Rational(2)));
}

XId UniformSum::nonnegative(XId n) { return x_.max(x_.number(Rational(0)), n); }

std::optional<XId> UniformSum::orderMask(const Formula &formula) {
  if (diagonal_) {
    return std::nullopt;
  }
  // The positive part of the difference has the form column − row + shift.
  auto &ctx = x_.context();
  const auto &formulas = queries_.formulas();
  if (math::sort(formulas, formula.args[0]) != math::Sort::index ||
      math::sort(formulas, formula.args[1]) != math::Sort::index) {
    return std::nullopt;
  }
  const bool reverse = formula.op == FormulaOp::gt || formula.op == FormulaOp::ge;
  const auto left = queries_.canonicalIn(term_, env_, formula.args[reverse ? 1 : 0]);
  const auto right = queries_.canonicalIn(term_, env_, formula.args[reverse ? 0 : 1]);
  const auto diff =
      mlir::succeeded(left) && mlir::succeeded(right) ? failures_.keep(ctx.sub(*right, *left)) : std::nullopt;
  if (!diff || ctx.sort(*diff) != math::Sort::index) {
    return std::nullopt;
  }
  const auto form = affine(ctx, failures_, term_, *diff);
  if (!form || form->coefficients.size() != 2 || !form->coefficients.contains({true, 0}) ||
      !form->coefficients.contains({false, 0})) {
    return std::nullopt;
  }
  const auto &row = form->coefficients.at({true, 0});
  const auto &col = form->coefficients.at({false, 0});
  if ((row != Rational(-1) && row != Rational(1)) || col != -row) {
    return std::nullopt;
  }
  const auto [smaller, larger] =
      row.sign() < 0 ? std::pair(extents_[0], extents_[1]) : std::pair(extents_[1], extents_[0]);
  const auto shift = x_.size(form->rest);
  if (!parametersOnly(ctx, form->rest)) {
    return std::nullopt;
  }
  // For each j on the larger side in the comparison, count indices below
  // j + shift and clip the count to the smaller side's extent.
  const auto below = [&](XId end) {
    const auto prefix = [&](XId k) { return chooseTwo(nonnegative(k)); };
    return x_.sub(x_.sub(prefix(x_.add(end, larger)), prefix(end)),
                  x_.sub(prefix(x_.sub(x_.add(end, larger), smaller)), prefix(x_.sub(end, smaller))));
  };
  const XId including = x_.add(shift, x_.number(Rational(1)));
  if (formula.op == FormulaOp::eq || formula.op == FormulaOp::ne) {
    const XId equal = x_.sub(below(including), below(shift));
    return formula.op == FormulaOp::eq ? equal : x_.sub(count(), equal);
  }
  return below(formula.op == FormulaOp::le || formula.op == FormulaOp::ge ? including : shift);
}

std::optional<XId> UniformSum::indexSum(const Formula &formula) {
  const auto coordinate = axis(formula.args[0]);
  const auto &step = math::node(queries_.formulas(), formula.args[1]);
  if (!coordinate || step.op != FormulaOp::integer) {
    return std::nullopt;
  }
  const XId extent = extents_[*coordinate];
  XId modulus = x_.number(step.number);
  if (formula.op == FormulaOp::shr || formula.op == FormulaOp::shl) {
    const bool left = (formula.op == FormulaOp::shl) == (step.number.sign() >= 0);
    modulus = x_.pow_open(x_.number(Rational(2)), x_.number(math::abs(step.number)));
    if (left) {
      return x_.mul(std::array{copies(*coordinate), modulus, chooseTwo(extent)});
    }
  } else if (step.number.sign() <= 0) {
    return std::nullopt;
  }
  // E = qm + r. Complete blocks have either a constant quotient or
  // one copy of each residue. The final block contains r values.
  const XId remainder = x_.mod(extent, modulus);
  const XId whole = x_.quotient(x_.sub(extent, remainder), modulus);
  const XId sum = formula.op == FormulaOp::mod ? x_.add(x_.mul(whole, chooseTwo(modulus)), chooseTwo(remainder))
                                               : x_.add(x_.mul(modulus, chooseTwo(whole)), x_.mul(whole, remainder));
  return x_.mul(copies(*coordinate), sum);
}

XId UniformSum::ones(XId extent, XId halfPeriod) {
  const XId period = x_.add(halfPeriod, halfPeriod);
  const XId tail = x_.mod(extent, period);
  const XId half = x_.quotient(x_.sub(extent, tail), x_.number(Rational(2)));
  return x_.add(half, nonnegative(x_.sub(tail, halfPeriod)));
}

std::optional<XId> UniformSum::bitSum(ExprId expression) {
  const auto &formulas = queries_.formulas();
  const auto &mask = math::node(formulas, expression);
  if (mask.op != FormulaOp::bit_and) {
    return std::nullopt;
  }
  const auto &left = math::node(formulas, mask.args[0]);
  const auto &right = math::node(formulas, mask.args[1]);
  if (!isLiteral(left, 1) && !isLiteral(right, 1)) {
    return std::nullopt;
  }
  ExprId value = mask.args[isLiteral(right, 1) ? 0 : 1];
  XId halfPeriod = x_.number(Rational(1));
  const auto &shift = math::node(formulas, value);
  if (shift.op == FormulaOp::shr) {
    const auto &position = math::node(formulas, shift.args[1]);
    if (position.op != FormulaOp::integer || position.number.sign() < 0) {
      return std::nullopt;
    }
    halfPeriod = x_.pow_open(x_.number(Rational(2)), x_.number(position.number));
    value = shift.args[0];
  }
  if (const auto coordinate = axis(value)) {
    return x_.mul(copies(*coordinate), ones(extents_[*coordinate], halfPeriod));
  }
  const auto &combine = math::node(formulas, value);
  if (combine.op != FormulaOp::bit_and && combine.op != FormulaOp::bit_xor) {
    return std::nullopt;
  }
  const auto first = axis(combine.args[0]);
  const auto second = axis(combine.args[1]);
  if (!first || !second) {
    return std::nullopt;
  }
  const XId a = ones(extents_[*first], halfPeriod);
  if (first == second) {
    return combine.op == FormulaOp::bit_xor ? x_.number(Rational(0)) : x_.mul(copies(*first), a);
  }
  const XId b = ones(extents_[*second], halfPeriod);
  if (combine.op == FormulaOp::bit_and) {
    return x_.mul(a, b);
  }
  return x_.add(x_.mul(a, x_.sub(extents_[*second], b)), x_.mul(x_.sub(extents_[*first], a), b));
}

std::optional<XId> UniformSum::tableSum(const Formula &formula) {
  if (formula.args.size() != 1) {
    return std::nullopt;
  }
  const auto &formulas = queries_.formulas();
  const auto &index = math::node(formulas, formula.args.front());
  if (index.op != FormulaOp::mod) {
    return std::nullopt;
  }
  const auto coordinate = axis(index.args[0]);
  const auto &modulus = math::node(formulas, index.args[1]);
  const auto table = names_.tables.find(formula.name);
  if (!coordinate || modulus.op != FormulaOp::integer || modulus.number.sign() <= 0 || table == names_.tables.end() ||
      table->second.extents.size() != 1) {
    return std::nullopt;
  }
  const auto period = modulus.number.numerator().as_natural_at_most(table->second.entries.size());
  if (!period || !x_.context().spend_ops(math::SaturatingCount(*period) * kLookupOps, "summing a table's entries")) {
    return std::nullopt;
  }
  const XId m = x_.number(modulus.number);
  const XId tail = x_.mod(extents_[*coordinate], m);
  const XId whole = x_.quotient(x_.sub(extents_[*coordinate], tail), m);
  llvm::SmallVector<XId> sums;
  sums.reserve(*period);
  for (std::size_t k = 0; k < *period; ++k) {
    const XId inTail = x_.positive(x_.sub(tail, x_.number(Rational(static_cast<std::int64_t>(k)))));
    sums.push_back(x_.mul(x_.scalar(table->second.entries[k]), x_.add(whole, inTail)));
  }
  return x_.mul(copies(*coordinate), x_.add(sums));
}

UniformSum::Step UniformSum::sumStep(ExprId expression) {
  if (const auto found = sums_.find(expression.value()); found != sums_.end()) {
    co_return found->second;
  }
  const auto keep = [&](std::optional<XId> result) {
    return sums_.try_emplace(expression.value(), result).first->second;
  };
  const auto &formulas = queries_.formulas();
  const Formula formula = math::node(formulas, expression);
  if (!math::reads_free(formulas, expression) && math::free_bound(formulas, expression) == 0) {
    co_return keep(x_.mul(count(), x_.scalar(expression)));
  }
  if (formula.op == FormulaOp::lt || formula.op == FormulaOp::le || formula.op == FormulaOp::gt ||
      formula.op == FormulaOp::ge || formula.op == FormulaOp::eq || formula.op == FormulaOp::ne) {
    co_return keep(orderMask(formula));
  }
  if (formula.op == FormulaOp::shr || formula.op == FormulaOp::shl || formula.op == FormulaOp::mod ||
      formula.op == FormulaOp::div) {
    co_return keep(indexSum(formula));
  }
  if (formula.op == FormulaOp::bit_and) {
    co_return keep(bitSum(expression));
  }
  if (formula.op == FormulaOp::lookup || formula.op == FormulaOp::scalar_lookup) {
    co_return keep(tableSum(formula));
  }
  if (formula.op == FormulaOp::conj) { // the total of the conjugates is the conjugate of the total
    const auto value = co_await formula.args.front();
    co_return keep(value ? std::optional(x_.conj(*value)) : std::nullopt);
  }
  if (formula.op == FormulaOp::add || formula.op == FormulaOp::sub || formula.op == FormulaOp::neg) {
    llvm::SmallVector<XId> sums;
    for (const ExprId term : formula.args) {
      const auto value = co_await term;
      if (!value) {
        co_return keep(std::nullopt);
      }
      sums.push_back(*value);
    }
    co_return keep(formula.op == FormulaOp::add   ? x_.add(sums)
                   : formula.op == FormulaOp::sub ? x_.sub(sums[0], sums[1])
                                                  : x_.neg(sums[0]));
  }
  if (formula.op == FormulaOp::mul) {
    std::optional<ExprId> varying;
    llvm::SmallVector<XId> factors;
    for (const ExprId factor : formula.args) {
      if (math::reads_free(formulas, factor)) {
        if (varying) {
          co_return keep(std::nullopt);
        }
        varying = factor;
      } else {
        factors.push_back(x_.scalar(factor));
      }
    }
    if (varying) {
      const auto total = co_await *varying;
      if (total) {
        factors.push_back(*total);
        co_return keep(x_.mul(factors));
      }
    }
  }
  co_return keep(std::nullopt);
}

std::optional<XId> UniformSum::sum(ExprId expression) {
  const auto total = Step::run(expression, [&](ExprId next) { return sumStep(next); });
  return total && *total != XId{} && !x_.context().meter_refused() ? total : std::nullopt;
}

} // namespace marble::certify
