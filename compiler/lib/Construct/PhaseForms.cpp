// A phase's exponent read as a signed product of shifted copies of one index (factoredPhaseExponent).

#include "Construct/PhaseForms.h"
#include "Construct/Registers.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Views.h"

#include <algorithm>

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;
using math::Rational;

mlir::FailureOr<std::optional<FactoredPhaseExponent>> factoredPhaseExponent(MatchContext &cx, ExprId exponent,
                                                                            const math::Axis &axis) {
  using Answer = std::optional<FactoredPhaseExponent>;
  if (!axis.path.empty()) {
    return Answer{};
  }
  auto &formulas = cx.queries.formulas();
  auto &ctx = cx.queries.context();
  auto &exact = cx.exact;

  struct SignedPart {
    ExprId value;
    bool negative;
  };
  llvm::SmallVector<SignedPart> pending{{.value = exponent}};
  llvm::SmallVector<SignedPart> closed;
  std::optional<SignedPart> product;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    const auto &node = math::node(formulas, part.value);
    if (node.op == FormulaOp::add || node.op == FormulaOp::sub || node.op == FormulaOp::neg) {
      for (const auto [position, operand] : llvm::enumerate(node.args)) {
        const bool negate = node.op == FormulaOp::neg || (node.op == FormulaOp::sub && position == 1);
        pending.push_back({.value = operand, .negative = part.negative != negate});
      }
    } else if (!math::reads_free(formulas, part.value)) {
      closed.push_back(part);
    } else if (!product && node.op == FormulaOp::mul && node.args.size() >= 2) {
      product = part;
    } else {
      return Answer{};
    }
  }
  if (!product) {
    return Answer{};
  }

  const math::Formula &body = math::node(formulas, product->value);
  if (!ctx.spend_ops(math::SaturatingCount(body.args.size() + closed.size()) * math::kStepOps,
                     "reading a phase polynomial's factors")) {
    return mlir::failure();
  }
  MARBLE_CHECK(variable, cx.queries.answered(ctx.var(axis.name)));
  FactoredPhaseExponent result{.negative = product->negative};
  const auto zero = exact.number(Rational(0));

  for (const ExprId factor : body.args) {
    if (!math::check_for_compilation_stop(ctx)) {
      return mlir::failure();
    }
    const auto &written = math::node(formulas, factor);
    if (written.op == FormulaOp::integer && math::abs(written.number.numerator()) == math::Integer(1)) {
      result.negative = result.negative != (written.number.sign() < 0);
      continue;
    }
    if (written.op != FormulaOp::add && written.op != FormulaOp::sub &&
        !math::is_free_variable(formulas, factor, axis.name)) {
      return Answer{};
    }
    MARBLE_CHECK(p, cx.queries.answered(math::canonical(ctx, formulas, factor)));
    MARBLE_CHECK(affine, cx.queries.answered(linear(ctx, *p, *variable)));
    if (!*affine || ctx.constant_value((**affine).a) != Rational(1) ||
        !std::ranges::all_of(ctx.terms((**affine).b), [&](const math::Term &term) {
          return term.coefficient.is_integer() && term.coefficient.sign() > 0 &&
                 std::ranges::all_of(ctx.factors(term.monomial), [&](const math::Factor &power) {
                   return ctx.data(power.symbol).kind == math::SymbolKind::param;
                 });
        })) {
      return Answer{};
    }
    const auto offset = exact.size((**affine).b);
    result.zeroOffsets += offset == zero;
    result.offsets.push_back(offset);
  }

  if (result.offsets.size() < 2) {
    return Answer{};
  }
  llvm::SmallVector<math::XId> constants;
  const auto origin = exact.mul(result.offsets);
  constants.push_back(result.negative ? exact.neg(origin) : origin);
  for (const auto &part : closed) {
    if (!math::check_for_compilation_stop(ctx)) {
      return mlir::failure();
    }
    const auto value = exact.scalar(part.value);
    constants.push_back(part.negative ? exact.neg(value) : value);
  }
  result.atZero = exact.add(constants);
  return Answer(std::move(result));
}

} // namespace marble::construct
