// A map's steps inverted (MapSteps.h): the mirror's B = A⁻¹ read off A's steps, and the steps of a closed constant.

#include <ranges>

#include "Construct/MapSteps.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;

mlir::FailureOr<std::optional<std::vector<Step>>> inverseOf(MatchContext &cx, const std::vector<Step> &steps,
                                                            ExprId variable) {
  const auto make = [&](FormulaOp op, std::vector<ExprId> args) {
    return cx.build.formula(math::Formula{.op = op, .args = std::move(args)});
  };
  // what a register step adds: its function's value (T[z]), which the result's range is read from, not the register's
  const auto added = [](const Operand &r) { return r.read.value_or(r.term); };
  std::vector<Step> out;
  ExprId at = variable;
  for (const auto &step : std::views::reverse(steps)) {
    Step inverse{.kind = step.kind, .k = step.k, .modulus = step.modulus, .operand = at, .result = at};
    std::optional<ExprId> result;
    switch (step.kind) {
    case StepKind::exclusive: // its own inverse, ⊕k or ⊕R
      inverse.reg = step.reg;
      result = make(FormulaOp::bit_xor, {at, step.reg ? added(*step.reg) : step.k});
      break;
    case StepKind::add:
      if (step.reg) { // y + R undone by y − R, and back
        inverse.reg = step.reg;
        inverse.reg->negative = !step.reg->negative;
        result = make(inverse.reg->negative ? FormulaOp::sub : FormulaOp::add, {at, added(*step.reg)});
        break;
      }
      inverse.kind = StepKind::subtract;
      result = make(FormulaOp::sub, {at, step.k});
      break;
    case StepKind::subtract:
      inverse.kind = StepKind::add;
      result = make(FormulaOp::add, {at, step.k});
      break;
    case StepKind::reflect:
      result = make(FormulaOp::sub, {step.k, at});
      break;
    case StepKind::modular: { // +k mod M undone by +(−k) mod M (lowering adds −k mod M, in [0, M))
      const auto &modulus = step.modulus;
      if (!modulus) {
        return mlir::failure();
      }
      if (step.reg) { // (y + R) mod M undone by (y − R) mod M
        inverse.reg = step.reg;
        inverse.reg->negative = !step.reg->negative;
        std::optional<ExprId> sum =
            make(inverse.reg->negative ? FormulaOp::sub : FormulaOp::add, {at, added(*step.reg)});
        if (!sum) {
          return mlir::failure();
        }
        result = make(FormulaOp::mod, {*sum, *modulus});
        break;
      }
      std::optional<ExprId> minusOne = cx.build.integer(-1); // +k mod M undone by + (−k) mod M, any integer k
      std::optional<ExprId> k =
          minusOne ? cx.build.product({*minusOne, step.k}) : mlir::FailureOr<ExprId>(mlir::failure());
      if (!k) {
        return mlir::failure();
      }
      std::optional<ExprId> sum = make(FormulaOp::add, {at, *k});
      if (!sum) {
        return mlir::failure();
      }
      inverse.k = *k;
      result = make(FormulaOp::mod, {*sum, *modulus});
      break;
    }
    case StepKind::shift:
    case StepKind::multiply: // y·u's inverse y·u⁻¹ mod 2^m has no formula in m
      return std::optional<std::vector<Step>>();
    }
    if (!result) {
      return mlir::failure();
    }
    inverse.result = *result;
    out.push_back(inverse);
    at = *result;
  }
  return std::optional(out);
}

mlir::FailureOr<std::vector<Step>> constantSteps(MatchContext &cx, ExprId k) {
  std::optional<ExprId> zero = cx.build.integer(0);
  if (!zero) {
    return mlir::failure();
  }
  return std::vector{Step{.kind = StepKind::exclusive, .k = k, .modulus = {}, .operand = *zero, .result = k}};
}

} // namespace marble::construct
