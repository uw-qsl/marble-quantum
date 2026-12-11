#pragma once

// The reader that recognizes a map's invertible steps in a formula. MapSteps.cpp walks the steps; MapOperands.cpp
// sorts a node's arguments into the operand, closed constants, and the register a step may add.

#include <optional>
#include <vector>

#include "Construct/MapSteps.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

// One node's arguments, sorted by what they read: the operand reads the track's variable and the track continues
// through it, the closed ones read no variable, and the register reads only other components or a family index.
struct Split {
  math::ExprId operand;
  std::vector<math::ExprId> closed;
  std::optional<Operand> reg;
};

class StepReader {
public:
  StepReader(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, math::Axis track)
      : cx_(cx), comp_(comp), env_(env), formulas_(cx.queries.formulas()), track_(std::move(track)) {}

  // The steps from `variable` to e, appended to `out`; false where e is no sequence of such steps.
  mlir::FailureOr<bool> steps(math::ExprId e, math::ExprId variable, std::vector<Step> &out);

private:
  mlir::FailureOr<std::vector<Step>> withConstants(const math::Formula &f, math::ExprId e, const Split &split);
  mlir::FailureOr<std::vector<Step>> withRegister(const math::Formula &f, math::ExprId e, const Split &split);
  mlir::FailureOr<std::vector<Step>> product(llvm::ArrayRef<math::ExprId> factors, math::ExprId operand,
                                             math::ExprId e);
  // steps' and modular's steps on the shared frames: operands nested at any depth.
  Traversal<mlir::FailureOr<bool>> stepsStep(math::ExprId e, math::ExprId variable, std::vector<Step> &out);
  Traversal<mlir::FailureOr<bool>> modularStep(math::ExprId e, math::ExprId inner, math::ExprId modulus,
                                               math::ExprId variable, std::vector<Step> &out);
  mlir::FailureOr<std::optional<math::ExprId>> exponentOf2(llvm::ArrayRef<math::ExprId> factors);
  // Defined in MapOperands.cpp.
  mlir::FailureOr<std::optional<Operand>> operandOf(math::ExprId term);
  mlir::FailureOr<std::optional<Split>> open(llvm::ArrayRef<math::ExprId> args);

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  math::Formulas &formulas_;
  math::Axis track_; // the track's variable
};

} // namespace marble::construct
