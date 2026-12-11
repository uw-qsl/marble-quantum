// --marble-unfold: removes every M† and Mᵀ by pushing it down to the comprehensions, where it only exchanges the
// indices and, for †, conjugates the entry: ⟦s | x, y⟧† = ⟦conj s | y, x⟧ and ⟦s | x, y⟧ᵀ = ⟦s | y, x⟧. A swap passes
// through + and ⊗ term by term, @ in reverse order, Σ and ⊕ into their bodies, and scale ((s · M)† = conj s · M†).
// ⊕ and scale are kept by name, since the normalization rules apply to them directly. add, matmul and kron stay
// flattened: an operand of the same kind used only by its user is merged into it.
//
// The program is rebuilt from what its result reads (Unfolder.h).

#include "marble/Transforms/Passes.h"

#include "Flatten.h"
#include "Unfolder.h"

namespace marble {

#define GEN_PASS_DEF_MARBLEUNFOLD
#include "marble/Transforms/Passes.h.inc"

namespace {

struct UnfoldPass : impl::MarbleUnfoldBase<UnfoldPass> {
  void runOnOperation() final {
    const ProgramOp program = getOperation();
    if (mlir::failed(detail::Unfolder(MarbleDialect::of(&getContext())).unfold(program))) {
      return signalPassFailure();
    }
    detail::FlattenWork work;
    if (mlir::failed(detail::flattenMatrixOperands(program, &work))) {
      return signalPassFailure();
    }
    flattenOperationsVisited += work.operationsVisited;
    flattenOperandsPlaced += work.operandsPlaced;
  }
};

} // namespace
} // namespace marble
