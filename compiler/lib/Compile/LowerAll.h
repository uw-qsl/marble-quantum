#pragma once

// The pipeline's last step: lower each headline to a circuit at every target size, check the circuit's counts against
// its lemma, run the passes, and record its layout and whether its angles can be written. Headlines are chosen among
// the results whose circuit can be written at a size: where lowering refuses the headline's own result
// there, the next result on its ladder is written, and the entry names each result refused and why. A size where no
// result can be written gets no circuit, only the headline's refusal in its report entry; the other sizes are
// unaffected.

#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include "Normalize/Queries.h"
#include "Select/CostModel.h"
#include "Select/Realization.h"
#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/compiler/Report.h"
#include "marble/math/ExactExpr.h"

namespace marble::circuit {
class PreparedAngles;
}

namespace marble::compile {

// The gates a circuit may write (Budget::circuit_gates; a budget past 2^63 is no limit).
math::Integer gatesAllowed(const math::Budget &budget);

// Which headline ladder chooses again where lowering refuses a lowering's result at a size: the least α's, the least
// α·cost's, both where one result heads both, or none for a frontier result written as a test oracle.
enum class Ladder : std::uint8_t { none, leastAlpha, leastCost, both };

// A headline to lower: its realization and values, its report entries marked `mark`, and its ladder.
struct Lowering {
  const select::Realization *headline;
  const select::Values *values;
  std::string_view mark;
  Ladder ladder = Ladder::none;
};

// A result a ladder chose, with its values.
struct OnLadder {
  const select::Realization *result;
  const select::Values *values;
};
// The next result on a headline's ladder at a size where lowering refused `refused` there (Selector::nextOnLadder):
// `cost` the least α·cost's ladder, else the least α's; none where every result is refused.
using NextOnLadder = llvm::function_ref<mlir::FailureOr<std::optional<OnLadder>>(
    llvm::ArrayRef<const select::Realization *> refused, bool cost)>;

// Lowers each headline at each target size into `module`: one report entry per size, marked by the headline's mark,
// its circuit in `circuits` and its α in `alphas`, headlines in order and each one's sizes in target order (two entries
// at a size where one result headed both ladders, lowering refused it, and the ladders chose different results). A
// result gets no circuit when the gates its lemma predicts pass the lowering budget (Budget::circuit_gates), the
// compilation runs out of work, or the file cannot write one of its angles; the next result on the headline's ladder is
// then tried (`next`), and the entry says which were refused and why, with a warning (an error under --strict). Each
// written circuit's angle decisions go in `angles` and the site its files' writing charges in `circuitSites`, beside
// it. Sizes are lowered fewest predicted gates first.
mlir::LogicalResult lowerAll(mlir::ModuleOp module, normalize::Queries &queries, math::ExactExprs &exact,
                             const std::vector<math::Names> &names, std::span<const Lowering> lowerings,
                             NextOnLadder next, const select::CostModel &model, bool strict, compiler::Report &report,
                             std::vector<circuit::CircuitOp> &circuits, std::vector<math::XId> &alphas,
                             std::vector<math::WorkSite> &circuitSites, std::vector<circuit::PreparedAngles> &angles,
                             std::vector<const select::Realization *> &writtenResults, bool &failed);

} // namespace marble::compile
