#pragma once

// Lowering: a realization at one target size, written as a circuit by structural recursion, a leaf by its
// construction's circuit and each combinator by its own rule, with every size and α evaluated exactly there. It is
// the one step whose time grows with the target size, in proportion to the gates it writes.

#include "llvm/ADT/STLFunctionalExtras.h"

#include "Construct/Construction.h"
#include "Select/Realization.h"

namespace marble::lower {

// The circuit named `name` for `p` at the values `names`, written at the builder's insertion point, then `finish` on it
// (its counts, passes and layout), in at most `steps` of the size's own work. Where a leaf declines the size (its exact
// angles would cost more than the work budget, or a budget's refusal met reading or writing it: LowerContext::declined)
// or the two pass `steps`, there is no circuit and no diagnostic: `declined` says why, and the part written is removed.
mlir::FailureOr<circuit::CircuitOp> lower(mlir::OpBuilder &builder, mlir::Location loc, llvm::StringRef name,
                                          math::ExactExprs &exact, normalize::Queries &queries,
                                          const math::Names &names, const select::Realization &p,
                                          math::MeterAllowance &allowance,
                                          llvm::function_ref<mlir::LogicalResult(circuit::CircuitBuilder &)> finish,
                                          std::optional<std::string> &declined, std::string_view model = "t+r");

// Lower a realization inside an existing circuit, with the caller's controls and data wires in force.
mlir::LogicalResult lowerInto(construct::LowerContext &context, const select::Realization &realization,
                              llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output);

// `names` with the bounds p's leaves find by lowering (XOp::found; Construction::foundBound) at its values, each the
// largest modulus of the values its leaf writes, exactly: before the circuit, so that every angle reading α has it.
// Where a leaf meets a budget's refusal reading its values (LowerContext::declineOrReportFault), there is no bound and
// no diagnostic: `declined` says why, as lower's does.
mlir::FailureOr<math::Names> foundBounds(mlir::MLIRContext *context, math::ExactExprs &exact,
                                         normalize::Queries &queries, const math::Names &names,
                                         const select::Realization &p, std::optional<std::string> &declined,
                                         std::string_view model);

// Why the circuit of `p` is not written at the values `names`, where a leaf's construction refuses that size
// (Construction::refusal): the first such reason; nullopt where lowering can write it.
std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries, const math::Names &names,
                                   const select::Realization &p);
// For each leaf of `p` whose α reads a found bound, why its bound cannot be given at the values `names`
// (Construction::foundRefusal), or nullopt.
std::vector<std::pair<const construct::LeafData *, std::optional<std::string>>>
foundRefusals(math::ExactExprs &exact, normalize::Queries &queries, const math::Names &names,
              const select::Realization &p);
// The leaves of `p` whose α reads a found bound, by their data (a leaf's data is shared by the realizations that hold
// it).
std::vector<const construct::LeafData *> openLeaves(math::ExactExprs &exact, const select::Realization &p);

} // namespace marble::lower
