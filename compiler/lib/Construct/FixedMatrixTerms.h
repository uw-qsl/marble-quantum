#pragma once

#include "Construct/Dense.h"
#include "Construct/ExactTerms.h"
#include "Construct/FixedStateBounds.h"
#include "Construct/Loader.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::construct {
using RationalBlock = std::vector<std::vector<math::Rational>>;

mlir::FailureOr<std::optional<DenseCore>> completeRationalBlock(MatchContext &cx, RationalBlock block, unsigned wr,
                                                                unsigned wc, MatchContext::ClassDominance dominance);

struct TwoLevelCompletion {
  DenseCore core;
  DenseWidths widths;
  friend bool operator==(const TwoLevelCompletion &, const TwoLevelCompletion &) = default;
};

mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const TwoLevelCompletion &value,
                                                                        MatchContext &match);
mlir::LogicalResult writeRegisterCircuit(const TwoLevelCompletion &value, LowerContext &lower,
                                         llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output);
declaration::RegisterCircuitChoice projectedCompletion(const TwoLevelCompletion &value, std::string_view suffix);

} // namespace marble::construct

namespace marble::declaration {

using construct::DenseCore;
using construct::DenseWidths;
using construct::RationalBlock;

// The extents of the rows and of the columns, where every one is a fixed number.
struct FixedEntryExtents {
  llvm::SmallVector<std::vector<math::Integer>, 2> axes;
};
[[nodiscard]] std::optional<FixedEntryExtents> fixed_entry_extents(const EntryRegisters &registers);
// The widths of the rows' and columns' registers and of the register a completion works on, where the block is small
// enough to complete.
[[nodiscard]] std::optional<DenseWidths> completion_widths(const EntryRegisters &registers,
                                                           const FixedEntryExtents &shapes);
// Whether a candidate already found for the same matrix is certain to be cheaper than any completion: one whose
// fixed diagonal or fixed states were read gives a lower bound on the completion's rotations.
[[nodiscard]] std::optional<bool>
found_candidate_is_cheaper(const EntryRegisters &registers, const FixedEntryExtents &shapes, const DenseWidths &widths);
// The entries by register code, zero at padding, where each one is a rational number.
[[nodiscard]] std::optional<RationalBlock> rational_entries(const EntryRegisters &registers,
                                                            const FixedEntryExtents &shapes, const DenseWidths &widths);
// A unitary whose first columns are [B/α; L], as two-level rotations, with α the largest singular value of B or a
// rational bound just above it.
[[nodiscard]] std::optional<DenseCore> orthonormal_completion(const EntryRegisters &registers, RationalBlock values,
                                                              const DenseWidths &widths);
[[nodiscard]] ExactNumber subnormalization_of(const DenseCore &completion);
// The completion as a found value (the core's UnitaryCompletion), written by unitary_completion on a register of
// core.d qubits, the last the added one that the caller postselects; alpha is the completion's normalization.
[[nodiscard]] Matrix completed_matrix(const EntryRegisters &registers, const DenseCore &core);

// A block of fixed rationals read as the unitary completion of its entries, in the nouns a header writes with: the
// completion and its normalization alpha, the register it acts on besides its added qubit (the wider of the rows' and
// the columns' registers) and the fresh qubits wanted where both are narrower than the block needs.
struct FixedBlockCompletion {
  Matrix completion;
  Formula normalization;
  Qubits data;
  Index fresh_data;
};
// None where an extent is not a fixed number, the block is too large to complete, a candidate already found is certain
// to be cheaper, an entry is not rational, or the completion is refused. `rows` and `columns` are the registers.
[[nodiscard]] std::optional<FixedBlockCompletion> fixed_block_completion(const EntryRegisters &registers, Qubits rows,
                                                                         Qubits columns);

} // namespace marble::declaration
