#pragma once

// What selection reads of a sum of blocks for the block families' headers (Construct/BlockSumTerms.h): the block
// terms, the products of factor classes they expand to on the data register's slots, one circuit per factor class (the
// pass's member), the blocks' levels and the Schur test. Nothing is added to the e-graph.

#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "Construct/ChildCircuit.h"
#include "Construct/ClassMatch.h"
#include "Selection.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::select {

// A factor's row slots and column slots (z : W × Unit has 1 and 0).
struct SlotCounts {
  unsigned rows = 0;
  unsigned cols = 0;
};

// Slot transpositions in order, (a, b) swapping the contents of slots a and b.
using Transpositions = std::vector<std::pair<unsigned, unsigned>>;

// The transpositions between the slot layout of a ⊗ of factors F_0 ⊗ … ⊗ F_{n−1} (the last factor lowest, a factor's
// slots in its own order) and the layout with factor `lowest` in the lowest slots and the others above it in their
// order: the columns' (actual → that layout, before the parts) and the rows' (that layout → actual, after them).
struct SlotLayout {
  Transpositions columns;
  Transpositions rows;
};
// nullopt where the rows and the columns do not total one number of slots, or `lowest` has more rows than columns;
// with no `lowest`, the identity.
std::optional<SlotLayout> slotLayout(std::span<const SlotCounts> factors, std::optional<std::size_t> lowest);
// The transpositions that move the content of slot s to slot `target[s]`, for a permutation of 0 … n − 1: n minus its
// number of cycles of them, the fewest possible.
Transpositions transpositions(std::span<const unsigned> target);

// A summand of the sum as products on whole slots: its block, scales and factor circuits.
struct SlotProduct {
  std::size_t term = 0; // its block term
  unsigned row = 0;
  unsigned col = 0;
  std::vector<math::ExprId> scales;
  std::vector<construct::ChildCircuit> factors;
};

struct SumReading {
  Selector &selector;
  saturate::ClassId cls;
  MatrixType type;
  std::vector<BlockTerm> terms;
  int policy = 0;

  // Read by products(): the data register's slot and how many, and each factor circuit's slots.
  ShapeType slot;
  unsigned slots = 0;
  using SlotsOfChildren = llvm::DenseMap<const Realization *, SlotCounts>;
  SlotsOfChildren counts = SlotsOfChildren();
  // The children made into realizations, each once.
  std::vector<std::pair<construct::ChildCircuit, RealizationRef>> made;
  std::optional<unsigned> levelCount;

  // The terms as products on whole slots of the data register: each term's operands, one of them expanded where it is
  // a sum of ⊗'s with the same slots in each place; an empty optional where a factor is not on whole slots or has no
  // member; failure() after a diagnostic.
  mlir::FailureOr<std::optional<std::vector<SlotProduct>>> products();
  // The child's realization: a class's member, or the ⊗ of its factors' times its scales, each made once.
  mlir::FailureOr<RealizationRef> realize(const construct::ChildCircuit &child);
  // The blocks' levels: the selector's one parameter-free extent; none where it is not.
  std::optional<unsigned> levels();
  // The Schur test's weights of the pairs (rows[k], cols[k]) at the blocks' α (Selector::weigh).
  mlir::FailureOr<std::optional<Weighted>> weigh(unsigned levels, const std::vector<unsigned> &rows,
                                                 const std::vector<unsigned> &cols,
                                                 const std::vector<math::XId> &alphas);
  [[nodiscard]] Combine &combine() const;
  // The match context the selector reads constructions with.
  [[nodiscard]] construct::MatchContext &match() const;
  // A compiler fault found while a construction of the sum is read: reported; failure().
  [[nodiscard]] mlir::LogicalResult fault(std::string_view stage, std::string_view what) const;
  // The consts and tables, no parameter: an α that evaluates there reads no size.
  [[nodiscard]] const math::Names &fixed() const;
};

// What a sum of blocks supplies to a construction read at its class (Construct/ClassMatch.h), from its reading.
class SumParts final : public construct::declaration::ClassParts {
public:
  explicit SumParts(SumReading &reading) : reading_(reading) {}
  mlir::FailureOr<math::XId> subnormalization(const construct::ChildCircuit &child) override;
  std::optional<construct::declaration::UnitCounts> units(const construct::ChildCircuit &child) override;
  mlir::FailureOr<math::XId> unitWidth() override;
  mlir::FailureOr<math::XId> registerWidth(marble::declaration::Side side) override;
  std::optional<unsigned> blockValues() override { return reading_.levels(); }
  bool blockRegisterIsLowest() override { return reading_.terms.front().low; }
  mlir::FailureOr<std::optional<Schur>> schurTest(unsigned levels, const std::vector<unsigned> &rows,
                                                  const std::vector<unsigned> &columns,
                                                  const std::vector<math::XId> &weights) override;

private:
  SumReading &reading_;
};

} // namespace marble::select
