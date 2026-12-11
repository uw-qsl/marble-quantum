#pragma once

// An anchored family's circuit writer, stage by stage, on registers it is given (AnchoredLower.cpp the stages,
// AnchoredLowerFused.cpp the words route's passes, AnchoredLowerShifts.cpp the index registers' shifts between them):
// see AnchoredPlan.h. The step kinds of StepFormsIndexed.h call the stages.

#include "Construct/AnchoredPlan.h"
#include "Construct/RegisterCircuit.h"

namespace marble::construct {

// The weight at every index tuple: its √|w| laid out by the indices' joint register's code (0 at padding), and its sign
// by the tuple's number (mixed radix, the first index highest).
struct WeightTables {
  std::vector<math::XId> amplitudes;
  std::vector<bool> negative;
};

class IndexedOperatorRegisters {
public:
  IndexedOperatorRegisters(LowerContext &lx, const IndexedOperatorOperands &data, llvm::ArrayRef<circuit::Qubit> system)
      : lx_(lx), b_(lx.builder), x_(lx.exact), data_(data), system_(system) {}

  // The registers the step list opened: one index register per index (its extent read at the target, its width the
  // extent's), the qubit that holds the controls in force (where the stage reads it), and the window's work
  // register (none on the words route). Nothing is allocated and nothing written.
  mlir::LogicalResult adopt(std::vector<std::vector<circuit::Qubit>> index, std::optional<circuit::Qubit> root,
                            std::vector<circuit::Qubit> work);
  // The indices prepared (or unprepared): the weighted state of the tables where given, else uniform on each.
  mlir::LogicalResult prepare(bool inverse, const WeightTables *weights);
  // The weight's tables (AnchoredLowerWeight.cpp).
  mlir::FailureOr<WeightTables> weightTables();
  // The phase π where the weight is negative: one iteration over the indices under the root.
  void signPass(const WeightTables &tables);
  // The dense route's passes `from` to `to` of its 2c (the gather of anchor 0 … c − 1, then the scatter back).
  mlir::LogicalResult passes(std::size_t from, std::size_t to);
  mlir::LogicalResult shifts(const std::vector<ShiftEvent> &events);
  // The words route under the choice register: where it holds m, word m's steps and phase, by one unary iteration
  // under `tree`, a copy of the root (the iteration toggles the control it is given while it runs, and the words'
  // shifts read the root). One word alone (no tree) runs under the root.
  mlir::LogicalResult apply_words(llvm::ArrayRef<circuit::Qubit> choice, std::optional<circuit::Qubit> tree);

private:
  mlir::FailureOr<std::uint64_t> count(const math::PolyId p);
  [[nodiscard]] std::vector<circuit::Digit> digits(const Anchor &a) const;
  void structuredShift(const ShiftEvent &e, const TableForm &form);
  mlir::LogicalResult word(std::size_t m, circuit::Control ctl);
  mlir::LogicalResult sweepStep(const SweepPlan &s, circuit::Control ctl);
  mlir::LogicalResult fusedStep(const FusedPlan &p, circuit::Control ctl);

  LowerContext &lx_;
  circuit::CircuitBuilder &b_;
  math::ExactExprs &x_;
  const IndexedOperatorOperands &data_;
  llvm::ArrayRef<circuit::Qubit> system_;
  std::vector<std::vector<circuit::Qubit>> index_;
  std::vector<std::uint64_t> extents_;
  circuit::Qubit root_;
  std::vector<circuit::Qubit> work_;
};

} // namespace marble::construct
