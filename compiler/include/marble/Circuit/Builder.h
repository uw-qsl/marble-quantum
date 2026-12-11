#pragma once

// The builder that lowering, the gadgets and the constructions write circuits with. Every gate goes into one
// circuit.circuit, in order, under its own controls plus the controls the builder holds in force, so a leaf lowered
// under a combinator's branch comes out as its controlled form with no special case. The AND is the one gate that
// takes more than its own two controls: the controls in force are folded in by a ladder of further ANDs into
// temporaries, one AND more per control.

#include <optional>
#include <vector>

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/math/ExactExpr.h"

namespace marble::circuit {

class CircuitBuilder {
public:
  // A new circuit named `name` at the builder's insertion point, its body empty; that insertion point stays after it.
  CircuitBuilder(mlir::OpBuilder &builder, mlir::Location loc, llvm::StringRef name);

  [[nodiscard]] CircuitOp circuit() const { return circuit_; }
  [[nodiscard]] math::ExactExprs &exact() const;
  // Standalone circuit builders can be used without a compiler's work account.
  void chargeWorkTo(const math::Context &context) { work_ = &context; }
  [[nodiscard]] math::SaturatingCount workToVisit() const { return visitWork_; }

  // Selection still prices legacy constructions before inverse cancellation. Retain their emitted gates until that
  // price has been checked, then discard the pairs before the circuit passes run.
  void retainInversePairsForCount() { retainInversePairs_ = true; }
  void discardInversePairs();

  // Remember the first rejected operation. Lowering discards the unfinished circuit before counting or returning it.
  void reject(math::Error error);
  [[nodiscard]] const std::optional<math::Error> &failure() const { return failure_; }

  // ---- Registers.
  mlir::Value input(unsigned width);
  mlir::Value alloc(unsigned width);
  mlir::Value temporary(unsigned width);
  // The qubits alloc has taken so far (temporaries aside): what lowering checks a part's lemma against.
  [[nodiscard]] std::uint64_t kept() const { return kept_; }
  void free(mlir::Value reg);
  // The rows' qubits, the lowest bit first: a whole register, or any qubits.
  void output(mlir::Value reg) { output(qubits(reg)); }
  void output(llvm::ArrayRef<Qubit> qubits);
  // The register's selected basis value stays held, outside the data output.
  void postselect(mlir::Value reg);
  // The qubits of a register, bit 0 first.
  static std::vector<Qubit> qubits(mlir::Value reg);

  // ---- Gates, each under the controls in force (Controlled) and its own.
  void x(Qubit q, llvm::ArrayRef<Control> own = {});
  void z(Qubit q, llvm::ArrayRef<Control> own = {});
  void h(Qubit q, llvm::ArrayRef<Control> own = {});
  void s(Qubit q, llvm::ArrayRef<Control> own = {});
  void sdg(Qubit q, llvm::ArrayRef<Control> own = {});
  void swap(Qubit a, Qubit b, llvm::ArrayRef<Control> own = {});
  void ry(Qubit q, math::XId angle, llvm::ArrayRef<Control> own = {});
  void rz(Qubit q, math::XId angle, llvm::ArrayRef<Control> own = {});
  void phase(Qubit q, math::XId angle, llvm::ArrayRef<Control> own = {});
  void gphase(math::XId angle, llvm::ArrayRef<Control> own = {});
  // A temporary AND into `target`, a fresh |0⟩ of a temporary register, and its uncompute. Under the controls
  // in force, the AND of all of them and its two own, by a ladder into further temporaries.
  void andGate(Qubit target, Control a, Control b);
  void unand(Qubit target, Control a, Control b);

  // The controls in force, the innermost last.
  [[nodiscard]] llvm::ArrayRef<Control> inForce() const { return inForce_; }

  // The controls in force while it lives: every gate built meanwhile takes them too (a combinator's branch).
  class Controlled {
  public:
    Controlled(CircuitBuilder &builder, llvm::ArrayRef<Control> controls);
    ~Controlled();
    Controlled(const Controlled &) = delete;
    Controlled &operator=(const Controlled &) = delete;
    Controlled(Controlled &&) = delete;
    Controlled &operator=(Controlled &&) = delete;

  private:
    CircuitBuilder &builder_;
    std::size_t saved_;
  };
  // No controls in force while it lives, for gates that multiply to the identity by themselves and touch no control:
  // under a branch, controlled-(G₁R₁…GₙRₙ) = G₁·cR₁…Gₙ·cRₙ when G₁…Gₙ = I. A multiplexed rotation's Gray-code
  // ordered CNOTs are such gates, so only its rotations need the branch's control.
  class Uncontrolled {
  public:
    explicit Uncontrolled(CircuitBuilder &builder);
    ~Uncontrolled();
    Uncontrolled(const Uncontrolled &) = delete;
    Uncontrolled &operator=(const Uncontrolled &) = delete;
    Uncontrolled(Uncontrolled &&) = delete;
    Uncontrolled &operator=(Uncontrolled &&) = delete;

  private:
    CircuitBuilder &builder_;
    std::vector<Control> saved_;
  };
  // Lifts these controls while it lives and keeps the others in force: for a padding flag that square sums' branches
  // tolerate (Construct/Registers.h's paddingFlags).
  class Without {
  public:
    Without(CircuitBuilder &builder, llvm::ArrayRef<Control> controls);
    ~Without();
    Without(const Without &) = delete;
    Without &operator=(const Without &) = delete;
    Without(Without &&) = delete;
    Without &operator=(Without &&) = delete;

  private:
    CircuitBuilder &builder_;
    std::vector<Control> saved_;
  };

private:
  [[nodiscard]] bool chargeOperation(std::size_t operands);
  const math::Context *work_ = nullptr;
  math::SaturatingCount visitWork_{0};
  template <class Gate>
  void gate(llvm::ArrayRef<Qubit> targets, llvm::ArrayRef<Control> own, std::optional<math::XId> angle);

  void cancelWithPrevious(mlir::Operation &gate);
  bool retainInversePairs_ = false;
  llvm::SmallVector<mlir::Operation *> remainingGates_;
  llvm::SmallVector<mlir::Operation *> inversePairs_;
  llvm::SmallDenseMap<mlir::Operation *, math::XId, 4> mergedPhases_;

  mlir::OpBuilder builder_; // its own, in the circuit's body: the caller's stays after the circuit
  mlir::Location loc_;
  CircuitOp circuit_;
  std::optional<math::Error> failure_;
  std::vector<Control> inForce_;
  llvm::SmallDenseSet<mlir::Value, 4> projected_;
  // Each AND computed and not yet uncomputed: its target, its two controls, the controls in force when it was computed,
  // and its ladder's temporaries (none without controls in force), uncomputed in reverse by unand.
  struct Computed {
    Qubit target;
    Control a;
    Control b;
    std::vector<Control> outer;
    std::vector<std::pair<Qubit, mlir::Value>> ladder;
    std::optional<llvm::SmallVector<Control, 4>> predicate;
  };
  std::vector<Computed> computed_;
  std::uint64_t kept_ = 0;
};

} // namespace marble::circuit
