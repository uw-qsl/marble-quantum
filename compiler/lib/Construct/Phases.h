#pragma once

// The middle of a two-phase assembly, Σ_p P_p ⊗ B_p, over a phase field Φ = `if B then E₁ else E₀` on the element
// components. B is a conjunction of comparisons of one component with a closed bound (a box of elements), and
// B_p = E_p·k + Z with one zero summand Z shared by both phases. The circuit computes the box's flags and their AND
// into a qubit q, runs each phase's dense core of B_p/A under its value of q, both at the common A, then uncomputes q
// and the flags, so α = A.

#include <optional>
#include <vector>

#include "Construct/Construction.h"
#include "Construct/Dense.h"
#include "Construct/IntervalBounds.h"

namespace marble::construct {

// Φ as read: the box's literals (over the element's components, numbered from 0), and the distinct values inside the
// box (E₁) and outside it (E₀).
struct PhaseField {
  std::vector<Literal> box;
  math::Rational inside;
  math::Rational outside;
};

// comp's weight as a phase field (a diagonal on comp's components, which the literals number), or none.
mlir::FailureOr<std::optional<PhaseField>> phaseField(MatchContext &cx, const normalize::Term &comp,
                                                      const normalize::Env &env);

// The middle's leaf on a square `type` whose first `elements` components are the element's (numbered as in the box's
// literals) and the rest the local block's. Each phase has a dense core of d₀ + 1 qubits on the block's register at
// the common α, built by denseCoreAt at the bound A ≥ max_p ‖B_p‖ that the caller certifies. A phase whose block is 0
// has no core, and its branch fails the cores' postselection; at least one core is present.
mlir::FailureOr<Leaf> phasesLeaf(MatchContext &cx, MatrixType type, std::size_t elements, const PhaseField &phases,
                                 std::optional<DenseCore> inside, std::optional<DenseCore> outside,
                                 const math::Rational &bound);

} // namespace marble::construct

namespace marble::declaration {

// One comparison of a component with a closed bound.
using PhaseLiteral = construct::Literal;

} // namespace marble::declaration
