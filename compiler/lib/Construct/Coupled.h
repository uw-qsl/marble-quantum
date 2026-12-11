#pragma once

// A coupling on a reducing subspace of its rest: X = D + E on a parameter-free square register, with E's spans closed
// under D and Dᵀ to (S_in, S_out), so that X = W·C·Vᵀ + D·(I − V·Vᵀ): a small dense core C on the coupled subspace and
// D's own realization elsewhere. The plan is the exact algebra, the frames and the core (Coupled.cpp); selection's
// node (Select's coupled combinator) holds it with D's realization as its part, whose circuit runs under f = 1.

#include <memory>
#include <string_view>

#include "Construct/Dense.h"
#include "Construct/Rationals.h"

namespace marble::construct::steps {
class StepList;
struct BasisRotations;
} // namespace marble::construct::steps

namespace marble::construct {

// The span of `o` in reduced row echelon form over Q (rows by pivot code), Gram–Schmidt'd in that order. nullopt where
// the meter refuses the elimination (each pivot's step charged before it, at its rows' sizes then, as `what`).
std::optional<Orthogonal> echelon(const math::Context &ctx, const Orthogonal &o, std::size_t n, std::string_view what);

struct Coupling {
  std::uint64_t in = 0;  // m_in, S_in's dimension: the input frame's window
  std::uint64_t out = 0; // m_out
  unsigned width = 0;    // the register's qubits
  DenseCore core;        // C = Wᵀ·X·V on the window's 2^e codes (e = core.d − 1)
  // V's reduction (V to the first m_in codes) and W's, made with the frames (framesOf), once a plan; the node's steps
  // (nodeSteps) are read per node, since their two rotations' angles depend on the D it holds.
  std::shared_ptr<const steps::BasisRotations> right;
  std::shared_ptr<const steps::BasisRotations> left;
};

// The spaces of a coupling (S_in, S_out in echelon form), and the coupling built from them: the plan is a function of
// the spaces and X alone, so the same spaces from different operands E are one plan (`key`).
struct Spaces {
  Orthogonal in;
  Orthogonal out;
  [[nodiscard]] std::string key() const;
};
// none where E is 0 or the spans close to all the valid space on a side, or the closure passes the meter.
std::optional<Spaces> spacesOf(const MatchContext &cx, const RMatrix &x, const RMatrix &e);
// The core of the coupling on these spaces (its frames empty: framesOf), and its frames.
std::optional<std::optional<Coupling>> coreOf(MatchContext &cx, const std::vector<math::Integer> &extents,
                                              const RMatrix &x, const Spaces &spaces);
// false where a frame is not built or has an angle the file cannot write; nullopt after a diagnostic.
std::optional<bool> framesOf(MatchContext &cx, const std::vector<math::Integer> &extents, const Spaces &spaces,
                             Coupling &plan);

// The circuit around D for the node whose part D has subnormalization `partAlpha`, and the node's own
// subnormalization: the coupling's header (CouplingConstruction.h) on this plan, read into the node's one step list.
// Each top-level step is a stretch of its own (price it with PriceMode::node); the part is written by the node's
// writer as a child frame.
struct CoupledNode {
  std::shared_ptr<const steps::StepList> steps;
  math::XId alpha;
};
mlir::FailureOr<CoupledNode> nodeSteps(MatchContext &cx, MatrixType type, const Coupling &plan, math::XId partAlpha);

} // namespace marble::construct
