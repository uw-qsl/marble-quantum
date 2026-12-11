// Dense's core (Dense.h): a block B = diag(√r)·m·diag(√c) of rationals m and positive rationals r, c, block encoded
// at α = σ₁ where σ₁² has degree at most 2 over Q, else a rational A ≥ σ₁ within 2^−τ (Spectral.h's scaled
// squared_norm), on the columns an input reaches. The completion is exact: I − BᵀB/α² = C·S′·C with C = diag(√c) and
// S′ = diag(1/c) − mᵀ·diag(r)·m/α² over Q(√δ), whose LDLᵀ S′ = L′D′L′ᵀ gives L = √D′·L′ᵀ·C, so V = [B/α; L] has
// orthonormal columns exactly: its entries √r_i·m_ij·√c_j/α and √d′_i·l′_ji·√c_j are square roots of field elements
// and of rationals only, which the reduction reads as its rows' and columns' scales (Dense.h's FieldColumns). U, whose
// first columns are V, is the reduction by minors' turns placed as two-level rotations and CNOTs, inverted
// (DenseMinors.cpp); its other columns, which no input reaches (the qubits past the columns' hold |0⟩), are any
// completion.

#include <cassert>
#include <ranges>

#include "Construct/Dense.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/Spectral.h"

namespace marble::construct {

using math::Quadratic;
using math::QuadraticField;
using math::Rational;
using math::XId;

XId fieldValue(math::ExactExprs &x, const Quadratic &q, const math::Integer &delta) {
  return x.add(x.number(q.a), x.mul(x.number(q.b), x.sqrt(x.number(Rational(delta)))));
}

namespace {

// V by its rows' and columns' square roots over Q(√δ) (Dense.h's FieldColumns): B/α's rows r_i/α², L's d′_i (a pivot 0
// has its row 0), the columns' c_j.
std::expected<std::optional<FieldColumns>, math::Error> fieldV(const math::Context &ctx, const QuadraticField &field,
                                                               const ScaledBlock &b,
                                                               std::span<const math::GramBlock> blocks,
                                                               const Quadratic &alpha2) {
  const std::size_t n = b.m.size();
  const std::size_t cols = b.cols.size();
  const Quadratic zero = QuadraticField::of(Rational(0));
  FieldColumns v{.delta = field.delta(),
                 .rows = std::vector(2 * n, zero),
                 .cols = b.cols,
                 .k = std::vector(2 * n, std::vector(cols, zero))};
  for (std::size_t i = 0; i < n; ++i) {
    v.rows[i] = *field.div(QuadraticField::of(b.rows[i]), alpha2); // α² > 0: B is not 0
    for (std::size_t j = 0; j < cols; ++j) {
      v.k[i][j] = QuadraticField::of(b.m[i][j]);
    }
  }
  for (const math::GramBlock &block : blocks) {
    const std::size_t width = block.columns.size();
    std::vector complement(width, std::vector<Quadratic>(width));
    for (std::size_t i = 0; i < width; ++i) {
      const auto diagonal = math::divide(Rational(1), b.cols[block.columns[i]]);
      if (!diagonal) {
        return std::unexpected(diagonal.error());
      }
      for (std::size_t j = 0; j <= i; ++j) {
        const auto scaled = field.div(QuadraticField::of(block.entries[i][j]), alpha2);
        if (!scaled) {
          return std::unexpected(scaled.error());
        }
        const Quadratic entry = QuadraticField::sub(QuadraticField::of(i == j ? *diagonal : Rational(0)), *scaled);
        complement[i][j] = entry;
        complement[j][i] = entry;
      }
    }
    const auto factors = math::ldl(ctx, field, complement);
    if (!factors) {
      return std::unexpected(factors.error());
    }
    if (!*factors) {
      return std::nullopt;
    }
    const math::Ldl &f = **factors;
    for (std::size_t i = 0; i < width; ++i) {
      if (!QuadraticField::is_zero(f.d[i])) {
        const std::size_t r = n + block.columns[i];
        v.rows[r] = f.d[i];
        for (std::size_t j = i; j < width; ++j) {
          v.k[r][block.columns[j]] = f.l[j][i];
        }
      }
    }
  }
  return v;
}

} // namespace

std::optional<std::optional<DenseCore>>
denseCore(MatchContext &cx, const ScaledBlock &b, unsigned d0, const std::optional<Rational> &at,
          llvm::function_ref<mlir::FailureOr<bool>(XId, std::uint64_t)> dominated) {
  const auto none = [] { return std::optional<DenseCore>(); };
  const math::Context &ctx = cx.queries.context();
  if (std::ranges::all_of(b.m, [](const auto &row) { return std::ranges::all_of(row, &Rational::is_zero); })) {
    return none(); // σ₁ = 0
  }
  select::SearchOutcome::Attempt attempt(cx.searchOutcome, ctx, "dense core");
  const auto blocks = math::gram_blocks(ctx, b.m, b.rows, at ? std::span<const Rational>() : std::span(b.cols));
  if (!blocks) {
    attempt.notFinished(blocks.error());
    return none();
  }
  std::expected<math::SquaredNorm, math::Error> norm =
      at.has_value()
          ? math::SquaredNorm{.delta = math::Integer(1), .squared = QuadraticField::of(*at * *at), .bound = at}
          : math::squared_norm(ctx, *blocks, b.cols);
  if (!norm.has_value()) {
    attempt.notFinished(norm.error());
    if (norm.error().code == math::ErrorCode::budget_exceeded && !cx.queries.checkCut()) {
      mlir::emitError(cx.queries.terms().here()) << norm.error().message;
      attempt.failed();
      return std::nullopt;
    }
    return none(); // its largest root not separated, or an optional candidate's scope refused: left to the others
  }
  math::ExactExprs &x = cx.exact;
  const XId alpha =
      norm->bound.has_value() ? x.number(*norm->bound) : x.sqrt(fieldValue(x, norm->squared, norm->delta));
  if (dominated) {
    // Reducing one column to a unit vector needs at least one turn per nonzero entry it loses.
    // Every turn can remove at most one entry and the CNOTs only permute them. The top half
    // of V already supplies this many entries, regardless of the completion underneath.
    std::vector<std::uint64_t> support(b.cols.size());
    for (const auto &row : b.m) {
      for (std::size_t column = 0; column < support.size(); ++column) {
        support[column] += row[column].is_zero() ? 0U : 1U;
      }
    }
    const auto pruned = dominated(alpha, std::ranges::max(support) - 1);
    if (mlir::failed(pruned)) {
      attempt.failed();
      return std::nullopt;
    }
    if (*pruned) {
      attempt.finished();
      return none();
    }
  }
  const QuadraticField field(norm->delta);
  // S′ = diag(1/c) − mᵀ·diag(r)·m/α² has the Gram matrix's blocks. Reading them in their original
  // column order gives the same LDLᵀ columns, including the singleton pivots for reachable zero columns.
  const auto completed = fieldV(ctx, field, b, *blocks, norm->squared);
  if (!completed && !math::implementation_fault(completed.error().code)) {
    mlir::emitError(cx.queries.terms().here()) << completed.error().message;
    attempt.failed();
    return std::nullopt;
  }
  if (!completed || !*completed) {
    (void)cx.reportInternalError(
        "completing a dense block",
        completed ? std::string("A dense block's completion must be positive semidefinite")
                  : std::format("A dense block's completion must factor: {}", completed.error().message));
    attempt.failed();
    return std::nullopt;
  }
  DenseCore out{.alpha = alpha, .bound = norm->bound.has_value(), .d = d0 + 1, .rotations = {}};
  // the reduction by minors (DenseMinors.cpp): every angle is read from V's minors, so no number passes their bound;
  // its turns are placed on the register, each pair one bit apart by the CNOTs it keeps
  std::expected<std::optional<Placed>, std::string> placed = reduceByMinors(x, **completed, out.d);
  if (!placed.has_value()) {
    (void)cx.reportInternalError(
        "reducing a dense block by minors",
        std::format("The reduction by minors must keep its invariants, found: {}", placed.error()));
    attempt.failed();
    return std::nullopt;
  }
  if (!placed->has_value()) {
    attempt.notFinished(select::UnfinishedReason::unwritableAngle);
    return none(); // the meter refused its work, or an angle could not be written: left to the others
  }
  out.rotations = std::move((*placed)->rotations);
  out.after = std::move((*placed)->after);
  // the circuit's angles, each inverted, each one a file can write: its nearest double decided
  if (!std::ranges::all_of(out.rotations,
                           [&](const TwoLevel &r) { return circuit::writable(x, x.neg(r.angle), true); })) {
    attempt.notFinished(select::UnfinishedReason::unwritableAngle);
    return none();
  }
  attempt.finished();
  return std::optional(std::move(out));
}

void coreLemma(math::ExactExprs &x, const DenseCore &core, select::Inventory &inventory) {
  std::uint64_t cnots = core.after.size();   // the relabelings' (placeTurns), which multiply to the identity
  for (const TwoLevel &r : core.rotations) { // the circuit's: each inverted
    assert(r.gate == TwoLevelGate::ry && "a core's rotations are a real V's (placeTurns)");
    inventory.groups.push_back(select::GateGroup{
        .kind = select::GateKind::ry, .controls = core.d - 1, .angle = x.neg(r.angle), .count = x.number(Rational(1))});
    cnots += r.before.size();
  }
  if (cnots > 0) {
    inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x,
                                                 .controls = 1,
                                                 .count = x.number(Rational(static_cast<std::int64_t>(cnots))),
                                                 .cancels = true});
  }
}

void writeCore(LowerContext &lx, const DenseCore &core, llvm::ArrayRef<circuit::Qubit> work) {
  // U = G†: the reduction's order reversed, each rotation inverted, each CNOT its own inverse; the CNOTs multiply to
  // the identity, so no control in force takes them
  const auto cnots = [&](const std::vector<std::pair<unsigned, unsigned>> &list) {
    const circuit::CircuitBuilder::Uncontrolled free(lx.builder);
    for (const auto &[control, target] : std::views::reverse(list)) {
      lx.builder.x(work[target], {circuit::Control{.qubit = work[control], .value = true}});
    }
  };
  cnots(core.after);
  for (auto r = core.rotations.rbegin(); r != core.rotations.rend(); ++r) {
    assert(r->gate == TwoLevelGate::ry && "a core's rotations are a real V's (placeTurns)");
    std::vector<circuit::Control> controls;
    for (unsigned bit = 0; bit < core.d; ++bit) {
      if (bit != r->bit) {
        controls.push_back(circuit::Control{.qubit = work[bit], .value = ((r->at >> bit) & 1U) != 0});
      }
    }
    const bool inverted = !compilerFault(CompilerFault::dense_angle_not_inverted); // fault: the reduction's own angle
    lx.builder.ry(work[r->bit], inverted ? lx.exact.neg(r->angle) : r->angle, controls);
    cnots(r->before);
  }
}

CoreWork coreWork(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit> out,
                  unsigned d0) {
  CoreWork w;
  w.qubits.assign(in.begin(), in.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(d0, in.size())));
  for (std::size_t k = in.size(); k < out.size() && w.qubits.size() < d0; ++k) {
    w.qubits.push_back(out[k]);
  }
  if (d0 > w.qubits.size()) {
    w.fresh = b.alloc(d0 - static_cast<unsigned>(w.qubits.size()));
    const std::vector<circuit::Qubit> more = circuit::CircuitBuilder::qubits(*w.fresh);
    w.qubits.insert(w.qubits.end(), more.begin(), more.end());
  }
  w.ancilla = b.alloc(1);
  w.qubits.push_back(circuit::Qubit{.reg = w.ancilla, .bit = 0});
  return w;
}

void CoreWork::release(circuit::CircuitBuilder &b) const {
  b.postselect(ancilla);
  if (fresh.has_value()) {
    b.postselect(*fresh);
  }
}

} // namespace marble::construct
