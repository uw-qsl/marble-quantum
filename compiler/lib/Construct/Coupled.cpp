// A coupling on a reducing subspace of its rest (Coupled.h): E's spans closed under D and Dᵀ by Gram–Schmidt over Q,
// each step charged to the meter first; C = Wᵀ·X·V as a dense core on its window; the frames, the reductions of the
// bases by their scales; the circuit around D, the header's (CouplingConstruction.h), read per node (Coupled.h).

#include "Construct/Coupled.h"
#include "Construct/CouplingConstruction.h"
#include "Construct/SelectedNode.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <bit>

#include "Construct/FusedSides.h"
#include "Construct/Registers.h"
#include "Construct/StepBases.h"
#include "Construct/StepList.h"
#include "marble/Circuit/Qasm.h"
#include "marble/math/Vectors.h"

namespace marble::construct {

using math::Rational;

namespace {

// The basis over its norms on the register's codes, by its scales (Dense.h's ScaledColumns), reduced to the first
// codes.
ScaledReduction frameOf(math::ExactExprs &x, const Orthogonal &basis, const std::vector<Stored> &stored,
                        unsigned width) {
  const std::size_t rows = std::size_t{1} << width;
  ScaledColumns v{.rows = std::vector(rows, Rational(1)),
                  .cols = {},
                  .k = std::vector(rows, std::vector(basis.g.size(), Rational(0)))};
  for (std::size_t j = 0; j < basis.g.size(); ++j) {
    v.cols.push_back(*math::divide(Rational(1), basis.norm2[j]));
    for (std::size_t i = 0; i < stored.size(); ++i) {
      v.k[stored[i].code][j] = basis.g[j][i];
    }
  }
  return reduce(x, v, width); // the natural order: the sparsest's second reduction would double a dear one's work
}

} // namespace

// The span of `o` in reduced row echelon form over Q (rows by pivot code), Gram–Schmidt'd in that order: a pivot's row
// has zeros at the other pivots, so the rows of a space that splits along the register's codes stay on their own
// codes, and Gram–Schmidt changes only the rows whose inner products are not 0. nullopt where the meter refuses the
// elimination.
std::optional<Orthogonal> echelon(const math::Context &ctx, const Orthogonal &o, std::size_t n, std::string_view what) {
  RMatrix rows = o.g;
  const std::size_t m = rows.size();
  std::size_t rank = 0;
  for (std::size_t c = 0; c < n && rank < m; ++c) {
    std::size_t pivot = rank;
    while (pivot < m && rows[pivot][c].is_zero()) {
      ++pivot;
    }
    if (pivot == m) {
      continue;
    }
    // the pivot's step at the rows' sizes now (rational elimination's entries grow to ratios of minors): m·n products
    // and their reductions, charged before it
    std::uint64_t bits = 1;
    for (const RVector &r : rows) {
      bits = std::max(bits, bitsOf(r));
    }
    if (!ctx.spend_products(math::SaturatingCount(m) * n, bits, bits, what).has_value() ||
        !ctx.spend_gcds(math::SaturatingCount(m) * n, bits, bits, what).has_value()) {
      return std::nullopt;
    }
    std::swap(rows[rank], rows[pivot]);
    const Rational lead = rows[rank][c];
    for (Rational &v : rows[rank]) {
      v = *math::divide(v, lead);
    }
    for (std::size_t r = 0; r < m; ++r) {
      if (r == rank || rows[r][c].is_zero()) {
        continue;
      }
      const Rational factor = rows[r][c];
      for (std::size_t k = 0; k < n; ++k) {
        rows[r][k] = rows[r][k] - factor * rows[rank][k];
      }
    }
    ++rank;
  }
  Orthogonal out;
  for (std::size_t r = 0; r < rank; ++r) {
    if (extend(out, rows[r], ctx, n, what) == Extended::refused) {
      return std::nullopt;
    }
  }
  return out;
}

std::optional<Spaces> spacesOf(const MatchContext &cx, const RMatrix &x, const RMatrix &e) {
  const auto none = [] { return std::optional<Spaces>(); };
  const math::Context &ctx = cx.queries.context();
  const std::size_t n = x.size();
  RMatrix d(n, RVector(n, Rational(0)));
  RMatrix dt(n, RVector(n, Rational(0)));
  std::uint64_t bits = 1;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      d[i][j] = x[i][j] - e[i][j];
      dt[j][i] = d[i][j];
    }
    bits = std::max({bits, bitsOf(d[i]), bitsOf(e[i])});
  }
  const std::string_view what = "a coupling's closure";
  // E's spans, then each basis vector's image once, under D into S_out and under Dᵀ into S_in (a basis's images span
  // the space's), until neither grows; all the valid space on a side reduces nothing
  Orthogonal in;
  Orthogonal out;
  for (std::size_t j = 0; j < n; ++j) {
    RVector column(n);
    for (std::size_t i = 0; i < n; ++i) {
      column[i] = e[i][j];
    }
    if (extend(out, column, ctx, n, what) == Extended::refused || extend(in, e[j], ctx, n, what) == Extended::refused) {
      return none();
    }
  }
  if (in.g.empty()) {
    return none(); // E is 0
  }
  std::size_t mappedIn = 0;
  std::size_t mappedOut = 0;
  while (mappedIn < in.g.size() || mappedOut < out.g.size()) {
    if (in.g.size() >= n || out.g.size() >= n) {
      return none();
    }
    const bool fromIn = mappedIn < in.g.size();
    const RVector v = fromIn ? in.g[mappedIn++] : out.g[mappedOut++];
    if (!ctx.spend_products(math::SaturatingCount(n) * n, bits, bitsOf(v), what).has_value() ||
        extend(fromIn ? out : in, multiply(fromIn ? d : dt, v), ctx, n, what) == Extended::refused) {
      return none();
    }
  }
  if (in.g.size() >= n || out.g.size() >= n) {
    return none();
  }
  // the bases the frames and the core use: sparse, not the closure's (whose entries grow a column)
  {
    std::optional<Orthogonal> sparseIn = echelon(ctx, in, n, what);
    std::optional<Orthogonal> sparseOut = echelon(ctx, out, n, what);
    if (!sparseIn || !sparseOut || sparseIn->g.size() != in.g.size() || sparseOut->g.size() != out.g.size()) {
      return none();
    }
    in = *std::move(sparseIn);
    out = *std::move(sparseOut);
  }
  return Spaces{.in = std::move(in), .out = std::move(out)};
}

std::string Spaces::key() const {
  std::string text;
  for (const Orthogonal *side : {&in, &out}) {
    for (const RVector &row : side->g) {
      for (const Rational &v : row) {
        text += v.text();
        text += ',';
      }
      text += ';';
    }
    text += '|';
  }
  return text;
}

std::optional<std::optional<Coupling>> coreOf(MatchContext &cx, const std::vector<math::Integer> &extents,
                                              const RMatrix &x, const Spaces &spaces) {
  const auto none = [] { return std::optional<Coupling>(); };
  const math::Context &ctx = cx.queries.context();
  const std::size_t n = x.size();
  const std::string_view what = "a coupling's core";
  const Orthogonal &in = spaces.in;
  const Orthogonal &out = spaces.out;
  std::uint64_t bits = 1;
  for (const RVector &row : x) {
    bits = std::max(bits, bitsOf(row));
  }
  // C = Wᵀ·X·V on the window of 2^e codes, as the dense core's scaled block: m_ij = ⟨w_i, X·v_j⟩, its rows' and
  // columns' scales 1/‖w_i‖² and 1/‖v_j‖², the rows past m_out 0
  const std::size_t mIn = in.g.size();
  const std::size_t mOut = out.g.size();
  const unsigned e0 =
      denseBits(static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(mOut)))),
                static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(mIn)))));
  const std::size_t window = std::size_t{1} << e0;
  ScaledBlock block{.m = RMatrix(window, RVector(mIn, Rational(0))), .rows = RVector(window, Rational(1)), .cols = {}};
  for (std::size_t j = 0; j < mIn; ++j) {
    // X·v_j's n² products at X's and v_j's sizes; then the m_out inner products, which math::inner_product charges
    const std::uint64_t vBits = bitsOf(in.g[j]);
    if (!ctx.spend_products(math::SaturatingCount(n) * n, bits, vBits, what).has_value()) {
      return none();
    }
    const RVector image = multiply(x, in.g[j]);
    for (std::size_t i = 0; i < mOut; ++i) {
      std::expected<Rational, math::Error> entry = math::inner_product(ctx, out.g[i], image, what);
      if (!entry.has_value()) {
        return none();
      }
      block.m[i][j] = *std::move(entry);
    }
    block.cols.push_back(*math::divide(Rational(1), in.norm2[j]));
  }
  for (std::size_t i = 0; i < mOut; ++i) {
    block.rows[i] = *math::divide(Rational(1), out.norm2[i]);
  }
  std::optional<std::optional<DenseCore>> core = denseCore(cx, block, e0);
  if (!core) {
    return std::nullopt;
  }
  if (!core->has_value()) {
    return none();
  }
  const mlir::FailureOr<unsigned> width = widthOrReportedFault(cx.queries.terms().here(), "coupling a matrix", extents);
  if (mlir::failed(width)) {
    return std::nullopt;
  }
  return std::optional(
      Coupling{.in = mIn, .out = mOut, .width = *width, .core = **std::move(core), .right = nullptr, .left = nullptr});
}

mlir::FailureOr<CoupledNode> nodeSteps(MatchContext &cx, MatrixType type, const Coupling &plan, math::XId partAlpha) {
  const normalize::Term sum{.kind = normalize::Kind::add, .type = type}; // the class's matrix, a sum
  const normalize::Env environment;
  MARBLE_CHECK(node, declaration::selectedNode<marble::declaration::Coupling>(cx, sum, environment,
                                                                              {.width = plan.width,
                                                                               .inputBasis = plan.right->rotations,
                                                                               .outputBasis = plan.left->rotations,
                                                                               .inputDimension = plan.in,
                                                                               .outputDimension = plan.out,
                                                                               .core = plan.core,
                                                                               .coreWidth = plan.core.d - 1},
                                                                              {partAlpha}));
  if (!node->has_value())
    return cx.reportInternalError("coupled", "The coupling's header declined the plan selection made for it");
  return CoupledNode{.steps = std::move((*node)->steps), .alpha = (*node)->subnormalization};
}

// the frames, their angles each one a file can write
std::optional<bool> framesOf(MatchContext &cx, const std::vector<math::Integer> &extents, const Spaces &spaces,
                             Coupling &plan) {
  select::SearchOutcome::Attempt attempt(cx.searchOutcome, cx.queries.context(), "coupling frame");
  const mlir::FailureOr<std::vector<Stored>> storedOrFault =
      storedValuesOrReportedFault(cx.queries.terms().here(), "framing a coupling", extents);
  if (mlir::failed(storedOrFault)) {
    return std::nullopt;
  }
  const std::vector<Stored> &stored = *storedOrFault;
  ScaledReduction right = frameOf(cx.exact, spaces.in, stored, plan.width);
  ScaledReduction left = frameOf(cx.exact, spaces.out, stored, plan.width);
  if (mlir::failed(checkReduction(cx.queries.terms().here(), right)) ||
      mlir::failed(checkReduction(cx.queries.terms().here(), left))) {
    return std::nullopt;
  }
  if (!right || !left) {
    if (!right)
      attempt.notFinished(std::get<select::UnfinishedReason>(right.error()));
    if (!left)
      attempt.notFinished(std::get<select::UnfinishedReason>(left.error()));
    return false;
  }
  for (const std::vector<TwoLevel> *frame : {&*right, &*left}) {
    if (!std::ranges::all_of(*frame, [&](const TwoLevel &r) { return circuit::writable(cx.exact, r.angle, true); })) {
      attempt.notFinished(select::UnfinishedReason::unwritableAngle);
      return false;
    }
  }
  plan.right = std::make_shared<const steps::BasisRotations>(
      steps::BasisRotations{.rotations = *std::move(right), .width = plan.width});
  plan.left = std::make_shared<const steps::BasisRotations>(
      steps::BasisRotations{.rotations = *std::move(left), .width = plan.width});
  attempt.finished();
  return true;
}

} // namespace marble::construct
