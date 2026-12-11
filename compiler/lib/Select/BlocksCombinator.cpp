// Building the weighted blocks' realization node: the parts' realizations X_k, their (row, column) block pairs, the
// weights' preparations as the multiplexed angles they apply, and the node's own gates (both preparations, the [T = k]
// chains, the level adders).

#include "BlocksPrepare.h"
#include "Combinators.h"

#include "Construct/Arithmetic.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::select {

using math::XId;

mlir::FailureOr<RealizationRef> blocksNode(Combine &c, saturate::ClassId cls, MatrixType type, unsigned levels,
                                           std::vector<unsigned> rows, std::vector<unsigned> cols,
                                           const std::vector<RealizationRef> &parts, const BlockWeights &weights,
                                           bool low) {
  math::ExactExprs &x = c.exact;
  const std::size_t terms = parts.size();
  const auto levelWidth = static_cast<unsigned>(math::register_width(math::Integer(levels)));
  const auto termWidth =
      static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(terms) + 2)));
  // the chain's temporaries sit beside the parts' ladders: a bound on the qubits
  const auto out = std::make_shared<Realization>(CountBound{});
  out->op = Op::blocks;
  out->cls = cls;
  out->type = type;
  const XId zero = x.number(math::Rational(0));
  const XId one = x.number(math::Rational(1));
  out->own = Inventory{.width = zero, .ancillas = x.number(math::Rational(termWidth)), .temporaries = zero};
  out->widthPlus = x.number(math::Rational(levelWidth));
  out->times = one;
  mlir::FailureOr<std::vector<std::vector<XId>>> right =
      preparation(c, levelWidth, termWidth, cols, weights.rightSquares, terms);
  mlir::FailureOr<std::vector<std::vector<XId>>> left =
      preparation(c, levelWidth, termWidth, rows, weights.leftSquares, terms + 1);
  if (mlir::failed(right) || mlir::failed(left)) {
    return mlir::failure();
  }
  rotations(x, *right, false, out->own);
  rotations(x, *left, true, out->own);
  // the [T = k] chains, and the level adders (v ← v + r_k − s_k)
  out->own.groups.push_back(GateGroup{.kind = GateKind::andGate,
                                      .count = x.number(math::Rational(static_cast<std::int64_t>(terms) *
                                                                       (static_cast<std::int64_t>(termWidth) - 1)))});
  std::vector<XId> carries{zero};
  for (std::size_t k = 0; k < terms; ++k) {
    const math::Integer shift = math::modulo_power2(math::Integer(static_cast<std::int64_t>(rows[k])) -
                                                        math::Integer(static_cast<std::int64_t>(cols[k])),
                                                    levelWidth);
    carries.push_back(construct::controlledAdderLemma(x, x.number(math::Rational(levelWidth)),
                                                      x.number(math::Rational(shift)), one, out->own));
  }
  out->blocks = Blocks{.rows = std::move(rows),
                       .cols = std::move(cols),
                       .levelWidth = levelWidth,
                       .termWidth = termWidth,
                       .alpha = weights.alpha,
                       .carries = x.max(carries),
                       .prepare = *std::move(right),
                       .unprepare = *std::move(left),
                       .low = low};
  for (const RealizationRef &p : parts) {
    ++c.fallbackWork;
    out->efficient = out->efficient && p->efficient;
    out->holdsFallback = out->holdsFallback || p->holdsFallback;
    out->parts.push_back(p);
  }
  moved(c, *out, out->parts);
  // A part that is not square moves its rows onto the shared output register by swaps (a leaf's lemma bounds them as
  // free alone), each costing a Fredkin's AND under its term's control: at most one swap per row qubit, as `moved`
  // counts.
  for (const RealizationRef &p : out->parts) {
    const std::optional<XId> in = widthOf(x, c.queries, p->type.getCols());
    const std::optional<XId> rowsWidth = widthOf(x, c.queries, p->type.getRows());
    if (!in || !rowsWidth) {
      return mlir::failure();
    }
    if (*in != *rowsWidth) {
      out->own.groups.push_back(GateGroup{.kind = GateKind::swap, .inForce = 1, .count = *rowsWidth});
    }
  }
  return RealizationRef(out);
}

} // namespace marble::select
