#include "Construct/ConstructionAdapter.h"
#include "Construct/DenseCircuit.h"
#include "Construct/Registers.h"
#include "marble/Support/Check.h"

namespace marble::construct {
namespace {

using Block = RationalBlock;
using math::Rational;

// A block given by its values, rows × columns in the shapes' stored order, at its codes: its rows padded to 2^d₀, its
// columns the 2^w(C) an input reaches.
mlir::FailureOr<Block> padded(const MatchContext &cx, const std::vector<std::vector<Rational>> &values,
                              const std::vector<math::Integer> &rows, const std::vector<math::Integer> &cols,
                              const DenseWidths &widths) {
  Block block(std::uint64_t{1} << widths.bits, std::vector<Rational>(std::uint64_t{1} << widths.cols, Rational(0)));
  MARBLE_CHECK(r, storedValuesOrReportedFault(cx.queries.terms().here(), "padding a dense block", rows));
  MARBLE_CHECK(c, storedValuesOrReportedFault(cx.queries.terms().here(), "padding a dense block", cols));
  for (std::size_t i = 0; i < r->size(); ++i) {
    for (std::size_t j = 0; j < c->size(); ++j) {
      block[(*r)[i].code][(*c)[j].code] = values[i][j];
    }
  }
  return block;
}

} // namespace

std::optional<DenseWidths> denseWidthsIfFits(const MatchContext &cx, llvm::ArrayRef<math::Integer> rows,
                                             llvm::ArrayRef<math::Integer> cols, std::string_view attempt) {
  constexpr unsigned kMostBits = 63 / 3; // n³ codes within a 64-bit count
  const std::uint64_t d0 = std::max({unnarrowedWidthOf(rows), unnarrowedWidthOf(cols), std::uint64_t{1}});
  if (!cx.permitsWidth(d0, kMostBits, attempt) ||
      !cx.permitsNodes(math::SaturatingCount(std::uint64_t{1} << (3 * d0)), attempt)) {
    return std::nullopt;
  }
  // each width at most d₀, so at most kMostBits: narrowed exactly
  return DenseWidths{.rows = static_cast<unsigned>(unnarrowedWidthOf(rows)),
                     .cols = static_cast<unsigned>(unnarrowedWidthOf(cols)),
                     .bits = static_cast<unsigned>(d0)};
}

select::Inventory rotationFloor(math::ExactExprs &x, unsigned width, unsigned ancillas, unsigned controls,
                                std::uint64_t turns, std::uint64_t generic) {
  const auto number = [&](std::uint64_t k) { return x.number(Rational(math::Integer::from_natural(k))); };
  select::Inventory lower{.width = number(width), .ancillas = number(ancillas), .temporaries = number(0)};
  if (turns > generic) {
    lower.groups.push_back(
        select::GateGroup{.kind = select::GateKind::x, .controls = controls, .count = number(turns - generic)});
  }
  if (generic > 0) {
    lower.groups.push_back(
        select::GateGroup{.kind = select::GateKind::ry, .controls = controls, .count = number(generic)});
  }
  return lower;
}

mlir::FailureOr<std::optional<Leaf>> denseOf(MatchContext &cx, const std::vector<std::vector<Rational>> &values,
                                             const std::vector<math::Integer> &rows,
                                             const std::vector<math::Integer> &cols, const std::string &detail) {
  const std::optional<DenseWidths> widths = denseWidthsIfFits(cx, rows, cols, "dense");
  if (!widths) {
    return std::optional<Leaf>();
  }
  MARBLE_CHECK(block, padded(cx, values, rows, cols, *widths));
  MARBLE_CHECK(core, completeRationalBlock(cx, *std::move(block), widths->rows, widths->cols, cx.dominatedInClass));
  if (!*core)
    return std::optional<Leaf>{};
  const auto alpha = (**core).alpha;
  auto leaf = declaration::constructionFor<marble::declaration::Dense>().placeRegisters(
      cx, alpha, projectedCompletion({.core = **std::move(core), .widths = *widths}, detail));
  if (mlir::failed(leaf))
    return mlir::failure();
  return mlir::FailureOr<std::optional<Leaf>>(*std::move(leaf));
}

mlir::FailureOr<std::optional<DenseCore>>
denseCoreAt(MatchContext &cx, const std::vector<std::vector<Rational>> &values, const std::vector<math::Integer> &rows,
            const std::vector<math::Integer> &cols, const Rational &at, std::span<const Rational> weights) {
  const std::optional<DenseWidths> widths = denseWidthsIfFits(cx, rows, cols, "dense");
  if (!widths) {
    return std::optional<DenseCore>();
  }
  MARBLE_CHECK(unscaled, padded(cx, values, rows, cols, *widths));
  ScaledBlock block = ScaledBlock::unscaled(*std::move(unscaled));
  if (!weights.empty()) { // each stored row's and column's weight at its code, a padding one's 1 (its entries are 0)
    MARBLE_CHECK(storedRows, storedValuesOrReportedFault(cx.queries.terms().here(), "weighting a dense core", rows));
    MARBLE_CHECK(storedCols, storedValuesOrReportedFault(cx.queries.terms().here(), "weighting a dense core", cols));
    const std::vector<Stored> &r = *storedRows;
    const std::vector<Stored> &c = *storedCols;
    if (rows != cols || weights.size() != r.size() ||
        std::ranges::any_of(weights, [](const Rational &w) { return w.sign() <= 0; })) {
      return cx.reportInternalError(
          "weighting a dense core",
          std::format("A dense core's weights must be one positive rational per row of a square block, found {} "
                      "weights for {} rows ({})",
                      weights.size(), r.size(), rows == cols ? "square" : "not square"));
    }
    for (std::size_t i = 0; i < r.size(); ++i) {
      block.rows[r[i].code] = weights[i];
    }
    for (std::size_t j = 0; j < c.size(); ++j) {
      block.cols[c[j].code] = weights[j];
    }
  }
  std::optional<std::optional<DenseCore>> core = denseCore(cx, block, widths->bits, at);
  if (!core) {
    return mlir::failure();
  }
  return *std::move(core);
}

} // namespace marble::construct
