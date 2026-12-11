// The symbol route's candidate at a sum (Selection.h): where the class is a circulant on Range 2^n
// (Saturate/ClassSymbol.h, the reader the σ₁ certificate uses) with rational coefficients at the compilation's consts,
// the sum is Σ_d c_d·S^d and the symbol construction receives its stencil.

#include "marble/Support/Check.h"
#include <ranges>

#include "Construct/ConstructionAdapter.h"
#include "Construct/Registers.h"
#include "Construct/SymbolConstruction.h"
#include "Saturate/ClassSymbol.h"
#include "Selection.h"

namespace marble::select {

mlir::LogicalResult Selector::symbol(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  if (!graph.env(c).empty()) {
    return mlir::success(); // a family inside a family is read with the outer one (as the anchored family's)
  }
  const normalize::Term &term = seeded_.terms->at(e.term);
  const math::Context &ctx = seeded_.queries->context();
  std::optional<std::vector<math::PolyId>> extents = seeded_.queries->extents(term.type.getRows());
  if (!extents) {
    return mlir::failure();
  }
  // a square matrix on one range of 2^n points
  if (term.type.getRows() != term.type.getCols() || extents->size() != 1) {
    return mlir::success();
  }
  const std::optional<math::XId> width = construct::powerOf2(match_.exact, ctx, extents->front());
  if (!width) {
    return mlir::success();
  }
  saturate::ClassSymbols symbols(graph, *seeded_.queries, match_.exact);
  const std::optional<saturate::ClassSymbol> symbol = symbols.of(c);
  if (!symbol || symbol->moduli != *extents) {
    return mlir::success();
  }
  // The symbol's δ is j − i ≡ δ (S[i][j] = s_δ); M = Σ_d c_d·S^d has M[i][j] = c_d at i ≡ j + d, so d = −δ, ascending
  // (the map's order, reversed). The coefficients at the consts must be rationals.
  math::ExactExprs &x = match_.exact;
  math::Stencil stencil;
  for (const auto &[key, coefficient] : symbol->terms | std::views::reverse) {
    // the stencil takes its span and its offsets from the least in exact or unsigned arithmetic (CirculantSupremum)
    const std::optional<std::int64_t> offset = (-key.front()).as_int64_safe_to_negate();
    const std::expected<math::XId, math::Error> value = x.with_consts(coefficient, match_.fixed);
    // a coefficient kept as a power (a long chain of scales: ClassSymbols) is written out here, where it is read
    std::optional<math::Rational> rational = value.has_value() ? x.rational(*value) : std::nullopt;
    if (value.has_value() && !rational) {
      if (const std::expected<math::Rational, math::Error> written = x.rational_at(*value, {}); written.has_value()) {
        rational = *written;
      }
    }
    if (!value && value.error().code != math::ErrorCode::misuse) {
      outcome_.include(NotFinished::fromRefusal("symbol coefficient", value.error()));
    }
    if (!outcome_.permits(offset.has_value(), "symbol offset", UnfinishedReason::numberLimit) || !rational) {
      return mlir::success(); // an offset past 64 bits, or a coefficient that is no rational
    }
    if (!rational->is_zero()) {
      stencil.terms.emplace_back(*offset, *rational);
    }
  }
  if (stencil.terms.empty()) {
    return mlir::success();
  }
  MARBLE_CHECK(made, construct::declaration::selectedLeaf<marble::declaration::SymbolConstruction>(
                         match_, term, graph.env(c), {.stencil = std::move(stencil), .width = *width}));
  if (!made->has_value()) {
    return mlir::success();
  }
  return offer(c, out, leaf(combine_, c, e.term, term.type, **std::move(made)));
}

} // namespace marble::select
