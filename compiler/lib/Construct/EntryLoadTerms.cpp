#include "Construct/EntryLoadTerms.h"

#include "Construct/RegisterPlanTerms.h"

#include "Select/Combinators.h"
#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"

namespace marble::declaration {

namespace {
using construct::MatchContext;

// f on σ_R × σ_C as the diagonal ⟦f(p)·[p = q]⟧ of the pair of shapes, R's components first (highest): x read as p's
// first components, y as the rest.
inline mlir::FailureOr<normalize::Term> diagonalOf(MatchContext &cx, const normalize::Term &comp) {
  normalize::Build &b = cx.build;
  llvm::SmallVector<math::ExprId> sizes(comp.type.getRows().getSizes());
  const std::size_t k = sizes.size();
  llvm::append_range(sizes, comp.type.getCols().getSizes());
  const ShapeType pair = b.shape(sizes);
  if (!cx.entryLoaderCoordinates) {
    cx.entryLoaderCoordinates.emplace(b.fresh("p"), b.fresh("q"));
  }
  const auto &[p, q] = *cx.entryLoaderCoordinates;
  std::vector<math::Substitution> substitutions;
  for (const auto &[name, from, count] :
       {std::tuple(comp.row, std::size_t{0}, k), std::tuple(comp.col, k, sizes.size() - k)}) {
    MARBLE_CHECK(image, b.valueOfAxes(p, sizes.size(), from, count));
    if (image->has_value()) { // none for a Unit side, whose variable has no axis and nothing reads
      substitutions.push_back(math::Substitution{.name = name, .path = {}, .image = **image});
    }
  }
  const std::expected<math::ExprId, math::Error> f =
      math::substitute(cx.queries.formulas(), comp.formula, substitutions, cx.queries.dialect().getBudget());
  if (!f.has_value()) {
    return mlir::emitError(cx.queries.terms().here())
           << "cannot write the entry loader's diagonal: " << f.error().message;
  }
  MARBLE_CHECK(wp, b.whole(p, pair));
  MARBLE_CHECK(wq, b.whole(q, pair));
  MARBLE_CHECK(pin, b.pin(*wp, *wq)); // 1 where both sides are Unit
  MARBLE_CHECK(weight, b.product({*f, *pin}));
  MARBLE_CHECK(diagonal, b.comp(b.type(pair, pair), p, q, *weight));
  return b.terms().at(*diagonal);
}

} // namespace

std::optional<math::XId> entry_width(const EntryRegisters &registers, EntrySide side) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  const auto shape = side == EntrySide::row ? reading.entry.type.getRows() : reading.entry.type.getCols();
  const std::optional<math::XId> width = select::widthOf(match.exact, match.queries, shape);
  if (!width)
    reading.recordFailure();
  return width;
}

std::optional<EntryDimensions> entry_dimensions(const EntryRegisters &registers) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  const auto rows = reading.entry.type.getRows();
  const auto columns = reading.entry.type.getCols();
  const std::optional<math::XId> rowWidth = select::widthOf(match.exact, match.queries, rows);
  const std::optional<math::XId> columnWidth = select::widthOf(match.exact, match.queries, columns);
  const std::optional<math::XId> rowCount = select::valuesOf(match.exact, match.queries, rows);
  const std::optional<math::XId> columnCount = select::valuesOf(match.exact, match.queries, columns);
  if (!rowWidth || !columnWidth || !rowCount || !columnCount) {
    reading.recordFailure();
    return std::nullopt;
  }
  return EntryDimensions{.rows = rows,
                         .columns = columns,
                         .widths = {.rows = *rowWidth, .columns = *columnWidth},
                         .rowCount = reading.exact_number(*rowCount),
                         .columnCount = reading.exact_number(*columnCount)};
}

std::optional<normalize::Term> diagonal_of_entries(const EntryRegisters &registers) {
  const auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (!reading.context.loads)
    return std::nullopt;
  return detail::readRegisterEntry(registers, all_entries(),
                                   [](MatchContext &match, const normalize::Term &term,
                                      const normalize::Env &) -> mlir::FailureOr<std::optional<normalize::Term>> {
                                     std::optional<normalize::Term> diagonal = diagonalOf(match, term);
                                     if (!diagonal)
                                       return mlir::failure();
                                     return mlir::FailureOr<std::optional<normalize::Term>>(std::move(diagonal));
                                   });
}

std::vector<ChildCircuit> child_candidates(const EntryRegisters &registers, const normalize::Term &child,
                                           ChildOffers offers) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (!reading.context.loads)
    return {};
  auto choices = reading.context.loads(child, reading.environment, offers);
  if (mlir::failed(choices)) {
    reading.recordFailure();
    return {};
  }
  return *std::move(choices);
}

std::optional<EntriesAsDiagonal> entries_as_diagonal(const EntryRegisters &registers) {
  const auto dimensions = entry_dimensions(registers);
  if (!dimensions)
    return std::nullopt;
  const auto diagonal = diagonal_of_entries(registers);
  if (!diagonal)
    return std::nullopt;
  auto children = child_candidates(registers, *diagonal, ChildOffers::withFallbacks);
  if (children.empty())
    return std::nullopt;
  return EntriesAsDiagonal{.scale = sqrt(dimensions->rowCount * dimensions->columnCount),
                           .diagonal = found_matrix(registers, std::move(children))};
}

ExactNumber subnormalization_of(const ChildCircuit &child) {
  if (auto *reading = construct::declaration::RegisterMatch::active)
    return reading->exact_number(child.subnormalization());
  detail::DeclarationBuild::reportIssue("Use subnormalization_of in an EntryRegisters reading",
                                        source_location::current());
  return 0;
}

} // namespace marble::declaration
