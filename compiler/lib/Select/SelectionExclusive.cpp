// The exclusive-shifts candidate at a sum (Construct/ExclusiveShiftsConstruction.h). The summands, nested sums
// flattened, are read as guarded translations (ExclusiveRead.h) and grouped by their scales and b. A group whose guards
// cover the residues mod 2^b exactly once, with distinct images, is a permutation of the register, so it becomes one
// leaf at α 1 under its scales. The other summands are summed beside it.

#include "Selection.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <limits>
#include <map>
#include <ranges>

#include "Construct/ConstructionAdapter.h"
#include "Construct/ExclusiveShiftsConstruction.h"
#include "ExclusiveRead.h"

namespace marble::select {

mlir::LogicalResult Selector::exclusive(saturate::ClassId c, const saturate::ENode &e, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  const normalize::Terms &terms = *seeded_.terms;
  normalize::Queries &queries = *seeded_.queries;
  const math::Formulas &formulas = queries.formulas();
  if (!graph.env(c).empty()) {
    return mlir::success();
  }
  const normalize::Term &term = terms.at(e.term);
  const MatrixType type = term.type;
  if (type.getRows() != type.getCols() || type.getRows().getSizes().size() != 1) {
    return mlir::success();
  }
  const std::optional<std::vector<saturate::Summand>> summands = summandClasses(c, e);
  mlir::FailureOr<std::vector<math::PolyId>> extents = queries.extents(type.getRows());
  if (!summands) {
    return mlir::success(); // a cycle
  }
  MARBLE_CHECK_OK(extents);
  const math::PolyId extent = extents->front();
  // the summands read, grouped by their scales and b; the others summed beside
  using Members = std::vector<std::pair<saturate::Summand, GuardedTranslation>>;
  std::map<std::pair<std::vector<std::uint32_t>, unsigned>, Members> groups;
  std::vector<saturate::Summand> rest;
  for (const saturate::Summand &summand : *summands) {
    std::optional<GuardedTranslation> r =
        guardedTranslation(graph, terms, formulas, type, summand.k, graph.find(c).value);
    MARBLE_CHECK(fits, r ? onTheExtent(queries, *r, extent) : mlir::FailureOr<bool>(false));
    if (!*fits) {
      rest.push_back(summand);
      continue;
    }
    std::vector<std::uint32_t> key;
    for (const math::ExprId s : r->scales) {
      key.push_back(s.value());
    }
    groups[{key, r->bits}].emplace_back(summand, *std::move(r));
  }
  // a group is a leaf under its scales where its residues cover Z_(2^b) once, its images do too, and its scales are
  // closed
  std::vector<RealizationRef> parts;
  for (auto &[key, members] : groups) {
    const unsigned bits = key.second;
    const std::vector<math::ExprId> &factors = members.front().second.scales;
    const bool closed = std::ranges::none_of(
        factors, [&](math::ExprId s) { return math::reads_free(formulas, s) || math::free_bound(formulas, s) != 0; });
    const bool sized = bits < std::numeric_limits<std::size_t>::digits && (std::size_t{1} << bits) == members.size();
    std::vector<std::optional<marble::declaration::ResidueTranslation>> byResidue(sized ? members.size() : 0);
    bool bijective = sized && closed;
    for (const auto &[summand, r] : members) {
      const std::optional<std::uint64_t> at = r.residue.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
      bijective = bijective && summand.copies == 1 && at && *at < byResidue.size() && !byResidue[*at]; // each once
      if (bijective) {
        byResidue[*at] = marble::declaration::ResidueTranslation{.residue = r.residue, .shift = r.translation.t};
      }
    }
    std::vector<marble::declaration::ResidueTranslation> pieces;
    pieces.reserve(byResidue.size());
    for (std::optional<marble::declaration::ResidueTranslation> &p : byResidue) {
      bijective = bijective && p.has_value();
      if (bijective) {
        pieces.push_back(*std::move(p));
      }
    }
    // the leaf itself checks that σ is one-to-one
    std::optional<construct::Leaf> made;
    if (bijective) {
      auto ordered = std::make_shared<const std::vector<marble::declaration::ResidueTranslation>>(std::move(pieces));
      MARBLE_CHECK(candidate, construct::declaration::selectedLeaf<marble::declaration::ExclusiveShifts>(
                                  match_, term, graph.env(c),
                                  {.translations = {.extent = extent, .bits = bits, .pieces = std::move(ordered)}}));
      made = std::move(*candidate);
    }
    if (!made) {
      for (const auto &[summand, r] : members) {
        rest.push_back(summand); // no cover of Z_(2^b), two residues of one image, or a scale that reads a variable
      }
      continue;
    }
    RealizationRef part = leaf(combine_, c, e.term, type, *std::move(made));
    for (const math::ExprId s : std::views::reverse(factors)) { // the innermost first
      MARBLE_CHECK(scaled, scale(combine_, c, type, s, part));
      part = *scaled;
    }
    parts.push_back(std::move(part));
  }
  if (parts.empty()) {
    return mlir::success();
  }
  RealizationRef whole = parts.front();
  for (std::size_t k = 1; k < parts.size(); ++k) {
    whole = lcu(combine_, c, type, whole, parts[k]);
  }
  MARBLE_CHECK(others, othersOf(c, type, rest, {whole}, &out));
  return withOthers(c, type, {whole}, *others, out);
}

} // namespace marble::select
