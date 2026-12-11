// Free boundaries' zero summands at one regime (Selection.h's boundaryRegime; SelectionBoundary.cpp finds the pattern
// and the regimes). The reduced grid's elements are enumerated, each with its class (the sides it touches) and its
// corners' places (the masks along the outer maps applied there), giving the groups of cells meeting at each place.
// Then Z_c and A come from class_zero_summand, a dense core of k + Z_c is built per class, and the middle
// (Construct/Boundary.h) goes into the product.

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/CheckForCompilationStop.h"
#include <algorithm>
#include <map>

#include "Assembly.h"
#include "Selection.h"

#include "Construct/Boundary.h"
#include "Construct/Dense.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ZeroSummand.h"

namespace marble::select {
namespace {

using math::ExprId;
using math::Integer;
using math::Rational;
using Tuple = std::vector<Integer>;

// A form's value at an element.
Integer valueAt(const Affine &a, const Tuple &element) {
  Integer out = a.offset;
  for (std::size_t q = 0; q < element.size(); ++q) {
    out += a.cell[q] * element[q];
  }
  return out;
}

// A refusal of an optional candidate (out of a resource, or undecided): the candidate is not built; any other error is
// the compiler's.
bool optionalRefusal(const math::Error &error) {
  return error.code == math::ErrorCode::budget_exceeded || error.code == math::ErrorCode::domain;
}

bool isZero(const construct::RMatrix &m) {
  return std::ranges::all_of(m, [](const auto &row) { return std::ranges::all_of(row, &Rational::is_zero); });
}

} // namespace

mlir::FailureOr<bool> Selector::boundaryRegime(const ProductSite &site, const AssemblyPattern &pattern,
                                               const BoundaryGrid &grid, const std::map<std::string, Integer> &regime,
                                               const std::optional<TightFrame> &frame, Frontier &out) {
  const saturate::ENode &node = seeded_.graph->node(site.mid);
  const normalize::Term &kron = seeded_.terms->at(node.term);
  const math::Context &ctx = seeded_.queries->context();
  math::ExactExprs &x = combine_.exact;
  const std::vector<FormPath> &rows = pattern.rows;
  const std::vector<FormPath> &cols = pattern.cols;
  const std::size_t d = pattern.cells.size();
  const std::size_t n = rows.size();
  const auto error = [&](const math::Error &e) -> mlir::FailureOr<bool> {
    if (optionalRefusal(e)) {
      outcome_.include(NotFinished::fromRefusal("boundary norm", e));
      return false;
    }
    return reportInternalError(seeded_.terms->origin(node.term), "certifying a boundary construction", e,
                               combine_.model.name(), targets_);
  };
  // the reduced grid: a free component at its parameter's value in the regime; one no form carries at 1 (its values
  // repeat every place's cells as many times, which no group's sum tells apart)
  math::Names reduced;
  for (const auto &[name, v] : regime) {
    reduced.params.emplace(name, v);
  }
  std::vector<Integer> extent(d, Integer(1));
  Integer elements(1);
  for (std::size_t q = 0; q < grid.free.size(); ++q) {
    extent[grid.free[q]] = regime.at(grid.names[q]);
    elements *= extent[grid.free[q]];
  }
  // the walk, charged before it runs: each element's 2n tuples and n² places (bounded by m₀ per free component)
  const std::optional<std::uint64_t> count = (elements * Integer(static_cast<std::int64_t>(n * n + 2 * n)))
                                                 .as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!outcome_.permits(count.has_value(), "boundary enumeration", UnfinishedReason::numberLimit)) {
    return false; // past any budget's steps
  }
  if (std::expected<void, math::Error> spent =
          ctx.spend_products(math::SaturatingCount(*count), 64, 64, "the classes' places");
      !spent) {
    return error(spent.error());
  }
  math::Denoter denoter(x, reduced);
  // a corner's tuple at an element, none where a mask on its path drops it
  const auto tupleAt = [&](const FormPath &q,
                           const Tuple &element) -> std::expected<std::optional<Tuple>, math::Error> {
    for (const MaskedForms &m : q.masks) {
      Tuple at;
      at.reserve(m.at.size());
      for (const Affine &a : m.at) {
        at.push_back(valueAt(a, element));
      }
      for (const ExprId mask : m.map->masks) {
        MARBLE_TRY(v, denoter.scalar(mask, {{m.map->target, at}}));
        const std::optional<Rational> kept = x.rational(v);
        if (!kept || (!kept->is_zero() && *kept != Rational(1))) {
          return std::unexpected(math::Error{.code = math::ErrorCode::internal, .message = "a mask not 0 or 1"});
        }
        if (kept->is_zero()) {
          return std::optional<Tuple>();
        }
      }
    }
    Tuple tuple;
    tuple.reserve(q.end.size());
    for (const Affine &a : q.end) {
      tuple.push_back(valueAt(a, element));
    }
    return std::optional(std::move(tuple));
  };
  // the elements, each one's class the sides it touches (first, last) per free component, and the places' groups
  std::map<std::vector<bool>, std::size_t> classes;
  std::map<std::pair<Tuple, Tuple>, std::vector<math::ClassZeroSummandProblem::Cell>> places;
  Tuple element(d, Integer(0));
  for (bool more = true; more;) {
    std::vector<bool> sides;
    for (const std::size_t q : grid.free) {
      sides.push_back(element[q].is_zero());
      sides.push_back(element[q] == extent[q] - Integer(1));
    }
    const std::size_t cls = classes.try_emplace(sides, classes.size()).first->second;
    std::vector<std::optional<Tuple>> at(n);
    std::vector<std::optional<Tuple>> to(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::expected<std::optional<Tuple>, math::Error> r = tupleAt(rows[i], element);
      if (!r) {
        return error(r.error());
      }
      std::expected<std::optional<Tuple>, math::Error> s = tupleAt(cols[i], element);
      if (!s) {
        return error(s.error());
      }
      at[i] = *std::move(r);
      to[i] = *std::move(s);
    }
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if (const auto running = math::check_for_compilation_stop(ctx); !running) {
          return error(running.error());
        }
        if (at[i] && to[j]) {
          places[{*at[i], *to[j]}].push_back({.cls = cls, .row = i, .col = j});
        }
      }
    }
    more = false; // the next element, the last component fastest
    for (std::size_t e = d; e-- > 0;) {
      element[e] += Integer(1);
      if (element[e] < extent[e]) {
        more = true;
        break;
      }
      element[e] = Integer(0);
    }
  }
  // the frame's weights: the tight frame's node counts, else 1 (the padded gather's overlap, which the outer factors'
  // α carry)
  std::vector<std::vector<bool>> sidesOf(classes.size());
  for (const auto &[sides, cls] : classes) {
    sidesOf[cls] = sides;
  }
  const std::optional<TightLayout> layout =
      frame.has_value() ? tightLayout(pattern, grid.free, sidesOf, frame->bits, outcome_) : std::nullopt;
  std::vector<std::vector<Affine>> rowForms;
  std::vector<std::vector<Affine>> colForms;
  rowForms.reserve(n);
  colForms.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    rowForms.push_back(rows[i].end);
    colForms.push_back(cols[i].end);
  }
  math::ClassZeroSummandProblem problem{.block = pattern.block,
                                        .classes = classes.size(),
                                        .groups = {},
                                        .cell = cellOf(rowForms),
                                        .weights = layout ? layout->weights
                                                          : std::vector(classes.size(), std::vector(n, Rational(1)))};
  if (problem.cell != cellOf(colForms)) {
    problem.cell.clear(); // the two sides' cells differ: no interior's Z of both
  }
  for (auto &[place, group] : places) {
    problem.groups.push_back(std::move(group));
  }
  const std::expected<math::ClassZeroSummand, math::Error> zero = math::class_zero_summand(ctx, problem);
  if (!zero.has_value()) {
    return error(zero.error()); // refused or undecided: an optional candidate, not built
  }
  if (zero->bound.is_zero() || (!layout && std::ranges::all_of(zero->z, isZero))) {
    return false; // every class's block 0, or (padded) no Z helps: the product as it is; a tight frame's Z = 0 is
                  // its weighted bound max_c ‖W k W‖, below the padded c·‖k‖
  }
  std::vector<construct::BoundaryClass> made(classes.size());
  bool cored = false;
  for (const auto &[sides, cls] : classes) {
    construct::RMatrix b = pattern.block;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        b[i][j] += zero->z[cls][i][j];
      }
    }
    for (std::size_t q = 0; q < grid.free.size(); ++q) {
      made[cls].sides.emplace_back(sides[2 * q], sides[2 * q + 1]);
    }
    if (isZero(b)) {
      continue; // a zero block: its branch fails the cores' postselection
    }
    std::vector<Rational> weights; // the tight frame's: b relabeled to the gathers' corner bits, each row its weight
    if (layout) {
      construct::RMatrix moved(n, std::vector<Rational>(n));
      weights.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        weights[layout->relabel[i]] = layout->weights[cls][i];
        for (std::size_t j = 0; j < n; ++j) {
          moved[layout->relabel[i]][layout->relabel[j]] = b[i][j];
        }
      }
      b = std::move(moved);
    }
    mlir::FailureOr<std::optional<construct::DenseCore>> core =
        construct::denseCoreAt(match_, b, site.extents, site.extents, zero->bound, weights);
    MARBLE_CHECK_OK(core);
    if (!core->has_value()) {
      return false;
    }
    made[cls].core = **std::move(core);
    cored = true;
  }
  if (!cored) {
    return false; // no class has a block: nothing to build
  }
  construct::BoundaryRegime br;
  for (std::size_t q = 0; q < grid.free.size(); ++q) {
    br.extents.push_back(pattern.cells[grid.free[q]]);
    br.reduced.push_back(regime.at(grid.names[q]));
    br.exact.push_back(regime.at(grid.names[q]) < grid.threshold.at(grid.names[q]));
  }
  mlir::FailureOr<construct::Leaf> leafed =
      construct::boundaryLeaf(match_, kron.type, d, grid.free, std::move(br), std::move(made), zero->bound);
  MARBLE_CHECK_OK(leafed);
  const std::map<std::size_t, std::vector<RealizationRef>> padded; // no factor in place of its frontier
  return assembledProduct(site.c, site.factors, site.p,
                          leaf(combine_, site.factors[site.p], node.term, kron.type, *std::move(leafed)), out,
                          layout ? frame->factors : padded);
}

} // namespace marble::select
