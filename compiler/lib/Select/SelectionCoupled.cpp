// The coupling construction at a class (Selection.h's couplings). For a sum on a parameter-free square shape, each
// operand of a sum node is tried as E with its siblings' sum as D, where E's spans are closed under D
// (Construct/Coupled.h); each candidate of D (othersOf's) gives one candidate.

#include "Selection.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <map>

#include "Construct/Coupled.h"
#include "marble/math/Sorting.h"

namespace marble::select {

// Record the operands before their frontiers are priced. A coupling combines the rest with its own workspace,
// so a smaller standalone peak does not suffice to replace a rest that holds fewer permanent ancillas.
mlir::LogicalResult Selector::findCouplingSummands() {
  const saturate::EGraph &graph = *seeded_.graph;
  for (const saturate::ClassId c : graph.classes()) {
    if (canonical(c) != canonical(seeded_.root) && !siteBlocks_.contains(canonical(c))) {
      continue;
    }
    const auto nodes = graph.nodes(c);
    if (std::ranges::none_of(nodes, [&](saturate::NodeId n) { return graph.node(n).kind == normalize::Kind::add; })) {
      continue;
    }
    const auto extents = squareExtents(c);
    if (!extents) {
      return mlir::failure();
    }
    if (!*extents) {
      continue;
    }
    for (const saturate::NodeId n : nodes) {
      const saturate::ENode &sum = graph.node(n);
      if (sum.kind == normalize::Kind::add) {
        for (const saturate::ClassId child : sum.children) {
          if (canonical(child) != canonical(seeded_.root)) {
            couplingSummands_.insert(canonical(child));
          }
        }
      }
    }
  }
  return mlir::success();
}

mlir::LogicalResult Selector::couplings(saturate::ClassId c, Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  if (graph.find(c) != graph.find(seeded_.root) && !siteBlocks_.contains(graph.find(c).value)) {
    if (!squareNonmatches_.contains(graph.find(c).value) &&
        std::ranges::any_of(graph.nodes(c),
                            [&](saturate::NodeId n) { return graph.node(n).kind == normalize::Kind::add; }))
      outcome_.include({.attempt = "coupling", .reason = UnfinishedReason::scopeRestriction});
    return mlir::success(); // the root and a site block, as compression's two-sided form
  }
  const std::optional<std::optional<std::vector<math::Integer>>> extents = squareExtents(c);
  if (!extents) {
    return mlir::failure();
  }
  if (!extents->has_value()) {
    return mlir::success();
  }
  const std::optional<std::optional<construct::RMatrix>> whole = matrixOf(c);
  if (!whole) {
    return mlir::failure();
  }
  if (!whole->has_value()) {
    return mlir::success();
  }
  // Each sum node's operands are taken as they are, not its nested sums' summands, since D and E must be classes (an
  // operand may itself be a sum within): E an operand, D its siblings' sum, one plan per E class. A plan and the
  // spaces it was made from are shared by the operands that close to the same spaces. Projection, normalization and
  // dense synthesis are only needed when the rest can improve on the current least alpha.
  struct Built {
    construct::Spaces spaces;
    std::shared_ptr<construct::Coupling> plan;
    bool triedCore = false;
  };
  std::map<std::uint32_t, std::shared_ptr<Built>> plans;
  std::map<std::string, std::shared_ptr<Built>> byspaces;
  // the sum nodes with the fewest operands first: their siblings' sums are the cheapest to price, and a coupling found
  // there keeps the dearer nodes' (equal cores) out by the test below
  std::vector<saturate::NodeId> sums;
  for (const saturate::NodeId n : graph.nodes(c)) {
    if (graph.node(n).kind == normalize::Kind::add) {
      sums.push_back(n);
    }
  }
  marble::sort(sums, [&](saturate::NodeId a, saturate::NodeId b) {
    return graph.node(a).children.size() < graph.node(b).children.size();
  });
  for (const saturate::NodeId n : sums) {
    const saturate::ENode &e = graph.node(n);
    for (const saturate::ClassId child : e.children) {
      const saturate::ClassId k = graph.find(child);
      auto [at, fresh] = plans.try_emplace(k.value);
      // each E's plan in its own share of the construction's work, so that one dear core leaves the others theirs
      if (fresh && mlir::failed(optional([&]() -> mlir::LogicalResult {
            const std::optional<std::optional<construct::RMatrix>> coupling = matrixOf(k);
            if (!coupling) {
              return mlir::failure();
            }
            if (!coupling->has_value()) {
              return mlir::success();
            }
            std::optional<construct::Spaces> spaces = construct::spacesOf(match_, **whole, **coupling);
            if (!spaces) {
              return mlir::success();
            }
            // the plan is a function of the spaces and X: the operands that close to the same spaces share it
            auto [built, newPlan] = byspaces.try_emplace(spaces->key());
            if (newPlan) {
              built->second = std::make_shared<Built>(Built{.spaces = *std::move(spaces), .plan = {}});
            }
            at->second = built->second;
            return mlir::success();
          }))) {
        return mlir::failure();
      }
    }
  }
  // whether a plan's core alone is below every candidate's α so far (equal is not below: a candidate at the core's α
  // already stands, and the least α is what the construction seeks). A candidate whose α has no value there (a budget
  // cut while it was valued) is not passed over: the attempt stops, since its work is spent.
  const auto below = [&](const construct::Coupling &plan) {
    return std::ranges::all_of(out, [&](const RealizationRef &p) {
      const std::expected<math::XId, math::Error> alpha = alphaAt(*p, 0);
      return alpha.has_value() && match_.exact.less(plan.core.alpha, *alpha) == math::Truth::yes;
    });
  };
  // Plans are priced in the sum nodes' order (fewest operands first: their siblings' sums are the cheapest, and a
  // coupling found there keeps the dearer nodes' out by `below`), each operand's plan framed when first priced. A plan
  // whose core is strictly below a framed plan's core is not priced: a work cutoff, not a dominance (a coupling's α is
  // max(α_C, α_D), D's on the whole space, so a smaller core can win where its D is cheaper). A plan whose frames fail
  // leaves the others their share.
  // Regardless of the core, the coupling's alpha is at least the sum of the siblings' least alphas.
  // If a completed member already reaches that bound, the existing least-alpha cutoff applies before projecting the
  // core. Different gate or qubit costs can still matter, so this remains an unfinished coupling attempt.
  const auto ends = [&](const RealizationRef &p) -> std::optional<std::pair<math::Rational, math::Rational>> {
    const mlir::FailureOr<const Values *> v = values(p);
    const std::optional<Enclosure> b =
        mlir::succeeded(v) && (*v)->alphaBounds.size() > targetOrder().front() // the first target by value
            ? (*v)->alphaBounds[targetOrder().front()]
            : std::nullopt;
    const std::uint64_t most = match_.exact.context().budget().number_bits; // the ends as fractions, exactly
    const std::optional<math::Rational> lo = b ? b->first.rational(most) : std::nullopt;
    const std::optional<math::Rational> hi = b ? b->second.rational(most) : std::nullopt;
    return lo && hi ? std::optional(std::pair(*lo, *hi)) : std::nullopt;
  };
  std::map<std::uint32_t, math::Rational> least; // lowest's, by class
  const auto lowest = [&](saturate::ClassId k) {
    if (const auto found = least.find(k.value); found != least.end()) {
      return found->second;
    }
    std::optional<math::Rational> min;
    for (const RealizationRef &p : frontier(k)) {
      const std::optional<std::pair<math::Rational, math::Rational>> range = ends(p);
      if (!range) {
        min = math::Rational(0);
        break;
      }
      if (!min || range->first < *min) {
        min = range->first;
      }
    }
    return least.emplace(k.value, min.value_or(math::Rational(0))).first->second;
  };
  const auto reached = [&](const saturate::ENode &e, std::size_t i) {
    math::Rational bound(0);
    for (std::size_t j = 0; j < e.children.size(); ++j) {
      if (j != i) {
        bound = bound + lowest(graph.find(e.children[j]));
      }
    }
    return std::ranges::any_of(out, [&](const RealizationRef &p) {
      const std::optional<std::pair<math::Rational, math::Rational>> range = ends(p);
      return range && !(bound < range->second);
    });
  };
  std::map<const Built *, bool> framed;           // each plan's frames, made once
  const construct::Coupling *framedTop = nullptr; // the largest framed core
  for (const saturate::NodeId n : sums) {
    const saturate::ENode &e = graph.node(n);
    const MatrixType type = seeded_.terms->at(e.term).type;
    for (std::size_t i = 0; i < e.children.size(); ++i) {
      const std::shared_ptr<Built> &built = plans.at(graph.find(e.children[i]).value);
      if (!built) {
        continue;
      }
      if (reached(e, i)) {
        outcome_.include({.attempt = "coupling", .reason = UnfinishedReason::unprovedCut});
        continue;
      }
      if (!built->triedCore) {
        built->triedCore = true;
        MARBLE_CHECK_OK(optional([&]() -> mlir::LogicalResult {
          const math::MeterSite site(queries().context(),
                                     {.stage = "selection", .ruleOrConstruction = "coupling", .target = &match_.fixed});
          auto core = construct::coreOf(match_, **extents, **whole, built->spaces);
          if (!core) {
            return mlir::failure();
          }
          if (*core) {
            built->plan = std::make_shared<construct::Coupling>(**std::move(core));
          }
          return mlir::success();
        }));
      }
      if (!built->plan) {
        continue;
      }
      const construct::Coupling &plan = *built->plan;
      if (framedTop != nullptr && match_.exact.less(plan.core.alpha, framedTop->core.alpha) == math::Truth::yes) {
        outcome_.include({.attempt = "coupling", .reason = UnfinishedReason::unprovedCut});
        continue; // the work cutoff (above)
      }
      // once a coupling made for an earlier operand stands at the core's α, the others are not priced: their couplings
      // are at that α too and differ only in D's T, R and qubits, so the frontier is left incomplete there for speed
      if (!below(plan)) {
        outcome_.include({.attempt = "coupling", .reason = UnfinishedReason::unprovedCut});
        continue;
      }
      auto [made, fresh] = framed.try_emplace(built.get(), false);
      if (fresh && mlir::failed(optional([&]() -> mlir::LogicalResult { // its frames, in a share of their own
            const std::optional<bool> ok = construct::framesOf(match_, **extents, built->spaces, *built->plan);
            if (!ok) {
              return mlir::failure();
            }
            made->second = *ok;
            return mlir::success();
          }))) {
        return mlir::failure();
      }
      if (!made->second) {
        continue;
      }
      if (framedTop == nullptr || match_.exact.less(framedTop->core.alpha, plan.core.alpha) == math::Truth::yes) {
        framedTop = &plan;
      }
      std::vector<saturate::Summand> rest;
      for (std::size_t j = 0; j < e.children.size(); ++j) {
        if (j != i) {
          rest.push_back(saturate::Summand{
              .k = graph.find(e.children[j]), .copies = 1, .term = seeded_.terms->at(e.term).operands[j]});
        }
      }
      MARBLE_CHECK(others, othersOf(c, type, rest));
      if (!others->has_value()) {
        outcome_.include({.attempt = "coupling", .reason = UnfinishedReason::cycle});
        continue;
      }
      for (const RealizationRef &d : **others) {
        MARBLE_CHECK(member, coupled(combine_, match_, c, type, built->plan, d));
        MARBLE_CHECK_OK(offer(c, out, *member));
      }
    }
  }
  return mlir::success();
}

} // namespace marble::select
