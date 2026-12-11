// The weighted family's candidates (Selection.h): the sum Σ d. w(d)·p, where the body's class holds the scale w(d)·p
// and w loads as a state (Construct/Prepare.h), built as an LCU at α = S·α(p), S = Σ|w|, instead of through the
// scale's diagonal, whose α is the maximum of |w| over all of d's values.

#include "Construct/Prepare.h"
#include "Selection.h"
#include "marble/Support/Check.h"

#include "marble/math/Rewrite.h"

namespace marble::select {

using normalize::Kind;

mlir::LogicalResult Selector::weighted(saturate::ClassId c, const saturate::ENode &e, const normalize::Term &term,
                                       Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  if (e.kind != Kind::sum || term.shape.getSizes().size() != 1) {
    return mlir::success();
  }
  for (const saturate::NodeId n :
       std::vector<saturate::NodeId>(graph.nodes(e.children[0]).begin(), graph.nodes(e.children[0]).end())) {
    const saturate::ENode &s = graph.node(n);
    if (s.kind != Kind::scale) {
      continue;
    }
    const normalize::Term &scale = seeded_.terms->at(s.term);
    // a weight of the family's index alone: one that reads another family's is multiplexed over both
    const std::vector<std::string> reads = math::free_variables(combine_.queries.formulas(), scale.formula);
    if (reads.size() != 1 || reads.front() != term.var) {
      continue;
    }
    std::optional<std::optional<construct::StatePlan>> plan =
        construct::loadingClass(match_, graph.env(c), scale.formula, term.var, term.shape);
    if (!plan) {
      return mlir::failure();
    }
    if (!plan->has_value()) {
      continue;
    }
    const auto shared = std::make_shared<const construct::StatePlan>(std::move(**plan));
    for (const RealizationRef &p : frontier(s.children[0])) {
      MARBLE_CHECK_OK(offer(c, out, family(combine_, c, term.type, true, term.var, term.shape, p, shared)));
    }
  }
  return mlir::success();
}

} // namespace marble::select
