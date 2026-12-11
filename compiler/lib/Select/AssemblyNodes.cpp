// A class's node read as translation maps, one per ⊗ part (Assembly.h's nodeParts and nodeMaps): SelectionAssembly.cpp
// reads a product's outer factors this way, and SelectionBoundaryTight.cpp a factor's other nodes.

#include "Assembly.h"
#include "marble/Support/Check.h"

namespace marble::select {

std::vector<normalize::TermId> nodeParts(const normalize::Terms &terms, const saturate::ENode &node) {
  const normalize::Term &t = terms.at(node.term);
  return t.kind == normalize::Kind::kron ? std::vector<normalize::TermId>(t.operands.begin(), t.operands.end())
                                         : std::vector<normalize::TermId>{node.term};
}

mlir::FailureOr<std::optional<std::vector<TranslationMap>>> nodeMaps(normalize::Queries &queries,
                                                                     const saturate::EGraph &graph, saturate::ClassId k,
                                                                     saturate::NodeId n, bool forward) {
  normalize::Terms &terms = queries.terms();
  const saturate::ENode &node = graph.node(n);
  const normalize::Term &t = terms.at(node.term);
  const bool kron = t.kind == normalize::Kind::kron;
  const std::vector<normalize::TermId> parts = nodeParts(terms, node);
  std::vector<TranslationMap> maps;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (terms.at(parts[i]).kind != normalize::Kind::comp) {
      return std::optional<std::vector<TranslationMap>>();
    }
    const normalize::Env env = kron ? normalize::operandEnv(terms, t, graph.env(k), i) : graph.env(k);
    MARBLE_CHECK(m, translationMap(queries, terms.at(parts[i]), env, forward));
    if (!m->has_value()) {
      return std::optional<std::vector<TranslationMap>>();
    }
    maps.push_back(**std::move(m));
  }
  return std::optional(std::move(maps));
}

} // namespace marble::select
