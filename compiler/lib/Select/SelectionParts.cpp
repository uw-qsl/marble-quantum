// A sum's private parts (Selection.h's isPrivatePart): found once, priced where their sum's top node is priced, each
// part's members bounded by the top class's complete candidates before the join above it reads them.

#include "Construct/Registers.h"
#include "Selection.h"
#include "marble/Support/Check.h"
#include "marble/math/Formula.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::select {

namespace {

// The one node of a class that has one.
const saturate::ENode &onlyNode(const saturate::EGraph &graph, saturate::ClassId c) {
  return graph.node(*graph.nodes(c).begin());
}

bool binarySum(const saturate::ENode &node) { return node.kind == normalize::Kind::add && node.children.size() == 2; }

} // namespace

void Selector::findPrivateParts() {
  const saturate::EGraph &graph = *seeded_.graph;
  std::set<std::uint32_t> cyclic; // a class of a component of several is priced in passes: never a private part
  for (const auto &component : graph.components()) {
    if (component.size() > 1) {
      for (const saturate::ClassId c : component) {
        cyclic.insert(graph.find(c).value);
      }
    }
  }
  // a scale by a number of magnitude 1 that reads no index: priced as its body times a phase (Scaled.cpp), its α its
  // body's
  const auto unitScale = [&](const saturate::ENode &node) {
    if (node.kind != normalize::Kind::scale || node.children.size() != 1) {
      return false;
    }
    const math::ExprId factor = seeded_.terms->at(node.term).formula;
    const math::Formulas &formulas = combine_.queries.formulas();
    if (math::reads_free(formulas, factor) || math::free_bound(formulas, factor) != 0) {
      return false;
    }
    math::ExactExprs &x = combine_.exact;
    const std::optional<math::Rational> magnitude = x.rational(x.abs(construct::readScaleFactor(x, factor).value));
    return magnitude.has_value() && *magnitude == math::Rational(1);
  };
  const auto inTree = [&](const saturate::ENode &node) { return binarySum(node) || unitScale(node); };
  // each class that can be a part by itself: one node of the tree's kinds, read once by one node of those kinds of
  // another class, with the node that reads it
  const saturate::ClassId root = graph.find(seeded_.root);
  std::map<std::uint32_t, saturate::NodeId> readBy;
  for (const saturate::ClassId listed : graph.classes()) {
    const saturate::ClassId c = graph.find(listed);
    if (c == root || cyclic.contains(c.value) || couplingSummands_.contains(c.value) || siteBlocks_.contains(c.value) ||
        graph.nodes(c).size() != 1 || graph.users(c).size() != 1) {
      continue;
    }
    const saturate::NodeId user = *graph.users(c).begin();
    const saturate::ENode &reader = graph.node(user);
    if (!inTree(onlyNode(graph, c)) || !inTree(reader) || graph.classOf(user) == c) {
      continue;
    }
    // read once by that node: (c + c) is two readings of one class
    const auto readings =
        std::ranges::count_if(reader.children, [&](saturate::ClassId k) { return graph.find(k) == c; });
    if (readings == 1) {
      readBy.emplace(c.value, user);
    }
  }
  // A part is priced where the top sum of its tree is (priceParts): through the scales above it, the tree must reach a
  // sum's node. A class read by a scale that is no part itself is none, nor are those below it.
  std::map<std::uint32_t, bool> reachesASum;
  for (const auto &[first, reader] : readBy) {
    std::vector<std::uint32_t> path{first};
    std::optional<bool> reaches;
    for (saturate::NodeId at = reader; !reaches;) {
      if (binarySum(graph.node(at))) {
        reaches = true;
        break;
      }
      const std::uint32_t scale = graph.classOf(at).value;
      if (const auto known = reachesASum.find(scale); known != reachesASum.end()) {
        reaches = known->second;
      } else if (const auto up = readBy.find(scale); up != readBy.end()) {
        path.push_back(scale);
        at = up->second;
      } else {
        reaches = false;
      }
    }
    for (const std::uint32_t c : path) {
      reachesASum[c] = *reaches;
    }
  }
  for (const auto &[c, reaches] : reachesASum) {
    if (reaches) {
      privateParts_.insert(c);
    }
  }
}

const std::vector<RealizationRef> &Selector::joined(saturate::ClassId k) const {
  if (!isPrivatePart(k) || pricingWholeParts_) {
    return frontier(k);
  }
  static const std::vector<RealizationRef> none;
  const auto found = partsJoined_.find(seeded_.graph->find(k).value);
  return found == partsJoined_.end() ? none : found->second;
}

mlir::LogicalResult Selector::priceParts(const saturate::ENode &e, const Frontier &out) {
  const saturate::EGraph &graph = *seeded_.graph;
  if (!binarySum(e) || std::ranges::none_of(e.children, [&](saturate::ClassId k) { return isPrivatePart(k); })) {
    return mlir::success();
  }
  // The tree of binary sums (and unit scales) below e, walked on a stack (a sum nests as deep as the program wrote it):
  // its leaves, the
  // classes that are no private part, each with its depth (the LCUs above it), and each private part with the leaves
  // it sums, after the parts below it. A part is on a chain where every other summand on its way up to e is a leaf:
  // the bound reads the leaves outside a part as joined to it by LCUs, which holds there. In a tree, another summand
  // on the way up is itself a part, whose set holds more than LCUs of its leaves (its fused sum, its blocks), so the
  // parts below such a level are priced in full.
  struct Part {
    saturate::ClassId cls;
    std::size_t lo = 0;
    std::size_t hi = 0;
    unsigned depth = 0;
    bool onChain = true;
  };
  struct Open {
    const saturate::ENode *node;
    std::optional<saturate::ClassId> part; // none: e itself
    unsigned depth;
    std::size_t lo;
    bool onChain = true;
    std::size_t next = 0;
  };
  std::vector<saturate::ClassId> leaves;
  std::vector<unsigned> leafDepth;
  std::vector<Part> parts;
  std::vector<Open> open{{.node = &e, .part = std::nullopt, .depth = 0, .lo = 0}};
  while (!open.empty()) {
    Open &at = open.back();
    if (at.next == at.node->children.size()) {
      if (at.part) {
        parts.push_back({.cls = *at.part, .lo = at.lo, .hi = leaves.size(), .depth = at.depth, .onChain = at.onChain});
      }
      open.pop_back();
      continue;
    }
    // a sum's node puts its two summands under one more LCU; a unit scale's one child stays at its depth
    const bool sumNode = binarySum(*at.node);
    const std::optional<saturate::ClassId> other =
        sumNode ? std::optional(graph.find(at.node->children[1 - at.next])) : std::nullopt;
    const saturate::ClassId k = graph.find(at.node->children[at.next++]);
    const unsigned below = sumNode ? at.depth + 1 : at.depth;
    if (isPrivatePart(k)) {
      const bool onChain = at.onChain && !(other && isPrivatePart(*other));
      open.push_back({.node = &onlyNode(graph, k), .part = k, .depth = below, .lo = leaves.size(), .onChain = onChain});
    } else {
      leaves.push_back(k);
      leafDepth.push_back(below);
    }
  }
  // The complete candidates of e's class bound each part's members (SelectionBound.cpp, with the tree's own depths):
  // none where there is none yet, the bound is off, or a leaf has no bound.
  std::optional<SumBounds> bounds;
  if (combine_.boundSums && !out.empty()) {
    std::vector<const std::vector<RealizationRef> *> kids;
    kids.reserve(leaves.size());
    for (const saturate::ClassId leaf : leaves) {
      kids.push_back(&frontier(leaf));
    }
    const MatrixType type = seeded_.terms->at(e.term).type;
    MARBLE_CHECK(found, sumBounds(kids, type.getRows() == type.getCols(), leafDepth));
    bounds = *std::move(found);
  }
  for (const Part &part : parts) {
    std::vector<RealizationRef> set;
    MARBLE_CHECK_OK(priced(part.cls, set));
    if (bounds && part.onChain) {
      std::vector<RealizationRef> kept;
      for (RealizationRef &p : set) {
        MARBLE_CHECK(beaten, boundedOut(p, part.lo, part.hi, part.depth, *bounds, out.members()));
        if (!*beaten) {
          kept.push_back(std::move(p));
        }
      }
      set = std::move(kept);
    }
    partsJoined_[part.cls.value] = std::move(set);
  }
  return mlir::success();
}

mlir::LogicalResult Selector::priceWhole(saturate::ClassId c) {
  const saturate::EGraph &graph = *seeded_.graph;
  // c and the private parts below it that have no whole frontier yet, each after those below it
  std::vector<saturate::ClassId> order;
  struct Open {
    saturate::ClassId cls;
    std::size_t next = 0;
  };
  std::vector<Open> open{{.cls = graph.find(c)}};
  while (!open.empty()) {
    Open &at = open.back();
    const saturate::ENode &node = onlyNode(graph, at.cls);
    if (at.next == node.children.size()) {
      order.push_back(at.cls);
      open.pop_back();
      continue;
    }
    const saturate::ClassId k = graph.find(node.children[at.next++]);
    if (isPrivatePart(k) && !frontiers_.contains(k.value)) {
      open.push_back({.cls = k});
    }
  }
  const llvm::SaveAndRestore whole(pricingWholeParts_, true);
  for (const saturate::ClassId part : order) {
    std::vector<RealizationRef> set;
    MARBLE_CHECK_OK(priced(part, set));
    frontiers_[part.value] = std::move(set);
  }
  return mlir::success();
}

} // namespace marble::select
