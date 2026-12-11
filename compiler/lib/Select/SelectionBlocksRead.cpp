// The block terms of a sum (Selection.h): its summands [c ·] E(r_k, s_k) ⊗ X_k, E a selector of one block of a block
// matrix (or a parameter-free selector of several entries, a term each; or with the selector as the last factor),
// read through the e-graph.

#include "Selection.h"

#include "marble/math/Sorting.h"
#include <algorithm>
#include <map>
#include <utility>

namespace marble::select {

using math::Rational;
using normalize::Kind;

std::optional<std::vector<Selector::BlockEntry>> Selector::blockEntries(saturate::ClassId k) {
  const saturate::EGraph &graph = *seeded_.graph;
  const auto known = blockEntries_.find(graph.find(k).value);
  if (known != blockEntries_.end()) {
    return known->second;
  }
  std::vector<BlockEntry> found;
  const MatrixType t = seeded_.terms->at(graph.node(graph.nodes(k).front()).term).type;
  if (t.getRows().getSizes().size() == 1 && t.getCols() == t.getRows()) {
    std::optional<std::optional<std::vector<math::Integer>>> extents = fixedExtents(t.getRows());
    if (!extents) {
      return std::nullopt;
    }
    const std::optional<std::uint64_t> l =
        extents->has_value() ? (**extents)[0].as_natural_at_most(std::numeric_limits<std::uint64_t>::max())
                             : std::nullopt;
    if (extents->has_value() && !l)
      outcome_.include({.attempt = "block selector", .reason = UnfinishedReason::numberLimit});
    if (l && *l >= 2 && match_.permitsNodes(math::SaturatingCount(*l) * *l, "block selector")) {
      const std::optional<std::optional<construct::RMatrix>> m = matrixOf(k);
      if (!m) {
        return std::nullopt;
      }
      for (std::size_t r = 0; m->has_value() && r < (*m)->size(); ++r) {
        for (std::size_t s = 0; s < (**m)[r].size(); ++s) {
          if (const Rational &v = (**m)[r][s]; !v.is_zero()) {
            found.push_back(BlockEntry{.row = static_cast<unsigned>(r), .col = static_cast<unsigned>(s), .value = v});
          }
        }
      }
      if (!outcome_.permits(!std::cmp_greater(found.size(), *l), "block selector", UnfinishedReason::unprovedCut)) {
        found.clear(); // past L entries: a dense S is no sparser as blocks, and its terms' preparations grow as L·K
      }
    }
  }
  blockEntries_.emplace(graph.find(k).value, found);
  return found;
}

std::optional<std::vector<BlockTerm>> Selector::blockTerm(saturate::ClassId k) {
  const saturate::EGraph &graph = *seeded_.graph;
  const normalize::Terms &terms = *seeded_.terms;
  bool failed = false;
  std::vector<BlockTerm> result;
  std::vector<math::ExprId> scales;
  // the classes on the way down: a class met again is a cycle (1·X and X ⊗ 1 merged into X's class), not read again
  std::vector<std::uint32_t> path{graph.find(k).value};
  const auto enter = [&](saturate::ClassId c) {
    const std::uint32_t root = graph.find(c).value;
    if (std::ranges::contains(path, root)) {
      return false;
    }
    path.push_back(root);
    return true;
  };
  // the selector's entries as terms over the other factors
  const auto termsOf = [&](saturate::ClassId selector, const std::vector<saturate::ClassId> &operands,
                           bool low) -> std::vector<BlockTerm> {
    const std::optional<std::vector<BlockEntry>> entries = blockEntries(selector);
    if (!entries) {
      failed = true;
      return {};
    }
    const MatrixType type = terms.at(graph.node(graph.nodes(selector).front()).term).type;
    std::vector<BlockTerm> out;
    for (const BlockEntry &e : *entries) {
      out.push_back(BlockTerm{.row = e.row,
                              .col = e.col,
                              .entry = e.value,
                              .low = low,
                              .scales = {},
                              .operands = operands,
                              .selector = type});
    }
    return out;
  };
  // a ⊗ node whose leftmost factor, through the nested ⊗ on the left (the binary spine), is the selector; or, where
  // `right` (no node of the class read so), its last factor at the node itself (the selector the lowest component)
  bool right = false;
  // a node and whether it is the outer one: the spine of nested ⊗s at any depth
  using PeelFrame = TraversalFrame<std::pair<saturate::NodeId, bool>, std::vector<BlockTerm>>;
  const auto peel = [&](std::pair<saturate::NodeId, bool> at) -> PeelFrame {
    const auto [n, outer] = at;
    const saturate::ENode &node = graph.node(n);
    if (failed || node.kind != Kind::kron || node.children.size() < 2) {
      co_return {};
    }
    if (right) {
      if (!outer) {
        co_return {};
      }
      const std::vector<saturate::ClassId> earlier(node.children.begin(), node.children.end() - 1);
      co_return termsOf(node.children.back(), earlier, true);
    }
    const std::vector<saturate::ClassId> later(node.children.begin() + 1, node.children.end());
    if (std::vector<BlockTerm> left = termsOf(node.children[0], later, false); !left.empty() || failed) {
      co_return left;
    }
    if (!enter(node.children[0])) {
      co_return {};
    }
    std::vector<BlockTerm> found;
    for (const saturate::NodeId m : graph.nodes(node.children[0])) {
      if (std::vector<BlockTerm> inner = co_await std::pair(m, false); !inner.empty()) {
        for (BlockTerm &t : inner) {
          t.operands.insert(t.operands.end(), later.begin(), later.end());
        }
        found = std::move(inner);
        break;
      }
    }
    path.pop_back();
    co_return found;
  };
  using ThroughFrame = TraversalFrame<saturate::NodeId, std::monostate>; // scales nested at any depth
  const auto through = [&](saturate::NodeId n) -> ThroughFrame {
    if (failed || !result.empty()) {
      co_return std::monostate{};
    }
    const saturate::ENode &node = graph.node(n);
    if (node.kind == Kind::scale) {
      if (!enter(node.children[0])) {
        co_return std::monostate{};
      }
      scales.push_back(terms.at(node.term).formula);
      for (const saturate::NodeId m : graph.nodes(node.children[0])) {
        co_await m;
      }
      scales.pop_back();
      path.pop_back();
    } else if (std::vector<BlockTerm> t = PeelFrame::run(std::pair(n, true), peel); !t.empty()) {
      for (BlockTerm &one : t) {
        one.scales = scales;
      }
      result = std::move(t);
    }
    co_return std::monostate{};
  };
  // the left reading on every node first (the spine's included), the right one only where none reads so: one
  // orientation per class, whatever its nodes' order
  for (const bool pass : {false, true}) {
    right = pass;
    for (const saturate::NodeId n : graph.nodes(k)) {
      (void)ThroughFrame::run(n, through);
    }
  }
  if (failed) {
    return std::nullopt;
  }
  return result;
}

// The summands, nested sums flattened (saturate::flattenSum: each distinct summand once, with its copies): a class is
// read as a block term before it is read as a sum, and as the sum of its first + node (one that is no cycle); a class
// no + node reads is one opaque summand (`rest`). Then the block terms placed (placeBlockTerms).
std::optional<bool> Selector::blockTerms(saturate::ClassId c, const saturate::ENode &e, std::vector<BlockTerm> &found,
                                         std::vector<saturate::Summand> &rest) {
  std::map<std::uint32_t, std::vector<BlockTerm>> byClass; // the classes read as block terms
  const std::optional<saturate::Flattened> sum =
      saturate::flattenSum(*seeded_.graph, c, e, [&](saturate::ClassId k) -> std::optional<saturate::ReadAs> {
        std::optional<std::vector<BlockTerm>> t = blockTerm(k);
        if (!t) {
          return std::nullopt;
        }
        if (t->empty()) {
          return saturate::ReadAs::open;
        }
        byClass.emplace(k.value, *std::move(t));
        return saturate::ReadAs::whole;
      });
  if (!sum) {
    return std::nullopt;
  }
  std::vector<BlockSummand> read;
  for (const saturate::Summand &s : sum->summands) {
    if (const auto t = byClass.find(s.k.value); t != byClass.end()) {
      read.push_back(BlockSummand{.summand = s, .terms = std::move(t->second)});
    } else {
      rest.push_back(s);
    }
  }
  placeBlockTerms(std::move(read), found, rest);
  return sum->decomposed;
}

void placeBlockTerms(std::vector<BlockSummand> read, std::vector<BlockTerm> &found,
                     std::vector<saturate::Summand> &rest) {
  using Orientation = std::pair<bool, MatrixType>;
  const auto orientation = [](const std::vector<BlockTerm> &t) {
    return Orientation{t.front().low, t.front().selector};
  };
  std::optional<Orientation> chosen;
  math::Integer most;
  for (const BlockSummand &r : read) {
    const Orientation o = orientation(r.terms);
    math::Integer count;
    for (const BlockSummand &other : read) {
      if (orientation(other.terms) == o) {
        count += other.summand.copies;
      }
    }
    if (count > most || (count == most && chosen && chosen->first && !o.first)) {
      chosen = o;
      most = count;
    }
  }
  marble::sort(read, {}, [](const BlockSummand &r) { return r.terms.size(); });
  for (BlockSummand &r : read) {
    const bool repeated =
        orientation(r.terms) != *chosen || std::ranges::any_of(r.terms, [&](const BlockTerm &mine) {
          return std::ranges::any_of(found, [&](const BlockTerm &o) { return o.row == mine.row && o.col == mine.col; });
        });
    if (repeated) {
      rest.push_back(r.summand);
      continue;
    }
    found.insert(found.end(), std::make_move_iterator(r.terms.begin()), std::make_move_iterator(r.terms.end()));
    if (r.summand.copies > 1) { // its pairs taken by its first copy
      rest.push_back(r.summand);
      rest.back().copies -= 1;
    }
  }
}

} // namespace marble::select
