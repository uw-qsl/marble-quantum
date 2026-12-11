// A sum node's summands, nested sums flattened (Summands.h).

#include "Saturate/Summands.h"

#include <algorithm>
#include <ranges>
#include <span>

#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::saturate {

std::optional<Flattened> flattenSum(const EGraph &graph, ClassId c, const ENode &e,
                                    llvm::function_ref<std::optional<ReadAs>(ClassId)> read,
                                    llvm::function_ref<std::optional<bool>(const ENode &)> mayOpen) {
  // each class met: still on the way down (a child that is one is a cycle), or read, through the + node it is read by
  struct Met {
    bool done = false;
    std::optional<NodeId> through; // none: one summand
  };
  llvm::DenseMap<std::uint32_t, Met> met;
  std::vector<ClassId> finished; // the classes read, each after the classes its + node reads
  bool failed = false;
  bool cyclic = false;
  met[graph.find(c).value] = Met{};
  // whether k is read (false: on the way down, or the reading stopped); each class read once, whatever the paths to it
  using VisitFrame = TraversalFrame<ClassId, bool>; // sums nested at any depth
  const auto visit = [&](ClassId k) -> VisitFrame {
    const ClassId root = graph.find(k);
    if (const auto known = met.find(root.value); known != met.end()) {
      co_return known->second.done;
    }
    met[root.value] = Met{};
    const std::optional<ReadAs> as = read(root);
    if (!as) {
      failed = true;
      co_return false;
    }
    std::optional<NodeId> through;
    for (const NodeId n : *as == ReadAs::open ? graph.nodes(root) : EGraph::Nodes()) {
      const ENode &candidate = graph.node(n);
      if (candidate.kind != normalize::Kind::add) {
        continue;
      }
      if (mayOpen) {
        const auto accepted = mayOpen(candidate);
        if (!accepted) {
          failed = true;
          co_return false;
        }
        if (!*accepted) {
          continue;
        }
      }
      bool acyclic = true; // every child read, the first that is not ending the reading
      for (const ClassId child : candidate.children) {
        if (!co_await child) {
          acyclic = false;
          break;
        }
      }
      if (failed) {
        co_return false;
      }
      if (acyclic) {
        through = n;
        break;
      }
      cyclic = true;
    }
    met[root.value] = Met{.done = true, .through = through};
    finished.push_back(root);
    co_return true;
  };
  Flattened out;
  std::vector<std::pair<ClassId, normalize::TermId>> top; // e's summands read, and their operands
  const auto &operands = graph.terms().at(e.term).operands;
  for (std::size_t i = 0; i < e.children.size(); ++i) {
    if (VisitFrame::run(e.children[i], visit)) {
      top.emplace_back(graph.find(e.children[i]), operands[i]);
    } else if (failed) {
      return std::nullopt;
    } else {
      out.decomposed = false;
    }
  }
  out.cyclic = cyclic || !out.decomposed;
  // the copies: the paths from e, each class's passed to its + node's children after every class above it
  llvm::DenseMap<std::uint32_t, math::Integer> copies;
  for (const auto &[k, operand] : top) {
    copies[k.value] += 1;
  }
  for (const ClassId k : std::views::reverse(finished)) {
    const std::optional<NodeId> through = met.at(k.value).through;
    const auto own = copies.find(k.value);
    if (!through || own == copies.end()) {
      continue;
    }
    const math::Integer paths = own->second; // a copy: the map may grow below
    for (const ClassId child : graph.node(*through).children) {
      copies[graph.find(child).value] += paths;
    }
  }
  // the summands in the order first met, depth first: a sum with no shared child lists them as its tree does
  llvm::DenseSet<std::uint32_t> listed;
  using ListFrame = TraversalFrame<std::pair<ClassId, normalize::TermId>, std::monostate>; // in order, at any depth
  const auto list = [&](std::pair<ClassId, normalize::TermId> summand) -> ListFrame {
    const auto [k, operand] = summand;
    if (!listed.insert(k.value).second) {
      co_return std::monostate{};
    }
    if (const std::optional<NodeId> through = met.at(k.value).through) {
      const ENode &sum = graph.node(*through);
      for (std::size_t i = 0; i < sum.children.size(); ++i) {
        co_await std::pair(graph.find(sum.children[i]), graph.terms().at(sum.term).operands[i]);
      }
      co_return std::monostate{};
    }
    out.summands.push_back(Summand{.k = k, .copies = copies.at(k.value), .term = operand});
    co_return std::monostate{};
  };
  for (const auto &[k, operand] : top) {
    (void)ListFrame::run(std::pair(k, operand), list);
  }
  return out;
}

} // namespace marble::saturate
