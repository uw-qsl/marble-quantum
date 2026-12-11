// A realization's whole inventory (Realization.h's inventoryOf): its registers as registersOf composes them, and the
// gate groups of every part under it, each under the controls the combinators above it add (Inventory.h's
// ControlsAdded), gathered in one walk where the whole inventory is asked.

#include <iterator>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"

#include "Combinators.h"

namespace marble::select {
namespace {

constexpr ControlsAdded kOwnGates{.makesIntolerant = true}; // a node's own gates, which no square branch skips

// What p's composition does to its part k: a product's left factor no longer on its sum's input; an LCU's branches one
// more control (a square one's tolerant flags none); a blocks term and a coupling's rest one more control, intolerant.
ControlsAdded addedToPart(const Realization &p, std::size_t k) {
  switch (p.op) {
  case Op::matmul:
    return k == 0 ? kOwnGates : ControlsAdded{};
  case Op::add: {
    const bool square = p.type.getRows() == p.type.getCols();
    return {.onTolerant = square ? 0U : 1U, .onIntolerant = 1, .makesIntolerant = !square};
  }
  case Op::blocks:
  case Op::coupled:
    return {.onTolerant = 1, .onIntolerant = 1, .makesIntolerant = true};
  case Op::leaf:
  case Op::kron:
  case Op::scale:
  case Op::sum:
  case Op::dsum:
    return {};
  }
  return {};
}

// p's parts in the order its circuit's inventory lists them: a product's right factor first, else as written.
std::size_t partInOrder(const Realization &p, std::size_t position) {
  return p.op == Op::matmul ? p.parts.size() - 1 - position : position;
}

// The gate groups of the nodes two parts use (a realization is shared, not a tree: a square's two factors are one
// realization), each gathered once, by node.
using SharedGroups = llvm::DenseMap<const Realization *, std::vector<GateGroup>>;

// A node's gate groups where they are made already: a leaf's, an inventory asked before (a blocks node's, for its
// peak), or a shared node's gathered; else null, and its parts are walked.
const std::vector<GateGroup> *madeGroups(const Realization &node, const SharedGroups &shared) {
  if (node.op == Op::leaf) {
    return &node.leaf->inventory.groups;
  }
  if (node.inventory.has_value()) {
    return &node.inventory->groups;
  }
  const auto known = shared.find(&node);
  return known != shared.end() ? &known->second : nullptr;
}

// The gate groups of `whole` and every part under it, under `change`, each merged into `groups` (its composition's
// order: the parts', an LCU's branch rotations, then its own; a node's made groups as they are), on an explicit stack.
void mergeEveryGroup(math::ExactExprs &x, MergedGroups &groups, const Realization &whole, ControlsAdded change,
                     const SharedGroups &shared) {
  struct Visit {
    const Realization *node;
    ControlsAdded change;
    std::size_t next = 0;
  };
  std::vector<Visit> pending{{.node = &whole, .change = change}};
  while (!pending.empty()) {
    Visit &top = pending.back();
    const Realization &node = *top.node;
    if (const std::vector<GateGroup> *made = madeGroups(node, shared)) {
      for (const GateGroup &g : *made) {
        groups.merge(x, top.change.applied(g));
      }
      pending.pop_back();
      continue;
    }
    if (top.next < node.parts.size()) {
      const std::size_t k = partInOrder(node, top.next++);
      const ControlsAdded inner = top.change.after(addedToPart(node, k));
      pending.push_back({.node = node.parts[k].get(), .change = inner});
      continue;
    }
    if (node.op == Op::add) {
      for (const GateGroup &g : branchRotations(
               x, angleOf(x, node),
               branchCopies(x, node, top.change.onIntolerant, top.change.onIntolerant - top.change.onTolerant))) {
        groups.merge(x, top.change.applied(g));
      }
    }
    const ControlsAdded own = top.change.after(kOwnGates);
    for (const GateGroup &g : node.own.groups) {
      groups.merge(x, own.applied(g));
    }
    pending.pop_back();
  }
}

// The gate groups of p's circuit, as a node's inventory joins its parts' (parts run in turn): its first part's groups
// as they are, under the change p makes to them, the other parts' merged in, an LCU's branch rotations added, its own
// gates merged. Made up from the last of its first parts whose groups are made (a leaf's, an inventory's, a shared
// node's), each other part's groups merged as one walk, so that a ⊗ or a @ of k factors, k prefixes deep, joins each
// group once rather than copying its prefix's groups at every factor.
std::vector<GateGroup> groupsUnder(math::ExactExprs &x, const Realization &p, const SharedGroups &shared) {
  std::vector<const Realization *> firstParts{&p}; // p, its first part, that part's first part, ...
  while (firstParts.size() == 1 || madeGroups(*firstParts.back(), shared) == nullptr) {
    firstParts.push_back(firstParts.back()->parts[partInOrder(*firstParts.back(), 0)].get());
  }
  MergedGroups groups(*madeGroups(*firstParts.back(), shared));
  for (auto node = std::next(firstParts.rbegin()); node != firstParts.rend(); ++node) {
    const Realization &q = **node;
    if (const ControlsAdded first = addedToPart(q, partInOrder(q, 0)); !first.addsNothing()) {
      groups.change([&](GateGroup &g) { g = first.applied(g); });
    }
    for (std::size_t position = 1; position < q.parts.size(); ++position) {
      const std::size_t k = partInOrder(q, position);
      mergeEveryGroup(x, groups, *q.parts[k], addedToPart(q, k), shared);
    }
    if (q.op == Op::add) { // added as they are, after the branches' groups
      for (const GateGroup &g : branchRotations(x, angleOf(x, q), branchCopies(x, q, 0, 0))) {
        groups.add(g);
      }
    }
    for (const GateGroup &g : q.own.groups) {
      groups.merge(x, kOwnGates.applied(g));
    }
  }
  return std::move(groups).release();
}

// The gate groups of p's whole circuit (p no leaf, its inventory not made): first those of each node under it that two
// parts use, children first (a node used once is walked where it is used), then p's. A part whose groups are made is
// read, not walked into: a blocks node over blocks asked before reads theirs rather than walking their parts again.
std::vector<GateGroup> circuitGroups(math::ExactExprs &x, const Realization &p) {
  const SharedGroups none;
  llvm::DenseMap<const Realization *, unsigned> uses;
  std::vector<const Realization *> childrenFirst;
  std::vector<std::pair<const Realization *, std::size_t>> pending{{&p, 0}};
  while (!pending.empty()) {
    auto &[node, next] = pending.back();
    if (next < node->parts.size()) {
      const Realization *part = node->parts[next++].get();
      if (++uses[part] == 1 && madeGroups(*part, none) == nullptr) {
        pending.emplace_back(part, 0);
      }
      continue;
    }
    childrenFirst.push_back(node);
    pending.pop_back();
  }
  SharedGroups shared;
  for (const Realization *node : childrenFirst) {
    if (uses.lookup(node) > 1) {
      shared.try_emplace(node, groupsUnder(x, *node, shared));
    }
  }
  return groupsUnder(x, p, shared);
}

} // namespace

const Inventory &inventoryOf(math::ExactExprs &x, const Realization &p) {
  if (p.inventory.has_value()) {
    return *p.inventory;
  }
  static const Inventory unavailable;
  if (x.context().meter_refused()) {
    return unavailable;
  }
  if (p.op == Op::leaf) {
    p.inventory = p.leaf->inventory;
    return *p.inventory;
  }
  const RegisterExpressions registers = registersOf(x, p);
  Inventory whole{.groups = circuitGroups(x, p),
                  .width = registers.width,
                  .ancillas = registers.ancillas,
                  .temporaries = registers.temporaries,
                  .beside = registers.beside};
  if (x.context().meter_refused()) { // a cut left expressions missing: a later price builds it again
    return unavailable;
  }
  p.inventory = std::move(whole);
  return *p.inventory;
}

} // namespace marble::select
