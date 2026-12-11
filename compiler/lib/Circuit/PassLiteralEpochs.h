#pragma once

// Maps from literals to epochs, for the uncontrol pass (PassesUncontrol.cpp): what a qubit's value implies, each
// literal (a qubit's value, by id) recorded with the epoch its qubit had then. Many qubits' maps share most of their
// entries: a carry extends its inputs' maps, and two carries forked from one share everything before the fork.
//
// A map is a big-endian Patricia trie (Morrison 1968; Okasaki and Gill, "Fast Mergeable Integer Maps", 1998), whose
// shape depends only on its entries, and its nodes are hash-consed (Ershov 1958; Filliâtre and Conchon, "Type-Safe
// Modular Hash-Consing", 2006): two equal maps are one node. So the union and the intersection of two maps return a
// shared subtree as it is without reading it, and cost O(d · log L) for d literals on which the maps differ, out of
// L literal ids, where a walk of one map costs its size. (A sorted tree such as llvm::ImmutableMap takes its shape
// from the order of its insertions, so equal maps built apart share no node, and it offers no union.) A node is freed
// once no map holds it, as llvm::ImmutableMap frees its own: what stays alive is what the live maps hold.

#include <cstdint>
#include <optional>

#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/RecyclingAllocator.h"

namespace marble::circuit::passes {

class LiteralEpochMaps;

// A map from literal ids to epochs, made by one LiteralEpochMaps, which must outlive it. Equal maps of one
// LiteralEpochMaps are equal handles. Example: {3: 0, 5: 2} records literal 3 at epoch 0 and literal 5 at epoch 2.
class LiteralEpochMap {
public:
  LiteralEpochMap() = default;
  LiteralEpochMap(const LiteralEpochMap &other);
  LiteralEpochMap(LiteralEpochMap &&other) noexcept;
  LiteralEpochMap &operator=(const LiteralEpochMap &other);
  LiteralEpochMap &operator=(LiteralEpochMap &&other) noexcept;
  ~LiteralEpochMap();

  [[nodiscard]] bool empty() const { return root_ == nullptr; }
  // The epoch the map records for the literal, if any.
  [[nodiscard]] std::optional<std::uint64_t> epochOf(std::uint64_t literal) const;
  friend bool operator==(const LiteralEpochMap &a, const LiteralEpochMap &b) { return a.root_ == b.root_; }

private:
  friend class LiteralEpochMaps;
  struct Node;
  // A handle that holds `root`.
  LiteralEpochMap(LiteralEpochMaps &maps, const Node *root);
  static std::optional<std::uint64_t> epochIn(const Node *root, std::uint64_t literal);
  void release();

  LiteralEpochMaps *maps_ = nullptr;
  const Node *root_ = nullptr;
};

// A leaf (`branchingBit` 0): one literal, `prefix`, and its epoch. A branch: its literals agree on the bits above
// `branchingBit`, a power of two (`prefix`, its bits from `branchingBit` down 0), and differ at it: `zero` holds those
// with that bit 0, `one` those with it 1, and neither is empty. Fixed once made, but for the count of its holders
// (the branches over it and the handles of it) and the mark `anyCurrent` sets.
struct LiteralEpochMap::Node : llvm::FoldingSetNode {
  Node(std::uint64_t prefix, std::uint64_t branchingBit, std::uint64_t epoch, const Node *zero, const Node *one)
      : prefix(prefix), branchingBit(branchingBit), epoch(epoch), zero(zero), one(one) {}
  [[nodiscard]] bool isLeaf() const { return branchingBit == 0; }
  void Profile(llvm::FoldingSetNodeID &id) const; // NOLINT(readability-identifier-naming): the name FoldingSet calls

  std::uint64_t prefix;
  std::uint64_t branchingBit;
  std::uint64_t epoch;
  const Node *zero;
  const Node *one;
  mutable std::uint64_t holders = 0;
  mutable bool noEntryCurrent = false;
};

// Makes, shares and frees the maps' nodes. The operations count their work in `steps`: one for an entry added (a walk
// of at most the trie's depth, 65 nodes for 64-bit literals), one for each pair of subtrees the union or the
// intersection opens, and one for each node `anyCurrent` opens.
class LiteralEpochMaps {
public:
  explicit LiteralEpochMaps(std::uint64_t &steps) : steps_(steps) {}
  LiteralEpochMaps(const LiteralEpochMaps &) = delete;
  LiteralEpochMaps &operator=(const LiteralEpochMaps &) = delete;
  LiteralEpochMaps(LiteralEpochMaps &&) = delete;
  LiteralEpochMaps &operator=(LiteralEpochMaps &&) = delete;
  ~LiteralEpochMaps() = default;

  // The map with the literal recorded at the later of its epoch there and `epoch`.
  [[nodiscard]] LiteralEpochMap withEntry(const LiteralEpochMap &map, std::uint64_t literal, std::uint64_t epoch);
  // Every literal of either map, at the later epoch where both record it.
  [[nodiscard]] LiteralEpochMap united(const LiteralEpochMap &a, const LiteralEpochMap &b);
  // The literals both maps record at the same epoch.
  [[nodiscard]] LiteralEpochMap agreed(const LiteralEpochMap &a, const LiteralEpochMap &b);

  // Whether some entry of the map is current: `isCurrent(literal, epoch)`. An entry is current while its qubit has not
  // been written since that epoch, so one found not current never is again, while this object lives: a subtree found
  // with no current entry is marked and never read again. Every call must pass that same test.
  [[nodiscard]] bool anyCurrent(const LiteralEpochMap &map,
                                llvm::function_ref<bool(std::uint64_t literal, std::uint64_t epoch)> isCurrent);

  // The nodes alive: those the live maps hold, shared ones once.
  [[nodiscard]] std::uint64_t nodesAlive() const { return nodesAlive_; }

private:
  friend class LiteralEpochMap;
  using Node = LiteralEpochMap::Node;
  // The one node with these fields (FoldingSet: a node is made once, then found), holding its sides.
  const Node *made(std::uint64_t prefix, std::uint64_t branchingBit, std::uint64_t epoch, const Node *zero,
                   const Node *one);
  const Node *leaf(std::uint64_t literal, std::uint64_t epoch);
  // The branch with these sides, `branch` itself where they are its own.
  const Node *rebuilt(const Node *branch, const Node *zero, const Node *one);
  // The branch over two tries whose literals differ above both their branching bits.
  const Node *joined(const Node *a, const Node *b);
  const Node *withLeaf(const Node *map, const Node *entry);
  const Node *united(const Node *a, const Node *b);
  const Node *agreed(const Node *a, const Node *b);
  bool anyCurrent(const Node *map, llvm::function_ref<bool(std::uint64_t literal, std::uint64_t epoch)> isCurrent);
  // One holder of `node` fewer: frees it when none is left, and so on down what only it held.
  void release(const Node *node);

  std::uint64_t &steps_;
  std::uint64_t nodesAlive_ = 0;
  llvm::RecyclingAllocator<llvm::BumpPtrAllocator, Node> nodes_;
  llvm::FoldingSet<Node> unique_;
};

} // namespace marble::circuit::passes
