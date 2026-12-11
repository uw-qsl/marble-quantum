// The maps of PassLiteralEpochs.h. Each recursive call below goes one level down a trie, and each level branches on a
// lower bit of a 64-bit literal than the level above, so no chain of calls is deeper than 65, whatever the circuit.

#include "PassLiteralEpochs.h"

#include <bit>
#include <memory>
#include <utility>

#include "llvm/ADT/SmallVector.h"

namespace marble::circuit::passes {
namespace {

// The bits of `literal` above `bit` (a power of two); the others 0.
std::uint64_t bitsAbove(std::uint64_t literal, std::uint64_t bit) { return literal & ~(bit | (bit - 1)); }
bool hasBit(std::uint64_t literal, std::uint64_t bit) { return (literal & bit) != 0; }

void profileOf(llvm::FoldingSetNodeID &id, std::uint64_t prefix, std::uint64_t branchingBit, std::uint64_t epoch,
               const void *zero, const void *one) {
  id.AddInteger(prefix);
  id.AddInteger(branchingBit);
  id.AddInteger(epoch);
  id.AddPointer(zero);
  id.AddPointer(one);
}

} // namespace

void LiteralEpochMap::Node::Profile(llvm::FoldingSetNodeID &id) const {
  profileOf(id, prefix, branchingBit, epoch, zero, one);
}

LiteralEpochMap::LiteralEpochMap(LiteralEpochMaps &maps, const Node *root) : maps_(&maps), root_(root) {
  if (root_ != nullptr) {
    ++root_->holders;
  }
}

LiteralEpochMap::LiteralEpochMap(const LiteralEpochMap &other) : maps_(other.maps_), root_(other.root_) {
  if (root_ != nullptr) {
    ++root_->holders;
  }
}

LiteralEpochMap::LiteralEpochMap(LiteralEpochMap &&other) noexcept
    : maps_(other.maps_), root_(std::exchange(other.root_, nullptr)) {}

LiteralEpochMap &LiteralEpochMap::operator=(const LiteralEpochMap &other) {
  if (this == &other) {
    return *this;
  }
  if (other.root_ != nullptr) {
    ++other.root_->holders; // before this map lets go of its own, which may be the same node
  }
  release();
  maps_ = other.maps_;
  root_ = other.root_;
  return *this;
}

LiteralEpochMap &LiteralEpochMap::operator=(LiteralEpochMap &&other) noexcept {
  if (this != &other) {
    release();
    maps_ = other.maps_;
    root_ = std::exchange(other.root_, nullptr);
  }
  return *this;
}

LiteralEpochMap::~LiteralEpochMap() { release(); }

void LiteralEpochMap::release() {
  if (root_ != nullptr) {
    maps_->release(root_);
    root_ = nullptr;
  }
}

std::optional<std::uint64_t> LiteralEpochMap::epochOf(std::uint64_t literal) const { return epochIn(root_, literal); }

std::optional<std::uint64_t> LiteralEpochMap::epochIn(const Node *root, std::uint64_t literal) {
  const Node *node = root;
  while (node != nullptr && !node->isLeaf()) {
    if (bitsAbove(literal, node->branchingBit) != node->prefix) {
      return std::nullopt;
    }
    node = hasBit(literal, node->branchingBit) ? node->one : node->zero;
  }
  if (node != nullptr && node->prefix == literal) {
    return node->epoch;
  }
  return std::nullopt;
}

LiteralEpochMap LiteralEpochMaps::withEntry(const LiteralEpochMap &map, std::uint64_t literal, std::uint64_t epoch) {
  ++steps_;
  if (const std::optional<std::uint64_t> recorded = map.epochOf(literal); recorded && *recorded >= epoch) {
    return map;
  }
  return {*this, withLeaf(map.root_, leaf(literal, epoch))};
}

LiteralEpochMap LiteralEpochMaps::united(const LiteralEpochMap &a, const LiteralEpochMap &b) {
  return {*this, united(a.root_, b.root_)};
}

LiteralEpochMap LiteralEpochMaps::agreed(const LiteralEpochMap &a, const LiteralEpochMap &b) {
  return {*this, agreed(a.root_, b.root_)};
}

bool LiteralEpochMaps::anyCurrent(const LiteralEpochMap &map,
                                  llvm::function_ref<bool(std::uint64_t literal, std::uint64_t epoch)> isCurrent) {
  return anyCurrent(map.root_, isCurrent);
}

auto LiteralEpochMaps::made(std::uint64_t prefix, std::uint64_t branchingBit, std::uint64_t epoch, const Node *zero,
                            const Node *one) -> const Node * {
  llvm::FoldingSetNodeID id;
  profileOf(id, prefix, branchingBit, epoch, zero, one);
  void *insertAt = nullptr;
  if (const Node *found = unique_.FindNodeOrInsertPos(id, insertAt)) {
    return found;
  }
  Node *node = std::construct_at(nodes_.Allocate(), prefix, branchingBit, epoch, zero, one);
  for (const Node *side : {zero, one}) {
    if (side != nullptr) {
      ++side->holders;
    }
  }
  unique_.InsertNode(node, insertAt);
  ++nodesAlive_;
  return node;
}

void LiteralEpochMaps::release(const Node *node) {
  if (--node->holders != 0) {
    return;
  }
  llvm::SmallVector<const Node *, 8> unheld{node};
  while (!unheld.empty()) {
    const Node *next = unheld.pop_back_val();
    for (const Node *side : {next->zero, next->one}) {
      if (side != nullptr && --side->holders == 0) {
        unheld.push_back(side);
      }
    }
    auto *freed = const_cast<Node *>(next); // made mutable by `made`; the maps see their nodes const
    unique_.RemoveNode(freed);
    std::destroy_at(freed);
    nodes_.Deallocate(freed);
    --nodesAlive_;
  }
}

auto LiteralEpochMaps::leaf(std::uint64_t literal, std::uint64_t epoch) -> const Node * {
  return made(literal, 0, epoch, nullptr, nullptr);
}

auto LiteralEpochMaps::rebuilt(const Node *branch, const Node *zero, const Node *one) -> const Node * {
  if (zero == branch->zero && one == branch->one) {
    return branch;
  }
  return made(branch->prefix, branch->branchingBit, 0, zero, one);
}

auto LiteralEpochMaps::joined(const Node *a, const Node *b) -> const Node * {
  const std::uint64_t bit = std::bit_floor(a->prefix ^ b->prefix);
  const bool aHasBit = hasBit(a->prefix, bit);
  return made(bitsAbove(a->prefix, bit), bit, 0, aHasBit ? b : a, aHasBit ? a : b);
}

// NOLINTNEXTLINE(misc-no-recursion): one level per trie level, each on a lower bit of a 64-bit literal: at most 65
auto LiteralEpochMaps::withLeaf(const Node *map, const Node *entry) -> const Node * {
  if (map == nullptr) {
    return entry;
  }
  if (map->isLeaf()) {
    if (map->prefix != entry->prefix) {
      return joined(map, entry);
    }
    return map->epoch >= entry->epoch ? map : entry;
  }
  if (bitsAbove(entry->prefix, map->branchingBit) != map->prefix) {
    return joined(map, entry);
  }
  if (hasBit(entry->prefix, map->branchingBit)) {
    return rebuilt(map, map->zero, withLeaf(map->one, entry));
  }
  return rebuilt(map, withLeaf(map->zero, entry), map->one);
}

// NOLINTNEXTLINE(misc-no-recursion): one level per trie level, each on a lower bit of a 64-bit literal: at most 65
auto LiteralEpochMaps::united(const Node *a, const Node *b) -> const Node * {
  ++steps_;
  if (a == b || b == nullptr) {
    return a;
  }
  if (a == nullptr) {
    return b;
  }
  if (a->isLeaf()) {
    return withLeaf(b, a);
  }
  if (b->isLeaf()) {
    return withLeaf(a, b);
  }
  if (a->branchingBit == b->branchingBit && a->prefix == b->prefix) {
    const Node *zero = united(a->zero, b->zero);
    const Node *one = united(a->one, b->one);
    return rebuilt(a, zero, one);
  }
  if (a->branchingBit > b->branchingBit && bitsAbove(b->prefix, a->branchingBit) == a->prefix) {
    return hasBit(b->prefix, a->branchingBit) ? rebuilt(a, a->zero, united(a->one, b))
                                              : rebuilt(a, united(a->zero, b), a->one);
  }
  if (b->branchingBit > a->branchingBit && bitsAbove(a->prefix, b->branchingBit) == b->prefix) {
    return hasBit(a->prefix, b->branchingBit) ? rebuilt(b, b->zero, united(a, b->one))
                                              : rebuilt(b, united(a, b->zero), b->one);
  }
  return joined(a, b);
}

// NOLINTNEXTLINE(misc-no-recursion): one level per trie level, each on a lower bit of a 64-bit literal: at most 65
auto LiteralEpochMaps::agreed(const Node *a, const Node *b) -> const Node * {
  ++steps_;
  if (a == b) {
    return a;
  }
  if (a == nullptr || b == nullptr) {
    return nullptr;
  }
  if (a->isLeaf()) {
    return LiteralEpochMap::epochIn(b, a->prefix) == a->epoch ? a : nullptr;
  }
  if (b->isLeaf()) {
    return LiteralEpochMap::epochIn(a, b->prefix) == b->epoch ? b : nullptr;
  }
  if (a->branchingBit == b->branchingBit && a->prefix == b->prefix) {
    const Node *zero = agreed(a->zero, b->zero);
    const Node *one = agreed(a->one, b->one);
    if (zero == nullptr || one == nullptr) {
      return zero == nullptr ? one : zero; // a branch keeps two sides: one side alone is that side's trie
    }
    return rebuilt(a, zero, one);
  }
  if (a->branchingBit > b->branchingBit && bitsAbove(b->prefix, a->branchingBit) == a->prefix) {
    return agreed(hasBit(b->prefix, a->branchingBit) ? a->one : a->zero, b);
  }
  if (b->branchingBit > a->branchingBit && bitsAbove(a->prefix, b->branchingBit) == b->prefix) {
    return agreed(a, hasBit(a->prefix, b->branchingBit) ? b->one : b->zero);
  }
  return nullptr; // their literals differ above both branching bits: none in common
}

// NOLINTNEXTLINE(misc-no-recursion): one level per trie level, each on a lower bit of a 64-bit literal: at most 65
bool LiteralEpochMaps::anyCurrent(const Node *map,
                                  llvm::function_ref<bool(std::uint64_t literal, std::uint64_t epoch)> isCurrent) {
  if (map == nullptr || map->noEntryCurrent) {
    return false;
  }
  ++steps_;
  const bool current = map->isLeaf() ? isCurrent(map->prefix, map->epoch)
                                     : anyCurrent(map->zero, isCurrent) || anyCurrent(map->one, isCurrent);
  if (!current) {
    map->noEntryCurrent = true;
  }
  return current;
}

} // namespace marble::circuit::passes
