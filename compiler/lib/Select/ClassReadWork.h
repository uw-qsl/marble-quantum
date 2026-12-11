#pragma once

#include "Saturate/EGraph.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::select {

// A class has a reading when one eligible member can answer. A member in a cycle waits for its own children.
// Becoming readable visits each waiting edge once. Members still waiting when the queue empties have no acyclic
// witness through this reader.
class ClassReadWork {
public:
  ClassReadWork(const saturate::EGraph &graph, llvm::ArrayRef<saturate::ClassId> component, std::size_t &edges)
      : graph_(graph), edges_(edges) {
    for (const auto member : component) {
      classes_.insert(member.value);
    }
  }

  void add(saturate::NodeId node, bool readsChildren, llvm::function_ref<bool(saturate::ClassId)> alreadyAnswered) {
    std::size_t pending = 0;
    if (readsChildren) {
      for (const auto child : graph_.node(node).children) {
        ++edges_;
        const auto root = graph_.find(child);
        if (classes_.contains(root.value) && !alreadyAnswered(root)) {
          waiting_[root.value].push_back(node);
          ++pending;
        }
      }
    }
    if (pending == 0) {
      ready_.push_back(node);
    } else {
      counts_.try_emplace(node.value, pending);
    }
  }

  [[nodiscard]] std::optional<saturate::NodeId> next() {
    if (next_ == ready_.size()) {
      return std::nullopt;
    }
    return ready_[next_++];
  }

  void answered(saturate::ClassId owner) {
    const auto at = waiting_.find(owner.value);
    if (at == waiting_.end()) {
      return;
    }
    for (const auto node : at->second) {
      ++edges_;
      if (--counts_.at(node.value) == 0) {
        ready_.push_back(node);
      }
    }
    waiting_.erase(at);
  }

  [[nodiscard]] bool blocked(saturate::NodeId node) const {
    const auto at = counts_.find(node.value);
    return at != counts_.end() && at->second != 0;
  }

private:
  const saturate::EGraph &graph_;
  std::size_t &edges_;
  llvm::DenseSet<std::uint32_t> classes_;
  llvm::DenseMap<std::uint32_t, llvm::SmallVector<saturate::NodeId, 2>> waiting_;
  llvm::DenseMap<std::uint32_t, std::size_t> counts_;
  llvm::SmallVector<saturate::NodeId> ready_;
  std::size_t next_ = 0;
};

} // namespace marble::select
