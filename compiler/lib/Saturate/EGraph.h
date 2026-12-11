#pragma once

// The e-graph: a C++ structure over normalization's hash-consed matrix terms (Normalize/Terms.h) rather than an MLIR
// dialect, since MLIR's rewrite drivers commit to one factorization. An e-node is an operator, its attributes, the
// families its indices read, and its child e-classes; an e-class holds the e-nodes known equal, all under the same
// families.
//
// Binders work as in normalization's terms: a family's body reads its index by name, and a term stands for the same
// matrix wherever the families its indices name have the same names, shapes and kinds, so it is one node there and two
// nodes where they differ (otherwise a body read under Range 3 and under Range 5 would be one class). This was chosen
// instead of slotted e-graphs' first-class binders. The seeds are M and NF(M), merged; an exploration rule adds its
// result to its input's class. Congruence is restored after every merge (egg's rebuild: the nodes that use a merged
// class are keyed again, from a worklist). Two nodes of one key both stay in their class: each is read through the
// term it was made from (its operands as written), which the key does not hold.

#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Normalize/Queries.h"
#include "Normalize/Terms.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/SaveAndRestore.h"

namespace marble::saturate {

struct ClassId {
  std::uint32_t value = 0;
  friend bool operator==(ClassId, ClassId) = default;
  friend auto operator<=>(ClassId, ClassId) = default;
  static constexpr std::uint64_t kWords = 1; // its value, where it is kept (Support/KeptWords.h)
};
struct NodeId {
  std::uint32_t value = 0;
  friend bool operator==(NodeId, NodeId) = default;
  friend auto operator<=>(NodeId, NodeId) = default;
};

// A node: the term it was made from (constructions read a comprehension's body, variables and type through it), the
// families its indices read (outermost first, the nearest of each name), and its operands as classes.
struct ENode {
  normalize::TermId term;
  normalize::Kind kind = normalize::Kind::comp;
  normalize::Env scope;
  std::vector<ClassId> children;
};

class EGraph {
public:
  explicit EGraph(normalize::Terms &terms);

  // The class of t under the families `env` (outermost first), its subterms added with it, each once under the
  // families its indices name.
  ClassId add(normalize::TermId t, const normalize::Env &env);
  // Ask before inserting each new node. An incomplete import has no class for its uninserted root.
  std::optional<ClassId> addWithinLimit(normalize::TermId t, const normalize::Env &env,
                                        llvm::function_ref<bool()> canAddNode);
  [[nodiscard]] std::optional<ClassId> classOf(normalize::TermId t, const normalize::Env &env) const;
  // The class of a node the graph holds with these children (found), if any: no node is added.
  [[nodiscard]] std::optional<ClassId> holding(const ENode &node) const;
  // Records that t, under the families `env`, is a spelling of c that adds no node (Exploration::adds): classOf(t)
  // answers c. Where t reads other families than c's nodes, or has a class already, nothing is recorded.
  void alias(normalize::TermId t, const normalize::Env &env, ClassId c);
  // Records that a and b are equal: where they are under the same families, one class with congruence restored, and
  // that class returned. Otherwise nullopt and no merge: a term and its normal form, or an exploration rule's result,
  // may read fewer families (an indicator folded away by range, a group of like terms of total 0 dropped), so they are
  // equal but cannot share a class, whose nodes share one scope.
  std::optional<ClassId> merge(ClassId a, ClassId b);
  [[nodiscard]] ClassId find(ClassId c) const;

  // The observer is called with the classes that joined, the surviving class first.
  mlir::LogicalResult observeMerges(llvm::function_ref<void(ClassId, ClassId)> observer,
                                    llvm::function_ref<mlir::LogicalResult()> run) {
    const llvm::SaveAndRestore listening(mergeObserver_, observer);
    return run();
  }

  using Nodes = std::ranges::subrange<std::list<NodeId>::const_iterator, std::list<NodeId>::const_iterator,
                                      std::ranges::subrange_kind::sized>;
  [[nodiscard]] Nodes nodes(ClassId c) const { return Nodes(members_[find(c).value]); }
  // Both endpoints remain valid when the ordered class joins another class.
  struct MemberSnapshot {
    std::list<NodeId>::const_iterator first;
    std::list<NodeId>::const_iterator last;
  };
  void newMembers(ClassId owner, std::optional<MemberSnapshot> &previous,
                  llvm::function_ref<void(NodeId, bool beforePrevious)> read) const;
  // The nodes of c one of each key: two nodes of one key differ only in their terms' written operands, so a reader that
  // reads a node's operands by their classes alone reads both alike. The one the hash-cons holds for the key is
  // offered; a node that held an earlier key of the same nodes and was not keyed again since may be offered beside it
  // (read twice, never missed).
  [[nodiscard]] auto nodesOnePerKey(ClassId c) const {
    return llvm::make_filter_range(nodes(c), [this](NodeId n) { return !sharesAKey_[n.value]; });
  }
  [[nodiscard]] Nodes users(ClassId c) const { return Nodes(users_[find(c).value]); }
  // Of c's users, those rebuild() keys again when c changes: one of each key, each listed once.
  [[nodiscard]] Nodes usersKeyedAgain(ClassId c) const { return Nodes(oneUserPerKey_[find(c).value]); }
  [[nodiscard]] const ENode &node(NodeId n) const { return nodes_[n.value]; }
  [[nodiscard]] ClassId classOf(NodeId n) const { return find(nodeClass_[n.value]); }
  // The families its nodes' indices read.
  [[nodiscard]] const normalize::Env &env(ClassId c) const {
    return nodes_[members_[find(c).value].front().value].scope;
  }
  // Equal guards as support: [not c] and 1 - [c] inside a product or quotient have one key.
  // The individual enodes remain available to constructions that recognize their written forms.
  [[nodiscard]] std::optional<std::uint32_t> guardedSupport(math::ExprId entry);
  [[nodiscard]] normalize::Terms &terms() const { return terms_; }
  // The classes, in id order.
  [[nodiscard]] std::vector<ClassId> classes() const;
  [[nodiscard]] std::size_t memberEntriesWritten() const { return memberEntriesWritten_; }
  [[nodiscard]] std::size_t revision() const { return revision_; }
  [[nodiscard]] std::size_t nodeCount() const { return nodes_.size(); }
  // The ids made so far: a class made later has an id past them (ids are given in order, merges keep the older).
  [[nodiscard]] std::uint32_t idCount() const { return static_cast<std::uint32_t>(parent_.size()); }
  // The class graph's strongly connected components (an edge from a class to each child of its nodes), every
  // component after the components it reaches: the order selection computes them in.
  [[nodiscard]] const std::vector<std::vector<ClassId>> &components() const;
  [[nodiscard]] llvm::ArrayRef<ClassId> cyclicComponent(ClassId member) const;

  // A family as a node's key reads it: its index's name, its shape (uniqued, by address as an integer, so that keys
  // compare by a total order), and whether it is a Σ.
  using ScopeKey = std::vector<std::tuple<std::string, std::uintptr_t, bool>>;

private:
  struct Components {
    std::vector<std::vector<ClassId>> ordered;
    llvm::DenseMap<std::uint32_t, std::size_t> cyclic;
  };
  [[nodiscard]] Components findComponents() const;
  mutable std::optional<Components> components_;

  // What makes two nodes one: the operator and the term's attributes, the families, and the classes of its operands.
  using Key = std::tuple<int, std::uintptr_t, std::uint32_t, std::string, std::string, std::string, std::uintptr_t,
                         ScopeKey, std::vector<std::uint32_t>>;
  [[nodiscard]] Key keyOf(const ENode &n) const;
  [[nodiscard]] static ScopeKey scopeKey(const normalize::Env &scope);
  std::optional<ClassId> fresh(ENode node, llvm::function_ref<bool()> canAddNode);
  // The union of two classes, the older keeping its id; its nodes' users are keyed again by rebuild().
  ClassId unite(ClassId a, ClassId b);
  void rebuild();

  normalize::Terms &terms_;
  math::Formulas &formulas_;
  std::map<std::pair<math::FormulaOp, std::vector<std::uint64_t>>, std::uint32_t> guardForms_;
  llvm::DenseMap<std::uint32_t, std::optional<std::uint32_t>> guardedSupport_;
  std::map<Key, ClassId> guardedClasses_;
  std::vector<ENode> nodes_;
  llvm::function_ref<void(ClassId, ClassId)> mergeObserver_;
  std::vector<ClassId> nodeClass_; // by node, possibly stale: find() it
  llvm::BitVector sharesAKey_;     // by node, at its last keying: the hash-cons holds another node for its key
  mutable std::vector<std::uint32_t> parent_; // union-find over classes, paths compressed by find
  // Splice whole ordered lists in constant time. Owning lists keep member iterators valid across merges,
  // so a reader can resume at either endpoint of its previous range.
  std::size_t memberEntriesWritten_ = 0;
  std::size_t revision_ = 0;
  std::vector<std::list<NodeId>> members_; // by canonical class
  std::vector<std::list<NodeId>> users_;   // by canonical class: the nodes that have it as a child
  // By canonical class: of its users, one of each key, each listed once, the ones rebuild() keys again.
  std::vector<std::list<NodeId>> oneUserPerKey_;
  std::vector<ClassId> pending_; // the classes merged since the last rebuild
  std::map<Key, NodeId> index_;  // the hash-cons, keyed canonically (and by keys gone stale)
  // A term imported under the families its indices name.
  std::map<std::pair<std::uint32_t, ScopeKey>, ClassId> imported_;
};

} // namespace marble::saturate
