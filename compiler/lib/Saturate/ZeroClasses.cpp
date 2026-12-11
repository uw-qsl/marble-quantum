// The classes decided to be the zero matrix (ZeroClasses.h).

#include "ZeroClasses.h"

#include <set>

#include "marble/math/Canonical.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::saturate {
namespace {

using normalize::Kind;

// A comprehension whose weight is the zero polynomial in its scope: decided by the canonical form (brackets range
// analysis proves 0 included; Queries::valueIsZero); an error or a larger form is not zero.
bool zeroWeight(Seeded &seeded, const ENode &node) {
  const normalize::Term &comp = seeded.terms->at(node.term);
  const mlir::FailureOr<bool> zero = seeded.queries->valueIsZero(comp, node.scope, comp.formula);
  return mlir::succeeded(zero) && *zero;
}

bool zeroFactor(Seeded &seeded, const normalize::Term &scale) {
  math::Context &ctx = seeded.queries->context();
  auto &formulas = seeded.queries->formulas();
  const auto &value = math::node(formulas, scale.formula);
  if (value.op == math::FormulaOp::integer || value.op == math::FormulaOp::rational) {
    return value.number.is_zero();
  }
  return math::canonical_zero(ctx, formulas, scale.formula).value_or(false);
}

} // namespace

mlir::LogicalResult markZeroClasses(Seeded &seeded) {
  const EGraph &graph = *seeded.graph;
  const auto classes = graph.classes();
  llvm::SmallVector<ClassId> pending;
  std::vector<bool> zero(graph.idCount(), false);
  const auto mark = [&](ClassId c) {
    zero[c.value] = true;
    seeded.zero.insert(c.value);
    pending.push_back(c);
  };
  for (const auto id : seeded.zero) {
    const ClassId c = graph.find(ClassId{id});
    if (!zero[c.value]) {
      zero[c.value] = true;
      pending.push_back(c);
    }
  }

  // One notification per operand occurrence, including multiple occurrences of the same child.
  std::vector<std::size_t> zeroOperands(graph.nodeCount(), 0);
  const auto notifyUsers = [&] {
    while (!pending.empty()) {
      const ClassId changed = pending.pop_back_val();
      for (const NodeId user : graph.users(changed)) {
        const ClassId c = graph.classOf(user);
        if (zero[c.value]) {
          continue;
        }
        const ENode &node = graph.node(user);
        if (node.kind != Kind::add || ++zeroOperands[user.value] == node.children.size()) {
          mark(c);
        }
      }
    }
  };
  for (const ClassId c : pending) {
    seeded.zero.insert(c.value);
  }
  notifyUsers();

  for (const ClassId c : classes) {
    if (zero[c.value]) {
      continue;
    }
    for (const NodeId n : graph.nodes(c)) {
      const ENode &node = graph.node(n);
      if ((node.kind == Kind::comp && zeroWeight(seeded, node)) ||
          (node.kind == Kind::scale && zeroFactor(seeded, seeded.terms->at(node.term))) ||
          (node.kind == Kind::add && node.children.empty())) {
        mark(c);
        notifyUsers();
        break;
      }
    }
  }
  return mlir::success();
}

bool isZeroClass(const Seeded &seeded, ClassId c) { return seeded.zero.contains(seeded.graph->find(c).value); }

void markZeroClass(Seeded &seeded, ClassId c) {
  const EGraph &graph = *seeded.graph;
  llvm::SmallVector<ClassId> pending{graph.find(c)};
  while (!pending.empty()) {
    const ClassId k = graph.find(pending.pop_back_val());
    if (!seeded.zero.insert(k.value).second) {
      continue;
    }
    seeded.zeroLog.push_back(k.value);
    for (const NodeId user : graph.users(k)) {
      const ClassId owner = graph.classOf(user);
      if (isZeroClass(seeded, owner)) {
        continue;
      }
      const ENode &node = graph.node(user);
      if (node.kind != Kind::add ||
          llvm::all_of(node.children, [&](ClassId child) { return isZeroClass(seeded, child); })) {
        pending.push_back(owner);
      }
    }
  }
}

namespace {

// The group with its members found (members that joined added up) and without zero coefficients.
Combination foundGroup(const Seeded &seeded, std::size_t index) {
  Combination out;
  for (const auto &[member, coefficient] : seeded.zeroGroups[index]) {
    out[seeded.graph->find(ClassId{member}).value] += coefficient;
  }
  std::erase_if(out, [](const auto &entry) { return entry.second.is_zero(); });
  return out;
}

} // namespace

void recordZeroGroup(Seeded &seeded, const Combination &group) {
  if (group.empty()) {
    return;
  }
  if (group.size() == 1) {
    markZeroClass(seeded, ClassId{group.begin()->first});
    return;
  }
  if (holdsZeroGroup(seeded, group)) { // a multiple of one recorded already
    return;
  }
  const std::uint32_t newest = group.rbegin()->first;
  const std::size_t index = seeded.zeroGroups.size();
  seeded.zeroGroupsByNewest[seeded.graph->find(ClassId{newest}).value].push_back(index);
  for (const auto &entry : group) {
    seeded.zeroGroupsByMember[seeded.graph->find(ClassId{entry.first}).value].push_back(index);
  }
  seeded.zeroGroups.emplace_back(group.begin(), group.end());
}

bool holdsZeroGroup(const Seeded &seeded, const Combination &combination) {
  for (const auto &[member, coefficient] : combination) {
    const auto listed = seeded.zeroGroupsByNewest.find(member);
    if (listed == seeded.zeroGroupsByNewest.end()) {
      continue;
    }
    for (const std::size_t index : listed->second) {
      const Combination group = foundGroup(seeded, index);
      const auto newest = group.find(member);
      if (newest == group.end()) {
        continue;
      }
      const auto multiple = math::divide(coefficient, newest->second);
      if (!multiple || multiple->is_zero()) {
        continue;
      }
      if (llvm::all_of(group, [&](const auto &entry) {
            const auto held = combination.find(entry.first);
            return held != combination.end() && held->second == *multiple * entry.second;
          })) {
        return true;
      }
    }
  }
  return false;
}

void zeroClassesJoined(Seeded &seeded, ClassId keep, ClassId gone) {
  if (const auto listed = seeded.zeroGroupsByNewest.find(gone.value); listed != seeded.zeroGroupsByNewest.end()) {
    std::vector<std::size_t> moved = std::move(listed->second);
    seeded.zeroGroupsByNewest.erase(listed);
    auto &into = seeded.zeroGroupsByNewest[keep.value];
    into.insert(into.end(), moved.begin(), moved.end());
  }
  // A group that held both classes now holds them as one: left with a single class, that class is the zero matrix
  // (a combination of one class is, as recordZeroGroup says). Only such a group can have shrunk at this join.
  std::vector<std::size_t> shrunk;
  if (const auto listed = seeded.zeroGroupsByMember.find(gone.value); listed != seeded.zeroGroupsByMember.end()) {
    std::vector<std::size_t> moved = std::move(listed->second);
    seeded.zeroGroupsByMember.erase(listed);
    auto &into = seeded.zeroGroupsByMember[keep.value];
    const std::set<std::size_t> kept(into.begin(), into.end());
    for (const std::size_t index : moved) {
      if (kept.contains(index)) {
        shrunk.push_back(index);
      }
    }
    into.insert(into.end(), moved.begin(), moved.end());
  }
  for (const std::size_t index : shrunk) {
    if (const Combination group = foundGroup(seeded, index); group.size() == 1) {
      markZeroClass(seeded, ClassId{group.begin()->first});
    }
  }
  // Zero on one side only: the users of the other side are told again, from the joined class.
  if (seeded.zero.contains(keep.value) != seeded.zero.contains(gone.value)) {
    seeded.zero.erase(keep.value);
    markZeroClass(seeded, keep);
  }
}

} // namespace marble::saturate
