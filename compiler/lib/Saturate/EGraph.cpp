#include "EGraph.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <cassert>
#include <set>
#include <utility>

namespace marble::saturate {
namespace {

std::uintptr_t address(const void *p) { return reinterpret_cast<std::uintptr_t>(p); }

normalize::Env scopeOfTerm(normalize::Terms &terms, normalize::TermId t, const normalize::Env &env) {
  const std::set<std::string> &reads = terms.indices(t);
  normalize::Env scope; // the families its indices name, the nearest of each name
  for (const normalize::Family &f : env) {
    if (reads.contains(f.name)) {
      std::erase_if(scope, [&](const normalize::Family &g) { return g.name == f.name; });
      scope.push_back(f);
    }
  }
  return scope;
}

} // namespace

EGraph::EGraph(normalize::Terms &terms)
    : terms_(terms), formulas_(MarbleDialect::of(terms.here().getContext()).formulas()) {}

std::optional<std::uint32_t> EGraph::guardedSupport(math::ExprId entry) {
  using math::ExprId;
  using math::FormulaOp;
  using GuardForm = decltype(guardForms_)::key_type;
  struct Reading {
    ExprId expression;
    bool visitedFactors = false;
  };
  llvm::SmallVector<Reading> pending{{.expression = entry}};
  while (!pending.empty()) {
    const ExprId next = pending.back().expression;
    if (guardedSupport_.contains(next.value())) {
      pending.pop_back();
      continue;
    }
    const auto &node = math::node(formulas_, next);
    std::optional<GuardForm> key;
    if (const auto guard = math::as_guard_support(formulas_, next)) {
      if (guard->comparison) {
        const auto ordered = guard->comparison->with_ordered_operands();
        key.emplace(ordered.op, std::vector<std::uint64_t>{ordered.left.value(), ordered.right.value()});
      } else if (guard->negated) {
        key.emplace(FormulaOp::logical_not, std::vector<std::uint64_t>{guard->predicate.value()});
      }
    } else if (node.op == FormulaOp::mul || node.op == FormulaOp::quotient) {
      const auto factors = llvm::ArrayRef(node.args).take_front(node.op == FormulaOp::quotient ? 1 : node.args.size());
      if (!pending.back().visitedFactors) {
        pending.back().visitedFactors = true;
        for (ExprId factor : llvm::reverse(factors)) {
          if (!guardedSupport_.contains(factor.value())) {
            pending.push_back({.expression = factor});
          }
        }
        continue;
      }
      std::vector<std::uint64_t> arguments;
      arguments.reserve(node.args.size());
      bool guarded = false;
      for (std::size_t i = 0; i < node.args.size(); ++i) {
        const ExprId argument = node.args[i];
        const auto support = i < factors.size() ? guardedSupport_.find(argument.value())->second : std::nullopt;
        guarded |= support.has_value();
        arguments.push_back(support ? (std::uint64_t{*support} << 1U) | 1U : std::uint64_t{argument.value()} << 1U);
      }
      if (guarded) {
        key.emplace(node.op, std::move(arguments));
      }
    }
    std::optional<std::uint32_t> support;
    if (key) {
      support = guardForms_.try_emplace(std::move(*key), static_cast<std::uint32_t>(guardForms_.size())).first->second;
    }
    guardedSupport_.try_emplace(next.value(), support);
    pending.pop_back();
  }
  return guardedSupport_.find(entry.value())->second;
}

EGraph::ScopeKey EGraph::scopeKey(const normalize::Env &scope) {
  ScopeKey out;
  out.reserve(scope.size());
  for (const normalize::Family &f : scope) {
    out.emplace_back(f.name, address(f.shape.getAsOpaquePointer()), f.sum);
  }
  return out;
}

EGraph::Key EGraph::keyOf(const ENode &n) const {
  const normalize::Term &t = terms_.at(n.term);
  std::vector<std::uint32_t> children;
  children.reserve(n.children.size());
  for (const ClassId c : n.children) {
    children.push_back(find(c).value);
  }
  return {static_cast<int>(t.kind),
          address(t.type.getAsOpaquePointer()),
          t.formula.value(),
          t.row,
          t.col,
          t.var,
          address(t.shape.getAsOpaquePointer()),
          scopeKey(n.scope),
          std::move(children)};
}

ClassId EGraph::find(ClassId c) const {
  std::uint32_t root = c.value;
  while (parent_[root] != root) {
    root = parent_[root];
  }
  for (std::uint32_t at = c.value; parent_[at] != root;) { // path compression
    const std::uint32_t next = parent_[at];
    parent_[at] = root;
    at = next;
  }
  return ClassId{root};
}

std::optional<ClassId> EGraph::holding(const ENode &node) const {
  const auto found = index_.find(keyOf(node));
  return found == index_.end() ? std::nullopt : std::optional(classOf(found->second));
}

std::optional<ClassId> EGraph::fresh(ENode node, llvm::function_ref<bool()> canAddNode) {
  Key key = keyOf(node);
  if (const auto found = index_.find(key); found != index_.end()) {
    return classOf(found->second);
  }
  if (!canAddNode()) {
    return std::nullopt;
  }
  const ClassId c{static_cast<std::uint32_t>(parent_.size())};
  const NodeId n{static_cast<std::uint32_t>(nodes_.size())};
  parent_.push_back(c.value);
  members_.push_back({n});
  ++memberEntriesWritten_;
  ++revision_;
  users_.emplace_back();
  oneUserPerKey_.emplace_back();
  for (const ClassId child : node.children) {
    users_[find(child).value].push_back(n);
    // listed once by a class it reads at several places (a ⊗ or a @ of k copies): n is the newest node, so a class met
    // again holds it last
    auto &listed = oneUserPerKey_[find(child).value];
    if (listed.empty() || listed.back() != n) {
      listed.push_back(n);
    }
  }
  nodes_.push_back(std::move(node));
  nodeClass_.push_back(c);
  sharesAKey_.push_back(false);
  if (const auto support = nodes_.back().kind == normalize::Kind::comp
                               ? guardedSupport(terms_.at(nodes_.back().term).formula)
                               : std::nullopt) {
    index_.emplace(key, n);
    std::get<2>(key) = *support;
    const auto [at, inserted] = guardedClasses_.try_emplace(std::move(key), c);
    if (!inserted) {
      // A leaf that immediately joins an older class adds no edges to the class graph.
      auto components = std::exchange(components_, std::nullopt);
      const ClassId shared = unite(at->second, c);
      components_ = std::move(components);
      pending_.pop_back();
      return shared;
    }
  } else {
    index_.emplace(std::move(key), n);
  }
  if (components_) {
    // Existing classes cannot reach this new class. It follows its children in component order.
    components_->ordered.push_back({c});
  }
  return c;
}

std::optional<ClassId> EGraph::classOf(normalize::TermId t, const normalize::Env &env) const {
  const auto found = imported_.find({t.value, scopeKey(scopeOfTerm(terms_, t, env))});
  return found == imported_.end() ? std::nullopt : std::optional(find(found->second));
}

void EGraph::alias(normalize::TermId t, const normalize::Env &env, ClassId c) {
  ScopeKey scope = scopeKey(scopeOfTerm(terms_, t, env));
  if (scope != scopeKey(this->env(c))) {
    return;
  }
  imported_.try_emplace({t.value, std::move(scope)}, find(c));
}

ClassId EGraph::add(normalize::TermId t, const normalize::Env &env) {
  return *addWithinLimit(t, env, [] { return true; });
}

std::optional<ClassId> EGraph::addWithinLimit(normalize::TermId t, const normalize::Env &env,
                                              llvm::function_ref<bool()> canAddNode) {
  using ImportKey = decltype(imported_)::key_type;
  struct Import {
    ENode node;
    normalize::Env operandEnv;
    ImportKey key;
  };
  llvm::SmallVector<Import> pending;
  const auto open = [&](normalize::TermId t, const normalize::Env &env) -> std::optional<ClassId> {
    auto scope = scopeOfTerm(terms_, t, env);
    ImportKey key{t.value, scopeKey(scope)};
    if (const auto found = imported_.find(key); found != imported_.end()) {
      return find(found->second);
    }
    const normalize::Term &term = terms_.at(t);
    const bool family = normalize::isFamily(term.kind);
    normalize::Env operands = env;
    if (family) {
      operands.push_back(
          normalize::Family{.name = term.var, .shape = term.shape, .sum = term.kind == normalize::Kind::sum});
    }
    pending.push_back({.node = {.term = t, .kind = term.kind, .scope = std::move(scope), .children = {}},
                       .operandEnv = std::move(operands),
                       .key = std::move(key)});
    return std::nullopt;
  };
  auto cls = open(t, env);
  while (!pending.empty()) {
    Import &frame = pending.back();
    const auto &operands = terms_.at(frame.node.term).operands;
    if (cls) {
      frame.node.children.push_back(*cls);
    }
    if (frame.node.children.size() < operands.size()) {
      cls = open(operands[frame.node.children.size()], frame.operandEnv);
      continue;
    }
    cls = fresh(std::move(frame.node), canAddNode);
    if (!cls) {
      break;
    }
    imported_.emplace(std::move(frame.key), *cls);
    pending.pop_back();
  }
  return cls;
}

void EGraph::newMembers(ClassId owner, std::optional<MemberSnapshot> &previous,
                        llvm::function_ref<void(NodeId, bool)> read) const {
  const auto members = nodes(owner);
  auto at = members.begin();
  const auto end = members.end();
  if (previous) {
    for (; at != previous->first; ++at) {
      read(*at, true);
    }
    at = std::next(previous->last);
  }
  for (; at != end; ++at) {
    read(*at, false);
  }
  previous = MemberSnapshot{.first = members.begin(), .last = std::prev(end)};
}

ClassId EGraph::unite(ClassId a, ClassId b) {
  const ClassId x = find(a);
  const ClassId y = find(b);
  if (x == y) {
    return x;
  }
  const ClassId keep = std::min(x, y); // the older class keeps its id
  const ClassId gone = std::max(x, y);
  assert(scopeKey(env(keep)) == scopeKey(env(gone)) && "a class's nodes are under the same families");
  components_.reset();
  parent_[gone.value] = keep.value;
  ++revision_;
  // Class and user order affect the readings offered. Preserve the older list's prefix.
  for (auto *lists : {&members_, &users_, &oneUserPerKey_}) {
    auto &into = (*lists)[keep.value];
    into.splice(into.end(), (*lists)[gone.value]);
  }
  if (mergeObserver_) {
    mergeObserver_(keep, gone);
  }
  pending_.push_back(keep);
  return keep;
}

std::optional<ClassId> EGraph::merge(ClassId a, ClassId b) {
  if (scopeKey(env(a)) != scopeKey(env(b))) {
    return std::nullopt;
  }
  const ClassId c = unite(a, b);
  rebuild();
  return find(c);
}

// Congruence: the nodes that use a merged class are keyed again; two with one key are one node, and their classes one,
// until no merge is pending (egg's rebuild). A class keys again one user of each key, as egg keeps its parents: users
// of one key are in one class from here on and their keys stay equal, so keying one again finds what keying all would;
// keying all, a class merged k times keyed every user each time (a chain of k scales by −1, whose levels fall into two
// classes, was quadratic in k). A user that reads the class at k places is listed once (fresh), so it is keyed once:
// a ⊗ of k copies of one block was keyed k times at the class's first rebuild, each time reading its k children.
// users_ still lists every user, once a child: markZeroClasses counts an add's zero summands by it.
void EGraph::rebuild() {
  while (!pending_.empty()) {
    const ClassId c = find(pending_.back());
    pending_.pop_back();
    const auto users = std::exchange(oneUserPerKey_[c.value], {}); // a union below appends to it
    std::set<Key> kept;
    for (const NodeId n : users) {
      Key key = keyOf(nodes_[n.value]);
      const auto [at, inserted] = index_.try_emplace(key, n);
      if (!inserted && classOf(at->second) != classOf(n)) {
        unite(classOf(at->second), classOf(n));
      }
      // one class from here on, and one key: the hash-cons's node reads for both. Set at every keying, not only once:
      // a node that shared an older key can be keyed again under another child's list and hold a new key, and the
      // nodes keyed after it then share it (a key's holder kept marked would leave the key with no node offered)
      sharesAKey_[n.value] = at->second != n;
      if (kept.insert(std::move(key)).second) {
        oneUserPerKey_[find(c).value].push_back(n);
      }
    }
  }
}

std::vector<ClassId> EGraph::classes() const {
  std::vector<ClassId> out;
  for (std::uint32_t c = 0; c < parent_.size(); ++c) {
    if (parent_[c] == c) {
      out.push_back(ClassId{c});
    }
  }
  return out;
}

// Tarjan's algorithm with an explicit stack of frames (a program's depth is not the call stack's): components come out
// in reverse topological order of the condensation, so each after every component it reaches.
const std::vector<std::vector<ClassId>> &EGraph::components() const {
  if (!components_) {
    components_ = findComponents();
  }
  return components_->ordered;
}

llvm::ArrayRef<ClassId> EGraph::cyclicComponent(ClassId member) const {
  const auto &ordered = components();
  const auto at = components_->cyclic.find(find(member).value);
  if (at == components_->cyclic.end()) {
    return {};
  }
  return ordered[at->second];
}

EGraph::Components EGraph::findComponents() const {
  constexpr std::uint32_t kUnvisited = UINT32_MAX;
  const std::size_t n = parent_.size();
  std::vector<std::uint32_t> index(n, kUnvisited);
  std::vector<std::uint32_t> low(n, 0);
  std::vector<bool> onStack(n, false);
  std::vector<std::uint32_t> stack;
  Components out;
  llvm::BitVector readsItself(n);
  std::uint32_t next = 0;
  const auto children = [&](std::uint32_t c) {
    std::vector<std::uint32_t> kids;
    for (const NodeId m : members_[c]) {
      for (const ClassId k : nodes_[m.value].children) {
        const auto child = find(k).value;
        kids.push_back(child);
        if (child == c) {
          readsItself.set(c);
        }
      }
    }
    marble::sort(kids);
    kids.erase(std::ranges::unique(kids).begin(), kids.end());
    return kids;
  };
  struct Frame {
    std::uint32_t v;
    std::vector<std::uint32_t> kids;
    std::size_t at = 0;
  };
  for (const ClassId root : classes()) {
    if (index[root.value] != kUnvisited) {
      continue;
    }
    std::vector<Frame> frames;
    const auto open = [&](std::uint32_t v) {
      index[v] = low[v] = next++;
      stack.push_back(v);
      onStack[v] = true;
      frames.push_back(Frame{.v = v, .kids = children(v), .at = 0});
    };
    open(root.value);
    while (!frames.empty()) {
      Frame &f = frames.back();
      if (f.at < f.kids.size()) {
        const std::uint32_t w = f.kids[f.at++];
        if (index[w] == kUnvisited) {
          open(w); // f is not used after this: open may move the frames
        } else if (onStack[w]) {
          low[f.v] = std::min(low[f.v], index[w]);
        }
        continue;
      }
      const std::uint32_t v = f.v;
      frames.pop_back();
      if (!frames.empty()) {
        low[frames.back().v] = std::min(low[frames.back().v], low[v]);
      }
      if (low[v] == index[v]) {
        std::vector<ClassId> component;
        std::uint32_t w = 0;
        do {
          w = stack.back();
          stack.pop_back();
          onStack[w] = false;
          component.push_back(ClassId{w});
        } while (w != v);
        marble::sort(component);
        if (component.size() > 1 || readsItself.test(v)) {
          for (const auto member : component) {
            out.cyclic.try_emplace(member.value, out.ordered.size());
          }
        }
        out.ordered.push_back(std::move(component));
      }
    }
  }
  return out;
}

} // namespace marble::saturate
