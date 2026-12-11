// A scope's shared list (Scope.h, ScopeNodes.h): adding a variable, dropping the last, finding a name, equality.

#include <cassert>
#include <ranges>

#include "ScopeNodes.h"
#include "marble/math/Hash.h"

namespace marble::math {

namespace detail {

ScopeNode::~ScopeNode() {
  std::shared_ptr<const ScopeNode> next = std::move(parent);
  while (next != nullptr && next.use_count() == 1) {
    std::shared_ptr<const ScopeNode> before = std::move(next->parent);
    next.reset(); // its parent already taken: it frees nothing further down
    next = std::move(before);
  }
}

} // namespace detail

namespace {

constexpr std::uint64_t kEmptyScopeHash = 0x5A;

} // namespace

Scope::Scope(std::vector<Variable> variables) {
  for (Variable &variable : variables) {
    add(std::move(variable));
  }
}

void Scope::add(Variable variable) {
  const std::shared_ptr<detail::ScopeNames::Factory> factory =
      last_ != nullptr ? last_->names_made_by : std::make_shared<detail::ScopeNames::Factory>(false);
  const detail::ScopeNames before = last_ != nullptr ? last_->names : factory->getEmptyMap();
  const bool named_before = before.lookup(variable.name) != nullptr; // then the name reads the earlier variable
  const std::size_t axes = axes_read() + (named_before ? 0 : variable.extents.size());
  const std::uint64_t hash = hash_mix(this->hash(), structural_hash(variable));
  const std::size_t count = size() + 1;
  // The node is made first, its names after: a name maps to the node, whose variable holds the text the key reads.
  auto node = std::make_shared<detail::ScopeNode>(std::move(variable), last_, factory, before, count, axes, hash);
  if (!named_before) {
    node->names = factory->add(before, node->variable.name, node.get());
  }
  last_ = std::move(node);
}

void Scope::drop_last() {
  assert(last_ != nullptr && "drop_last of the empty scope: the caller drops only what it added");
  std::shared_ptr<const detail::ScopeNode> before = last_->parent;
  last_ = std::move(before);
}

std::size_t Scope::size() const { return last_ != nullptr ? last_->size : 0; }

const Scope::Variable *Scope::find(std::string_view name) const {
  if (last_ == nullptr) {
    return nullptr;
  }
  const detail::ScopeNode *const *found = last_->names.lookup(name);
  return found != nullptr ? &(*found)->variable : nullptr;
}

std::size_t Scope::axes_read() const { return last_ != nullptr ? last_->axes_read : 0; }

llvm::SmallVector<const Scope::Variable *, 8> Scope::variables() const {
  llvm::SmallVector<const Variable *, 8> out;
  for (const detail::ScopeNode *node = last_.get(); node != nullptr; node = node->parent.get()) {
    out.push_back(&node->variable);
  }
  std::ranges::reverse(out);
  return out;
}

std::uint64_t Scope::hash() const {
  const detail::ScopeNode *const last = last_.get();
  return last != nullptr ? last->hash : kEmptyScopeHash;
}

bool operator==(const Scope &a, const Scope &b) {
  if (a.size() != b.size() || a.hash() != b.hash()) {
    return false;
  }
  // Equal sizes: the two walks reach the first variable together, or a node both lists share before it.
  for (const detail::ScopeNode *x = a.last_.get(), *y = b.last_.get(); x != y;
       x = x->parent.get(), y = y->parent.get()) {
    if (!(x->variable == y->variable)) {
      return false;
    }
  }
  return true;
}

} // namespace marble::math
