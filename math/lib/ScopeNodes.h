#pragma once

// The nodes of a scope's shared list (Scope.h), and what reads them: the Context's registration of a scope
// (Scopes.cpp). Internal to math/lib.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/ImmutableMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include "marble/math/Scope.h"

namespace marble::math::detail {

// The order and the profile of a scope's names (llvm::ImmutableMap's traits, the names LLVM reads): a name by its
// text, mapped to the node of the variable it reads.
struct ScopeNameTraits {
  using value_type = const std::pair<std::string_view, const ScopeNode *>;
  using value_type_ref = const value_type &;
  using key_type = const std::string_view;
  using key_type_ref = const std::string_view &;
  using data_type = const ScopeNode *const;
  using data_type_ref = data_type &;

  // NOLINTBEGIN(readability-identifier-naming): the names llvm::ImmutableMap calls
  static key_type_ref KeyOfValue(value_type_ref value) { return value.first; }
  static data_type_ref DataOfValue(value_type_ref value) { return value.second; }
  static bool isEqual(key_type_ref a, key_type_ref b) { return a == b; }
  static bool isLess(key_type_ref a, key_type_ref b) { return a < b; }
  static bool isDataEqual(data_type_ref a, data_type_ref b) { return a == b; }
  static void Profile(llvm::FoldingSetNodeID &id, value_type_ref value) {
    id.AddString(llvm::StringRef(value.first));
    id.AddPointer(value.second);
  }
  // NOLINTEND(readability-identifier-naming)
};
// Each name of a scope to the node of the variable it reads: a persistent map, so that a scope one variable longer
// shares the map of the scope it extends but for the one name it adds. Its trees come from a factory that every node
// of one list shares and that outlives them (ScopeNode::names_made_by).
using ScopeNames = llvm::ImmutableMap<std::string_view, const ScopeNode *, ScopeNameTraits>;

// The id a Context gave a node's scope, and which Context: its store's serial (Store::serial, never 0), so that an id
// is read only by the Context that gave it.
struct ScopeRegistration {
  std::uint64_t context = 0;
  std::uint32_t id = 0;
};

// A variable of a scope's list, with the list before it (`parent`, null for the first): what a scope one variable
// longer shares with the one it extends. Every field is fixed once made, but the registration, which the first Context
// to register the scope that ends here writes once, and `parent`, which only the destructor takes apart.
struct ScopeNode {
  ScopeNode(Scope::Variable variable, std::shared_ptr<const ScopeNode> parent,
            std::shared_ptr<ScopeNames::Factory> names_made_by, ScopeNames names, std::size_t size,
            std::size_t axes_read, std::uint64_t hash)
      : variable(std::move(variable)), parent(std::move(parent)), names_made_by(std::move(names_made_by)),
        names(std::move(names)), size(size), axes_read(axes_read), hash(hash) {}
  // Takes apart the nodes before it that no other scope holds one at a time, so that a list of any length is freed
  // by a loop, never by a destructor calling the next one down.
  ~ScopeNode();
  ScopeNode(const ScopeNode &) = delete;
  ScopeNode &operator=(const ScopeNode &) = delete;
  ScopeNode(ScopeNode &&) = delete;
  ScopeNode &operator=(ScopeNode &&) = delete;

  Scope::Variable variable;
  mutable std::shared_ptr<const ScopeNode> parent;
  std::shared_ptr<ScopeNames::Factory> names_made_by; // declared before `names`, so it is destroyed after them
  ScopeNames names;
  std::size_t size = 1;      // the variables up to this one
  std::size_t axes_read = 0; // Scope::axes_read
  std::uint64_t hash = 0;    // Scope::hash

  // The registration of the scope that ends here, by the first Context that registered it; none before. A node is
  // shared by every scope that extends it, which several Contexts may ask about, on several threads: so the
  // registration is published once (registered_once) and never changed, and another Context finds the scope by its
  // content (Scopes.cpp), one walk of its list a question, and writes nothing here.
  [[nodiscard]] std::optional<ScopeRegistration> registration() const {
    return state_.load(std::memory_order_acquire) == kWritten ? std::optional(registration_) : std::nullopt;
  }
  // `made` as the registration, where no Context has registered the scope yet; else nothing changes.
  void registered_once(ScopeRegistration made) const {
    std::uint8_t expected = kNone;
    if (state_.compare_exchange_strong(expected, kWriting, std::memory_order_acquire)) {
      registration_ = made;
      state_.store(kWritten, std::memory_order_release);
    }
  }

private:
  static constexpr std::uint8_t kNone = 0;
  static constexpr std::uint8_t kWriting = 1; // by the one Context whose exchange took it
  static constexpr std::uint8_t kWritten = 2;
  mutable std::atomic<std::uint8_t> state_{kNone};
  mutable ScopeRegistration registration_; // written once, while state_ is kWriting; read only once it is kWritten
};

// What the Context's registration reads of a scope's list (Scopes.cpp): the node it ends at, and the scope ending at
// a node.
class ScopeNodes {
public:
  static const std::shared_ptr<const ScopeNode> &last(const Scope &scope) { return scope.last_; }
  static Scope ending_at(std::shared_ptr<const ScopeNode> node) { return Scope(std::move(node)); }
};

} // namespace marble::math::detail
