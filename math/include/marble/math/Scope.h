#pragma once

// The free variables a formula may read, with the extents of their axes: a comprehension's row and column variables,
// and the indices of the families around it. Range analysis gives $x.k the range [0, extent_k - 1] (and $x, for a
// variable of one axis, [0, extent - 1]); canonical forms use it to prove brackets. Every question about a formula
// under its variables takes one (Canonical.h, Interval.h, Decide.h).
//
// A scope is a list that shares what it extends: `add` makes the scope one variable longer, its earlier variables held
// once by both the shorter scope and the longer, so a nest of k binders, each scope one longer than the one around it,
// holds k variables rather than k^2. A name reads the first variable of that name: in [i over Range N, j over Range 2,
// i over Range 4], $i ranges over Range N. Example: a comprehension ⟦x, y : …⟧ under Σa is the scope [x, y, a], its
// own variables first, then the families' indices from the innermost (Queries::scopeOf).
//
// A Context registers each scope it answers under once and gives it an id (detail::intern_scope); the scope keeps that
// id, so a scope asked about again is known by one comparison. Only the Context that gave the id reads it; equality and
// the hash read the variables alone.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "llvm/ADT/SmallVector.h"

#include "marble/math/Ids.h"

namespace marble::math {

namespace detail {
struct ScopeNode; // math/lib/ScopeNodes.h: a variable of the shared list, with the list before it
class ScopeNodes; // and what reads the nodes there: the Context's registration of a scope
} // namespace detail

class Scope {
public:
  struct Variable {
    std::string name;
    std::vector<PolyId> extents;

    [[nodiscard]] auto fields() const { return std::tie(name, extents); }
    friend bool operator==(const Variable &a, const Variable &b) { return a.fields() == b.fields(); }
  };

  Scope() = default;
  // The scope of `variables`, each added in turn (add): the first is the outermost.
  explicit Scope(std::vector<Variable> variables);

  // `variable` after the others, sharing them: the scope of a binder opened inside this one.
  void add(Variable variable);
  // The scope as it was before its last variable was added. The scope must not be empty.
  void drop_last();

  [[nodiscard]] bool empty() const { return last_ == nullptr; }
  [[nodiscard]] std::size_t size() const;
  // The variable `name` reads: the first of that name, or null where none is.
  [[nodiscard]] const Variable *find(std::string_view name) const;
  // The axes the scope's names read: for each name, the extents of the variable it reads (find), summed.
  [[nodiscard]] std::size_t axes_read() const;
  // The variables, the first added first. A walk of the list: its cost is the scope's size.
  [[nodiscard]] llvm::SmallVector<const Variable *, 8> variables() const;

  // The structural hash: of the variables, in order, and nothing else.
  [[nodiscard]] std::uint64_t hash() const;
  friend bool operator==(const Scope &a, const Scope &b);

private:
  friend class detail::ScopeNodes;
  explicit Scope(std::shared_ptr<const detail::ScopeNode> last) : last_(std::move(last)) {}

  std::shared_ptr<const detail::ScopeNode> last_; // null for the empty scope
};

} // namespace marble::math
