#pragma once

// Ordinals below ε0 in Cantor normal form, ω^e₁·c₁ + ⋯ + ω^e_k·c_k with e₁ > ⋯ > e_k and naturals c_i ≥ 1: the values
// of the termination order (Order.h). The sum and the product are the natural (Hessenberg) ones, which agree with the
// surreal field's on the ordinals: commutative, associative, distributive and strictly monotone. Hence an inequality
// between polynomials with natural coefficients that holds after a shift by 3 with nonnegative coefficients holds at
// every ordinal value of at least 3. ω^x is strictly monotone and turns sums into products.
//
// A value is kept as the expression that makes it and never expanded, since the natural product of k sums of two terms
// has 2^k terms in normal form. A pool interns the expressions, so equal expressions are one node and a product of a
// shared value with itself is a DAG that costs what it holds. Naturals are never multiplied out either: a product of
// naturals is read as the natural base with its multiplicity (3^(2^k) is one leaf with multiplicity 2^k), and a
// natural is read as a number only where that is no dearer than the symbolic reading, within the bits budget.
//
// A comparison first cancels what the two sides share, then reads the terms of both lazily in decreasing order and
// stops at the first difference. Its cost is the work it counts (`Compared::steps`), charged against a limit as it is
// done; past the limit the comparison is exhausted and gives no order.

#include <compare>
#include <concepts>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"

#include "marble/math/Budget.h"
#include "marble/math/Integer.h"

namespace marble::normalize {

inline constexpr std::uint64_t kDevelopmentCheckTerms = 100'000;
inline constexpr std::uint64_t kDevelopmentCheckNumberBits = std::uint64_t{1} << 24U;

// A value: a handle on a node of the pool that made it, valid while the pool lives; the null handle is the ordinal 0.
class Ordinal {
public:
  Ordinal() = default;
  [[nodiscard]] bool isZero() const { return node_ == nullptr; }
  // The same expression (one node): a sufficient test for equal values, not a necessary one.
  [[nodiscard]] bool identical(const Ordinal &other) const { return node_ == other.node_; }

  struct Node; // the expression, below

  explicit Ordinal(const Node *node) : node_(node) {} // made only by the pool
  [[nodiscard]] const Node *node() const { return node_; }

private:
  const Node *node_ = nullptr;
};

// The expression a value is. The pool interns nodes, so the same expression is one node; a sum's and a product's parts
// are kept in id order so that equal sums and products are the same expression. `bits`, `taken` and `height` are
// derived from the parts when the node is made, so asking them needs no walk of the DAG.
struct Ordinal::Node {
  enum class Kind : std::uint8_t {
    natural, // number >= 1
    omega,   // ω^parts[0], the exponent not 0
    sum,     // the natural sum of parts, two or more
    product, // the natural product of parts[0] and parts[1]
    minus    // parts[0] less the natural `number`
  };
  Kind kind = Kind::natural;
  math::Integer number;
  std::vector<Ordinal> parts;
  std::uint64_t id = 0;     // the order of creation, and the order of the leaves of a monomial
  std::uint64_t bits = 0;   // a bound on the bits of its value, kNotNumber where an ω is in it
  math::Integer taken;      // the sum of the numbers of the minus nodes under it, along every path
  std::uint64_t height = 1; // the longest path down from it, roughly what reading its first term costs
  static constexpr std::uint64_t kNotNumber = ~std::uint64_t{0};
};

// Named apart from `Kind`, which in this namespace is a term's kind.
using OrdinalKind = Ordinal::Node::Kind;

// Source produces the terms of one node, only as far as a comparison reads them (OrdinalTerms.cpp).
class Source;
class Run;
class Reducer;

class Ordinals {
public:
  Ordinals();
  ~Ordinals();
  Ordinals(const Ordinals &) = delete;
  Ordinals &operator=(const Ordinals &) = delete;

  std::expected<Ordinal, math::Error> naturalIfNonnegative(const math::Integer &n);
  // Only the bounded unsigned representation is total; signed and arbitrary-width numbers use the checked overload
  // above.
  Ordinal natural(std::same_as<unsigned> auto n) { return magnitude(math::Integer(n)); }
  Ordinal omegaTo(const Ordinal &exponent);        // ω^exponent
  Ordinal sum(std::span<const Ordinal> items);     // the natural sum of all
  Ordinal product(std::span<const Ordinal> items); // the natural product of all, 1 for none
  Ordinal plus(const Ordinal &a, const Ordinal &b);
  Ordinal times(const Ordinal &a, const Ordinal &b);
  // a less the natural n, defined where a's finite part is at least n; nullopt otherwise.
  std::optional<Ordinal> minus(const Ordinal &a, const math::Integer &n);

  // The order of a and b, and the work it took (terms read, monomials reduced, numbers built). `limit` bounds the work
  // and `bits` the numbers it may read; past either, the comparison is exhausted and gives no order (nullopt).
  struct Compared {
    std::optional<std::strong_ordering> order;
    std::uint64_t steps = 0;
  };
  Compared compare(const Ordinal &a, const Ordinal &b, std::uint64_t limit = kDevelopmentCheckTerms,
                   std::uint64_t bits = kDevelopmentCheckNumberBits);

  // The value as text, ω^(e)·c + … with naturals in decimal, cut off with an ellipsis after `nodes` printed terms,
  // since a value's normal form can be exponentially larger than its expression.
  [[nodiscard]] std::string text(const Ordinal &a, std::uint64_t nodes);

  // What the pool holds and has done: its interned nodes, what comparisons cached for later ones (orders found, term
  // sources, numbers), and the nodes `minus` visited to check its precondition (the work of building values).
  struct Stats {
    std::size_t nodes = 0;
    std::size_t orders = 0;
    std::size_t sources = 0;
    std::size_t numbers = 0;
    // Sources dropped while a comparison is under way are kept here till the run ends: a frame above may be inside one.
    std::vector<std::shared_ptr<void>>
        dropped;            // shared_ptr<void> keeps Source's deleter, since Source is incomplete here
    std::uint64_t held = 0; // what the pool keeps besides its nodes, in terms, monomials and limbs
    std::uint64_t finiteVisits = 0;
  };
  [[nodiscard]] Stats stats() const;

private:
  friend class Run;
  friend class Reducer;

  struct Hash {
    std::size_t operator()(const Ordinal::Node &n) const;
  };
  struct Same {
    bool operator()(const Ordinal::Node &a, const Ordinal::Node &b) const;
  };
  Ordinal intern(Ordinal::Node node);
  // The magnitude of a signed coefficient, as used for the two sides of an ordinal difference.
  Ordinal magnitude(const math::Integer &n);
  // min(the finite part of a, cap), the nodes looked at counted (OrdinalNumber.cpp).
  std::pair<math::Integer, bool> finiteCapped(const Ordinal &a, const math::Integer &cap);

  // What depends only on a node, cached across comparisons so that a later one does not compute it again.
  struct Cache {
    // The polynomial of a node over its leaves (OrdinalPoly.cpp): a monomial is the leaves by id with multiplicities.
    using Key = std::vector<std::pair<const Ordinal::Node *, math::Integer>>;
    struct KeyLess {
      bool operator()(const Key &a, const Key &b) const;
    };
    using Poly = std::map<Key, math::Integer, KeyLess>; // monomial to coefficient, never 0; check_names: allow (ids)
    // Built for the nodes a reduction asks about, in one pass over the sum nodes under each; dropped with the sources.
    llvm::DenseMap<const Ordinal::Node *, std::unique_ptr<Poly>> polys;
    Poly noPoly; // the polynomial of 0
    llvm::DenseMap<std::pair<const Ordinal::Node *, const Ordinal::Node *>, std::strong_ordering> orders;
    // The terms produced so far for each node. A run that ends over drops them all, since production stopped half way;
    // a run that ends holding more (terms, monomials, orders and numbers, counted in limbs) than its limit drops these
    // and the other caches too, so what is kept stays bounded by one comparison's work.
    llvm::DenseMap<const Ordinal::Node *, std::unique_ptr<Source>> sources;
    // Sources dropped while a comparison is under way are kept here till the run ends: a frame above may be inside one.
    std::vector<std::shared_ptr<void>>
        dropped;            // shared_ptr<void> keeps Source's deleter, since Source is incomplete here
    std::uint64_t held = 0; // what the pool keeps besides its nodes, in terms, entries and limbs
    // The value of a node with no ω in it as a number (OrdinalNumber.cpp).
    llvm::DenseMap<const Ordinal::Node *, std::unique_ptr<math::Integer>> numbers;
    // The finite part of a node clamped at a cap: (cap, value, whether no clamp was met under it).
    llvm::DenseMap<const Ordinal::Node *, std::tuple<math::Integer, math::Integer, bool>> finite;
    math::Integer zero;
  };

  std::unordered_set<Ordinal::Node, Hash, Same> nodes_;
  Cache cache_;
  std::uint64_t finiteVisits_ = 0;
};

} // namespace marble::normalize
