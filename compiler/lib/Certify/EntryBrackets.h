#pragma once

// The brackets of one term of a comprehension's entries read against the large components (EntryTerms.h): an equality
// [a = b] pairs a row component with a column component, an inequality [a < b] bounds a component of the rows or
// (through a pairing) of the columns.

#include <map>
#include <optional>
#include <vector>

#include "Certify/EntryPolys.h"
#include "Certify/EntryTerms.h"
#include "Certify/Ordering.h"
#include "Certify/Ring.h"

namespace marble::certify {

// One side's bounds on a component: lower ≤ index < upper, candidates.
struct Bounds {
  std::vector<math::PolyId> lowers;
  std::vector<math::PolyId> uppers;
};

// What pairs a large row component with a column component.
struct Pair {
  std::size_t column;
  math::Integer offset;
  bool periodic;
  friend bool operator==(const Pair &, const Pair &) = default;
};

// What a bracket says of the term: nothing more than is read (kept), that the term never holds (zero), or something
// that is not of the forms (declined).
enum class Outcome : std::uint8_t { kept, zero, declined };

// Pairings by row axis (the position among the large row components).
using Pairs = std::map<std::size_t, Pair>;

// Reads brackets in comp's scope, the large components being `shape`'s (its rowComponents, colComponents and extents).
class Brackets {
public:
  Brackets(normalize::Queries &queries, Failures &failures, const normalize::Term &comp, const normalize::Env &env,
           Ordering &order, const Entries &shape)
      : q_(queries), failures_(failures), ctx_(queries.context()), ring_(ctx_, failures), comp_(comp), env_(env),
        order_(order), shape_(shape) {}

  // [a = b] as a pairing of row axis → (column axis, offset): one side a modular shift of one variable, the other a
  // bare variable of the other kind, or an affine relation column = row + d. Outcome::zero where it never holds: two
  // pairings of one row that differ, for good if neither wraps, and for a modulus M above their offsets' difference
  // if both do ((i + a) mod M = j and (i + b) mod M = j hold together wherever M divides a − b), the threshold of
  // M > |a − b| joined into `from`; declined below it.
  Outcome pairing(const math::Formula &node, Pairs &pairs, Thresholds &from);
  // [a < b] as b − a > 0, affine in the large components; none otherwise.
  std::optional<Affine> inequality(const math::Formula &node);
  // The inequality g > 0 cut into the bounds of a row axis (rows) or a column axis (cols), through the pairing of the
  // column where there is one: declined where it reads several components of one side, an unpaired pair of axes, a
  // periodic pairing, or an end that is no integer polynomial.
  Outcome cut(const Affine &g, const Pairs &pairs, std::vector<Bounds> &rows, std::vector<Bounds> &cols);
  // e's canonical form in comp's scope, with the index tables' entries at literal indices folded in.
  std::optional<math::PolyId> canonical(math::ExprId e);

private:
  // The position of a row or column component among the large ones.
  [[nodiscard]] std::optional<std::size_t> axisOf(VarKey key) const;
  std::optional<Affine> affineOf(math::ExprId e);
  // γ·index + c0 > 0 on a side's index (a bracket of one component, or of a column in terms of its row once c0 holds
  // the offset): a lower bound index ≥ 1 − c0 (γ = 1), an upper bound index < c0 (γ = −1), for c0 an integer
  // polynomial; a bracket of no index decided (γ = 0).
  Outcome bound(const math::Rational &gamma, math::PolyId c0, Bounds &into);
  // The same for the column bracket g's coefficient `onCol` through column = row + offset: c0 = g.rest + onCol·offset.
  Outcome shiftedBound(const Affine &g, const math::Rational &gamma, const math::Rational &onCol,
                       const math::Integer &offset, Bounds &into);

  normalize::Queries &q_;
  Failures &failures_;
  math::Context &ctx_;
  Ring ring_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  Ordering &order_;
  const Entries &shape_;
};

} // namespace marble::certify
