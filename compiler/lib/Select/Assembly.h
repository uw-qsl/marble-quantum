#pragma once

#include "Select/SearchOutcome.h"

// Translation maps (Assembly.cpp; SelectionAssembly.cpp): a comprehension read as a function between basis tuples,
// each target component one bracket's other side (the formula split at `and`): a bare source component, (a + b) mod M
// of two, or (a + T[b]) mod M with T an index table of constant entries and M closed. These cover a periodic gather, a
// permutation of components and an identity. Carried through such maps, a component is an affine form in the
// elements' components (symbolic) plus the corners' offsets, under a modulus where one was taken: on a periodic grid
// an element's corners land at the element plus offsets, the same at every size.

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "marble/math/ZeroSummand.h"

#include "Normalize/Queries.h"
#include "Saturate/EGraph.h"

namespace marble::select {

// (a + T[b]) mod M: a is `base`, b the source's component `index` (0-based) and T[0 .. extent of b) the entries.
struct TableOffset {
  math::ExprId base;
  std::size_t index = 0;
  std::vector<math::Integer> values;
};

struct TranslationMap {
  std::vector<math::ExprId> image;                // per target component, its value over the source variable
  std::vector<std::optional<math::PolyId>> mods;  // per target component, the M of (a + b) mod M
  std::vector<std::optional<TableOffset>> tables; // per target component, the table of (a + T[b]) mod M if it is one
  // per target component, a sum with no modulus (a + b, a + T[b]: a free boundary's gather, its image within the
  // target's extent decided)
  std::vector<bool> plain;
  // brackets on the target alone that keep or drop a tuple (a subset type's mask: the fixed degrees of freedom);
  // `target` the variable they read
  std::vector<math::ExprId> masks;
  std::string target;
  std::string source;
  std::size_t sourceComponents = 0;

  // Whether the map is free (a plain sum) or masked anywhere: periodic groups do not hold through it.
  [[nodiscard]] bool bounded() const {
    return !masks.empty() || std::ranges::any_of(plain, [](bool p) { return p; });
  }
};

// The conjuncts of a formula: its brackets split at `and` and at a product, at any depth; the formula itself if it is
// neither.
std::vector<math::ExprId> conjuncts(const math::Formulas &formulas, math::ExprId e);

// The first `count` entries of the index table `name`, each a constant integer; nullopt for anything else (no such
// table, not an index table of one axis, fewer entries, a parametric entry).
std::optional<std::vector<math::Integer>> constantEntries(const math::Context &ctx, std::string_view table,
                                                          std::size_t count);

// comp (under `env`) as a map from its columns' tuples to its rows' (forward) or back; nullopt where it is none,
// failure() after a diagnostic.
mlir::FailureOr<std::optional<TranslationMap>> translationMap(normalize::Queries &queries, const normalize::Term &comp,
                                                              const normalize::Env &env, bool forward);
// Node n's parts: a ⊗'s operands, else the node's own term.
std::vector<normalize::TermId> nodeParts(const normalize::Terms &terms, const saturate::ENode &node);
// Node n of class k as its parts, each a translation map in the direction asked (each part a comprehension under its
// environment); nullopt where a part is none, failure() after a diagnostic.
mlir::FailureOr<std::optional<std::vector<TranslationMap>>> nodeMaps(normalize::Queries &queries,
                                                                     const saturate::EGraph &graph, saturate::ClassId k,
                                                                     saturate::NodeId n, bool forward);

// Whether m is the identity: each target component its own source component, bare.
bool isIdentity(const math::Formulas &formulas, const TranslationMap &m);

// A component's value through translation maps: Σ cell[k]·e_k + offset, e the elements' components, under `mod`
// where one was taken.
struct Affine {
  std::vector<math::Integer> cell;
  math::Integer offset;
  std::optional<math::PolyId> mod;
};

// The cell's rows as ZeroSummand.h reads them: each corner's forms' offsets where they carry an element component (its
// corner) and where they do not (its type).
std::vector<math::CellIndex> cellOf(const std::vector<std::vector<Affine>> &forms);
// The one element component a form carries (its coefficient 1), or none; nullopt where it carries two, or one by
// another coefficient.
std::optional<std::optional<std::size_t>> carriedComponent(const Affine &a);

// A corner's forms through the outer maps, and at each map with masks its target's forms there (free boundaries:
// SelectionBoundary.cpp evaluates the masks at each element of a reduced grid). `map` points into the maps the path
// was made through, which outlive it (the product's left and right factors, SelectionAssembly.cpp).
struct MaskedForms {
  const TranslationMap *map = nullptr;
  std::vector<Affine> at;
};
struct FormPath {
  std::vector<Affine> end;
  std::vector<MaskedForms> masks;
};

// A ⊗ of maps applied to `source`, each part reading the next of its components: the target's forms; nullopt where
// a sum is under two moduli.
std::optional<std::vector<Affine>> applyMaps(const math::Formulas &formulas, std::span<const TranslationMap> parts,
                                             const std::vector<Affine> &source);

// A corner of the local block on d element components (each e_k, then the corner's offsets) through `maps`, applied
// in their order (`reversed`: from the last), with the masks met on the way; nullopt where a sum is under two moduli.
std::optional<FormPath> pathThrough(const math::Formulas &formulas, std::size_t d,
                                    std::span<const math::Integer> corner,
                                    std::span<const std::vector<TranslationMap>> maps, bool reversed);

// A product's assembly at its middle (SelectionAssembly.cpp finds it): the elements' components' extents, the local
// block's corners and its matrix k, and each corner's paths through the outer maps, rows (the left factors) and
// columns (the right).
struct AssemblyPattern {
  std::vector<math::PolyId> cells;
  std::vector<std::vector<math::Integer>> corners;
  std::vector<std::vector<math::Rational>> block;
  std::vector<FormPath> rows;
  std::vector<FormPath> cols;
};

// The pairs (i, j) of the local block's corners that meet at one entry of the product, in sets (a zero summand's
// groups, ZeroSummand.h), read off the corners' forms symbolically in the elements, so no size is enumerated. The
// structure, the same for every corner: each form carries one element component or none, each component in a row form
// and in a column form, and a modulus on one is that component's extent (the grid periodic in it); then (i, j) and (i′,
// j′) meet at an entry, at a size where no offsets alias, iff the element moves by the same δ_e between them on both
// sides. At a size where offsets alias, the pairs meeting at an entry are unions of these sets, each pair once (an
// element is fixed by its row), so sums of 0 over them hold there too. nullopt where the forms are not so.
std::optional<std::vector<std::vector<std::pair<std::size_t, std::size_t>>>>
cornerPairsMeetingAtOneEntry(normalize::Queries &queries, const AssemblyPattern &pattern);

// The summand Z with zero sum over each of `groups` that makes max over the moduli v of ‖v·block + Z‖ least, and that
// bound A (ZeroSummand.h; the corners' parity cell where both sides have the same one); where that is refused and
// there are several moduli (a phase field's values), Z = 0 at the plain bound. `refused` is the refusal, if any, even
// where the plain bound stands in.
struct LeastNormSummand {
  std::optional<math::ZeroSummand> summand;
  std::optional<math::Error> refused;
};
LeastNormSummand leastNormSummandWithZeroSums(const math::Context &ctx, const AssemblyPattern &pattern,
                                              std::vector<std::vector<std::pair<std::size_t, std::size_t>>> groups,
                                              std::vector<math::Rational> moduli);

// The classes' middle on a tight frame (SelectionBoundaryTight.cpp): each block row's index once its corner component
// holds the corner's offset bits (`bits[z]`, the tight gathers') in place of z, and each class's weights, a row's the
// elements its node lies in (Π_d: 1 where the class touches the side the corner sits on, else 2). `sides[c]` is class
// c's (first, last) per free component, in `free`'s order. nullopt where the pattern's corners are not the gathers'
// (no local component alone decides a row's corner, or its offsets are not bits[z]'s, or the free components are not
// the gathers' dimensions in order, or a corner's column path has other offsets than its row path).
struct TightLayout {
  std::vector<std::size_t> relabel;
  std::vector<std::vector<math::Rational>> weights;
};
std::optional<TightLayout> tightLayout(const AssemblyPattern &pattern, std::span<const std::size_t> free,
                                       const std::vector<std::vector<bool>> &sides, std::span<const std::size_t> bits,
                                       SearchOutcome &outcome);

} // namespace marble::select
