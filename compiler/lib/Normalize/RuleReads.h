#pragma once

// Readers and plans shared by normalization rules and their callers.

#include "marble/Support/Check.h"
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "Build.h"
#include "Rule.h"

namespace marble::normalize {

// Each factor's reading and its number of summands (Queries::summands). A factor with two or more is a sum: a mixed one
// is distribution's, a one-sided one the scale split's.
struct SumFactor {
  math::Reading read = math::Reading::closed;
  std::size_t summands = 0;
};
mlir::FailureOr<std::vector<SumFactor>> sumFactors(Queries &queries, const Term &comp, const Env &env,
                                                   llvm::ArrayRef<math::ExprId> factors);
// The factors scale extraction takes on `side`: those that read that side only.
mlir::FailureOr<std::vector<std::uint32_t>> scaleFactorPositions(Queries &queries, const Term &comp, const Env &env,
                                                                 llvm::ArrayRef<math::ExprId> factors,
                                                                 math::Reading side);
// Whether a factor of comp reads one side alone, which scale extraction takes where it does not wait.
mlir::FailureOr<bool> hasScaleFactors(Queries &queries, const Term &comp, const Env &env,
                                      llvm::ArrayRef<math::ExprId> factors);
// Whether every rule of comp waits for a family's rule (Rules.cpp's holds()): for a reachable Σ around it whose index
// its factors pin, which pinned-sum collapse takes once the family stands directly over it (sum narrowing brings it
// there where it can); and for a Σ directly over it, where sum sinking or the inner-sum product applies. This is the
// strategy's "a family over one comprehension is processed together with it", stated on what the term reads.
mlir::FailureOr<bool> familyFirst(Queries &queries, TermId comp, const Env &env);
// Whether sum sinking waits while scale extraction takes a factor that does not read the index: yes in the rule's
// condition, no in the measure's sinkable count (Measure.h).
enum class ScaleExtractionFirst : bool { no, yes };
// Sum sinking's condition on comp, among its factors, for the index `name` of a Σ around it, as if the Σ stood directly
// over it: some factor reads the index, and the product of those
// that do is not mixed.
mlir::FailureOr<bool> sinkingOn(Queries &queries, TermId comp, const Env &env, llvm::ArrayRef<math::ExprId> factors,
                                std::string_view name, ScaleExtractionFirst weights);
// The inner-sum product's condition on a family over one comprehension, for the index `name` over `shape`
// in the termination advisory: comp is mixed, both sides read the index and neither pins it.
mlir::FailureOr<bool> familyProductOn(Queries &queries, const Term &comp, const Env &env,
                                      llvm::ArrayRef<math::ExprId> factors, std::string_view name, ShapeType shape);

// The pins of an index `name` over `shape`, bound in `env`, among comp's factors `factors` (read
// there): each of its axes pinned to an image that does not read it. Returns nullopt if an axis is unpinned.
struct Collapse {
  math::ExprId image;                           // e, the primary pins' images, a tuple over several axes
  std::optional<math::ExprId> other;            // e′, from the other side, where every axis has a pin from it
  math::Reading side = math::Reading::row_only; // the side e reads, whose other side takes e′
  std::vector<std::size_t> primaries;           // the factors that are e's pins, which the collapse removes
};
mlir::FailureOr<std::optional<Collapse>> collapse(Queries &queries, const Term &comp, const Env &env,
                                                  std::string_view name, ShapeType shape,
                                                  llvm::ArrayRef<math::ExprId> factors);
// The bracket f written solved by inverting its side's path to an axis x of comp (SolvedPin.cpp), row axes first:
// [x + j = N − 1] as [x = N − 1 − j], [x xor j = c] as [x = c xor j], [(x + j) mod m = t] as [x = (t − j) mod m] where
// 0 <= t < m and x in [0, m) are decided; f itself where a side is a variable (a pin already: an axis's, or a sum's
// opened index, which collapse reads), or no path inverts. Every other subterm stays as written, so the pin prints
// about as long as f; an equation with a Value side is left alone (xor floors its operands: [i xor j = 1/2] is 0
// everywhere). Sound: both sides are integers, each step is a bijection of the integers (+, −, ·(−1), xor), and the
// mod's case is a congruence of ring steps, read on [0, m).
mlir::FailureOr<math::ExprId> isolatedPin(Queries &queries, const Term &comp, const Env &env, math::ExprId f);

// Written equation solved for a coordinate when a short equivalent spelling is available.
mlir::FailureOr<math::ExprId> solvedPin(Queries &queries, const Term &comp, const Env &env, math::ExprId factor);

// x's image r where [a = b] is [x = r] by the isolator's steps (each a bijection), as it reads; nullopt where a step on
// the path is none, or r reads x. SolvedPin.cpp.
mlir::FailureOr<std::optional<math::ExprId>> solvedFor(Queries &queries, const Term &comp, const Env &env,
                                                       math::ExprId x, math::ExprId a, math::ExprId b);

// The inner-sum product's split of a mixed sum's factors and the factors beside it: those reading the row only (a),
// the others reading no row (b), or nullopt where one is mixed.
struct Separation {
  std::vector<math::ExprId> row;
  std::vector<math::ExprId> column;
};
mlir::FailureOr<std::optional<Separation>> separate(Queries &queries, const Term &comp, const Env &env,
                                                    llvm::ArrayRef<math::ExprId> factors);

// Whether f is a sign (−1)^e, whose exponent's even summands are no summands of it (math::even).
bool isSign(const math::Formulas &formulas, math::ExprId f);
// The operand of f the exponential split reads, nullopt where it splits none: exp's and a power's exponent, a phase's
// numerator (phase(a + b, m) = phase(a, m) · phase(b, m) at every m, phase(·, 0) = 1).
std::optional<std::size_t> splitOperand(const math::Formula &f);

// Index-map extraction's A: s's maximal subformulas of index sort that read `side` alone; and whether one is bare, an
// axis of `name` or one plus formulas that read no axis (IndexParts.cpp). `maximal` gives them as a set, in the order
// s is written in, for a reader that counts or replaces them; a reader that lists them (the components of an index
// map, the images two factors are compared by) takes them from maximalInValueOrder.
mlir::FailureOr<std::vector<math::ExprId>> maximal(Queries &queries, const Term &comp, const Env &env, math::ExprId s,
                                                   math::Reading side);
// `parts` in the value order, so that operands that commute give one list however they are written: first by the axes
// a part reads, in the coordinate's own order (the parts of a tuple's first axis before those of its second: the
// order of a coordinate's axes belongs to the matrix, so an entry that factors over the axes still does once its
// parts are a map's components), then by their canonical forms in marble_math's canonical order, the order a header's
// first_in_fixed_order takes a factor by. Two parts of one value (one canonical form) stand together, ordered by their
// texts.
mlir::FailureOr<std::vector<math::ExprId>> inValueOrder(Queries &queries, const Term &comp, const Env &env,
                                                        std::vector<math::ExprId> parts);
mlir::FailureOr<std::vector<math::ExprId>> maximalInValueOrder(Queries &queries, const Term &comp, const Env &env,
                                                               math::ExprId s, math::Reading side);
mlir::FailureOr<bool> bare(Queries &queries, const Term &comp, const Env &env, math::ExprId a, std::string_view name);
// Whether a is an axis of `name` times a negative number plus formulas that read no axis (−2·x + 3, −x), by its
// summands up to distributivity. Index-map extraction writes such an a as hi − k, from its high end, so that its
// image's closed summand is a's own; k + lo would bring lo = 2 − 2·N for −2·x, a closed summand the order's splits do
// not pay for where −2·x sits under a negation, as 2·x.
mlir::FailureOr<bool> decreasing(Queries &queries, const Term &comp, const Env &env, math::ExprId a,
                                 std::string_view name);
// comp's body with its maximal one-sided index subformulas each as it reads (IndexParts.cpp): where index-map
// extraction, and the pieces check, find A.
mlir::FailureOr<math::ExprId> partsAsRead(Queries &queries, const Term &comp, const Env &env);
// κ for a part `a` of A: its range, and κ's size, the range's width as a formula, when that is a size of the language
// (math::is_size), whose shape the front end reads back: a width reading div, mod or a bit operation is not one.
// `range` nullopt where range analysis does not know it, `exprs` empty where the width is not a size.
mlir::FailureOr<Found> extent(Queries &queries, const Term &comp, const Env &env, math::ExprId a);
// s's maximal parts of a side in value order, as index-map extraction, the image rule and the pieces check read them.
struct IndexPart {
  math::ExprId expr;
  bool bare = false;
  Found found;
};
mlir::FailureOr<std::vector<IndexPart>> indexParts(Queries &queries, const Term &comp, const Env &env, math::ExprId s,
                                                   math::Reading side);
// Index-map extraction's invariant: with `parts` replaced, comp's body as read names no axis of the variable `side`,
// the name its right side's register reuses (Build::cut). buildIndexMap holds every redex to it.
mlir::FailureOr<bool> partsAreEveryRead(Queries &queries, const Term &comp, const Env &env,
                                        llvm::ArrayRef<math::ExprId> parts, const std::string &side);
// A part `a` of `side`'s, as a map and its rest read it (IndexMaps.cpp): its value on the register, A − lo (hi − A from
// the high end), and its image at the register's axis k, k + lo (hi − k); a negative constant lo written k − c and A +
// c.
struct PartForms {
  math::ExprId value;
  math::ExprId image;
};
mlir::FailureOr<PartForms> partForms(FormulaBuilder &make, const Term &term, const Env &env, math::ExprId a,
                                     const Found &e, const std::string &side, math::ExprId k);
// The axes of a side determined by an index-map part.
mlir::FailureOr<llvm::SmallVector<std::uint32_t>> invertedAxes(Build &make, const Term &term, const Env &env,
                                                               math::ExprId part, const Found &found,
                                                               const std::string &side);
} // namespace marble::normalize
