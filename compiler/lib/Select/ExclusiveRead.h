#pragma once

// Reads the summands of a sum as guarded translations, for the exclusive-shifts candidate (SelectionExclusive.cpp).
// A summand is [c ·] T @ D, the form normalization gives [y = (x ± t) mod M] after [x mod 2^b = r]·[y = x], or one
// comprehension holding both the guard (on the column) and the translation. A translation applies only where its
// modulus is the register's extent 2^p with 2^b dividing it, so the guards split the whole register into residues.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "Normalize/Queries.h"
#include "Saturate/EGraph.h"
#include "marble/math/Formula.h"

namespace marble::select {

// [v mod 2^b = r], b ≥ 1 and 0 ≤ r < 2^b: v's name, b and r.
struct ResidueGuard {
  std::string var;
  unsigned bits = 0;
  math::Integer residue;
};
std::optional<ResidueGuard> residueGuard(const math::Formulas &formulas, math::ExprId e);

// [y = (x + t) mod M] (or (t + x), (x − t); or t = 0: [y = x mod M], [y = x]), y and x the comprehension's `row`
// and `col`: t and M (none for [y = x], the identity on the register).
struct Translation {
  math::Integer t;
  std::optional<math::ExprId> modulus;
};
std::optional<Translation> translation(const math::Formulas &formulas, math::ExprId e, const std::string &row,
                                       const std::string &col);

// A summand read as a guarded translation: its scales (outermost first), the guard's b and r, the translation, and the
// comprehension holding it.
struct GuardedTranslation {
  std::vector<math::ExprId> scales;
  unsigned bits = 0;
  math::Integer residue;
  Translation translation;
  normalize::TermId comp;
};
// Reads class k as a guarded translation on `type` (only comprehensions of that type count), looking through its
// scale nodes; none where no node reads so. `outer` is the sum's class, which starts on the path so k never re-enters
// it.
std::optional<GuardedTranslation> guardedTranslation(const saturate::EGraph &graph, const normalize::Terms &terms,
                                                     const math::Formulas &formulas, MatrixType type,
                                                     saturate::ClassId k, std::uint32_t outer);

// Whether r's modulus is `extent` and the extent is 2^p with p ≥ b, decided on the domain (a literal power of 2
// included).
mlir::FailureOr<bool> onTheExtent(normalize::Queries &queries, const GuardedTranslation &r, math::PolyId extent);

} // namespace marble::select
