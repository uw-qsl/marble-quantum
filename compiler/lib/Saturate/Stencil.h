#pragma once

// A periodic stencil used by the window and offset recognitions: a comprehension on
// Range m whose formula is Σ_t c_t·[(i + a_t) mod m = (j + b_t) mod m], or brackets written as differences
// [(i − j) mod m = c], its offsets and coefficients parameter-free and rational, and the modulus m its own extent as a
// polynomial: S[i][j] = s_δ at j − i ≡ δ (mod m).

#include <cstdint>
#include <map>
#include <optional>

#include "Normalize/Declarations/LegacyLanguage.h"
#include "Normalize/Queries.h"

namespace marble::saturate {

// comp's stencil, s_δ by δ, exact (zero coefficients dropped); nullopt where comp is no periodic stencil, failure()
// after a diagnostic.
mlir::FailureOr<std::optional<std::map<math::Integer, math::Rational>>>
readStencil(normalize::Queries &queries, const normalize::Term &comp, const normalize::Env &env);

// A sum of scaled periodic translations binds its shifts and weights in signed offset order.
std::optional<bool> matchPeriodicSum(normalize::declaration::Scope &scope, math::ExprId subject,
                                     const normalize::declaration::ExpressionRef &pattern);

// Whether the closed formula m is comp's extent (its one component's size) as a polynomial: the modulus of a stencil.
mlir::FailureOr<bool> isExtentOf(normalize::Queries &queries, const normalize::Term &comp, const normalize::Env &env,
                                 math::ExprId m);

// Whether the comprehension's extent is at least k, decided at the cut domain.
mlir::FailureOr<bool> extentAtLeast(normalize::Queries &queries, const normalize::Term &comp, const normalize::Env &env,
                                    const math::Integer &k);

// Whether e is (i − j) mod M or (j − i) mod M with i, j comp's row and column and M its extent: true for the first,
// false for the second; nullopt for any other formula.
mlir::FailureOr<std::optional<bool>> differenceMod(normalize::Queries &queries, const normalize::Term &comp,
                                                   const normalize::Env &env, math::ExprId e);

} // namespace marble::saturate
