#pragma once

// The classes decided to be the zero matrix (ZeroClasses.cpp). A program's result, or a piece of its selected
// realization, that is 0 has no block encoding at a finite α, so the realization as written (an LCU of X and −X at
// 2·σ₁(X)) stands, and the report says so with warning[zero-matrix].

#include <cstdint>
#include <map>

#include "Seed.h"

namespace marble::saturate {

// Adds to seeded.zero (which exploration fills with the classes whose summands all cancel) every class one of whose
// nodes is zero: a comprehension whose weight has the canonical form 0 in its scope, a scale by a factor of canonical
// form 0 or of a zero class, a sum with every summand zero, a product or ⊗ with a zero factor, a Σ or ⊕ of a zero body;
// to a fixed point. Only what is decided: a form the canonical form does not reduce to 0 is not zero here.
// failure() after a diagnostic.
mlir::LogicalResult markZeroClasses(Seeded &seeded);

// A combination of classes (found), each with a nonzero rational coefficient.
using Combination = std::map<std::uint32_t, math::Rational>;

// Whether exploration has decided that c is the zero matrix.
[[nodiscard]] bool isZeroClass(const Seeded &seeded, ClassId c);
// Records that c is the zero matrix, and with it every class that this makes zero: a scale, a product, a ⊗, a Σ or a ⊕
// of it, and a sum all of whose summands are zero.
void markZeroClass(Seeded &seeded, ClassId c);
// Records that the combination is the zero matrix (proved by exploration: two members of one class that differ by it,
// or a member that holds its own class beside it). A combination of one class makes that class zero.
void recordZeroGroup(Seeded &seeded, const Combination &group);
// Whether the combination holds a multiple of a recorded zero group, every member of the group at the same multiple.
[[nodiscard]] bool holdsZeroGroup(const Seeded &seeded, const Combination &combination);
// After classes keep and gone joined (keep survives): keep is zero where either was, and keeps gone's groups.
void zeroClassesJoined(Seeded &seeded, ClassId keep, ClassId gone);

} // namespace marble::saturate
