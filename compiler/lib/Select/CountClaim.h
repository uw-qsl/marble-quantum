#pragma once

// What a lemma's counts claim about the circuit they count (Construction.h's Leaf, Realization.h): that they are its
// counts (ExactCount), or upper bounds on them (CountBound). Neither is assumed: a construction states its lemma's
// claim where it makes a leaf (Leaf::countClaim has no default), a combinator its own gates' claim where it makes a
// node (Combinators.cpp's node), and a node's claim joins its parts'. A claim that depends on the size names its
// condition (ExactCountWhere), and the report states the claim at each size (Report.h's countsAre).
//
// Example: a phase polynomial on the diagonal walks its terms where its register is narrow enough and counts each phase
// it writes: at n = 40, (-1)^(i·i) costs T = R = 0, as written. Past that it counts every term an R: at n = 2^32,
// R = 27670116108416843776 bounds a circuit that has none. Exact at n = 40, upper bounds at n = 2^32.

#include <expected>
#include <span>
#include <variant>
#include <vector>

#include "Support/KeptWords.h"
#include "marble/math/ExactExpr.h"

namespace marble::select {

// The counts are the circuit's: T, R, qubits, gates and the Cliffords each equal to those of the circuit the
// construction writes, before the passes (Compile/LowerAll.cpp checks every written circuit against them). A lemma
// states it only where it counts each gate its circuit writer writes.
struct ExactCount {};

// The counts bound the circuit's: the cost model's measure of them (T + R by default), the qubits and the gates are at
// least the circuit's. T or R alone is no bound: a rotation counted an R may be written as a T or a Clifford.
struct CountBound {};

// Exact at a size where every condition is 1, a bound where one is 0: each condition an integer expression in the
// parameters, read off the same computation as the counts it qualifies (the phase polynomial's: 1 where its counts are
// those of the terms it writes, 0 where it counted every term an R).
struct ExactCountWhere {
  std::vector<math::XId> conditions;
  static constexpr std::uint64_t kWords = kKeptWords<decltype(conditions)>; // where it is kept (Support/KeptWords.h)
};

// What a lemma's counts claim at one size. Made with no alternative named, it is a bound (the first alternative), never
// an exact count.
using CountClaimAtSize = std::variant<CountBound, ExactCount>;

// A lemma's claim, at every size or by its conditions. It has no default: it is stated, or joined from claims stated.
class CountClaim {
public:
  CountClaim(ExactCount exact) : claim_(exact) {}
  CountClaim(CountBound bound) : claim_(bound) {}
  CountClaim(ExactCountWhere where) : claim_(std::move(where)) {}

  // The claim of gates that run together (a node's own and its parts'): a bound where any one is, exact where all are.
  [[nodiscard]] static CountClaim jointly(std::span<const CountClaim> claims);
  // A bound at every size, whatever the parameters.
  [[nodiscard]] bool boundAtEverySize() const { return std::holds_alternative<CountBound>(claim_); }
  // Exact at every size, whatever the parameters.
  [[nodiscard]] bool exactAtEverySize() const { return std::holds_alternative<ExactCount>(claim_); }
  // The claim at the size whose parameters `names` gives. A condition that has no number there (a budget refused its
  // work, or its host function gave nothing) leaves the counts a bound, which an exact count is too; the error only of
  // a condition that is a number other than 0 and 1, or of an internal fault, both faults of the compiler.
  [[nodiscard]] std::expected<CountClaimAtSize, math::Error> at(math::ExactExprs &x, const math::Names &names) const;

private:
  std::variant<CountBound, ExactCount, ExactCountWhere> claim_;

public:
  static constexpr std::uint64_t kWords = kKeptWords<decltype(claim_)>; // where it is kept (Support/KeptWords.h)
};

// Whether the claim at a size is that the counts are the circuit's.
[[nodiscard]] inline bool isExact(const CountClaimAtSize &claim) { return std::holds_alternative<ExactCount>(claim); }

} // namespace marble::select
