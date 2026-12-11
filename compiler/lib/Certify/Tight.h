#pragma once

// The certificate of *tight* for a bound that is a rational function of one parameter:
// a constant C and a threshold N₀ with α(N) ≤ C·lo(N) for every N ≥ N₀. α and lo are
// read as quotients of polynomials in the parameter (and in a power of 2 of it), the limit of α/lo is the ratio of
// their dominant terms, C the limit rounded up to a multiple of 1/16 (and one step more where it is a multiple), and
// N₀ the least value from which C·lo − α and the signs the reading used hold on the whole box {N ≥ N₀}, by the decider.

#include <map>
#include <optional>
#include <string>

#include "Certify/Failures.h"
#include "Certify/RationalFunction.h"
#include "Certify/Thresholds.h"
#include "marble/math/ExactExpr.h"

namespace marble::certify {

struct TightCertificate {
  math::Rational constant; // C
  Thresholds from;         // N₀
};

// The certificate for α/lo at this compilation's consts `names`; none where either is not such a quotient, the
// dominant terms have unequal growth or are not unique, or the decider does not settle a sign.
std::optional<TightCertificate> tightByLimit(math::ExactExprs &x, Failures &failures, math::XId alpha, math::XId lo,
                                             const math::Names &names, FractionReader::Products *products = nullptr);

// Whether α/hi is unbounded as the parameter grows (*not tight*: r ≥ α/σ₁ ≥ α/hi): the parameter factors of α and hi,
// read as quotients of polynomials, differ in growth with α's the greater, and hi's remaining factor is a positive
// number; false where either is not so read, or the growth is not decided.
bool ratioUnbounded(math::ExactExprs &x, Failures &failures, math::XId alpha, math::XId hi, const math::Names &names,
                    FractionReader::Products *products = nullptr);

} // namespace marble::certify
