#pragma once

// Sign questions about polynomials in one parameter, over the box {parameter ≥ v}:
// the least v from which they hold, by the decider on a cut of the
// domain, found by doubling and bisection (holding on a box holds on every smaller one).

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "Certify/Failures.h"
#include "Certify/Thresholds.h"
#include "marble/math/Context.h"

namespace marble::certify {

// The least integer v ≥ the domain's minimum of the one parameter the polynomials read such that every `nonnegative`
// polynomial is ≥ 0 and every `positive` one is > 0 (≥ 1: integer-valued polynomials) wherever the parameter is at
// least v; {param: v}, or {} where they read no parameter and hold. None where they read several parameters, the
// decider does not settle a sign, or no v below 2^kMostBits does.
std::optional<Thresholds> leastFrom(math::Context &ctx, Failures &failures,
                                    const std::vector<math::PolyId> &nonnegative,
                                    const std::vector<math::PolyId> &positive);

// The names of the parameters p's monomials read (a power symbol's exponent included).
void parameters(const math::Context &ctx, math::PolyId p, std::set<std::string> &into);

// 2^(slope·param + offset): a power symbol of the prime 2 whose exponent is a number, or a number times one parameter
// plus a number (`param` empty for a number, slope 0).
struct PowerOfTwo {
  std::string param;
  math::Rational slope;
  math::Rational offset;
};

// s as such; none for another symbol or exponent.
std::optional<PowerOfTwo> powerOfTwo(const math::Context &ctx, const math::Symbol &s);

// Whether p reads parameters alone (and powers of them): no variable of a comprehension, no lookup. Its sign means the
// same in every scope.
bool parametersOnly(const math::Context &ctx, math::PolyId p);

} // namespace marble::certify
