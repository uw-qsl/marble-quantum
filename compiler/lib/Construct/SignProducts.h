#pragma once

#include <optional>
#include <vector>

#include "marble/math/ExactExpr.h"

namespace marble::declaration {

// Where a window starts for the family index k: start + step·k, reduced modulo `modulus` when given. Closed, in the
// parameters.
struct SignWindowPosition {
  math::XId start;
  math::XId step;
  std::optional<math::XId> modulus;
  friend bool operator==(const SignWindowPosition &, const SignWindowPosition &) = default;
};

// c0 + u·Σ_{b<n} r^b·z(pos + b), r = 2 when `doubling`, else 1: the value of a bit, a popcount or a bit-weighted sum of
// a window of x's bits, which is 2^n − 1 over 2 at most. n ≥ 1 and the whole window inside the register at every size;
// n = 1 where a modulus is given. c0 ≥ 0 by the reader (half a count, or 0 for a pure window) and u a number (±1/2, or
// 1 for a pure window), which permits an endpoint check.
struct SignWindow {
  math::XId c0;
  math::XId u;
  math::XId n;
  bool doubling = false;
  SignWindowPosition pos;
  friend bool operator==(const SignWindow &, const SignWindow &) = default;
};

// coef·Σ_{k<extent} F₁(k)·F₂(k): no form is a constant, one a linear form, two a product (a square of one form when
// both are equal). A form with c0 = 0 is a pure window, which needs no head qubit.
struct SignProduct {
  math::XId coef;
  math::XId extent;
  std::vector<SignWindow> forms;
  friend bool operator==(const SignProduct &, const SignProduct &) = default;
};

} // namespace marble::declaration
