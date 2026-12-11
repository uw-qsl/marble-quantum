#pragma once

// A value as a product of what reads a parameter and what does not: 2^n·|z| is 2^n times a number,
// so that α and lo, each such a product with the same parameter factor, have a ratio that is a number (tight) and a
// growth that is the parameter factor's (not bounded), which no form of |Σ …| alone shows.

#include "marble/math/ExactExpr.h"

namespace marble::certify {

struct Scaled {
  math::XId scale; // the factors that read a parameter (1 for none)
  math::XId rest;  // the others
};

// e = scale·rest: a product's factors split by whether each is parameter-free (ExactExprs::parameter_free), |s·r| as
// the scale of s times |r| where s is positive by its form; any other value is wholly one or the other.
Scaled scaled(math::ExactExprs &x, math::XId e);

// |scale|: the scale itself where it is positive by its form, else its absolute value. A scale is any factor that reads
// a parameter (1 − 2^n is negative from n = 1), and σ₁ of s·A is |s|·σ₁(A).
math::XId magnitude(math::ExactExprs &x, math::XId scale);

} // namespace marble::certify
