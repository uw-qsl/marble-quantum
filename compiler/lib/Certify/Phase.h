#pragma once

// The phase of a character at a shift: e^(2πi·turn·d), the factor a profile of that turn picks up moving d places.

#include "marble/math/ExactExpr.h"

namespace marble::certify {

inline math::XId phase(math::ExactExprs &x, const math::Rational &turn, const math::Integer &d) {
  math::Rational r = turn * math::Rational(d);
  r = r - math::Rational(math::floor(r));
  return x.root(r);
}

} // namespace marble::certify
