#pragma once

// fourier_success(K) (ExactFourier.cpp): the Z_N transform's estimator's success probability, a value of an odd K ≥ 3
// defined by its certified enclosure; registered in every ExactExprs (ExactExpr.cpp), so that an angle that reads it is
// read back from its text wherever it is parsed.

#include <optional>
#include <span>

#include "marble/math/Integer.h"
#include "marble/math/RealBall.h"

namespace marble::math::detail {

// p̄ at K to `bits`, a ball that contains it; nullopt for any other argument than one odd K ≥ 3.
std::optional<RealBall> fourier_success_ball(std::span<const Integer> args, long bits);

} // namespace marble::math::detail
