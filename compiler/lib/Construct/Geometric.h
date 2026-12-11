#pragma once

// The geometric factor of a weight (Geometric.cpp; Prepare.h): r^d times a constant.

#include <optional>

#include "Construct/Construction.h"

namespace marble::construct {

// r^d·scale: the ratio and the constant it carries.
struct Geometric {
  math::XId ratio;
  math::XId scale;
};

// The geometric factor of f in the family index `d`: exp(κ·d + c) with κ and c closed and the exponent real (its
// canonical form is linear in d), or b^d with b closed, real and positive; nullopt for any other factor. failure()
// after a diagnostic.
mlir::FailureOr<std::optional<Geometric>> geometricFactor(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env, math::ExprId f,
                                                          const std::string &d);

} // namespace marble::construct
