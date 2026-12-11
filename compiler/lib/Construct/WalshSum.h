#pragma once

// The Walsh-sum class of the diagonal: ⟦c·g(x)·[x = y]⟧ on Range m with g a polynomial of degree at most 2 in the
// signs z_q = (−1)^(bit q of x). It is read from the normal form as groups, each a family sum of a product of at most
// two window forms (WalshSumRead.cpp), and built as an LCU over the groups' Walsh terms (WalshSumPlan.h). Two readings
// of one weight are offered (WalshSumGroups.cpp): the groups as the weight is written, and the terms of their expansion
// with like terms added (the Walsh coefficients).

#include <memory>
#include <optional>
#include <vector>

#include "Construct/Diagonal.h"
#include "Construct/SignProducts.h"

namespace marble::construct {

using marble::declaration::SignProduct;
using marble::declaration::SignWindow;
using marble::declaration::SignWindowPosition;

// The readings of g as groups, a weight read as a polynomial in bits (WalshSumRead.cpp): empty where it is none, one
// where the expansion is the weight as written. failure() after a diagnostic.
mlir::FailureOr<std::vector<std::vector<SignProduct>>> readWalsh(MatchContext &cx, const normalize::Term &comp,
                                                                 const normalize::Env &env, math::ExprId g);

} // namespace marble::construct
