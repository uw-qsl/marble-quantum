#pragma once

// Whether two anchors of a family name different qubits for every index: the dense route's window treats each anchor
// as a qubit of its own, so it needs this.

#include "Construct/Anchored.h"

namespace marble::construct {

// true: decided different for every index of the group `g` (where its weight is not 0, if it has one). false: not
// decided, or they meet. failure() after a diagnostic. The criteria that compare the digits' values hold at equal
// strides only; at two strides the positions s·f(i) + b and s'·g(i) + b' can meet.
mlir::FailureOr<bool> distinctAnchors(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                      const FamilyGroup &g, const Anchor &a, const Anchor &b);

} // namespace marble::construct
