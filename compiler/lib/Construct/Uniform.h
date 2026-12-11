#pragma once

// The uniform state on a shape's values (U_m on each component), both as gates at a target size and as its lemma.
// Per component m: tz(m) H, max(0, w − 1 − tz(m)) controlled H, one decision Ry where popcount(m) ≥ 2 and
// max(0, popcount(m) − 2) controlled ones, each an R (cos² in (1/2, 1)); a power of 2 needs only its Hadamards. The
// inverse costs the same.

#include <vector>

#include "Construct/Construction.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::construct {

// The lemma's gate groups for U_m, `times` over.
std::vector<select::GateGroup> uniformGroups(math::ExactExprs &x, math::XId m, math::XId times);
// The same for G_n(r), r ≠ 1 (`geometric`): U_n's tree with an Ry for each Hadamard, R each (circuit::geometric).
std::vector<select::GateGroup> stateGroups(math::ExactExprs &x, bool geometric, math::XId n, math::XId times);
// The lemma's gate groups for a table state's levels (circuit::tableState), `times` over: each level's Walsh angles
// as rotations, and a CNOT after each of a multiplexed level's (they cancel under a branch's control).
std::vector<select::GateGroup> tableStateGroups(math::ExactExprs &x, const circuit::TableAngles &angles,
                                                math::XId times);
// U on a register of the shape's components (or its inverse).
void uniformState(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, llvm::ArrayRef<math::Integer> extents,
                  bool inverse);

} // namespace marble::construct
