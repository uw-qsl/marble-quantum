#pragma once

// The sector pinch of the zero summand (ZeroSummand.h): a Z that drops k's blocks between parity sectors wherever the
// zero-sum constraints allow, bringing the bound toward its floor, the largest diagonal block's. Internal to math/lib.

#include <expected>
#include <optional>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Rational.h"
#include "marble/math/ZeroSummand.h"

namespace marble::math::detail {

using RationalMatrix = std::vector<std::vector<Rational>>;

// Whether the cell's corners are the vertices of a box (two values on each component that moves, at least one) with
// every type once at each: the sector pinch's cells.
bool is_box(const std::vector<CellIndex> &cell);

// Z for k (the families' E* = 1; Z for E*·k is E* times it, since every step is linear): in the cell's parity basis,
// the blocks of k between two sectors are dropped where the groups allow (`directions`, a basis of the Zs that
// assemble to zero), and what they force is kept on the fewest pairs of sectors, taken in order of their room (the
// least, over the pair, of max_E ‖E·k_ss‖ below the largest), with the least Frobenius norm there. nullopt where the
// cell is not a box with every type at each corner (or its length differs from k's), or `directions` is empty. Its
// work is charged to ctx's meter.
std::expected<std::optional<RationalMatrix>, Error> sector_pinch(const Context &ctx, const RationalMatrix &k,
                                                                 const std::vector<Rational> &moduli,
                                                                 const std::vector<CellIndex> &cell,
                                                                 const std::vector<RationalMatrix> &directions);

} // namespace marble::math::detail
