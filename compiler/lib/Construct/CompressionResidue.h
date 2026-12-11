#pragma once

// A window's frame's prelude gates (CompressionData.h, SectorFrame; CompressionSectors.cpp peels the first column's
// tensor factors with them): the one-qubit rotation onto (ρ, 0), and the chain, which takes a second column that is a
// product's residue (a product over the bits less its entry at e_0) to e_1. Each gate is applied, exactly, to every
// column of the window's rows.

#include <cstdint>
#include <utility>
#include <vector>

#include "Construct/CompressionData.h"

namespace marble::construct {

using FrameRows = std::vector<std::vector<math::XId>>; // the window's 2^a rows (its active bits' values), a column each

// The one-qubit rotation on `bit` that takes the pair (lo, hi) to (ρ, 0), ρ ≥ 0, under `controls`: its gates appended
// (none where the pair is (ρ, 0) already; Ry(2π), a sign, where it is (−ρ, 0)), each applied to every column of `rows`
// where the controls hold. An explicit reason where a sign is not decided or the pair is not decided real (its Ry and
// its ρ are a real pair's; nothing appended or applied).
std::expected<void, select::UnfinishedReason> rotateOnto(math::ExactExprs &x, FrameRows &rows, unsigned bit,
                                                         const std::vector<std::pair<unsigned, bool>> &controls,
                                                         math::XId lo, math::XId hi, std::vector<FrameGate> &gates);

// The chain, after the prelude has taken column 0 to e_0: where column 1 is c·(Q − Q(0)·e_0) for a product
// Q = ⊗ (x_i, y_i) over the a bits (each x_i and two of the y_i not 0), the gates that take it to e_1 (the row of bit
// 0) and fix e_0, appended and applied to every column. On the bits from i, D = x_i·|0⟩⊗D′ + y_i·|1⟩⊗Q′: the branch
// at 0 reduced by the chain on the bits after i, under bit i = 0 (none where D′ is 0); the branch at 1, Q′'s factors
// rotated to e_0, under bit i = 1 (none where y_i is 0); an X of bit i under bit i + 1, which brings the branch at 0
// onto bit i = 1 (none where D′ is 0); and the rotation of bit i + 1 under bit i = 1 that merges the two onto the row
// of bit i. The last bit's D is y·e, y ≥ 0 by the signs chosen (its factor and bit 0's negated together: the same
// product). Each level's gates take the levels' above controls too. false (rows and gates as they were) where column 1
// is not of that form, or a sign or a zero is not decided.
bool reduceResidue(math::ExactExprs &x, FrameRows &rows, std::vector<FrameGate> &gates);

} // namespace marble::construct
