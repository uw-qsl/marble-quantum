#pragma once

// The compression's frame (Compression.h): the columns of F = K·V as vectors over the register's codes, in the exact
// form the reduction reads; the dense core's block of a window; and K's reduction at a component.

#include <optional>
#include <vector>

#include "Construct/Compression.h"
#include "Construct/FusedSides.h"
#include "Construct/Registers.h"

namespace marble::construct {

class Frame {
public:
  Frame(math::ExactExprs &x, const Plan &plan, const std::vector<Stored> &stored, unsigned width);

  // A column by its scales (Dense.h's ScaledColumns): its entry at x is √rows()[x]·√scale·k[x].
  struct Column {
    std::vector<math::Rational> k;
    math::Rational scale;
  };
  // The column of the orthogonal vector g (valid coordinates, squared norm n): K·g/‖g‖ over the codes, whose entry at
  // x is (K′g)[x]/√(2^weight(x)·n), a rational over a square root of one: k = K′g, its scale 1/n.
  [[nodiscard]] Column column(const RVector &g, const math::Rational &n) const;
  // The rows' scales: 2^−weight at a valid code, 1 at a padding one.
  [[nodiscard]] const std::vector<math::Rational> &rows() const { return rows_; }
  // The column's values: k over the square root of its scales' inverse, as the per-sector frames read them.
  [[nodiscard]] std::vector<math::XId> values(const Column &c) const;

  // Where a side's pads have got to: the padding codes used, the valid unit vectors tried.
  struct Pool {
    std::size_t padding = 0;
    std::size_t unit = 0;
  };
  // The next column orthogonal to `known` (valid coordinates) and to the pads so far: a unit vector on a padding code
  // while there are, else the residue of a valid unit vector (added to `known`); nullopt when there is none.
  std::optional<Column> pad(Orthogonal &known, Pool &pool) const;

private:
  math::ExactExprs &x_;
  const Plan &plan_;
  const std::vector<Stored> &stored_;
  std::vector<math::Rational> rows_;
  math::XId zero_;
  std::vector<std::uint64_t> padding_;
};

// The block as the dense core's scaled block over its window of 2^e codes: C_j ⊕ c·I (⊕ 0 for c = 0),
// diag(√r)·m·diag(√r′).
ScaledBlock windowBlock(const Block &b, const math::Rational &c, unsigned e);

// K's reduction at one component: the unitary whose columns are K's rows (the unnormalized pair e_a + e_b, e_b − e_a;
// e_v elsewhere), so that its reduction, as it is, applies K.
ScaledReduction changeOf(math::ExactExprs &x, const Involution &g, std::uint64_t extent);

} // namespace marble::construct
