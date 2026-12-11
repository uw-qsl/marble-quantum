#pragma once

// A comprehension's entries as a sum of terms whose sums against a witness close in closed form:
// c·Π_a F_a with c a closed scalar, a running over the large components of the rows (the components of
// constant extent up to kSmallExtent are given values, `Fixed`) and F_a one of
// - a pairing, [column_b = row_a + d]·row_a^p·column_b^q, or modulo the extent, [column_b = (row_a + d) mod M], the
//   rows an interval [lower, upper) of the extent where the affine brackets hold and both ends lie inside it; or
// - a separation, row_a^p·column_a^q over an interval of the rows and an interval of the columns, nothing relating
//   them (the factor of a rank-one piece u·vᵀ).
// A formula that is not a sum of such terms is declined.

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "Certify/EntryExpand.h"
#include "Certify/Thresholds.h"
#include "Certify/Vector.h"

namespace marble::certify {

// One large row component of a term. Paired: the column component `column` is the row plus `offset` (modulo the
// extent where `periodic`), for the rows lower ≤ row < upper, weighted row^rowPower·column^colPower. Separated: the
// rows lower ≤ row < upper weighted row^rowPower, and the columns colLower ≤ column < colUpper weighted
// column^colPower.
struct Pairing {
  bool paired = true;
  std::size_t column = 0; // the large column component this pairs with (separated: the same index)
  math::Integer offset;
  bool periodic = false;
  math::PolyId lower;
  math::PolyId upper;
  math::PolyId colLower;
  math::PolyId colUpper;
  std::uint32_t rowPower = 0;
  std::uint32_t colPower = 0;
};

struct EntryTerm {
  math::XId coefficient;         // closed in the rows and columns
  std::vector<Pairing> pairings; // one per large row component
};

struct Entries {
  std::vector<std::size_t> rowComponents; // the large components of the rows (indices into the shape)
  std::vector<std::size_t> colComponents;
  std::vector<math::PolyId> rowExtents; // of those
  std::vector<math::PolyId> colExtents;
  std::vector<EntryTerm> terms;
  // From where every interval is ordered (lower ≤ upper) and the bounds chosen among candidates are the greatest and
  // the least there.
  Thresholds from;
  // Rows and columns the same large components, each row component paired or separated with its own column: a witness
  // serves both sides.
  [[nodiscard]] bool square() const;
};

// comp's entries under `env` with the components of `fixed` given those values; none where its formula is not of that
// form, a large row component is paired with no column or a column twice, or a bound is not decided among candidates.
std::optional<Entries> readEntries(normalize::Queries &queries, Failures &failures, math::ExactExprs &x,
                                   const normalize::Term &comp, const normalize::Env &env, const Fixed &fixed = {});

} // namespace marble::certify
