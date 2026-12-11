#pragma once

#include <optional>
#include <vector>

#include "marble/math/Canonical.h"

namespace marble::math {

// A parity contribution from one nonnegative coordinate, such as bit 2 of x
// or parity(x & 5). With neither a position nor a mask, it reads every bit.
struct CoordinateParity {
  Axis axis;
  std::optional<Integer> position;
  std::optional<Integer> mask;
};

// An exclusive-or of coordinate bit readings and a constant.
struct ParityOfCoordinates {
  std::vector<CoordinateParity> readings;
  bool odd = false;
};

// An index's low bit, as a parity of coordinate bits where the written
// expression allows that reading. All free coordinates denote naturals.
std::optional<ParityOfCoordinates> parity_of_coordinates(const Formulas &formulas, ExprId exponent);

// A predicate selecting one of the two values of a bit, such as [($x >> 3) mod 2 > 0].
struct CoordinateBitTest {
  Axis axis;
  Integer position;
  bool fails_on_odd;
};

// Read a comparison of a coordinate bit with a rational constant by its truth table.
std::expected<std::optional<CoordinateBitTest>, Error> as_coordinate_bit_test(Context &ctx, Formulas &formulas,
                                                                              ExprId expression);

} // namespace marble::math
