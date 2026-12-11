#pragma once

// The counting prelude of a sparse diagonal. A diagonal symmetric among components of one extent is a function of
// each bit orbit's popcount, so adders that count the orbits give the decision tree a smaller register to branch on.

#include <optional>
#include <vector>

#include "Construct/SparseDiagonal.h"

namespace marble::construct {

// What a decision tree is built over: the adders before it (none: the register itself), the tree's register (its bit j
// the working qubit features[j]), its width, and each code's value there.
struct TreeInput {
  std::vector<SparseDiagonal::Adder> adders;
  std::vector<unsigned> features;
  unsigned width = 0;
  std::vector<std::pair<std::uint64_t, math::XId>> values;
};

// The counted input on the register of `extents` (the last component lowest). An orbit is one bit position across two
// or more components of one extent, every other bit stands alone, and the features are each orbit's popcount, then the
// bits alone. None where the values do not factor through the features on every input (all 2^w within `nodes`,
// padding included, where the diagonal is 0), or where no two inputs share a feature.
std::optional<TreeInput> countedInput(math::ExactExprs &x, const std::vector<math::Integer> &extents,
                                      const std::vector<std::pair<std::uint64_t, math::XId>> &values,
                                      std::uint64_t nodes);

} // namespace marble::construct
