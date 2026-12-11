#include "Construct/Gather.h"

#include <algorithm>

namespace marble::construct {

using math::Integer;

std::optional<Integer> offsetTop(std::span<const Integer> offsets) {
  Integer top(0);
  for (const Integer &t : offsets) {
    if (t.sign() < 0) {
      return std::nullopt;
    }
    top = std::max(top, t);
  }
  return top;
}

} // namespace marble::construct
