// κ of a window matrix: each entry is binned by the number of zero bits in its row and column indices together.

#include "Construct/StateTerm.h"

#include <algorithm>
#include <bit>

namespace marble::construct {

std::optional<std::vector<math::Rational>> StateTerm::kappaOf(const std::vector<std::vector<math::Rational>> &m,
                                                              unsigned c) {
  const std::uint64_t size = std::uint64_t{1} << c;
  if (m.size() != size || std::ranges::any_of(m, [&](const auto &row) { return row.size() != size; })) {
    return std::nullopt;
  }
  std::vector<math::Rational> kappa(2 * c + 1);
  for (std::size_t r = 0; r < m.size(); ++r) {
    for (std::size_t s = 0; s < m.size(); ++s) {
      if (!m[r][s].is_zero()) {
        const unsigned zeros =
            (c - static_cast<unsigned>(std::popcount(r))) + (c - static_cast<unsigned>(std::popcount(s)));
        kappa[zeros] += m[r][s];
      }
    }
  }
  return kappa;
}

} // namespace marble::construct
