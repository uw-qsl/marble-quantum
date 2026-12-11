// The exact kernel of the zero-sum constraints (ZeroKernel.h), computed over the integers so the basis is exact.

#include "ZeroKernel.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>

#include <flint/fmpz_mat.h>

#include "Flint.h"

namespace marble::math::detail {

std::expected<std::vector<RationalMatrix>, Error> zero_kernel(Meter &meter, std::size_t n, const Groups &groups,
                                                              bool symmetric) {
  // its work, charged before any of it is allocated: the nullspace of the constraints (groups × free entries), and
  // building everything it will hold, the constraints, the nullspace's matrix (free entries²) and the basis (at most
  // free entries × n²), an output costing at least its size
  const std::size_t rows = std::max<std::size_t>(groups.size(), 1); // FLINT's nullspace of no rows is the whole space
  // n is a block's side, held in memory as its n² entries: n² and n(n + 1)/2 are exact
  const std::uint64_t square = n * n;
  const std::uint64_t free = symmetric ? n * (n + 1) / 2 : square;
  const SaturatingCount entries = SaturatingCount(rows) * free;
  const SaturatingCount built = entries + (SaturatingCount(free) * free) + (SaturatingCount(free) * square);
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops((entries * std::min<std::uint64_t>(rows, free) * kZeroKernelOps) + (built * kBuiltLimbOps),
                      "the zero summand's kernel"));
  std::vector<std::pair<std::size_t, std::size_t>> cells; // the free entries
  std::vector<std::size_t> slot(n * n, 0);                // the free entry that sets (i, j)
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = symmetric ? i : 0; j < n; ++j) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      slot[i * n + j] = cells.size();
      if (symmetric) {
        slot[j * n + i] = cells.size();
      }
      cells.emplace_back(i, j);
    }
  }
  FlintMatrix constraints(rows, cells.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    for (const auto &[i, j] : groups[g]) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      fmpz *entry = constraints.at(g, slot[i * n + j]);
      fmpz_add_ui(entry, entry, 1);
    }
  }
  FlintMatrix directions(cells.size(), cells.size()); // the basis is its first `dimension` columns
  const auto dimension = static_cast<std::size_t>(fmpz_mat_nullspace(directions.get(), constraints.get()));
  std::vector<RationalMatrix> basis(dimension, RationalMatrix(n, std::vector<Rational>(n)));
  for (std::size_t b = 0; b < dimension; ++b) {
    for (std::size_t c = 0; c < cells.size(); ++c) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      const auto [i, j] = cells[c];
      basis[b][i][j] = Rational(directions.entry(c, b));
      if (symmetric) {
        basis[b][j][i] = basis[b][i][j];
      }
    }
  }
  return basis;
}

} // namespace marble::math::detail
