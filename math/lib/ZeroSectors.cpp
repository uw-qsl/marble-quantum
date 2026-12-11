// The sector pinch of the zero summand (ZeroSectors.h). The cell's corners are the vertices of a box, an index a
// corner (bits b, one per axis) and a type t; the parity basis is H's columns, H[(b, t)][(s, t′)] = [t =
// t′]·(−1)^(s·b), with HᵀH = 2^D·I. A matrix m reads m̂ = Hᵀ·m·H/2^D there, its sector blocks m̂_ss′ the s and s′
// columns'. A Z that assembles to zero leaves each m̂_ss as it is wherever the parity fields are the frame's (they are
// its fields at the box's frequencies), so ‖E·k̂_ss‖ is a floor on the bound; the pinch keeps those blocks and drops the
// others.

#include "ZeroSectors.h"

#include <algorithm>
#include <bit>
#include <map>
#include <numeric>

#include "Metered.h"
#include "RationalSolve.h"
#include "TopRoot.h"
#include "ZeroCertificate.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// The cell as a box: each index's sector column (s·types + t), nullopt where it is not one.
struct Box {
  std::size_t axes = 0;
  std::size_t types = 0;
  std::vector<std::size_t> bits; // per index, its corner's bits as a number
  std::vector<std::size_t> type;
};

std::optional<Box> boxOf(const std::vector<CellIndex> &cell) {
  if (cell.empty()) {
    return std::nullopt;
  }
  const std::size_t width = cell.front().corner.size();
  std::vector<std::pair<Integer, Integer>> range; // per corner component, its two values (low, high), or one
  std::vector<std::size_t> axis;                  // the corner components that move
  for (std::size_t c = 0; c < width; ++c) {
    std::vector<Integer> values;
    for (const CellIndex &i : cell) {
      if (i.corner.size() != width) {
        return std::nullopt;
      }
      values.push_back(i.corner[c]);
    }
    marble::sort(values);
    values.erase(std::ranges::unique(values).begin(), values.end());
    if (values.size() > 2) {
      return std::nullopt;
    }
    range.emplace_back(values.front(), values.back());
    if (values.size() == 2) {
      axis.push_back(c);
    }
  }
  std::map<std::vector<Integer>, std::size_t> types;
  for (const CellIndex &i : cell) {
    types.try_emplace(i.type, types.size());
  }
  Box box{.axes = axis.size(), .types = types.size(), .bits = {}, .type = {}};
  if (axis.size() >= static_cast<std::size_t>(std::bit_width(cell.size())) ||
      (types.size() << axis.size()) != cell.size()) {
    return std::nullopt; // more axes than the rows could hold (a shift past the word), or not every type at each corner
  }
  std::vector<bool> seen(cell.size(), false);
  for (const CellIndex &i : cell) {
    std::size_t b = 0;
    for (std::size_t a = 0; a < axis.size(); ++a) {
      b |= static_cast<std::size_t>(i.corner[axis[a]] == range[axis[a]].second) << a;
    }
    const std::size_t t = types.at(i.type);
    if (seen[b * box.types + t]) {
      return std::nullopt; // a type twice at one corner
    }
    seen[b * box.types + t] = true;
    box.bits.push_back(b);
    box.type.push_back(t);
  }
  return box;
}

// The bits of the largest numerator or denominator among the entries (their arithmetic's size, Cost.h).
std::uint64_t bitsOf(const std::vector<Rational> &v) {
  std::uint64_t out = 0;
  for (const Rational &r : v) {
    out = std::max({out, r.numerator_bits(), r.denominator_bits()});
  }
  return out;
}
std::uint64_t bitsOf(const std::vector<std::vector<Rational>> &m) {
  std::uint64_t out = 0;
  for (const std::vector<Rational> &row : m) {
    out = std::max(out, bitsOf(row));
  }
  return out;
}

// m̂ = Hᵀ·m·H/2^D.
RationalMatrix toSectors(const Box &box, const RationalMatrix &m) {
  const std::size_t n = m.size();
  const Rational scale(*divide(Rational(1), Rational(math::power2(box.axes))));
  const auto h = [&](std::size_t i, std::size_t col) {
    const std::size_t s = col / box.types;
    if (col % box.types != box.type[i]) {
      return 0;
    }
    return std::popcount(s & box.bits[i]) % 2 == 0 ? 1 : -1;
  };
  RationalMatrix half(n, std::vector<Rational>(n)); // m·H
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t r = 0; r < n; ++r) {
        if (const int v = h(r, j); v != 0 && !m[i][r].is_zero()) {
          half[i][j] += v > 0 ? m[i][r] : -m[i][r];
        }
      }
    }
  }
  RationalMatrix out(n, std::vector<Rational>(n));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t r = 0; r < n; ++r) {
        if (const int v = h(r, i); v != 0 && !half[r][j].is_zero()) {
          out[i][j] += v > 0 ? half[r][j] : -half[r][j];
        }
      }
      out[i][j] *= scale;
    }
  }
  return out;
}

} // namespace

bool is_box(const std::vector<CellIndex> &cell) {
  const std::optional<Box> box = boxOf(cell);
  return box.has_value() && box->axes > 0;
}

std::expected<std::optional<RationalMatrix>, Error> sector_pinch(const Context &ctx, const RationalMatrix &k,
                                                                 const std::vector<Rational> &moduli,
                                                                 const std::vector<CellIndex> &cell,
                                                                 const std::vector<RationalMatrix> &directions) {
  const std::size_t n = k.size();
  const std::optional<Box> box = cell.size() == n ? boxOf(cell) : std::nullopt;
  if (!box || box->axes == 0 || directions.empty()) {
    return std::nullopt;
  }
  Meter &meter = meter_of(ctx);
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(SaturatingCount(directions.size() + 1) * n * n * n * product_ops(limbs(k), limbs(k)),
                      "the zero summand's parity basis"));
  const RationalMatrix kh = toSectors(*box, k);
  std::vector<RationalMatrix> zh;
  zh.reserve(directions.size());
  for (const RationalMatrix &z : directions) {
    zh.push_back(toSectors(*box, z));
  }
  const std::size_t sectors = std::size_t{1} << box->axes;
  const auto sector = [&](std::size_t p) { return p / box->types; };
  // each sector's floor max_E ‖E·k̂_ss‖, and the room below the largest
  std::vector<Rational> floor;
  for (std::size_t s = 0; s < sectors; ++s) {
    RationalMatrix block(box->types, std::vector<Rational>(box->types));
    for (std::size_t i = 0; i < box->types; ++i) {
      for (std::size_t j = 0; j < box->types; ++j) {
        block[i][j] = kh[s * box->types + i][s * box->types + j];
      }
    }
    const RationalMatrix none(box->types, std::vector<Rational>(box->types));
    MARBLE_TRY(each, certified_bound(ctx, block, moduli, none));
    floor.push_back(each);
  }
  const Rational top = *std::ranges::max_element(floor);
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  for (std::size_t s = 0; s < sectors; ++s) {
    for (std::size_t t = s + 1; t < sectors; ++t) {
      pairs.emplace_back(s, t);
    }
  }
  const auto room = [&](const std::pair<std::size_t, std::size_t> &p) {
    return top - std::max(floor[p.first], floor[p.second]);
  };
  marble::sort(pairs, [&](const auto &a, const auto &b) { return room(a) > room(b); });
  // b̂ = k̂ + Σ x_j·Ẑ_j, entry by entry: v + M·x
  const std::size_t d = zh.size();
  for (std::size_t allowed = 0; allowed <= pairs.size(); ++allowed) {
    std::vector<std::vector<bool>> open(sectors, std::vector<bool>(sectors, false));
    for (std::size_t s = 0; s < sectors; ++s) {
      open[s][s] = true;
    }
    for (std::size_t a = 0; a < allowed; ++a) {
      open[pairs[a].first][pairs[a].second] = open[pairs[a].second][pairs[a].first] = true;
    }
    std::vector<std::vector<Rational>> forced;
    std::vector<Rational> rhs;
    std::vector<std::vector<Rational>> kept; // the entries the Frobenius norm is taken of
    std::vector<Rational> at;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = 0; q < n; ++q) {
        std::vector<Rational> row(d);
        for (std::size_t j = 0; j < d; ++j) {
          row[j] = zh[j][p][q];
        }
        const bool diagonal = sector(p) == sector(q);
        if (!open[sector(p)][sector(q)]) {
          forced.push_back(std::move(row));
          rhs.push_back(-kh[p][q]);
        } else {
          kept.push_back(std::move(row));
          at.push_back(diagonal ? Rational(0) : kh[p][q]); // a diagonal block's change, an open pair's value
        }
      }
    }
    MARBLE_TRY(solutions, solve_rational(meter, std::move(forced), std::move(rhs), d));
    if (!solutions.has_value()) {
      continue;
    }
    // x = x₀ + N·y, y of the least ‖kept·(x₀ + N·y) + at‖: kept's rows times x₀ and N's columns, charged at their size
    const std::uint64_t l =
        limbs(std::max({bitsOf(solutions->particular), bitsOf(kept), bitsOf(solutions->nullspace)}));
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(SaturatingCount(kept.size()) * d * (solutions->nullspace.size() + 1) * product_ops(l, l),
                        "the zero summand's least squares"));
    std::vector<std::vector<Rational>> q(kept.size(), std::vector<Rational>(solutions->nullspace.size()));
    std::vector<Rational> c(kept.size());
    for (std::size_t r = 0; r < kept.size(); ++r) {
      c[r] = at[r] + std::inner_product(kept[r].begin(), kept[r].end(), solutions->particular.begin(), Rational(0));
      for (std::size_t f = 0; f < solutions->nullspace.size(); ++f) {
        q[r][f] = std::inner_product(kept[r].begin(), kept[r].end(), solutions->nullspace[f].begin(), Rational(0));
      }
    }
    MARBLE_TRY(y, least_squares(meter, q, c, solutions->nullspace.size()));
    std::vector<Rational> x = solutions->particular;
    for (std::size_t f = 0; f < y.size(); ++f) {
      for (std::size_t j = 0; j < d; ++j) {
        x[j] += y[f] * solutions->nullspace[f][j];
      }
    }
    const std::uint64_t lx = limbs(std::max(bitsOf(x), bitsOf(directions.front())));
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(SaturatingCount(d) * (n * n) * product_ops(lx, lx), "the zero summand's sum of directions"));
    RationalMatrix z(n, std::vector<Rational>(n));
    for (std::size_t j = 0; j < d; ++j) {
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t r = 0; r < n; ++r) {
          z[p][r] += x[j] * directions[j][p][r];
        }
      }
    }
    return z; // Σ x_j·Z_j: in the kernel by construction
  }
  return internal_error("the sector pinch with every pair of sectors open has a solution"); // nothing is forced there
}

} // namespace marble::math::detail
