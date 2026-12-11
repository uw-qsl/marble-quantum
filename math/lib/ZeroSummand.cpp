// The zero summand (ZeroSummand.h): a Z that assembles to zero, added to the block to lower a certified bound on
// max_E ‖E·k + Z‖. Its exact candidates are each certified (ZeroCertificate.cpp) and the least kept. Every candidate is
// linear in its target E* (the equal split's means, the sector pinch's solves), so each family's Z for E* = 1 is made
// once and scaled. The kernel of the constraints (ZeroKernel.cpp) feeds the sector pinch (ZeroSectors.cpp); the equal
// split and the classes' remainders are one operation, an entry less its group's mean.

#include "marble/math/ZeroSummand.h"
#include "marble/math/Sorting.h"

#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <string_view>
#include <tuple>

#include "Metered.h"
#include "ZeroCertificate.h"
#include "ZeroKernel.h"
#include "ZeroSectors.h"

namespace marble::math {
namespace {

using Cell = ClassZeroSummandProblem::Cell;
using ClassGroups = std::vector<std::vector<Cell>>;
using detail::certified_bound;
using detail::Groups;
using detail::is_symmetric;
using detail::RationalMatrix;
using detail::weighted_bound;

std::expected<void, Error> check_block(const RationalMatrix &block, std::string_view who) {
  const std::size_t n = block.size();
  if (n == 0 || std::ranges::any_of(block, [n](const auto &row) { return row.size() != n; })) {
    return fail(ErrorCode::misuse, std::format("{}: the block is empty or not square", who));
  }
  return {};
}

std::expected<void, Error> check(const RationalMatrix &block, const std::vector<Rational> &moduli,
                                 const Groups &groups) {
  MARBLE_RETURN_IF_ERROR(check_block(block, "zero_summand"));
  const std::size_t n = block.size();
  if (moduli.empty()) {
    return fail(ErrorCode::misuse, "zero_summand: no moduli");
  }
  for (const auto &group : groups) {
    if (std::ranges::any_of(group, [n](const auto &cell) { return cell.first >= n || cell.second >= n; })) {
      return fail(ErrorCode::misuse, std::format("zero_summand: a group has an entry outside the {} × {} block", n, n));
    }
  }
  return {};
}

ClassGroups one_class(const Groups &groups) {
  ClassGroups out;
  out.reserve(groups.size());
  for (const auto &group : groups) {
    out.emplace_back();
    for (const auto &[i, j] : group) {
      out.back().push_back({.cls = 0, .row = i, .col = j});
    }
  }
  return out;
}

// x less each group's mean on its entries (a group's entries then sum to 0), an entry in no group as it is; a symmetric
// block's (i, j) and (j, i) one entry, so that a group listing either sets both. nullopt where an entry is in groups
// whose means differ.
std::optional<std::vector<RationalMatrix>> centered(std::vector<RationalMatrix> x, const ClassGroups &groups,
                                                    bool symmetric) {
  const std::size_t n = x.front().size();
  std::vector<std::vector<std::vector<std::optional<Rational>>>> set(
      x.size(), std::vector<std::vector<std::optional<Rational>>>(n, std::vector<std::optional<Rational>>(n)));
  for (const auto &group : groups) {
    Rational sum(0);
    for (const Cell &cell : group) {
      sum += x[cell.cls][cell.row][cell.col];
    }
    const Rational mean = sum * *divide(Rational(1), Rational(static_cast<std::int64_t>(group.size())));
    for (const Cell &cell : group) {
      const Rational value = x[cell.cls][cell.row][cell.col] - mean;
      for (const auto &[i, j] : {std::pair{cell.row, cell.col}, std::pair{cell.col, cell.row}}) {
        std::optional<Rational> &s = set[cell.cls][i][j];
        if (s.has_value() && *s != value) {
          return std::nullopt;
        }
        s = value;
        if (!symmetric) {
          break;
        }
      }
    }
  }
  for (std::size_t c = 0; c < x.size(); ++c) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if (const std::optional<Rational> &s = set[c][i][j]; s.has_value()) {
          x[c][i][j] = *s;
        }
      }
    }
  }
  return x;
}

bool assembles_to_zero(const std::vector<RationalMatrix> &z, const ClassGroups &groups) {
  return std::ranges::all_of(groups, [&](const auto &group) {
    Rational sum(0);
    for (const Cell &cell : group) {
      sum += z[cell.cls][cell.row][cell.col];
    }
    return sum.is_zero();
  });
}

RationalMatrix scaled(RationalMatrix z, const Rational &e) {
  for (auto &row : z) {
    for (Rational &v : row) {
      v *= e;
    }
  }
  return z;
}

} // namespace

std::expected<Groups, Error> cell_groups(const std::vector<CellIndex> &cell) {
  const std::size_t width = cell.empty() ? 0 : cell.front().corner.size();
  if (std::ranges::any_of(cell, [width](const CellIndex &index) { return index.corner.size() != width; })) {
    return fail(ErrorCode::misuse, "cell_groups: corners of different lengths");
  }
  std::map<std::tuple<std::vector<Integer>, std::vector<Integer>, std::vector<Integer>>,
           std::vector<std::pair<std::size_t, std::size_t>>>
      own;
  for (std::size_t i = 0; i < cell.size(); ++i) {
    for (std::size_t j = 0; j < cell.size(); ++j) {
      std::vector<Integer> offset = cell[j].corner;
      for (std::size_t a = 0; a < offset.size(); ++a) {
        offset[a] -= cell[i].corner[a];
      }
      own[{std::move(offset), cell[i].type, cell[j].type}].emplace_back(i, j);
    }
  }
  Groups out;
  out.reserve(own.size());
  for (auto &[key, group] : own) {
    out.push_back(std::move(group));
  }
  return out;
}

std::expected<ZeroSummand, Error> zero_summand(const Context &ctx, const ZeroSummandProblem &problem) {
  MARBLE_RETURN_IF_ERROR(check(problem.block, problem.moduli, problem.groups));
  const RationalMatrix &k = problem.block;
  const std::size_t n = k.size();
  if (!problem.cell.empty() && problem.cell.size() != n) {
    return fail(ErrorCode::misuse,
                std::format("zero_summand: {} cell rows for a {} × {} block", problem.cell.size(), n, n));
  }
  std::vector<Rational> moduli = problem.moduli;
  marble::sort(moduli);
  moduli.erase(std::ranges::unique(moduli).begin(), moduli.end());
  ZeroSummand best{.z = RationalMatrix(n, std::vector<Rational>(n)), .bound = Rational(0)};
  MARBLE_TRY(plain, certified_bound(ctx, k, moduli, best.z));
  best.bound = plain;
  if (plain.is_zero()) {
    return best;
  }
  // the families' Z at E* = 1: the equal split, −(k less its groups' means), and the sector pinch
  const ClassGroups groups = one_class(problem.groups);
  const bool symmetric = is_symmetric(k);
  std::vector<RationalMatrix> families;
  if (std::optional<std::vector<RationalMatrix>> c = centered({k}, groups, symmetric)) {
    families.push_back(scaled(std::move(c->front()), Rational(-1)));
  }
  if (detail::is_box(problem.cell)) {
    MARBLE_TRY(directions, detail::zero_kernel(detail::meter_of(ctx), n, problem.groups, symmetric));
    MARBLE_TRY(pinch, detail::sector_pinch(ctx, k, moduli, problem.cell, directions));
    if (pinch.has_value()) {
      families.push_back(*pinch);
    }
  }
  // the targets E*: each modulus, and the moduli's midrange (which centres them where nothing constrains Z)
  std::vector<Rational> targets = moduli;
  const Rational middle = (moduli.front() + moduli.back()) * *divide(Rational(1), Rational(2));
  if (!std::ranges::binary_search(moduli, middle)) {
    targets.push_back(middle);
  }
  for (const RationalMatrix &family : families) {
    for (const Rational &e : targets) {
      if (e.is_zero()) {
        continue;
      }
      std::vector<RationalMatrix> z{scaled(family, e)};
      if (!assembles_to_zero(z, groups)) {
        return internal_error("a zero summand's candidate assembles to zero");
      }
      MARBLE_TRY(bound, certified_bound(ctx, k, moduli, z.front()));
      if (bound < best.bound) {
        best = ZeroSummand{.z = std::move(z.front()), .bound = bound};
      }
    }
  }
  return best;
}

std::expected<ClassZeroSummand, Error> class_zero_summand(const Context &ctx, const ClassZeroSummandProblem &problem) {
  MARBLE_RETURN_IF_ERROR(check_block(problem.block, "class_zero_summand"));
  const RationalMatrix &k = problem.block;
  const std::size_t n = k.size();
  const std::size_t classes = problem.classes;
  if (classes == 0) {
    return fail(ErrorCode::misuse, "class_zero_summand: no classes");
  }
  for (const auto &group : problem.groups) {
    for (const Cell &cell : group) {
      if (cell.cls >= classes || cell.row >= n || cell.col >= n) {
        return fail(
            ErrorCode::misuse,
            std::format("class_zero_summand: a group has an entry outside its {} classes of {} × {}", classes, n, n));
      }
    }
  }
  if (problem.weights.size() != classes || std::ranges::any_of(problem.weights, [n](const std::vector<Rational> &w) {
        return w.size() != n || std::ranges::any_of(w, [](const Rational &v) { return v.sign() <= 0; });
      })) {
    return fail(ErrorCode::misuse, "class_zero_summand: the weights are not one positive value per row of each class");
  }
  if (!problem.cell.empty() && problem.cell.size() != n) {
    return fail(ErrorCode::misuse, "class_zero_summand: the cell has another length than the block");
  }
  const auto bound_of = [&](const std::vector<RationalMatrix> &z) -> std::expected<Rational, Error> {
    Rational bound(0);
    for (std::size_t c = 0; c < classes; ++c) {
      RationalMatrix m = z[c];
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          m[i][j] += k[i][j];
        }
      }
      MARBLE_TRY(each, weighted_bound(ctx, m, problem.weights[c]));
      bound = std::max(bound, each);
    }
    return bound;
  };
  const std::vector<RationalMatrix> zero(classes, RationalMatrix(n, std::vector<Rational>(n)));
  MARBLE_TRY(plain, bound_of(zero));
  ClassZeroSummand out{.z = zero, .bound = plain};
  if (problem.cell.empty()) {
    return out; // no interior's Z to start from
  }
  // the interior's Z in every class, each group's remainder split evenly over its entries
  MARBLE_TRY(own, cell_groups(problem.cell));
  MARBLE_TRY(
      interior,
      zero_summand(ctx, ZeroSummandProblem{.block = k, .moduli = {Rational(1)}, .groups = own, .cell = problem.cell}));
  std::optional<std::vector<RationalMatrix>> z =
      centered(std::vector(classes, interior.z), problem.groups, is_symmetric(k));
  if (!z.has_value()) {
    return out; // an entry two groups set unevenly: Z = 0
  }
  // a row with no entry in any group is a free degree of the support: Z_c cancels its row and column of k
  std::vector<std::vector<bool>> grouped(classes, std::vector<bool>(n, false));
  for (const auto &group : problem.groups) {
    for (const Cell &cell : group) {
      grouped[cell.cls][cell.row] = true;
      grouped[cell.cls][cell.col] = true;
    }
  }
  for (std::size_t c = 0; c < classes; ++c) {
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; !grouped[c][i] && j < n; ++j) {
        (*z)[c][i][j] = -k[i][j];
        (*z)[c][j][i] = -k[j][i];
      }
    }
  }
  if (!assembles_to_zero(*z, problem.groups)) {
    return internal_error("the classes' zero summand assembles to zero");
  }
  MARBLE_TRY(bound, bound_of(*z));
  if (bound < out.bound) {
    out = ClassZeroSummand{.z = *std::move(z), .bound = bound};
  }
  return out;
}

std::expected<Rational, Error> plain_bound(const Context &ctx, const std::vector<std::vector<Rational>> &block,
                                           const std::vector<Rational> &moduli) {
  MARBLE_RETURN_IF_ERROR(check(block, moduli, {}));
  const std::size_t n = block.size();
  return certified_bound(ctx, block, moduli, RationalMatrix(n, std::vector<Rational>(n, Rational(0))));
}

} // namespace marble::math
