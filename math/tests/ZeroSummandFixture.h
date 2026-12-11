#pragma once

// The helpers of ZeroSummandTest.cpp: the finite elements (Q1 Poisson,
// Q4 plane-stress elasticity in its dof order), their constraint groups ("assembles to zero" per corner offset and
// component pair), and the exact checks of a result.

#include <map>
#include <tuple>

#include <gtest/gtest.h>

#include "marble/math/Budget.h"
#include "marble/math/Spectral.h"
#include "marble/math/ZeroSummand.h"

namespace marble::math::testing {

using Matrix = std::vector<std::vector<Rational>>;

inline Rational q(std::int64_t p, std::int64_t r) { return *Rational::fraction(Integer(p), Integer(r)); }

// An element: its block, its corners and its components per corner.
struct Element {
  Matrix block;
  std::vector<std::pair<int, int>> corners;
  std::size_t components = 1;
};

// Q1 Poisson on the unit square, corners (0,0), (1,0), (0,1), (1,1): 2/3 on the diagonal, −1/6 to a neighbour along an
// edge, −1/3 across the diagonal.
inline Element poisson() {
  Element e{.block = {}, .corners = {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, .components = 1};
  for (int i = 0; i < 4; ++i) {
    e.block.emplace_back();
    for (int j = 0; j < 4; ++j) {
      e.block.back().push_back(i == j ? q(2, 3) : (i + j == 3) ? q(-1, 3) : q(-1, 6));
    }
  }
  return e;
}

// Q4 plane-stress elasticity, ν = 3/10, its element matrix in its dof order (its kk
// and permutation table), corners (0,1), (1,1), (1,0), (0,0).
inline Element elasticity() {
  const Rational nu = q(3, 10);
  const std::vector<Rational> kk = {q(1, 2) - nu * q(1, 6),
                                    q(1, 8) + nu * q(1, 8),
                                    q(-1, 4) - nu * q(1, 12),
                                    q(-1, 8) + nu * q(3, 8),
                                    q(-1, 4) + nu * q(1, 12),
                                    q(-1, 8) - nu * q(1, 8),
                                    nu * q(1, 6),
                                    q(1, 8) - nu * q(3, 8)};
  const std::vector<std::vector<int>> p = {{0, 1, 2, 3, 4, 5, 6, 7}, {1, 0, 7, 6, 5, 4, 3, 2}, {2, 7, 0, 5, 6, 3, 4, 1},
                                           {3, 6, 5, 0, 7, 2, 1, 4}, {4, 5, 6, 7, 0, 1, 2, 3}, {5, 4, 3, 2, 1, 0, 7, 6},
                                           {6, 3, 4, 1, 2, 7, 0, 5}, {7, 2, 1, 4, 3, 6, 5, 0}};
  const Rational scale = *divide(Rational(1), Rational(1) - nu * nu);
  Element e{.block = {}, .corners = {{0, 1}, {1, 1}, {1, 0}, {0, 0}}, .components = 2};
  for (const auto &row : p) {
    e.block.emplace_back();
    for (const int index : row) {
      e.block.back().push_back(scale * kk[static_cast<std::size_t>(index)]);
    }
  }
  return e;
}

// The cell's rows: index c·nc + a at corner c, of type a.
inline std::vector<CellIndex> cell_of(const Element &e) {
  std::vector<CellIndex> out;
  for (const auto &[x, y] : e.corners) {
    for (std::size_t a = 0; a < e.components; ++a) {
      out.push_back({.corner = {Integer(x), Integer(y)}, .type = {Integer(static_cast<std::int64_t>(a))}});
    }
  }
  return out;
}

// The groups of the reference's constraint_rows: for a pair of corners the offset d = corner₂ − corner₁ and a pair of
// components (a, b), the entries (c·nc + a, c₂·nc + b) with that (d, a, b).
inline ZeroSummandProblem problem_of(const Element &e, std::vector<Rational> moduli) {
  std::map<std::tuple<int, int, std::size_t, std::size_t>, std::vector<std::pair<std::size_t, std::size_t>>> groups;
  const std::size_t nc = e.components;
  for (std::size_t c = 0; c < e.corners.size(); ++c) {
    for (std::size_t c2 = 0; c2 < e.corners.size(); ++c2) {
      for (std::size_t a = 0; a < nc; ++a) {
        for (std::size_t b = 0; b < nc; ++b) {
          groups[{e.corners[c2].first - e.corners[c].first, e.corners[c2].second - e.corners[c].second, a, b}]
              .emplace_back(c * nc + a, c2 * nc + b);
        }
      }
    }
  }
  ZeroSummandProblem p{.block = e.block, .moduli = std::move(moduli), .groups = {}, .cell = cell_of(e)};
  for (auto &[key, group] : groups) {
    p.groups.push_back(std::move(group));
  }
  return p;
}

inline Matrix phase(const ZeroSummandProblem &p, const Rational &modulus, const Matrix &z) {
  Matrix m = z;
  for (std::size_t i = 0; i < m.size(); ++i) {
    for (std::size_t j = 0; j < m.size(); ++j) {
      m[i][j] += modulus * p.block[i][j];
    }
  }
  return m;
}

// Every group of `p` sums to exactly 0 in z.
inline void expect_assembles_to_zero(const ZeroSummandProblem &p, const Matrix &z) {
  for (const auto &group : p.groups) {
    Rational sum(0);
    for (const auto &[i, j] : group) {
      sum += z[i][j];
    }
    EXPECT_TRUE(sum.is_zero());
  }
}

// A²·I − MᵀM is positive semidefinite for every phase's M = E·k + Z, by an exact LDLᵀ (Spectral.h): A ≥ ‖M‖, checked
// independently of the certificate's route (largest_eigenvalue).
inline void expect_bounds_norms(const Context &ctx, const ZeroSummandProblem &p, const ZeroSummand &s) {
  const QuadraticField q1{Integer(1)};
  for (const Rational &modulus : p.moduli) {
    const Matrix m = phase(p, modulus, s.z);
    const std::size_t n = m.size();
    std::vector rows(n, std::vector(n, Quadratic{}));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        Rational gram(0);
        for (std::size_t r = 0; r < n; ++r) {
          gram += m[r][i] * m[r][j];
        }
        rows[i][j] = QuadraticField::of((i == j ? s.bound * s.bound : Rational(0)) - gram);
      }
    }
    const auto factored = ldl(ctx, q1, rows);
    ASSERT_TRUE(factored.has_value());
    EXPECT_TRUE(factored->has_value()) << "A² I − MᵀM is not positive semidefinite for E = " << modulus.text();
  }
}

} // namespace marble::math::testing
