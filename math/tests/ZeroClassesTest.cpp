// The zero summand with one Z per class of element (ZeroSummand.h, class_zero_summand):
// the MBB beam. A class is the set of sides of the grid an element touches
// (9 on a grid of 3 × 3 or more); the supports (x fixed on the left edge, y fixed at the bottom-right node) are rows
// and columns the assembled matrix does not have, so a Z entry that meets one of them is free. With the tight frame's
// weights (each row's node multiplicity) the bound is the interior's 400/91 at every size from 3 × 3 (the SDP
// on the frame that is not tight: 4.3934 at 3 × 3, 4.4491 from 4 × 4 up).

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>

#include <gtest/gtest.h>

#include "ZeroSummandFixture.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

using namespace testing;

// The beam's problem on nelx × nely elements of the Q4 plane-stress elasticity block (ν = 3/10, its dof order): the
// node (x, y) is x·(nely + 1) + y, an element (ex, ey) has the corners (0,1), (1,1), (1,0), (0,0) from (ex, ey), the
// dofs of node k are 2k and 2k + 1.
struct Beam {
  ClassZeroSummandProblem problem;
  std::size_t classes = 0;
  std::map<std::tuple<bool, bool, bool, bool>, std::size_t> keys; // a class's sides → its index
};

// `tight`: each class's weights its rows' node multiplicities; else the frame's overlap 4 everywhere.
Beam beam(std::size_t nelx, std::size_t nely, bool tight = true) {
  const Element e = elasticity();
  const std::size_t nodes = (nelx + 1) * (nely + 1);
  std::set<std::size_t> fixed;
  for (std::size_t y = 0; y <= nely; ++y) {
    fixed.insert(2 * y); // the x displacement of the left edge
  }
  fixed.insert(2 * nodes - 1); // the y displacement of the bottom-right node
  std::map<std::tuple<bool, bool, bool, bool>, std::size_t> classes;
  std::map<std::pair<std::size_t, std::size_t>, std::vector<ClassZeroSummandProblem::Cell>> places; // (p, q) → entries
  std::map<std::size_t, std::int64_t> shared;                                                       // a node's elements
  for (std::size_t ex = 0; ex < nelx; ++ex) {
    for (std::size_t ey = 0; ey < nely; ++ey) {
      for (const auto &[dx, dy] : e.corners) {
        ++shared[(ex + static_cast<std::size_t>(dx)) * (nely + 1) + ey + static_cast<std::size_t>(dy)];
      }
    }
  }
  std::map<std::size_t, std::vector<Rational>> weights; // a class's, from its first element (checked the same after)
  for (std::size_t ex = 0; ex < nelx; ++ex) {
    for (std::size_t ey = 0; ey < nely; ++ey) {
      const auto sides = std::make_tuple(ex == 0, ex == nelx - 1, ey == 0, ey == nely - 1);
      const std::size_t cls = classes.try_emplace(sides, classes.size()).first->second;
      std::vector<std::size_t> dofs;
      std::vector<Rational> w;
      for (const auto &[dx, dy] : e.corners) {
        const std::size_t node = (ex + static_cast<std::size_t>(dx)) * (nely + 1) + ey + static_cast<std::size_t>(dy);
        dofs.push_back(2 * node);
        dofs.push_back(2 * node + 1);
        w.insert(w.end(), 2, Rational(tight ? shared.at(node) : 4));
      }
      const auto [known, made] = weights.try_emplace(cls, w);
      EXPECT_EQ(known->second, w) << "a class whose elements' nodes differ";
      for (std::size_t a = 0; a < 8; ++a) {
        for (std::size_t b = 0; b < 8; ++b) {
          if (!fixed.contains(dofs[a]) && !fixed.contains(dofs[b]) && dofs[a] <= dofs[b]) {
            places[{dofs[a], dofs[b]}].push_back({.cls = cls, .row = a, .col = b});
          }
        }
      }
    }
  }
  Beam out{.problem = {.block = e.block, .classes = classes.size(), .groups = {}, .cell = cell_of(e), .weights = {}},
           .classes = classes.size(),
           .keys = classes};
  for (std::size_t c = 0; c < classes.size(); ++c) {
    out.problem.weights.push_back(weights.at(c));
  }
  for (auto &[place, cells] : places) {
    out.problem.groups.push_back(std::move(cells));
  }
  return out;
}

class ZeroClassesTest : public ::testing::Test {
protected:
  // The result with the claims that hold for every instance: each group sums to 0 exactly, each Z symmetric, A ≥
  // ‖diag(√w)·M·diag(√w)‖ for every class (M = k + Z_c) by an exact LDLᵀ of A²·W⁻¹ − M·W·M (congruent to A²·I − XᵀX),
  // and A no larger than the bound at every Z_c = 0.
  ClassZeroSummand solve(const ClassZeroSummandProblem &p) {
    std::expected<ClassZeroSummand, Error> s = class_zero_summand(ctx, p);
    EXPECT_TRUE(s.has_value()) << (s.has_value() ? "" : s.error().message);
    if (!s.has_value()) {
      return {.z = {}, .bound = Rational(0)};
    }
    for (const auto &group : p.groups) {
      Rational sum(0);
      for (const auto &cell : group) {
        sum += s->z[cell.cls][cell.row][cell.col];
      }
      EXPECT_TRUE(sum.is_zero());
    }
    const QuadraticField q1{Integer(1)};
    const std::size_t n = p.block.size();
    double plain = 0;
    for (std::size_t c = 0; c < s->z.size(); ++c) {
      const std::vector<Rational> &w = p.weights[c];
      Matrix m = s->z[c];
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          EXPECT_EQ(s->z[c][i][j], s->z[c][j][i]);
          m[i][j] += p.block[i][j];
        }
      }
      std::vector rows(n, std::vector(n, Quadratic{}));
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
          Rational mwm(0);
          for (std::size_t r = 0; r < n; ++r) {
            mwm += m[i][r] * w[r] * m[r][j];
          }
          rows[i][j] =
              QuadraticField::of((i == j ? s->bound * s->bound * *divide(Rational(1), w[i]) : Rational(0)) - mwm);
        }
      }
      const auto factored = ldl(ctx, q1, rows);
      EXPECT_TRUE(factored.has_value() && factored->has_value()) << "A²·W⁻¹ − M·W·M is not positive semidefinite";
      const std::expected<SquaredNorm, Error> unsummed = squared_norm(ctx, p.block, w, w);
      EXPECT_TRUE(unsummed.has_value());
      if (unsummed.has_value()) {
        plain =
            std::max(plain, unsummed->bound
                                ? unsummed->bound->to_double()
                                : std::sqrt(unsummed->squared.a.to_double() +
                                            unsummed->squared.b.to_double() * std::sqrt(unsummed->delta.to_double())));
      }
    }
    EXPECT_LE(s->bound.to_double(), plain * (1 + 1e-9));
    return *std::move(s);
  }
  // The certificate's relative slack 2^−τ, twice.
  [[nodiscard]] double slack() const { return 2 * std::ldexp(1.0, -static_cast<int>(ctx.budget().tau)); }
  Context ctx;
};

// The interior's 400/91 (its own block's floor at weight 4, the periodic optimum) bounds every boundary class as well.
TEST_F(ZeroClassesTest, ThreeByThreeIs400Over91) {
  const Beam b = beam(3, 3);
  EXPECT_EQ(b.classes, 9U);
  const ClassZeroSummand s = solve(b.problem);
  EXPECT_GE(s.bound, q(400, 91));
  EXPECT_LE(s.bound.to_double(), 400.0 / 91 * (1 + slack()));
}

// The distinct groups of a beam, each a sorted set of cells: the problem's constraints whatever their multiplicity.
std::set<std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>> constraintsOf(const Beam &b) {
  std::set<std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>> out;
  for (const auto &group : b.problem.groups) {
    std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> cells;
    cells.reserve(group.size());
    for (const auto &cell : group) {
      cells.emplace_back(cell.cls, cell.row, cell.col);
    }
    marble::sort(cells);
    out.insert(std::move(cells));
  }
  return out;
}

// From 4 × 4 the supports and the corners see every adjacency of classes (an edge element beside an edge element, an
// interior one beside an interior one), so the problem's constraints are the same set at every larger size (checked at
// 8 × 8); the bound is 400/91 at each, and on a rectangle.
TEST_F(ZeroClassesTest, FourByFourAndBeyondIs400Over91) {
  const Beam four = beam(4, 4);
  EXPECT_EQ(four.classes, 9U);
  const Beam eight = beam(8, 8);
  EXPECT_EQ(eight.classes, 9U);
  EXPECT_EQ(constraintsOf(eight), constraintsOf(four));
  for (const Beam *b : {&four, &eight}) {
    const ClassZeroSummand s = solve(b->problem);
    EXPECT_GE(s.bound, q(400, 91));
    EXPECT_LE(s.bound.to_double(), 400.0 / 91 * (1 + slack()));
  }
  for (const auto &[x, y] : {std::pair{3, 4}, std::pair{4, 3}}) {
    const ClassZeroSummand s = solve(beam(static_cast<std::size_t>(x), static_cast<std::size_t>(y)).problem);
    EXPECT_LE(s.bound.to_double(), 400.0 / 91 * (1 + slack()));
  }
}

// The frame that is not tight (the overlap 4 at every row, its boundary elements' missing neighbours padded) leaves
// the boundary classes above the interior: the bound lies between 400/91 and Z = 0's 40/7.
TEST_F(ZeroClassesTest, AFrameThatIsNotTight) {
  const ClassZeroSummand s = solve(beam(4, 4, false).problem);
  EXPECT_GT(s.bound.to_double(), 400.0 / 91 * 1.05);
  EXPECT_LT(s.bound.to_double(), 40.0 / 7);
}

// Lemma F1 in use: the classes' Zs solved on the 4 × 4 beam (the regime m₀ = 4) are the 8 × 8 beam's too: every group
// of the larger grid sums to 0 under them, each element taking its class's Z by its sides.
TEST_F(ZeroClassesTest, TheRegimesZsHoldOnALargerGrid) {
  const Beam four = beam(4, 4);
  const ClassZeroSummand s = solve(four.problem);
  for (const std::size_t m : {5U, 8U}) {
    const Beam large = beam(m, m);
    std::vector<std::size_t> to(large.classes); // a large grid's class → the regime's
    for (const auto &[sides, c] : large.keys) {
      to[c] = four.keys.at(sides);
    }
    for (const auto &group : large.problem.groups) {
      Rational sum(0);
      for (const auto &cell : group) {
        sum += s.z[to[cell.cls]][cell.row][cell.col];
      }
      EXPECT_TRUE(sum.is_zero()) << m;
    }
  }
}

// Where two groups would give one entry different shares, the classes stay at Z = 0 (the bound at Z = 0's): a two-point
// cell whose interior Z is diag(−1, 1) (the equal split of [[3, −1], [−1, 1]]), entry (0, 0) of class 0 alone in one
// group (its share +1) and beside class 1's (1, 1) in another (its share 0).
TEST_F(ZeroClassesTest, AnEntryTwoGroupsSetUnevenlyLeavesZAtZero) {
  const ClassZeroSummandProblem p{
      .block = {{Rational(3), Rational(-1)}, {Rational(-1), Rational(1)}},
      .classes = 2,
      .groups = {{{.cls = 0, .row = 0, .col = 0}}, {{.cls = 0, .row = 0, .col = 0}, {.cls = 1, .row = 1, .col = 1}}},
      .cell = {{.corner = {Integer(0)}, .type = {}}, {.corner = {Integer(1)}, .type = {}}},
      .weights = {{Rational(1), Rational(1)}, {Rational(1), Rational(1)}}};
  const ClassZeroSummand s = solve(p);
  for (const Matrix &z : s.z) {
    EXPECT_TRUE(std::ranges::all_of(z, [](const auto &row) { return std::ranges::all_of(row, &Rational::is_zero); }));
  }
}

// Fewer classes at the small sizes: m = 1 is one class (all four sides), 2 × 2 four.
TEST_F(ZeroClassesTest, TheClassesOfASmallGrid) {
  EXPECT_EQ(beam(1, 1).classes, 1U);
  EXPECT_EQ(beam(2, 2).classes, 4U);
  EXPECT_EQ(beam(3, 3).classes, 9U);
  for (const std::size_t m : {1U, 2U}) {
    solve(beam(m, m).problem); // its claims, the bound at Z = 0's at most among them
  }
}

// One class of all the elements is the one-Z form on a grid where every element has the same neighbours: the periodic
// beam's Z, a class problem with the groups of the elasticity fixture.
TEST_F(ZeroClassesTest, OneClassIsTheOrdinaryZeroSummand) {
  const ZeroSummandProblem ordinary = problem_of(elasticity(), {Rational(1)});
  ClassZeroSummandProblem classes{.block = ordinary.block,
                                  .classes = 1,
                                  .groups = {},
                                  .cell = ordinary.cell,
                                  .weights = {std::vector<Rational>(ordinary.block.size(), Rational(1))}};
  for (const auto &group : ordinary.groups) {
    classes.groups.emplace_back();
    for (const auto &[i, j] : group) {
      classes.groups.back().push_back({.cls = 0, .row = i, .col = j});
    }
  }
  const ClassZeroSummand a = solve(classes);
  const std::expected<ZeroSummand, Error> b = zero_summand(ctx, ordinary);
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(a.bound, b->bound);
  EXPECT_EQ(a.z.front(), b->z);
}

TEST_F(ZeroClassesTest, Misuse) {
  ClassZeroSummandProblem p = beam(3, 3).problem;
  p.groups.front().push_back({.cls = p.classes, .row = 0, .col = 0});
  EXPECT_EQ(class_zero_summand(ctx, p).error().code, ErrorCode::misuse);
  p.groups.front().pop_back();
  p.weights.pop_back(); // a class without weights
  EXPECT_EQ(class_zero_summand(ctx, p).error().code, ErrorCode::misuse);
  p.weights.push_back(std::vector<Rational>(p.block.size(), Rational(0))); // a weight that is not positive
  EXPECT_EQ(class_zero_summand(ctx, p).error().code, ErrorCode::misuse);
  p.weights.back().assign(p.block.size(), Rational(1));
  p.cell.pop_back(); // a cell shorter than the block
  EXPECT_EQ(class_zero_summand(ctx, p).error().code, ErrorCode::misuse);
  p.cell.clear();
  p.classes = 0;
  EXPECT_EQ(class_zero_summand(ctx, p).error().code, ErrorCode::misuse);
}

} // namespace
} // namespace marble::math
