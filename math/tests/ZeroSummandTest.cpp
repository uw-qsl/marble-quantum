// The zero summand (ZeroSummand.h): the FEM table (Poisson 4 and 12, elasticity 400/91 and 1200/91, each the
// optimum: the sector pinch reaches the floor no Z goes below), the exactness of Z and of A, a block that is not
// symmetric, the cases with no kernel and with a free one, cells in one and three dimensions, and the refusals.

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <tuple>

#include <gtest/gtest.h>

#include "ZeroSummandFixture.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

using namespace testing;

// The relative slack of a certified bound (Spectral.h's A < √λ·(1 + 2^−τ)).
double slack(const Context &ctx) { return std::ldexp(1.0, -static_cast<int>(ctx.budget().tau)); }

class ZeroSummandTest : public ::testing::Test {
protected:
  // The zero summand of `p`, with the claims that hold for every instance: every group sums to 0 exactly, Z symmetric
  // where the block is, A ≥ ‖E·k + Z‖ by an independent exact LDLᵀ, and A no larger than the bound for Z = 0.
  ZeroSummand solve(const ZeroSummandProblem &p) {
    std::expected<ZeroSummand, Error> s = zero_summand(ctx, p);
    EXPECT_TRUE(s.has_value()) << (s.has_value() ? "" : s.error().message);
    if (!s.has_value()) {
      return {.z = {}, .bound = Rational(0)};
    }
    expect_assembles_to_zero(p, s->z);
    expect_bounds_norms(ctx, p, *s);
    ZeroSummandProblem none = p;
    none.groups.clear();
    for (std::size_t i = 0; i < p.block.size(); ++i) {
      for (std::size_t j = 0; j < p.block.size(); ++j) {
        none.groups.push_back({{i, j}}); // every entry pinned to 0: the kernel is {0}
      }
    }
    const std::expected<ZeroSummand, Error> plain = zero_summand(ctx, none);
    const std::expected<Rational, Error> unsummed = plain_bound(ctx, p.block, p.moduli);
    EXPECT_TRUE(plain.has_value());
    EXPECT_TRUE(unsummed.has_value());
    if (plain.has_value() && unsummed.has_value()) {
      EXPECT_LE(s->bound, plain->bound);
      EXPECT_EQ(*unsummed, plain->bound); // the bound at Z = 0, by itself (two-phase assembly where Z is refused)
    }
    return *std::move(s);
  }
  [[nodiscard]] double alpha(const ZeroSummand &s) const { return 4 * s.bound.to_double(); }
  Context ctx;
};

TEST_F(ZeroSummandTest, PoissonHomogeneousIsFour) {
  const ZeroSummand s = solve(problem_of(poisson(), {Rational(1)}));
  EXPECT_GE(s.bound, Rational(1)); // the optimum, exactly: no Z does better
  EXPECT_LE(alpha(s), 4 * (1 + 2 * slack(ctx)));
}

TEST_F(ZeroSummandTest, PoissonTwoPhaseIsTwelve) {
  const ZeroSummand s = solve(problem_of(poisson(), {Rational(1), Rational(3)}));
  EXPECT_GE(s.bound, Rational(3));
  EXPECT_LE(alpha(s), 12 * (1 + 2 * slack(ctx)));
}

TEST_F(ZeroSummandTest, ElasticityHomogeneousIs400Over91) {
  const ZeroSummand s = solve(problem_of(elasticity(), {Rational(1)}));
  EXPECT_GE(s.bound, q(100, 91)); // 4A = 400/91 = 4.3956044, the optimum
  EXPECT_LE(alpha(s), 400.0 / 91 * (1 + 2 * slack(ctx)));
}

// One Z for both phases: the pinch of 3·k (the dominant phase's couplings cancelled, the other's within its room), at
// the floor 3·100/91 of the stiff phase.
TEST_F(ZeroSummandTest, ElasticityTwoPhaseIs1200Over91) {
  const ZeroSummand s = solve(problem_of(elasticity(), {Rational(1), Rational(3)}));
  EXPECT_GE(s.bound, q(300, 91));
  EXPECT_LE(alpha(s), 1200.0 / 91 * (1 + 2 * slack(ctx)));
}

// Without the cell (no parity basis) only the equal split and Z = 0 are tried: elasticity's equal split is its least
// Frobenius norm, 4·A = 465/91 (5.11), below Z = 0's 40/7 and above the pinch's 400/91.
TEST_F(ZeroSummandTest, WithoutTheCellTheEqualSplit) {
  ZeroSummandProblem p = problem_of(elasticity(), {Rational(1)});
  p.cell.clear();
  const ZeroSummand s = solve(p);
  EXPECT_GT(alpha(s), 400.0 / 91 * 1.1);
  EXPECT_LT(alpha(s), 40.0 / 7);
}

// Duplicated and reordered moduli are the same problem; a zero modulus is a phase of Z alone.
TEST_F(ZeroSummandTest, ModuliAreASet) {
  const ZeroSummand a = solve(problem_of(poisson(), {Rational(1), Rational(3)}));
  const ZeroSummand b = solve(problem_of(poisson(), {Rational(3), Rational(1), Rational(3)}));
  EXPECT_EQ(a.z, b.z);
  EXPECT_EQ(a.bound, b.bound);
  const ZeroSummand with_zero = solve(problem_of(poisson(), {Rational(0), Rational(1)}));
  EXPECT_GE(with_zero.bound, Rational(1)); // the phase 0 needs ‖Z‖ ≤ A, which the optimum 1 of {1} has to meet
}

TEST_F(ZeroSummandTest, Deterministic) {
  const ZeroSummandProblem p = problem_of(elasticity(), {Rational(1), Rational(3)});
  const Context other;
  const ZeroSummand a = solve(p);
  const std::expected<ZeroSummand, Error> b = zero_summand(other, p);
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(a.z, b->z);
  EXPECT_EQ(a.bound, b->bound);
  EXPECT_EQ(ctx.work_spent() > 0, other.work_spent() > 0);
}

// A block that is not symmetric (an advection–diffusion window on three points, its offsets spread unevenly) takes a
// general Z: the equal split along each diagonal (the groups: the entries at one offset sum to zero), a Toeplitz block.
TEST_F(ZeroSummandTest, NonSymmetricBlockTakesTheEqualSplit) {
  const Matrix k = {{Rational(2), Rational(-1), Rational(0)},
                    {Rational(-3), Rational(2), Rational(0)},
                    {Rational(0), Rational(0), Rational(2)}};
  ZeroSummandProblem p{.block = k, .moduli = {Rational(1)}, .groups = {}, .cell = {}};
  for (int d = -2; d <= 2; ++d) {
    p.groups.emplace_back();
    for (int i = 0; i < 3; ++i) {
      if (i + d >= 0 && i + d < 3) {
        p.groups.back().emplace_back(i, i + d);
      }
    }
  }
  const ZeroSummand s = solve(p);
  for (std::size_t i = 0; i + 1 < 3; ++i) { // k + Z is Toeplitz: −1/2 above the diagonal, −3/2 below, 2 on it
    EXPECT_EQ(k[i][i + 1] + s.z[i][i + 1], q(-1, 2));
    EXPECT_EQ(k[i + 1][i] + s.z[i + 1][i], q(-3, 2));
  }
  const std::expected<Rational, Error> plain = plain_bound(ctx, k, p.moduli);
  ASSERT_TRUE(plain.has_value());
  EXPECT_LT(s.bound, *plain);
}

// A kernel of {0} (every entry pinned) returns Z = 0 and A = max_E ‖E·k‖; with no constraints at all Z may be anything,
// and the midrange's split centres the phases: −(E₁ + E₃)/2·k, leaving ‖k‖·(E₃ − E₁)/2, the optimum.
TEST_F(ZeroSummandTest, KernelExtremes) {
  const Matrix k = {{Rational(3), Rational(0)}, {Rational(0), Rational(4)}};
  ZeroSummandProblem pinned{.block = k, .moduli = {Rational(1), Rational(2)}, .groups = {}};
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      pinned.groups.push_back({{i, j}});
    }
  }
  const std::expected<ZeroSummand, Error> none = zero_summand(ctx, pinned);
  ASSERT_TRUE(none.has_value());
  EXPECT_EQ(none->z, (Matrix{{Rational(0), Rational(0)}, {Rational(0), Rational(0)}}));
  EXPECT_GE(none->bound, Rational(8));
  EXPECT_LE(none->bound.to_double(), 8 * (1 + slack(ctx)));

  const ZeroSummandProblem free{.block = k, .moduli = {Rational(1), Rational(3)}, .groups = {}, .cell = {}};
  const ZeroSummand s = solve(free);
  EXPECT_GE(s.bound, Rational(4));
  EXPECT_LE(s.bound.to_double(), 4 * (1 + 2 * slack(ctx)));
  // the zero block has nothing to cancel: Z = 0, A = 0
  const std::expected<ZeroSummand, Error> zero =
      zero_summand(ctx, {.block = {{Rational(0)}}, .moduli = {Rational(1)}, .groups = {}, .cell = {}});
  ASSERT_TRUE(zero.has_value());
  EXPECT_TRUE(zero->bound.is_zero());
}

// A symmetric block of six points on a line with a deterministic spread of entries, two and three phases: the claims of
// `solve` hold, and a third phase never lowers the optimum of the first two.
TEST_F(ZeroSummandTest, ALineOfSixPoints) {
  Element line{.block = {}, .corners = {}, .components = 1};
  for (int i = 0; i < 6; ++i) {
    line.corners.emplace_back(i, 0);
    line.block.emplace_back();
    for (int j = 0; j < 6; ++j) {
      line.block.back().push_back(q(i == j ? 2 + i % 3 : -((i * j + i + j) % 4), 1 + (i + j) % 3));
    }
  }
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < i; ++j) {
      line.block[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          line.block[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
    }
  }
  const ZeroSummand two = solve(problem_of(line, {Rational(1), Rational(2)}));
  const ZeroSummand three = solve(problem_of(line, {Rational(1), Rational(2), Rational(3)}));
  EXPECT_GE(three.bound.to_double(), two.bound.to_double() * (1 - 4 * slack(ctx)));
}

// plain_bound: the bound at Z = 0, and misuse as zero_summand's; a block past double's range is exact too (no floating
// point anywhere: its zero summand is the unit block's scaled).
TEST_F(ZeroSummandTest, ThePlainBound) {
  const Rational big = *Rational::from_text("1" + std::string(400, '0'));
  Element e = poisson();
  for (auto &row : e.block) {
    for (Rational &v : row) {
      v = v * big;
    }
  }
  const ZeroSummandProblem p = problem_of(e, {Rational(1), Rational(3)});
  const std::expected<ZeroSummand, Error> large = zero_summand(ctx, p);
  ASSERT_TRUE(large.has_value()) << large.error().message;
  EXPECT_GE(large->bound, Rational(3) * big);
  const std::expected<Rational, Error> plain = plain_bound(ctx, p.block, p.moduli);
  ASSERT_TRUE(plain.has_value()) << plain.error().message;
  const std::expected<Rational, Error> unit = plain_bound(ctx, poisson().block, p.moduli);
  ASSERT_TRUE(unit.has_value());
  // A ≥ ‖3·k‖ ≥ 3·|k₀₀| (a norm at least any entry): 2·10^400 and 2
  EXPECT_GE(*plain, Rational(2) * big);
  EXPECT_GE(*unit, Rational(2));
  EXPECT_FALSE(plain_bound(ctx, {}, {Rational(1)}).has_value());
  EXPECT_FALSE(plain_bound(ctx, poisson().block, {}).has_value());
}

// A cell's problem on its own groups (ZeroSummand.h's cell_groups), for cells of any dimension.
ZeroSummandProblem own(const Matrix &k, const std::vector<CellIndex> &cell, std::vector<Rational> moduli) {
  const std::expected<std::vector<std::vector<std::pair<std::size_t, std::size_t>>>, Error> groups = cell_groups(cell);
  EXPECT_TRUE(groups.has_value());
  return {
      .block = k, .moduli = std::move(moduli), .groups = groups.value_or(decltype(groups)::value_type{}), .cell = cell};
}

// A hexahedral cell (8 corners, three axes): the Q1 Laplacian, ∑ over the axes of K₁ ⊗ M₁ ⊗ M₁ (K₁ the 1D stiffness,
// M₁ the mass), is already diagonal in its parity basis, so its bound is the floor 1/2 at once (8·A = σ₁ = 4), and 3/2
// for the phases {1, 3}.
TEST_F(ZeroSummandTest, AHexahedralCell) {
  const auto k1 = [](std::size_t a, std::size_t b) { return a == b ? Rational(1) : Rational(-1); };
  const auto m1 = [](std::size_t a, std::size_t b) { return a == b ? q(1, 3) : q(1, 6); };
  Matrix k(8, std::vector<Rational>(8));
  std::vector<CellIndex> cell;
  cell.reserve(8);
  for (std::size_t i = 0; i < 8; ++i) {
    cell.push_back(
        {.corner = {Integer(static_cast<std::int64_t>(i >> 2U)), Integer(static_cast<std::int64_t>((i >> 1U) & 1U)),
                    Integer(static_cast<std::int64_t>(i & 1U))},
         .type = {}});
    for (std::size_t j = 0; j < 8; ++j) {
      const std::array<std::size_t, 3> a = {i >> 2U, (i >> 1U) & 1U, i & 1U};
      const std::array<std::size_t, 3> b = {j >> 2U, (j >> 1U) & 1U, j & 1U};
      for (std::size_t axis = 0; axis < 3; ++axis) {
        Rational term(1);
        for (std::size_t c = 0; c < 3; ++c) {
          term *= c == axis ? k1(a[c], b[c]) : m1(a[c], b[c]);
        }
        k[i][j] += term;
      }
    }
  }
  const ZeroSummand one = solve(own(k, cell, {Rational(1)}));
  EXPECT_GE(one.bound, q(1, 2));
  EXPECT_LE(one.bound.to_double(), 0.5 * (1 + 2 * slack(ctx)));
  const ZeroSummand two = solve(own(k, cell, {Rational(1), Rational(3)}));
  EXPECT_GE(two.bound, q(3, 2));
  EXPECT_LE(two.bound.to_double(), 1.5 * (1 + 2 * slack(ctx)));
}

// A two-point cell of a line with two types whose coupling between the sectors is partly antisymmetric: the symmetric
// part is dropped (the kernel's), the antisymmetric part stays (no Z moves it), and the bound is the norm of what is
// left, below Z = 0's.
TEST_F(ZeroSummandTest, ALineCellKeepsWhatItMustNot) {
  // in the parity basis: D₀ = diag(1, 0), D₁ = diag(0, 1), and the coupling [[0, 2], [0, 0]] (sym part 1, antisym 1)
  const Matrix kh = {{Rational(1), Rational(0), Rational(0), Rational(2)},
                     {Rational(0), Rational(0), Rational(0), Rational(0)},
                     {Rational(0), Rational(0), Rational(0), Rational(0)},
                     {Rational(2), Rational(0), Rational(0), Rational(1)}};
  // back to the nodes: index 2·corner + type, H = [[1, 1], [1, −1]] ⊗ I₂, k = H·k̂·Hᵀ/2
  Matrix k(4, std::vector<Rational>(4));
  const auto h = [](std::size_t node, std::size_t col) {
    return (node % 2 != col % 2) ? 0 : ((node / 2) * (col / 2)) % 2 == 0 ? 1 : -1;
  };
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      for (std::size_t p = 0; p < 4; ++p) {
        for (std::size_t r = 0; r < 4; ++r) {
          k[i][j] += Rational(static_cast<std::int64_t>(h(i, p)) * h(j, r)) * kh[p][r] * q(1, 2);
        }
      }
    }
  }
  std::vector<CellIndex> cell;
  cell.reserve(4);
  for (std::size_t i = 0; i < 4; ++i) {
    cell.push_back(
        {.corner = {Integer(static_cast<std::int64_t>(i / 2))}, .type = {Integer(static_cast<std::int64_t>(i % 2))}});
  }
  const ZeroSummand s = solve(own(k, cell, {Rational(1)}));
  const std::expected<Rational, Error> plain = plain_bound(ctx, k, {Rational(1)});
  ASSERT_TRUE(plain.has_value());
  EXPECT_LT(s.bound, *plain);
  EXPECT_GE(s.bound, Rational(1)); // the floor, max ‖D_s‖
}

// A symmetric block given one group of each transposed pair (as a free boundary lists a place once, p ≤ q): the equal
// split sets each entry's mirror too, so it is the one of the problem with every group.
TEST_F(ZeroSummandTest, AGroupListingOneOrientationSetsBoth) {
  const ZeroSummandProblem both = problem_of(elasticity(), {Rational(1)});
  ZeroSummandProblem upper = both;
  upper.cell.clear();
  const auto sorted = [](std::vector<std::pair<std::size_t, std::size_t>> g, bool transpose) {
    for (auto &[i, j] : g) {
      if (transpose) {
        std::swap(i, j);
      }
    }
    marble::sort(g);
    return g;
  };
  std::erase_if(upper.groups, [&](const auto &group) { return sorted(group, true) < sorted(group, false); });
  EXPECT_LT(upper.groups.size(), both.groups.size());
  ZeroSummandProblem full = both;
  full.cell.clear();
  const ZeroSummand a = solve(upper);
  const ZeroSummand b = solve(full);
  EXPECT_EQ(a.z, b.z);
  EXPECT_EQ(a.bound, b.bound);
}

// The cell's own groups, and the cells that are not boxes: a type twice at a corner, three values on an axis, corners
// of different lengths, no axis at all; each leaves the equal split and Z = 0 (the same bound as without the cell).
TEST_F(ZeroSummandTest, CellsThatAreNotBoxes) {
  const auto c = [](const std::vector<std::int64_t> &corner, std::int64_t type) {
    CellIndex out;
    for (const std::int64_t v : corner) {
      out.corner.emplace_back(v);
    }
    out.type.emplace_back(type);
    return out;
  };
  const std::vector<std::vector<CellIndex>> bad = {
      {c({0}, 0), c({0}, 0), c({1}, 0), c({1}, 1)}, // a type twice at corner 0
      {c({0}, 0), c({1}, 0), c({2}, 0), c({3}, 0)}, // four values on the axis
      {c({0}, 0), c({1}, 0), c({0}, 1), c({1}, 1)}, // a box (the control)
      {c({0}, 0), c({0}, 1), c({0}, 2), c({0}, 3)}, // no axis that moves
  };
  const Matrix k = {{Rational(2), Rational(-1), Rational(0), Rational(1)},
                    {Rational(-1), Rational(2), Rational(1), Rational(0)},
                    {Rational(0), Rational(1), Rational(2), Rational(-1)},
                    {Rational(1), Rational(0), Rational(-1), Rational(2)}};
  for (std::size_t b = 0; b < bad.size(); ++b) {
    const ZeroSummandProblem p = own(k, bad[b], {Rational(1)});
    ZeroSummandProblem none = p;
    none.cell.clear();
    const ZeroSummand with = solve(p);
    const ZeroSummand without = solve(none);
    if (b == 2) {
      EXPECT_LE(with.bound, without.bound); // the box: the pinch is tried too
    } else {
      EXPECT_EQ(with.bound, without.bound) << b;
    }
  }
  const std::vector<std::vector<CellIndex>> ragged = {
      {c({0}, 0), c({1, 0}, 0)},
      {c({0, 1}, 0), c({1}, 0)},
      {c({}, 0), c({1}, 0)},
      {c({0}, 0), c({}, 0)},
  };
  for (const auto &cell : ragged) {
    const auto groups = cell_groups(cell);
    ASSERT_FALSE(groups.has_value());
    EXPECT_EQ(groups.error().code, ErrorCode::misuse);
  }
}

TEST_F(ZeroSummandTest, MalformedProblemsAreMisuse) {
  const Matrix k = {{Rational(1), Rational(0)}, {Rational(0), Rational(1)}};
  const std::vector<ZeroSummandProblem> bad = {
      {.block = {}, .moduli = {Rational(1)}, .groups = {}, .cell = {}},
      {.block = {{Rational(1), Rational(0)}}, .moduli = {Rational(1)}, .groups = {}, .cell = {}},
      {.block = {{Rational(1), Rational(0)}, {Rational(0)}}, .moduli = {Rational(1)}, .groups = {}, .cell = {}},
      {.block = k, .moduli = {}, .groups = {}, .cell = {}},
      {.block = k, .moduli = {Rational(1)}, .groups = {{{0, 2}}}, .cell = {}},
      {.block = k, .moduli = {Rational(1)}, .groups = {{{0, 0}, {5, 0}}}, .cell = {}},
      {.block = k, .moduli = {Rational(1)}, .groups = {}, .cell = {CellIndex{}}}};
  for (const ZeroSummandProblem &p : bad) {
    const std::expected<ZeroSummand, Error> r = zero_summand(ctx, p);
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().code, ErrorCode::misuse);
  }
}

// The work budget refuses, and nothing hangs: the kernel's matrices are charged before any of them is made.
TEST_F(ZeroSummandTest, BudgetsRefuse) {
  const ZeroSummandProblem p = problem_of(elasticity(), {Rational(1), Rational(3)});
  Budget little;
  little.compilation_steps = 100;
  const Context starved(Domain(), little);
  const std::expected<ZeroSummand, Error> over = zero_summand(starved, p);
  ASSERT_FALSE(over.has_value());
  EXPECT_EQ(over.error().code, ErrorCode::budget_exceeded);
  EXPECT_EQ(over.error().site(), "math.work");

  // charged before anything is made (a 128-wide block would allocate gigabytes first): a 128 × 128 block's kernel,
  // about 2^28 entries, charged past the two million steps that leave room for its characteristic polynomial
  ZeroSummandProblem wide{.block = std::vector<std::vector<Rational>>(128, std::vector<Rational>(128, Rational(0))),
                          .moduli = {Rational(1)},
                          .groups = {{{0, 1}}},
                          .cell = {}};
  wide.block[0][0] = Rational(1);
  for (std::size_t i = 0; i < 128; ++i) { // a box of seven axes: the sector pinch's kernel, counted first
    std::vector<Integer> corner;
    corner.reserve(7);
    for (std::size_t a = 0; a < 7; ++a) {
      corner.emplace_back(static_cast<std::int64_t>((i >> a) & 1U));
    }
    wide.cell.push_back({.corner = std::move(corner), .type = {}});
  }
  Budget twoMillion;
  twoMillion.compilation_steps = 2'000'000;
  const Context limited(Domain(), twoMillion);
  const std::expected<ZeroSummand, Error> huge = zero_summand(limited, wide);
  ASSERT_FALSE(huge.has_value());
  EXPECT_EQ(huge.error().site(), "math.work");
  EXPECT_NE(huge.error().message.find("the zero summand's kernel"), std::string::npos) << huge.error().message;
}

// The work is charged, the same on every run, and grows with the block's size.
TEST_F(ZeroSummandTest, TheWorkIsChargedAndGrows) {
  const Context first;
  const Context second;
  const ZeroSummandProblem small = problem_of(poisson(), {Rational(1)});
  ASSERT_TRUE(zero_summand(first, small).has_value());
  ASSERT_TRUE(zero_summand(second, small).has_value());
  EXPECT_EQ(first.work_spent(), second.work_spent());
  EXPECT_GT(first.work_spent(), 0U);
  const Context third;
  ASSERT_TRUE(zero_summand(third, problem_of(elasticity(), {Rational(1)})).has_value());
  EXPECT_GT(third.work_spent(), first.work_spent());
  EXPECT_LT(third.work_spent(),
            third.budget().compilation_steps / 100); // elasticity's in a hundredth of the budget's work
}

} // namespace
} // namespace marble::math
