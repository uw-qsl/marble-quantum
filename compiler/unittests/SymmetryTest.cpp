// The symmetry split's exact algebra (Symmetry.cpp, CompressionPlan.cpp),
// on rational matrices without a pipeline: the involutions a matrix has, the group's projectors and
// change of basis, and the plan (the sectors' bases, cores, and Ā rebuilt from them).

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <set>

#include "Construct/Compression.h"

namespace marble::construct {
namespace {

// The meter the plans' Gram–Schmidt is charged to (Compression.h's planOf): the default budget's.
const math::Context &planContext() {
  static const math::Context ctx;
  return ctx;
}

using math::Integer;
using math::Rational;

Rational q(std::int64_t p, std::int64_t d = 1) { return *Rational::fraction(Integer(p), Integer(d)); }

constexpr std::uint64_t kNodes = 100'000; // Budget::value_size

// F1 on (Range 3)³ in stored order.
RMatrix f1() {
  const std::vector<Rational> w{q(1, 4), q(1, 4), q(1)};
  const std::vector<std::int64_t> vel{1, -1, 0};
  RMatrix a(27, RVector(27, Rational(0)));
  for (std::size_t i = 0; i < 27; ++i) {
    for (std::size_t j = 0; j < 27; ++j) {
      const std::array<std::size_t, 3> ai{i / 9, i / 3 % 3, i % 3};
      const std::array<std::size_t, 3> bj{j / 9, j / 3 % 3, j % 3};
      std::int64_t dot = 0;
      for (std::size_t k = 0; k < 3; ++k) {
        dot += vel[ai[k]] * vel[bj[k]];
      }
      a[i][j] = w[ai[0]] * w[ai[1]] * w[ai[2]] * q(1 + 3 * dot) - (i == j ? Rational(1) : Rational(0));
    }
  }
  return a;
}

RVector vector(std::initializer_list<std::int64_t> values) {
  RVector out;
  for (const std::int64_t v : values) {
    out.emplace_back(v);
  }
  return out;
}

TEST(Symmetry, TheInvolutionsF1Has) {
  const Register reg({3, 3, 3});
  EXPECT_EQ(reg.count, 27U);
  EXPECT_EQ(reg.digit(14, 0), 1U); // 14 = 1·9 + 1·3 + 2
  EXPECT_EQ(reg.digit(14, 1), 1U);
  EXPECT_EQ(reg.digit(14, 2), 2U);
  const std::vector<Involution> found = symmetries(reg, f1(), kNodes);
  ASSERT_EQ(found.size(), 3U);
  for (std::size_t c = 0; c < 3; ++c) {
    EXPECT_EQ(found[c].component, c);
    ASSERT_EQ(found[c].cycles.size(), 1U);
    EXPECT_EQ(found[c].cycles[0], (std::pair<std::uint64_t, std::uint64_t>{0, 1})); // the velocities +1 and −1
  }
}

// No involution of a generic matrix; the most 2-cycles, the first of them, of a Klein four; none past the work the
// candidates may take (Range 20 has 2.4·10¹⁸ involutions), and all of Range 5's (25, two cycles at most).
TEST(Symmetry, TheChoiceAmongCandidates) {
  const Register four({4});
  RMatrix generic(4, RVector(4, Rational(0)));
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      generic[i][j] = q(1 + static_cast<std::int64_t>(i * 4 + j));
    }
  }
  EXPECT_TRUE(symmetries(four, generic, kNodes).empty());
  // invariant under (0 1)(2 3), (0 2)(1 3) and (0 3)(1 2): a[x][y] depends on x xor y
  RMatrix klein(4, RVector(4, Rational(0)));
  for (std::size_t i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < 4; ++j) {
      klein[i][j] = q(1 + static_cast<std::int64_t>(i ^ j));
    }
  }
  const std::vector<Involution> found = symmetries(four, klein, kNodes);
  ASSERT_EQ(found.size(), 1U);
  EXPECT_EQ(found[0].cycles.size(), 2U);
  EXPECT_EQ(found[0].cycles[0], (std::pair<std::uint64_t, std::uint64_t>{0, 1}));
  const Register five({5});
  RMatrix identity(5, RVector(5, Rational(0)));
  for (std::size_t i = 0; i < 5; ++i) {
    identity[i][i] = Rational(1);
  }
  ASSERT_EQ(symmetries(five, identity, kNodes).size(), 1U);
  EXPECT_EQ(symmetries(five, identity, kNodes)[0].cycles.size(), 2U);
  const Register twenty({20});
  RMatrix big(20, RVector(20, Rational(0)));
  for (std::size_t i = 0; i < 20; ++i) {
    big[i][i] = Rational(1);
  }
  EXPECT_TRUE(symmetries(twenty, big, kNodes).empty());
  EXPECT_TRUE(symmetries(five, identity, 100).empty()); // 25 candidates of 25 comparisons: 625 > 100
  // under the largest budget, the involutions of 40 points (about 2.4·10^25) are past it: their count is not wrapped,
  // nor a count past the budget read as budget + 1 (0 there)
  const Register forty({40});
  RMatrix unit(40, RVector(40, Rational(0)));
  for (std::size_t i = 0; i < 40; ++i) {
    unit[i][i] = Rational(1);
  }
  EXPECT_TRUE(symmetries(forty, unit, std::numeric_limits<std::uint64_t>::max()).empty());
}

// The projections on every sector at once (one pass over the generators, 2^(r+1)·N additions, where each
// projection alone sums over the group): the same vectors as project, sector by sector, on groups of rank 1 to 3; the
// sectors' dimensions (trace(Π_s)) sum to N and each is the rank of its projected unit vectors; a charge that refuses
// ends it before any addition.
TEST(Symmetry, EveryProjectionInOnePass) {
  const Register reg({3, 4, 2});
  const std::vector<Involution> all{Involution{.component = 0, .cycles = {{0, 2}}},
                                    Involution{.component = 1, .cycles = {{0, 3}, {1, 2}}},
                                    Involution{.component = 2, .cycles = {{0, 1}}}};
  for (std::size_t rank = 1; rank <= all.size(); ++rank) {
    const Group group(reg, std::vector<Involution>(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(rank)));
    RVector v;
    for (std::int64_t k = 0; k < 24; ++k) {
      v.push_back(*Rational::fraction(math::Integer(k * k - 7 * k + 3), math::Integer(k % 5 + 1)));
    }
    std::uint64_t charged = 0;
    const std::optional<std::vector<RVector>> parts = group.projections(v, [&](std::uint64_t additions) {
      charged = additions;
      return true;
    });
    ASSERT_TRUE(parts.has_value());
    ASSERT_EQ(parts->size(), group.sectors());
    EXPECT_EQ(charged, std::uint64_t{2} * group.sectors() * 24);
    std::size_t total = 0;
    for (std::uint32_t s = 0; s < group.sectors(); ++s) {
      EXPECT_EQ((*parts)[s], group.project(s, v)) << rank << ", " << s;
      Orthogonal basis; // the rank of Π_s: its projected unit vectors' span
      const math::Context unbounded(math::Domain(), math::Budget{.compilation_steps = std::uint64_t{1} << 60U});
      for (std::size_t x = 0; x < 24; ++x) {
        RVector e(24, Rational(0));
        e[x] = Rational(1);
        (void)extend(basis, group.project(s, e), unbounded);
      }
      EXPECT_EQ(group.dimension(s), basis.g.size()) << rank << ", " << s;
      total += group.dimension(s);
    }
    EXPECT_EQ(total, 24U);
    EXPECT_FALSE(group.projections(v, [](std::uint64_t) { return false; }).has_value());
  }
}

// The 7-cube's adjacency [Σ_k (i_k − j_k)² = 1] on Range 2 to the 7 has 7 symmetries and 128 sectors;
// its plan's projections, each sector's by a sum over the group, are charged, one pass over the generators: a meter of
// one step declines the plan at its first projection, and the default budget's plan spends real work (and finds nothing
// to compress: the adjacency is of full rank, every sector full).
TEST(Symmetry, AHypercubesPlanIsCharged) {
  constexpr unsigned kR = 7;
  const std::vector<std::uint64_t> extents(kR, 2);
  const std::size_t n = std::size_t{1} << kR;
  RMatrix cube(n, RVector(n, Rational(0)));
  for (std::size_t x = 0; x < n; ++x) {
    for (unsigned k = 0; k < kR; ++k) {
      cube[x][x ^ (std::size_t{1} << k)] = Rational(1);
    }
  }
  EXPECT_EQ(symmetries(Register(extents), cube, kNodes).size(), static_cast<std::size_t>(kR));
  const math::Context poor(math::Domain(), math::Budget{.compilation_steps = 1});
  EXPECT_FALSE(planOf(poor, extents, cube, Rational(0), kNodes).has_value());
  EXPECT_LE(poor.work_spent(), 1U);
  const math::Context ample;
  EXPECT_FALSE(planOf(ample, extents, cube, Rational(0), kNodes).has_value()); // full rank
  EXPECT_GT(ample.work_spent(), 1U);
}

// Π_s are orthogonal projectors summing to the identity; K′ takes a sector to the codes of its parity (b of a cycle
// is odd) and keeps the norm with the weights 2^−weight.
TEST(Symmetry, SectorsAndTheChangeOfBasis) {
  const Register reg({3, 3});
  const Group group(reg,
                    {Involution{.component = 0, .cycles = {{0, 1}}}, Involution{.component = 1, .cycles = {{1, 2}}}});
  EXPECT_EQ(group.sectors(), 4U);
  RVector v;
  for (std::int64_t k = 0; k < 9; ++k) {
    v.emplace_back(3 * k * k - 5 * k + 2);
  }
  RVector total(9, Rational(0));
  for (std::uint32_t s = 0; s < 4; ++s) {
    const RVector part = group.project(s, v);
    EXPECT_EQ(group.project(s, part), part); // idempotent
    for (std::uint32_t t = 0; t < 4; ++t) {
      if (t != s) {
        EXPECT_EQ(group.project(t, part), RVector(9, Rational(0)));
      }
    }
    for (std::size_t x = 0; x < 9; ++x) {
      total[x] += part[x];
    }
    // K′ of the part vanishes off the parity pattern s: bit 0 for component 0's b = 1, bit 1 for component 1's b = 2
    const RVector image = group.hadamard(part);
    for (std::size_t x = 0; x < 9; ++x) {
      const bool odd0 = reg.digit(x, 0) == 1;
      const bool odd1 = reg.digit(x, 1) == 2;
      const bool in = ((s & 1U) != 0) == odd0 && ((s & 2U) != 0) == odd1;
      EXPECT_TRUE(in || image[x].is_zero()) << "sector " << s << ", value " << x;
    }
  }
  EXPECT_EQ(total, v);
  // ‖K′v‖² weighted by 2^−weight is ‖v‖²
  const RVector image = group.hadamard(v);
  Rational before(0);
  Rational after(0);
  for (std::size_t x = 0; x < 9; ++x) {
    before += v[x] * v[x];
    after += image[x] * image[x] * q(1, static_cast<std::int64_t>(std::uint64_t{1} << group.weight(x)));
  }
  EXPECT_EQ(before, after);
  EXPECT_EQ(group.weight(0), 1U); // (0, 0): component 0's value 0 is in a cycle, component 1's value 0 is fixed
  EXPECT_EQ(group.weight(4), 2U); // (1, 1)
  EXPECT_EQ(group.weight(8), 1U); // (2, 2)
}

TEST(Plan, F1) {
  const std::optional<Plan> plan = planOf(planContext(), {3, 3, 3}, f1(), Rational(-1), kNodes);
  ASSERT_TRUE(plan.has_value());
  EXPECT_FALSE(plan->twoSided);
  EXPECT_EQ(plan->group.rank(), 3U);
  EXPECT_EQ(plan->dimension, 8U);
  ASSERT_EQ(plan->blocks.size(), 4U); // the all-even sector and the three with one odd digit, each of dimension 2
  for (const Block &b : plan->blocks) {
    EXPECT_EQ(b.left.g.size(), 2U);
    EXPECT_EQ(b.left.g, b.right.g); // S is reduced by A₀ on both sides: one basis
  }
  // the sectors: bit i of the index is component i's parity; the all-even one is 0, the others a single bit
  std::set<std::uint32_t> sectors;
  for (const Block &b : plan->blocks) {
    sectors.insert(b.sector);
  }
  EXPECT_EQ(sectors, (std::set<std::uint32_t>{0, 1, 2, 4}));
}

// Never the scalar part's span: F1 without its c (c = 0, one-sided would be everything) has rank 27 and no
// compression; −I alone has no A₀.
TEST(Plan, WhatIsNotCompressed) {
  EXPECT_FALSE(planOf(planContext(), {3, 3, 3}, f1(), Rational(0), kNodes).has_value());
  RMatrix minus(5, RVector(5, Rational(0)));
  for (std::size_t i = 0; i < 5; ++i) {
    minus[i][i] = Rational(-1);
  }
  EXPECT_FALSE(planOf(planContext(), {5}, minus, Rational(-1), kNodes).has_value());
  EXPECT_FALSE(planOf(planContext(), {5}, RMatrix(5, RVector(5, Rational(0))), Rational(0), kNodes).has_value());
}

// The two-sided form: |0⟩⟨1| has the left space e₀ and the right space e₁ (V alone would give 0), and Ā is rebuilt from
// them.
TEST(Plan, TheTwoSidedForm) {
  RMatrix a(5, RVector(5, Rational(0)));
  a[0][1] = Rational(1);
  const std::optional<Plan> plan = planOf(planContext(), {5}, a, Rational(0), kNodes);
  ASSERT_TRUE(plan.has_value());
  EXPECT_TRUE(plan->twoSided);
  ASSERT_EQ(plan->blocks.size(), 1U);
  const Block &b = plan->blocks[0];
  ASSERT_EQ(b.left.g.size(), 1U);
  EXPECT_EQ(b.left.g[0], vector({1, 0, 0, 0, 0}));
  EXPECT_EQ(b.right.g[0], vector({0, 1, 0, 0, 0}));
  EXPECT_EQ(b.m[0][0], Rational(1));
}

// The scalar part matters: with c = −1, A₀ = A + I of A = [[1, 2, 0, 0], [0, −1, 0, 0], …, −I] lives on the first two
// values (S has dimension 2); with another c, A − c·I is of full rank and nothing is compressed.
TEST(Plan, TheScalarPartIsA0sOwn) {
  RMatrix a(4, RVector(4, Rational(0)));
  for (std::size_t i = 0; i < 4; ++i) {
    a[i][i] = Rational(-1);
  }
  a[0][1] = Rational(2);
  a[0][0] = Rational(1);
  const std::optional<Plan> right = planOf(planContext(), {4}, a, Rational(-1), kNodes);
  ASSERT_TRUE(right.has_value()); // A₀ = [[2, 2], [0, 0]] on the first two values and 0 elsewhere
  EXPECT_EQ(right->dimension, 2U);
  EXPECT_FALSE(planOf(planContext(), {4}, a, Rational(7), kNodes).has_value());
}

} // namespace
} // namespace marble::construct
