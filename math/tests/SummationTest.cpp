// Sums of polynomials over polytopes (math/lib/Polytope.h), against enumeration of the integer points. The method is
// internal, and evaluate reaches it only through isum, so it is tested here directly.

#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "OpenPoly.h"
#include "Polytope.h"
#include "TestUtil.h"

namespace marble::math::detail {
namespace {

using testing::value_or_fail;

// The sum by enumeration over the box [-bound, bound]^dims, which contains the polytope.
Rational enumerate(const Polytope &polytope, const OpenPoly &weight, std::int64_t bound) {
  const std::size_t d = polytope.dims;
  std::vector<std::int64_t> x(d, -bound);
  Rational out;
  while (true) {
    bool inside = true;
    for (std::size_t r = 0; r < polytope.rows.size() && inside; ++r) {
      Integer lhs(0);
      for (std::size_t k = 0; k < d; ++k) {
        lhs += polytope.rows[r][k] * Integer(x[k]);
      }
      inside = lhs <= polytope.bounds[r];
    }
    if (inside) {
      std::vector<Integer> point;
      point.reserve(d);
      for (const std::int64_t value : x) {
        point.emplace_back(value);
      }
      out += weight.at(point);
    }
    std::size_t k = 0;
    for (; k < d; ++k) {
      if (++x[k] <= bound) {
        break;
      }
      x[k] = -bound;
    }
    if (k == d) {
      return out;
    }
  }
}

// The box |x_k| <= bound, as constraints.
Polytope box(std::size_t d, std::int64_t bound) {
  Polytope out{.dims = d};
  for (std::size_t k = 0; k < d; ++k) {
    for (const std::int64_t sign : {1, -1}) {
      std::vector<Integer> row(d, Integer(0));
      row[k] = Integer(sign);
      out.rows.push_back(std::move(row));
      out.bounds.push_back(Integer(bound));
    }
  }
  return out;
}

TEST(Polytope, AgreesWithEnumeration) {
  std::mt19937_64 random(20261011); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int example = 0; example < 400; ++example) {
    const std::size_t d = 1 + random() % 3;
    const std::int64_t bound = 2 + static_cast<std::int64_t>(random() % 6);
    Polytope polytope = box(d, bound);
    const int cuts = static_cast<int>(random() % 4);
    const std::int64_t spread = example % 2 == 0 ? 4 : 40; // large coefficients make cones of large index
    for (int c = 0; c < cuts; ++c) {
      std::vector<Integer> row;
      row.reserve(d);
      for (std::size_t k = 0; k < d; ++k) {
        row.push_back(Integer(static_cast<std::int64_t>(random() % (2 * spread + 1)) - spread));
      }
      polytope.rows.push_back(std::move(row));
      polytope.bounds.push_back(Integer(static_cast<std::int64_t>(random() % (4 * spread + 1)) - spread));
    }
    OpenPoly weight;
    for (int t = 0; t < 3; ++t) {
      OpenPoly::Exponents exponents(d);
      for (std::size_t k = 0; k < d; ++k) {
        exponents[k] = static_cast<std::uint32_t>(random() % 3);
      }
      weight.add(std::move(exponents), Rational(static_cast<std::int64_t>(random() % 7) - 3));
    }
    const Budget budget;
    Meter meter(budget); // a Meter keeps a reference to its Budget
    const std::expected<Rational, Error> sum = weighted_sum(polytope, weight, meter);
    ASSERT_TRUE(sum.has_value()) << example << ": " << sum.error().message;
    EXPECT_EQ(*sum, enumerate(polytope, weight, bound)) << "example " << example;
  }
}

TEST(Polytope, DegenerateShapes) {
  const Budget budget;
  Meter meter(budget);
  const OpenPoly one(Rational(1));
  Polytope empty = box(2, 3);
  empty.rows.push_back({Integer(1), Integer(1)});
  empty.bounds.push_back(Integer(-10)); // x + y <= -10, outside the box
  EXPECT_EQ(value_or_fail(weighted_sum(empty, one, meter)), Rational(0));
  Polytope line = box(2, 3); // x = 2, a segment of 7 points
  line.rows.push_back({Integer(1), Integer(0)});
  line.bounds.push_back(Integer(2));
  line.rows.push_back({Integer(-1), Integer(0)});
  line.bounds.push_back(Integer(-2));
  EXPECT_EQ(value_or_fail(weighted_sum(line, one, meter)), Rational(7));
  EXPECT_EQ(value_or_fail(weighted_sum(line, OpenPoly::slot(0), meter)), Rational(14));
  const Polytope point{.dims = 0};
  EXPECT_EQ(value_or_fail(weighted_sum(point, OpenPoly(Rational(5)), meter)), Rational(5));
}

// A box of side 2^100 with a floor: the count and the sum of the floor, exact within the work budget.
TEST(Polytope, HugeBoxes) {
  const Budget budget;
  Meter meter(budget);
  const Integer side = *pow(Integer(2), 100, Budget{});
  // 0 <= i <= side - 1, and t = floor(i / 3): 0 <= i - 3 t <= 2.
  Polytope polytope{.dims = 2};
  polytope.rows = {
      {Integer(-1), Integer(0)}, {Integer(1), Integer(0)}, {Integer(-1), Integer(3)}, {Integer(1), Integer(-3)}};
  polytope.bounds = {Integer(0), side - Integer(1), Integer(0), Integer(2)};
  EXPECT_EQ(value_or_fail(weighted_sum(polytope, OpenPoly(Rational(1)), meter)), Rational(side));
  // sum of floor(i / 3) for i < 2^100: with 2^100 = 3 q + 1, it is 3 q (q - 1) / 2 + q.
  const Integer q = divexact(side - Integer(1), Integer(3));
  EXPECT_EQ(value_or_fail(weighted_sum(polytope, OpenPoly::slot(1), meter)),
            Rational(divexact(Integer(3) * q * (q - Integer(1)), Integer(2)) + q));
}

} // namespace
} // namespace marble::math::detail
