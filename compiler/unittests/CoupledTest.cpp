// The coupling's bases (Construct/Coupled.h): the span of a space in
// reduced echelon form, Gram–Schmidt'd in the rows' order, keeps a space that splits along the register's codes on its
// own codes, with small numbers, where the closure's order mixes the parts.

#include <gtest/gtest.h>

#include "Construct/Coupled.h"

namespace marble::construct {
namespace {

using math::Rational;

// Σ a_k·b_k, the test's own, apart from the owner's (math::inner_product).
Rational sumOfProducts(const RVector &a, const RVector &b) {
  Rational out(0);
  for (std::size_t k = 0; k < a.size(); ++k) {
    out += a[k] * b[k];
  }
  return out;
}

RVector vec(std::initializer_list<std::int64_t> values) {
  RVector out;
  for (const std::int64_t v : values) {
    out.emplace_back(v);
  }
  return out;
}

Orthogonal basisOf(const std::vector<RVector> &vectors, const math::Context &ctx) {
  Orthogonal out;
  for (const RVector &v : vectors) {
    EXPECT_NE(extend(out, v, ctx, v.size(), "a test"), Extended::refused);
  }
  return out;
}

// span{a, f} with a on codes 0..2 and f on 4..5, given by mixed vectors a + f and a − f and then 2a + 3f: the echelon
// rows are a and f alone, orthogonal, each on its own codes.
TEST(CoupledTest, ASplitSpaceKeepsItsPartsOnTheirCodes) {
  const math::Context ctx;
  const RVector a = vec({1, 1, 2, 0, 0, 0});
  const RVector f = vec({0, 0, 0, 0, 1, 3});
  std::vector<RVector> mixed;
  for (const auto &[ca, cf] : {std::pair{1, 1}, std::pair{1, -1}, std::pair{2, 3}}) {
    RVector v(6, Rational(0));
    for (std::size_t i = 0; i < 6; ++i) {
      v[i] = Rational(ca) * a[i] + Rational(cf) * f[i];
    }
    mixed.push_back(v);
  }
  const Orthogonal closure = basisOf(mixed, ctx);
  ASSERT_EQ(closure.g.size(), 2U);
  const std::optional<Orthogonal> rows = echelon(ctx, closure, 6, "a test");
  ASSERT_TRUE(rows.has_value());
  ASSERT_EQ(rows->g.size(), 2U);
  for (const RVector &row : rows->g) {
    bool onA = false;
    bool onF = false;
    for (std::size_t i = 0; i < 6; ++i) {
      onA = onA || (i < 3 && !row[i].is_zero());
      onF = onF || (i >= 3 && !row[i].is_zero());
    }
    EXPECT_NE(onA, onF) << "a row on both parts";
  }
  EXPECT_TRUE(sumOfProducts(rows->g[0], rows->g[1]).is_zero());
  // the same space: each of a and f is a combination of the rows (extending by it adds nothing)
  Orthogonal check = *rows;
  EXPECT_EQ(extend(check, a, ctx, 6), Extended::dependent);
  EXPECT_EQ(extend(check, f, ctx, 6), Extended::dependent);
}

// Rows with a shared tail are orthogonalized only against the rows they overlap: the third row here is orthogonal to
// the first already (a different part), and the second changes by the first's multiple alone.
TEST(CoupledTest, OnlyOverlappingRowsAreChanged) {
  const math::Context ctx;
  const Orthogonal closure = basisOf({vec({1, 0, 1, 1, 0, 0}), vec({0, 1, 1, 1, 0, 0}), vec({0, 0, 0, 0, 1, 1})}, ctx);
  const std::optional<Orthogonal> rows = echelon(ctx, closure, 6, "a test");
  ASSERT_TRUE(rows.has_value());
  ASSERT_EQ(rows->g.size(), 3U);
  EXPECT_TRUE(sumOfProducts(rows->g[0], rows->g[1]).is_zero());
  EXPECT_TRUE(sumOfProducts(rows->g[0], rows->g[2]).is_zero());
  EXPECT_TRUE(sumOfProducts(rows->g[1], rows->g[2]).is_zero());
  for (std::size_t i = 0; i < 4; ++i) { // the third row is untouched: 0 on the first four codes
    EXPECT_TRUE(rows->g[2][i].is_zero());
  }
}

} // namespace
} // namespace marble::construct
