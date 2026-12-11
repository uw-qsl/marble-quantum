// The product of two matrices of closed exact expressions (ExactMatrixProduct.h): rationals multiplied and added as
// rationals, equal rows, columns and dot products computed once, and each dot product one n-ary sum, so that the work
// grows with the entries and the distinct summands, never with a partial sum read again.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/ExactMatrixProduct.h"

namespace marble::math {
namespace {

struct Arena {
  explicit Arena(const Budget &budget = {}) : context(Domain{}, budget) {}
  XId number(std::int64_t numerator, std::int64_t denominator = 1) {
    return expressions.number(*Rational::fraction(Integer(numerator), Integer(denominator)));
  }
  // The side x side matrix whose entry (i, j) is entry(*this, i, j).
  ExpressionMatrix square(std::size_t side, auto entry) {
    ExpressionMatrix matrix(side, std::vector<XId>(side));
    for (std::size_t i = 0; i < side; ++i) {
      for (std::size_t j = 0; j < side; ++j) {
        matrix[i][j] = entry(*this, static_cast<std::int64_t>(i), static_cast<std::int64_t>(j));
      }
    }
    return matrix;
  }

  Context context;
  Formulas formulas;
  ExactExprs expressions{context, formulas};
};

// The work of squaring the side x side matrix of `entry`, in a fresh arena with the default budget.
std::uint64_t work_of_square(std::size_t side, auto entry) {
  Arena arena;
  const ExpressionMatrix matrix = arena.square(side, entry);
  const std::uint64_t before = arena.context.work_spent();
  const auto product = matrix_product(arena.expressions, matrix, matrix);
  EXPECT_TRUE(product.has_value()) << side << ": " << product.error().message;
  return arena.context.work_spent() - before;
}

// (i+1)/(j+1) squared at side 8 is 8 (i+1)/(j+1), entry by entry.
TEST(MatrixProduct, ADenseRationalProductIsTheRationalOne) {
  constexpr std::int64_t kSide = 8;
  Arena arena;
  const ExpressionMatrix matrix =
      arena.square(kSide, [](Arena &a, std::int64_t i, std::int64_t j) { return a.number(i + 1, j + 1); });
  const auto product = matrix_product(arena.expressions, matrix, matrix);
  ASSERT_TRUE(product.has_value()) << product.error().message;
  for (std::int64_t i = 0; i < kSide; ++i) {
    for (std::int64_t j = 0; j < kSide; ++j) {
      EXPECT_EQ(arena.expressions.rational((*product)[i][j]),
                *Rational::fraction(Integer(kSide * (i + 1)), Integer(j + 1)));
    }
  }
}

// The all-ones square at side 256 is 256 everywhere, within the default budget; doubling the side quadruples the
// entries and at most quadruples the work (one dot product serves them all, whatever the side).
TEST(MatrixProduct, EqualRowsAndColumnsShareOneDotProduct) {
  const auto one = [](Arena &a, std::int64_t, std::int64_t) { return a.number(1); };
  Arena arena;
  const ExpressionMatrix matrix = arena.square(256, one);
  const auto product = matrix_product(arena.expressions, matrix, matrix);
  ASSERT_TRUE(product.has_value()) << product.error().message;
  const XId expected = arena.number(256);
  for (const auto &row : *product) {
    for (const XId entry : row) {
      EXPECT_EQ(entry, expected);
    }
  }
  const std::uint64_t at64 = work_of_square(64, one);
  const std::uint64_t at128 = work_of_square(128, one);
  EXPECT_LE(at128, 4 * at64);
  EXPECT_LE(work_of_square(256, one), 4 * at128);
}

// exp((n i + j)/37) at side n: every row, column and summand distinct. A dot product of n terms read as one n-ary sum
// costs about n, so doubling the side multiplies the work by about 8 (n^3 summands), not 16 (each partial sum read
// again: n^4).
TEST(MatrixProduct, EachDistinctDotProductIsOneSumOfItsTerms) {
  const auto distinct = [](std::size_t side) {
    const auto n = static_cast<std::int64_t>(side);
    return [n](Arena &a, std::int64_t i, std::int64_t j) { return a.expressions.exp(a.number((n * i) + j, 37)); };
  };
  const std::uint64_t at8 = work_of_square(8, distinct(8));
  const std::uint64_t at16 = work_of_square(16, distinct(16));
  const std::uint64_t at32 = work_of_square(32, distinct(32));
  EXPECT_LE(at16, 10 * at8);
  EXPECT_LE(at32, 10 * at16);
}

TEST(MatrixProduct, MismatchedInnerDimensionsAreMisuse) {
  Arena arena;
  const auto product = matrix_product(arena.expressions, {{arena.number(1), arena.number(1)}}, {{arena.number(1)}});
  ASSERT_FALSE(product.has_value());
  EXPECT_EQ(product.error().code, ErrorCode::misuse);
}

// Past the work budget the product is refused with the resource named, never cut short to a partial matrix.
TEST(MatrixProduct, AProductPastTheWorkBudgetIsRefused) {
  Arena arena(Budget{.compilation_steps = 1'000});
  const ExpressionMatrix matrix = arena.square(
      32, [](Arena &a, std::int64_t i, std::int64_t j) { return a.expressions.exp(a.number((32 * i) + j)); });
  const auto product = matrix_product(arena.expressions, matrix, matrix);
  ASSERT_FALSE(product.has_value());
  EXPECT_EQ(product.error().code, ErrorCode::budget_exceeded);
  ASSERT_TRUE(product.error().resource().has_value());
  EXPECT_EQ(product.error().resource()->name, "compilation_steps");
}

} // namespace
} // namespace marble::math
