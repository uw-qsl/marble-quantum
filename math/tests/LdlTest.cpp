// The fraction-free LDLᵀ over Q(√δ) (Spectral.cpp) against the field recurrence,
// kept here as the reference: the same L and D exactly, on random positive semidefinite matrices of every rank
// (zero pivots among them), on matrices that are not, and on entries of many digits.

#include <gtest/gtest.h>

#include "marble/math/Spectral.h"

namespace marble::math {
namespace {

using Field = QuadraticField;
using Square = std::vector<std::vector<Quadratic>>;

// The field recurrence: every division in Q(√δ).
std::expected<std::optional<Ldl>, Error> reference(const Field &field, const Square &s) {
  const std::size_t n = s.size();
  Ldl out{.l = std::vector(n, std::vector(n, Field::of(Rational(0)))), .d = std::vector(n, Field::of(Rational(0)))};
  for (std::size_t k = 0; k < n; ++k) {
    Quadratic dk = s[k][k];
    for (std::size_t m = 0; m < k; ++m) {
      dk = Field::sub(dk, field.mul(field.mul(out.l[k][m], out.l[k][m]), out.d[m]));
    }
    if (field.sign(dk) < 0) {
      return std::nullopt;
    }
    out.d[k] = dk;
    out.l[k][k] = Field::of(Rational(1));
    for (std::size_t i = k + 1; i < n; ++i) {
      Quadratic t = s[i][k];
      for (std::size_t m = 0; m < k; ++m) {
        t = Field::sub(t, field.mul(field.mul(out.l[i][m], out.l[k][m]), out.d[m]));
      }
      if (Field::is_zero(dk)) {
        if (!Field::is_zero(t)) {
          return std::nullopt;
        }
        continue;
      }
      MARBLE_TRY(lik, field.div(t, dk));
      out.l[i][k] = lik;
    }
  }
  return out;
}

class Generator {
public:
  std::int64_t next(std::int64_t bound) {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::int64_t>((state_ >> 33U) % (2 * static_cast<std::uint64_t>(bound) + 1)) - bound;
  }
  Rational rational(std::int64_t bound, std::int64_t denominator) {
    return *Rational::fraction(Integer(next(bound)), Integer(1 + std::abs(next(denominator))));
  }

private:
  std::uint64_t state_ = 12345;
};

// Bᵀ·B for B of `rows` rows of entries p + q√δ: positive semidefinite, of rank at most `rows`.
Square gram(const Field &field, Generator &g, std::size_t n, std::size_t rows, std::int64_t bound,
            std::int64_t denominator) {
  std::vector<std::vector<Quadratic>> b(rows, std::vector<Quadratic>(n));
  for (auto &row : b) {
    for (Quadratic &e : row) {
      e = {.a = g.rational(bound, denominator),
           .b = field.delta() == Integer(1) ? Rational(0) : g.rational(bound, denominator)};
    }
  }
  Square s(n, std::vector<Quadratic>(n, Field::of(Rational(0))));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t r = 0; r < rows; ++r) {
        s[i][j] = Field::add(s[i][j], field.mul(b[r][i], b[r][j]));
      }
    }
  }
  return s;
}

void expectSame(const Context &ctx, const Field &field, const Square &s) {
  const std::optional<Ldl> want = reference(field, s).value();
  const std::optional<Ldl> got = ldl(ctx, field, s).value();
  ASSERT_EQ(got.has_value(), want.has_value());
  if (want.has_value() && got.has_value()) {
    EXPECT_EQ(got->l, want->l);
    EXPECT_EQ(got->d, want->d);
  }
}

TEST(LdlTest, TheSameFactorsAsTheFieldRecurrence) {
  const Context ctx;
  Generator g;
  for (const std::int64_t delta : {1, 2, 3, 5, 6}) {
    const Field field{Integer(delta)};
    for (const std::size_t n : {1U, 2U, 3U, 5U, 8U}) {
      for (std::size_t rows = 1; rows <= n + 1; ++rows) { // rank 1 .. n, and a full-rank n + 1 rows
        expectSame(ctx, field, gram(field, g, n, rows, 9, 6));
      }
    }
  }
}

TEST(LdlTest, NotSemidefiniteIsRefusedAsBefore) {
  const Context ctx;
  Generator g;
  for (const std::int64_t delta : {1, 2, 5}) {
    const Field field{Integer(delta)};
    for (int round = 0; round < 40; ++round) { // symmetric matrices of random entries: mostly indefinite
      const std::size_t n = 2 + static_cast<std::size_t>(round % 4);
      Square s(n, std::vector<Quadratic>(n));
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
          s[i][j] = s[j][i] = {.a = g.rational(5, 3), .b = delta == 1 ? Rational(0) : g.rational(5, 3)};
        }
      }
      expectSame(ctx, field, s);
    }
  }
}

TEST(LdlTest, LongEntriesAndAZeroPivotUnderAColumn) {
  const Context ctx;
  Generator g;
  const Field field{Integer(7)};
  Integer big(1);
  for (int k = 0; k < 40; ++k) {
    big = big * Integer(1'000'000'007);
  }
  Square s = gram(field, g, 6, 3, 9, 6); // rank 3 of 6: zero pivots
  for (auto &row : s) {
    for (Quadratic &e : row) {
      e = field.mul(e, {.a = *Rational::fraction(big, big + Integer(2)), .b = Rational(1)});
    }
  }
  expectSame(ctx, field, s);
}

} // namespace
} // namespace marble::math
