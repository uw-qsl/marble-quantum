// The fraction-free Gram–Schmidt over Q (Construct/Rationals.cpp) against the rational
// recurrence, as the reference: the same orthogonal vectors, squared norms and coefficients
// exactly, on random lists with dependent and zero vectors, and on lists a caller merged without the elimination's
// cache; the size of its numbers on the 46 × 46 table of 13-digit entries; and its charge, step by step
// at the steps' sizes, which a meter too small for a step declines before its arithmetic.

#include <gtest/gtest.h>

#include "Construct/Rationals.h"

namespace marble::construct {
namespace {

using math::Integer;
using math::Rational;

// Σ a_k·b_k, one rational operation at a time: the reference's own, apart from the owner's (math::inner_product).
Rational sumOfProducts(const RVector &a, const RVector &b) {
  Rational out(0);
  for (std::size_t k = 0; k < a.size(); ++k) {
    out += a[k] * b[k];
  }
  return out;
}

// A meter that never refuses these tests' work: the elimination charges every step to one.
const math::Context &unbounded() {
  static const math::Context ctx(math::Domain(), math::Budget{.compilation_steps = std::uint64_t{1} << 60U});
  return ctx;
}

// v less its projections on o's vectors, one rational operation at a time.
struct Reference {
  Orthogonal o;
  RVector mu;
  bool extend(RVector v) {
    mu.clear();
    const RVector original = v;
    for (std::size_t k = 0; k < o.g.size(); ++k) {
      mu.push_back(*math::divide(sumOfProducts(original, o.g[k]), o.norm2[k]));
      const Rational m = *math::divide(sumOfProducts(v, o.g[k]), o.norm2[k]);
      for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] -= m * o.g[k][i];
      }
    }
    Rational norm2 = sumOfProducts(v, v);
    if (norm2.is_zero()) {
      return false;
    }
    o.g.push_back(std::move(v));
    o.norm2.push_back(std::move(norm2));
    return true;
  }
};

class Random {
public:
  std::int64_t next(std::int64_t bound) {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::int64_t>((state_ >> 33U) % (2 * static_cast<std::uint64_t>(bound) + 1)) - bound;
  }
  Rational rational(std::int64_t bound, std::int64_t denominator) {
    return *Rational::fraction(Integer(next(bound)), Integer(1 + std::abs(next(denominator))));
  }

private:
  std::uint64_t state_ = 99;
};

// A list of vectors of length `length`: random, then some combinations of the earlier ones, zeros and repeats.
std::vector<RVector> list(Random &r, std::size_t count, std::size_t length, std::int64_t bound,
                          std::int64_t denominator) {
  std::vector<RVector> out;
  for (std::size_t j = 0; j < count; ++j) {
    RVector v(length, Rational(0));
    const std::int64_t kind = out.size() < 2 ? 0 : r.next(3) + 3;
    if (kind <= 2) {
      for (Rational &e : v) {
        e = r.next(2) == 0 ? Rational(0) : r.rational(bound, denominator); // sparse, as the tables' rows are
      }
    } else if (kind == 3) { // a combination of two earlier vectors
      const Rational a = r.rational(4, 3);
      const Rational b = r.rational(4, 3);
      for (std::size_t i = 0; i < length; ++i) {
        v[i] = a * out[0][i] + b * out[1][i];
      }
    } else if (kind == 4) { // a repeat
      v = out[static_cast<std::size_t>(r.next(static_cast<std::int64_t>(out.size()) - 1) +
                                       static_cast<std::int64_t>(out.size()) - 1) %
              out.size()];
    }
    out.push_back(std::move(v));
  }
  return out;
}

TEST(GramSchmidtTest, TheSameVectorsAsTheRationalRecurrence) {
  Random r;
  for (const std::size_t length : {1U, 2U, 3U, 5U, 8U}) {
    for (const std::int64_t denominator : {1, 6}) {
      for (int round = 0; round < 6; ++round) {
        Reference want;
        Orthogonal got;
        for (const RVector &v : list(r, length + 3, length, 12, denominator)) {
          const bool added = want.extend(v);
          const std::optional<Reduction> reduction = reduce(got, v, unbounded());
          ASSERT_TRUE(reduction.has_value());
          EXPECT_EQ(reduction->mu, want.mu);
          EXPECT_EQ(extend(got, v, unbounded()) == Extended::added, added);
          EXPECT_EQ(got.g, want.o.g);
          EXPECT_EQ(got.norm2, want.o.norm2);
        }
      }
    }
  }
}

// Lists merged by a caller (Compression.cpp's known vectors) carry no cache: the elimination reads them as they are.
TEST(GramSchmidtTest, AListMergedWithoutItsCacheIsRead) {
  Random r;
  Reference want;
  for (const RVector &v : list(r, 6, 6, 9, 4)) {
    want.extend(v);
  }
  Orthogonal merged;
  merged.g = want.o.g;
  merged.norm2 = want.o.norm2;
  for (const RVector &v : list(r, 4, 6, 9, 4)) {
    const bool added = want.extend(v);
    EXPECT_EQ(extend(merged, v, unbounded()) == Extended::added, added);
    EXPECT_EQ(merged.g, want.o.g);
    EXPECT_EQ(merged.norm2, want.o.norm2);
  }
}

// 46 vectors of 46 entries of 13 digits: the orthogonal vectors are exact (checked pairwise on a sample
// of pairs and each against its norm), and every primitive vector's entries within the Gram determinants' bound,
// 2k·(B + ½ log₂ L) bits, with the rational recurrence's remainders reduced at every operation.
TEST(GramSchmidtTest, TheLargeTableStaysWithinTheGramBound) {
  constexpr std::uint64_t kN = 46;
  Random r;
  std::vector<RVector> rows(kN, RVector(kN, Rational(0)));
  for (RVector &row : rows) {
    for (Rational &e : row) {
      e = Rational(Integer(r.next(5'000'000'000'000LL) + 5'000'000'000'001LL));
    }
  }
  Orthogonal o;
  for (const RVector &v : rows) {
    ASSERT_EQ(extend(o, v, unbounded()), Extended::added);
  }
  ASSERT_EQ(o.g.size(), kN);
  for (std::size_t k = 0; k < kN; k += 5) {
    EXPECT_EQ(sumOfProducts(o.g[k], o.g[k]), o.norm2[k]);
    for (std::size_t j = 0; j < k; j += 7) {
      EXPECT_TRUE(sumOfProducts(o.g[k], o.g[j]).is_zero()) << k << ", " << j;
    }
  }
  const std::uint64_t entry = 44; // 13 digits
  const std::uint64_t log = 6;    // ⌈log₂ 46⌉
  for (std::size_t k = 0; k < kN; ++k) {
    for (const Integer &e : o.primitive[k].p) {
      EXPECT_LE(e.bits(), 2 * (k + 2) * entry + (k + 2) * log) << k;
    }
  }
}

// The charge by the steps' sizes (Rationals.h's reduce): Gram–Schmidt of 90 vectors of length 90
// spanning rank 6 costs about a fifth of rank 30's (each vector meets the basis it has, at most the rank); the same
// vectors and norms as the uncharged elimination; a meter short of a step declines it before its arithmetic (entries
// of 400 digits, so that a step is whole steps of work: the meter counts operations by the step); and a basis that
// spans its space takes no further vector at no work.
TEST(GramSchmidtTest, AVectorIsChargedByTheBasisItMeets) {
  constexpr std::size_t kN = 90;
  Random r;
  const auto spanning = [&](std::size_t rank) {
    std::vector<RVector> basis(rank, RVector(kN, Rational(0)));
    for (RVector &b : basis) {
      for (Rational &e : b) {
        e = r.rational(9, 3);
      }
    }
    std::vector<RVector> rows;
    for (std::size_t k = 0; k < kN; ++k) { // combinations of the basis
      RVector v(kN, Rational(0));
      for (const RVector &b : basis) {
        const Rational c(r.next(4));
        for (std::size_t i = 0; i < kN; ++i) {
          v[i] += c * b[i];
        }
      }
      rows.push_back(std::move(v));
    }
    return rows;
  };
  const auto charge = [&](const std::vector<RVector> &rows, std::size_t rank) {
    const math::Context ctx(math::Domain(), math::Budget{.compilation_steps = std::uint64_t{1} << 60U});
    Orthogonal o;
    Orthogonal plain;
    for (const RVector &v : rows) {
      const Extended added = extend(o, v, ctx, kN, "a Gram–Schmidt");
      EXPECT_NE(added, Extended::refused);
      EXPECT_EQ(added, extend(plain, v, unbounded()));
    }
    EXPECT_EQ(o.g.size(), rank);
    EXPECT_EQ(o.g, plain.g);
    EXPECT_EQ(o.norm2, plain.norm2);
    return ctx.work_spent();
  };
  const std::uint64_t six = charge(spanning(6), 6);
  const std::uint64_t thirty = charge(spanning(30), 30);
  EXPECT_GT(six, 0U);
  EXPECT_LT(3 * six, thirty);
  // a meter short of a vector's reduction declines it, o as it was
  const Rational big = *Rational::fraction(Integer::from_decimal("1" + std::string(400, '0')).value(), Integer(1));
  const auto scaled = [&](RVector v) {
    for (Rational &e : v) {
      e = e * big;
    }
    return v;
  };
  const std::vector<RVector> rows = spanning(6);
  Orthogonal one;
  ASSERT_EQ(extend(one, scaled(rows[0]), unbounded()), Extended::added);
  const math::Context poor(math::Domain(), math::Budget{.compilation_steps = 1});
  Orthogonal held = one;
  EXPECT_EQ(extend(held, scaled(rows[1]), poor, kN, "a Gram–Schmidt"), Extended::refused);
  EXPECT_EQ(held.g.size(), 1U);
  // spanned: no work
  const math::Context none(math::Domain(), math::Budget{.compilation_steps = 1});
  EXPECT_EQ(extend(one, scaled(rows[1]), none, 1, "a Gram–Schmidt"), Extended::dependent);
  EXPECT_EQ(none.work_spent(), 0U);
}

} // namespace
} // namespace marble::construct
