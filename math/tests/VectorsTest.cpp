// Vectors of numbers (Vectors.h): the Hermitian inner product, the squared norm, the conjugate, realness (unknown too)
// and a phase times a real vector, each against an independent computation: the entries' values in doubles (approx)
// combined with std::conj; exactly where a value folds (⟨(1, i), (1, i)⟩ = 2, ‖(1, i/2, 1)‖² = 9/4); and a real
// vector's product the sum as built, node for node. Over the integers and the rationals, against the polarization
// identity and doubles. The work counted: each entry visited, and the numbers' products by their sizes, refused by a
// meter short of them.

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "marble/math/ExactExpr.h"
#include "marble/math/Vectors.h"

namespace marble::math {
namespace {

class VectorsTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t d) { return x.number(*Rational::fraction(Integer(p), Integer(d))); }
  XId i() { return x.imag(); }
  // a + b·i
  XId complex(XId a, XId b) { return x.add(a, x.mul(b, i())); }

  // Entries of every kind a fused sum's vector holds: rationals, √r, i·q, a + b·i, roots of unity, and sums of them.
  std::vector<XId> drawn(std::mt19937 &rng, std::size_t size) {
    std::uniform_int_distribution<int> kind(0, 6);
    std::uniform_int_distribution<std::int64_t> small(-3, 3);
    std::vector<XId> out;
    for (std::size_t k = 0; k < size; ++k) {
      const std::int64_t a = small(rng);
      const std::int64_t b = small(rng);
      switch (kind(rng)) {
      case 0:
        out.push_back(n(a));
        break;
      case 1:
        out.push_back(x.mul(n(a), x.sqrt(n(2))));
        break;
      case 2:
        out.push_back(x.mul(q(b, 2), i()));
        break;
      case 3:
        out.push_back(complex(n(a), q(b, 3)));
        break;
      case 4:
        out.push_back(x.root(*Rational::fraction(Integer(a + 3), Integer(8))));
        break;
      case 5:
        out.push_back(x.add(x.sqrt(n(3)), x.mul(n(b), i())));
        break;
      default:
        out.push_back(n(0));
      }
    }
    return out;
  }

  std::vector<std::complex<double>> values(const std::vector<XId> &v) {
    std::vector<std::complex<double>> out;
    out.reserve(v.size());
    for (const XId e : v) {
      out.push_back(x.approx(e));
    }
    return out;
  }

  static std::complex<double> hermitian(const std::vector<std::complex<double>> &a,
                                        const std::vector<std::complex<double>> &b) {
    std::complex<double> out = 0;
    for (std::size_t k = 0; k < a.size(); ++k) {
      out += std::conj(a[k]) * b[k];
    }
    return out;
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// The product conjugates its first vector: ⟨(1, i), (1, i)⟩ = 2 where Σ a_k·b_k = 0; ⟨(1, i/2, 1), (−i/2, 1, 0)⟩ = −i
// where Σ a_k·b_k = 0 (orthogonal only without the conjugate); ⟨(1, i), (1, −i)⟩ = 0 where Σ a_k·b_k = 2.
TEST_F(VectorsTest, TheProductConjugatesItsFirstVector) {
  const std::vector<XId> u{n(1), i()};
  EXPECT_EQ(x.rational(inner_product(x, u, u)), std::optional(Rational(2)));
  const std::vector<XId> a{n(1), x.mul(q(1, 2), i()), n(1)};
  const std::vector<XId> b{x.mul(q(-1, 2), i()), n(1), n(0)};
  EXPECT_EQ(x.equals(inner_product(x, a, b), x.neg(i())), Truth::yes);
  EXPECT_EQ(x.equals(inner_product(x, b, a), i()), Truth::yes); // ⟨b, a⟩ = conj ⟨a, b⟩
  const std::vector<XId> w{n(1), x.neg(i())};
  EXPECT_EQ(x.is_zero(inner_product(x, u, w)), Truth::yes);
}

// ‖(1, i/2, 1)‖² = 9/4, ‖(1, i)‖² = 2 (its square sum is 0), ‖(1 + i)/2‖² = 1/2: rationals, and at least 0 by their
// form where they do not fold.
TEST_F(VectorsTest, TheSquaredNormIsTheModulusSquared) {
  EXPECT_EQ(x.rational(squared_norm(x, std::vector<XId>{n(1), x.mul(q(1, 2), i()), n(1)})),
            std::optional(*Rational::fraction(Integer(9), Integer(4))));
  EXPECT_EQ(x.rational(squared_norm(x, std::vector<XId>{n(1), i()})), std::optional(Rational(2)));
  const XId half = squared_norm(x, std::vector<XId>{x.mul(q(1, 2), complex(n(1), n(1)))});
  EXPECT_EQ(x.equals(half, q(1, 2)), Truth::yes) << x.text(half);
  const XId mixed = squared_norm(x, std::vector<XId>{x.add(x.sqrt(n(3)), i()), n(2)});
  EXPECT_TRUE(x.positive_form(mixed)) << x.text(mixed);
  EXPECT_EQ(x.equals(mixed, n(8)), Truth::yes) << x.text(mixed);
}

// Drawn vectors of every kind of entry, against the doubles' Hermitian product; the squared norm real, at least 0
// and the product of a vector with itself.
TEST_F(VectorsTest, AgainstTheValuesInDoubles) {
  std::mt19937 rng(7); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (int round = 0; round < 40; ++round) {
    const std::vector<XId> a = drawn(rng, 5);
    const std::vector<XId> b = drawn(rng, 5);
    const std::complex<double> want = hermitian(values(a), values(b));
    const std::complex<double> got = x.approx(inner_product(x, a, b));
    EXPECT_NEAR(got.real(), want.real(), 1e-9) << round;
    EXPECT_NEAR(got.imag(), want.imag(), 1e-9) << round;
    const XId norm = squared_norm(x, a);
    EXPECT_EQ(x.is_real(norm), Truth::yes) << x.text(norm);
    EXPECT_NEAR(x.approx(norm).real(), hermitian(values(a), values(a)).real(), 1e-9) << round;
    EXPECT_NE(x.less(norm, n(0)), Truth::yes) << x.text(norm);
    std::vector<std::complex<double>> conjugates = values(conj(x, a));
    for (std::size_t k = 0; k < a.size(); ++k) {
      EXPECT_NEAR(std::abs(conjugates[k] - std::conj(x.approx(a[k]))), 0.0, 1e-12) << round << ", " << k;
    }
  }
}

// A real vector: the product and the squared norm are Σ a_k·b_k and Σ a_k·a_k as built, the conjugate the vector
// itself, node for node (so that a construction asking them of real vectors builds what it built before).
TEST_F(VectorsTest, ARealVectorAsBuilt) {
  const std::vector<XId> a{n(2), x.sqrt(n(3)), q(-1, 2), x.quotient(n(1), x.sqrt(n(7))), n(0)};
  const std::vector<XId> b{q(1, 3), n(-1), x.sqrt(n(2)), n(5), n(4)};
  std::vector<XId> products;
  std::vector<XId> squares;
  for (std::size_t k = 0; k < a.size(); ++k) {
    products.push_back(x.mul(a[k], b[k]));
    squares.push_back(x.mul(a[k], a[k]));
  }
  EXPECT_EQ(inner_product(x, a, b), x.add(products));
  EXPECT_EQ(squared_norm(x, a), x.add(squares));
  EXPECT_EQ(conj(x, a), a);
  EXPECT_EQ(is_real(x, a), Truth::yes);
}

TEST_F(VectorsTest, Realness) {
  EXPECT_EQ(is_real(x, std::vector<XId>{n(1), x.sqrt(n(2))}), Truth::yes);
  EXPECT_EQ(is_real(x, std::vector<XId>{n(1), i(), n(3)}), Truth::no);
  EXPECT_EQ(is_real(x, std::vector<XId>{x.mul(i(), i())}), Truth::yes);         // −1
  EXPECT_EQ(is_real(x, std::vector<XId>{x.add(i(), x.conj(i()))}), Truth::yes); // i + (−i)
  EXPECT_EQ(is_real(x, std::vector<XId>{}), Truth::yes);
  // √z, z = arccos(1/3) − π/4 − arccos(4√2/9)/2: 0, whose sign no precision decides; and beside an imaginary entry, no
  const std::expected<XId, Error> z = x.parse("arccos(1/3) - 1/4 * pi - 1/2 * arccos(4/9 * sqrt(2))");
  ASSERT_TRUE(z.has_value());
  EXPECT_EQ(is_real(x, std::vector<XId>{n(1), x.sqrt(*z)}), Truth::unknown);
  EXPECT_EQ(is_real(x, std::vector<XId>{x.sqrt(*z), i()}), Truth::no);
}

// A vector that is one phase times a real one: the phase (modulus 1) and the direction (real entries) together, their
// product the vector (in doubles); none for (1, i/2, 1) nor for the zero vector.
TEST_F(VectorsTest, APhaseTimesARealVector) {
  const auto expectProduct = [&](const std::vector<XId> &v, const PhaseTimesReal &found) {
    EXPECT_NEAR(std::abs(x.approx(found.phase)), 1.0, 1e-12);
    ASSERT_EQ(found.direction.size(), v.size());
    for (std::size_t k = 0; k < v.size(); ++k) {
      EXPECT_EQ(x.is_real(found.direction[k]), Truth::yes) << x.text(found.direction[k]);
      EXPECT_NEAR(std::abs((x.approx(found.phase) * x.approx(found.direction[k])) - x.approx(v[k])), 0.0, 1e-12) << k;
    }
  };
  const XId half = q(1, 2);
  const std::vector<XId> phased{i(), x.mul(half, i()), i(), n(0)};
  const std::optional<PhaseTimesReal> p = as_phase_times_real(x, phased);
  ASSERT_TRUE(p.has_value());
  EXPECT_EQ(x.equals(p->phase, i()), Truth::yes) << x.text(p->phase);
  EXPECT_EQ(p->direction, (std::vector<XId>{n(1), half, n(1), n(0)}));
  const XId oneAndI = complex(n(1), n(1));
  const std::vector<XId> diagonal{n(0), oneAndI, x.mul(n(-2), oneAndI)};
  const std::optional<PhaseTimesReal> d = as_phase_times_real(x, diagonal);
  ASSERT_TRUE(d.has_value());
  EXPECT_NEAR(std::abs(x.approx(d->phase) - std::complex<double>(1, 1) / std::sqrt(2.0)), 0.0, 1e-12);
  expectProduct(diagonal, *d);
  const std::optional<PhaseTimesReal> real = as_phase_times_real(x, std::vector<XId>{n(-3), n(2)});
  ASSERT_TRUE(real.has_value());
  EXPECT_EQ(real->phase, n(-1));
  EXPECT_FALSE(as_phase_times_real(x, std::vector<XId>{n(1), x.mul(half, i()), n(1)}).has_value());
  EXPECT_FALSE(as_phase_times_real(x, std::vector<XId>{n(0), n(0)}).has_value());
  // drawn vectors, each a phase times a real one: found, their product the vector
  std::mt19937 rng(5); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uniform_int_distribution<std::int64_t> small(-4, 4);
  for (int round = 0; round < 20; ++round) {
    const XId phase = x.root(*Rational::fraction(Integer(small(rng) + 4), Integer(8)));
    std::vector<XId> v;
    v.reserve(4);
    for (int k = 0; k < 4; ++k) {
      v.push_back(x.mul(x.mul(q(small(rng), 3), x.sqrt(n(1 + (k % 2)))), phase));
    }
    const std::optional<PhaseTimesReal> found = as_phase_times_real(x, v);
    if (std::ranges::all_of(v, [&](XId e) { return x.is_zero(e) == Truth::yes; })) {
      EXPECT_FALSE(found.has_value());
      continue;
    }
    ASSERT_TRUE(found.has_value()) << round;
    expectProduct(v, *found);
  }
}

// Each traversal of a vector is charged where it is done, entry by entry, so that its steps grow with its length
// whatever its entries are (rationals, which realness answers at once, and zeros among them); a meter of one step
// refuses a long one (the refusal sticky: the context has no work left).
TEST(VectorsWorkTest, EachEntryVisitedIsCharged) {
  const auto steps = [](std::size_t length, int which) {
    Context ctx(Domain(), Budget{.compilation_steps = std::uint64_t{1} << 60U});
    Formulas formulas;
    ExactExprs x(ctx, formulas);
    std::vector<XId> v;
    v.reserve(length);
    for (std::size_t k = 0; k < length; ++k) {
      v.push_back(x.number(Rational(static_cast<std::int64_t>(k % 3))));
    }
    const std::uint64_t before = ctx.work_spent();
    switch (which) {
    case 0:
      static_cast<void>(is_real(x, v));
      break;
    case 1:
      static_cast<void>(conj(x, v));
      break;
    case 2:
      static_cast<void>(squared_norm(x, v));
      break;
    default:
      static_cast<void>(inner_product(x, v, v));
    }
    return ctx.work_spent() - before;
  };
  for (int which = 0; which < 4; ++which) {
    const std::uint64_t small = steps(4096, which);
    const std::uint64_t large = steps(16384, which);
    EXPECT_GT(small, 0U) << which;
    EXPECT_GE(large, 3 * small) << which;
  }
  Context poor(Domain(), Budget{.compilation_steps = 1});
  Formulas formulas;
  ExactExprs x(poor, formulas);
  const std::vector<XId> ones(16384, x.number(Rational(1)));
  static_cast<void>(is_real(x, ones));
  EXPECT_EQ(poor.work_left(), 0U);
}

// Over the integers and the rationals: the polarization identity ⟨a, b⟩ = (‖a + b‖² − ‖a − b‖²)/4, and each
// against the doubles (exact at these sizes).
TEST_F(VectorsTest, IntegersAndRationals) {
  std::mt19937 rng(11); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::uniform_int_distribution<std::int64_t> pick(-9, 9);
  for (int round = 0; round < 40; ++round) {
    std::vector<Rational> a;
    std::vector<Rational> b;
    std::vector<Integer> ia;
    std::vector<Integer> ib;
    double want = 0;
    double wantIntegral = 0;
    for (int k = 0; k < 6; ++k) {
      const std::int64_t p = pick(rng);
      const std::int64_t r = pick(rng);
      a.push_back(*Rational::fraction(Integer(p), Integer(1 + (k % 3))));
      b.push_back(*Rational::fraction(Integer(r), Integer(2)));
      ia.emplace_back(p);
      ib.emplace_back(r);
      want += (static_cast<double>(p) / (1 + (k % 3))) * (static_cast<double>(r) / 2);
      wantIntegral += static_cast<double>(p * r);
    }
    std::vector<Rational> sum;
    std::vector<Rational> difference;
    for (std::size_t k = 0; k < a.size(); ++k) {
      sum.push_back(a[k] + b[k]);
      difference.push_back(a[k] - b[k]);
    }
    const Rational product = inner_product(ctx, a, b, "a test").value();
    EXPECT_EQ(product,
              *divide(squared_norm(ctx, sum, "a test").value() - squared_norm(ctx, difference, "a test").value(),
                      Rational(4)));
    EXPECT_NEAR(product.to_double(), want, 1e-9);
    EXPECT_EQ(Rational(inner_product(ctx, ia, ib, "a test").value()).to_double(), wantIntegral);
  }
}

// The products of numbers are charged by their sizes and their count, each before it is done: entries of 4,000 digits
// cost more than four times those of 1,000 (a product of x limbs by y is about x·y/2 operations there), 32 entries
// about four times 8, a zero entry nothing for its product; and a meter that refuses a step returns its refusal.
TEST(VectorsWorkTest, NumbersAreChargedBySizeAndRefused) {
  const auto steps = [](std::size_t digits, std::size_t entries, bool zeros) {
    const Context ctx(Domain(), Budget{.compilation_steps = std::uint64_t{1} << 60U});
    const Integer big = Integer::from_decimal("1" + std::string(digits, '0')).value();
    std::vector<Rational> a(entries, Rational(zeros ? Integer(0) : big + Integer(1)));
    std::vector<Integer> ia(entries, zeros ? Integer(0) : big + Integer(3));
    const std::uint64_t before = ctx.work_spent();
    EXPECT_TRUE(squared_norm(ctx, a, "a test").has_value());
    EXPECT_TRUE(inner_product(ctx, ia, ia, "a test").has_value());
    return ctx.work_spent() - before;
  };
  const std::uint64_t thousand = steps(1000, 8, false);
  EXPECT_GT(thousand, 0U);
  EXPECT_GT(steps(4000, 8, false), 4 * thousand);
  EXPECT_GE(steps(1000, 32, false), 3 * thousand);
  EXPECT_LT(steps(1000, 8, true), thousand / 8);
  const Context poor(Domain(), Budget{.compilation_steps = 1});
  const Integer big = Integer::from_decimal("1" + std::string(4000, '0')).value();
  const std::vector<Rational> wide(8, Rational(big));
  const std::vector<Integer> integral(8, big);
  EXPECT_FALSE(squared_norm(poor, wide, "a test").has_value());
  EXPECT_FALSE(inner_product(poor, integral, integral, "a test").has_value());
}

} // namespace
} // namespace marble::math
