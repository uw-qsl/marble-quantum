// Closed forms of finite sums in canonical forms (CanonicalFaulhaber.cpp): a sum of a
// polynomial in its variable over sizes is a polynomial in them (Faulhaber), where the extents are decided sizes and
// the result within the degree and nodes budgets; else the sum stays. Each closed form is checked against the sum
// iterated here, term by term, exactly.

#include <format>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::value_or_fail;

// The canonical form of the formula `text` on `ctx`.
PolyId canon(Context &ctx, Formulas &formulas, std::string_view text) {
  return value_or_fail(canonical(ctx, formulas, value_or_fail(parse_formula(formulas, text))));
}

bool stays(const Context &ctx, PolyId p) { return ctx.text(p).contains("isum"); }

Rational at(Context &ctx, PolyId p, std::initializer_list<std::pair<const char *, std::int64_t>> params) {
  Assignment values;
  for (const auto &[name, value] : params) {
    values.set(*ctx.param(name), Integer(value));
  }
  return value_or_fail(ctx.evaluate(p, values));
}

// The closed form `text` has on `ctx` agrees with the sum Σ_{k<n} body(k, m), iterated, for n = 1 ... 9, m = 1 ... 3.
void expect_sum(
    Context &ctx, Formulas &formulas, std::string_view text,
    const std::function<Rational(std::int64_t, std::int64_t)> &body,
    const std::function<std::int64_t(std::int64_t)> &length = [](std::int64_t n) { return n; }) {
  const PolyId p = canon(ctx, formulas, text);
  EXPECT_FALSE(stays(ctx, p)) << text << " = " << ctx.text(p);
  for (std::int64_t n = 1; n <= 9; ++n) {
    for (std::int64_t m = 1; m <= 3; ++m) {
      Rational expected(0);
      for (std::int64_t k = 0; k < length(n); ++k) {
        expected = expected + body(k, m);
      }
      EXPECT_EQ(at(ctx, p, {{"N", n}, {"M", m}}), expected) << text << " at " << n << ", " << m;
    }
  }
}

Rational pow(std::int64_t k, int e) {
  Rational out(1);
  for (int i = 0; i < e; ++i) {
    out = out * Rational(k);
  }
  return out;
}

TEST(Faulhaber, AFiniteSumOverAConstantIsANumber) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range 2. $k + 1")), "3");
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range 3. $k")), "3");
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range 1. $k ^ 3 + 5")), "5");
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range 10. $k ^ 2")), "285");
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range 4. 7")), "28"); // a term reading nothing: |shape| times it
}

TEST(Faulhaber, WideValueLimitsKeepClosedSumsExact) {
  const auto maximum = knob(Knob::value_size).maximum;
  for (const auto limit : {maximum - 1, maximum, std::uint64_t{1} << 63U, UINT64_MAX}) {
    SCOPED_TRACE(limit);
    Formulas formulas;
    Context ctx(domain_of("N >= 1, M >= 1"), Budget{.value_size = limit});
    expect_sum(ctx, formulas, "sum $k : Range N. $k", [](auto k, auto) { return Rational(k); });
    expect_sum(
        ctx, formulas, "sum $k : Range (N + 1). $k ^ 2", [](auto k, auto) { return Rational(k * k); },
        [](auto n) { return n + 1; });
  }
}

TEST(Faulhaber, APowerOfTheVariableIsAPolynomialInTheExtent) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range N. $k")), "1/2 * N^2 - 1/2 * N");
  EXPECT_EQ(ctx.sort(canon(ctx, formulas, "sum $k : Range N. $k")), Sort::index); // an integer, though fractional
  EXPECT_EQ(ctx.text(canon(ctx, formulas, "sum $k : Range N. $k ^ 2")), "1/3 * N^3 - 1/2 * N^2 + 1/6 * N");
  for (int e = 0; e <= 12; ++e) {
    expect_sum(ctx, formulas, std::format("sum $k : Range N. $k ^ {}", e),
               [&](std::int64_t k, std::int64_t) { return pow(k, e); });
  }
}

TEST(Faulhaber, AParameterIsAnExtent) {
  Context ctx(domain_of("n >= 1, N >= 1, M >= 1"));
  Formulas formulas;
  const PolyId p = canon(ctx, formulas, "sum $k : Range n. $k ^ 5");
  EXPECT_FALSE(stays(ctx, p));
  EXPECT_EQ(ctx.text(p), "1/6 * n^6 - 1/2 * n^5 + 5/12 * n^4 - 1/12 * n^2");
  for (std::int64_t n = 1; n <= 9; ++n) {
    Rational expected(0);
    for (std::int64_t k = 0; k < n; ++k) {
      expected = expected + pow(k, 5);
    }
    EXPECT_EQ(at(ctx, p, {{"n", n}}), expected);
  }
  // The extent a polynomial of parameters, or a power (n is a size, and so is 2^n).
  expect_sum(
      ctx, formulas, "sum $k : Range (N * N + 1). 2 * $k - 3",
      [](std::int64_t k, std::int64_t) { return Rational(2 * k - 3); }, [](std::int64_t n) { return n * n + 1; });
  const PolyId q = canon(ctx, formulas, "sum $k : Range (2 ^ n). $k");
  EXPECT_FALSE(stays(ctx, q));
  for (std::int64_t n = 1; n <= 6; ++n) {
    const Rational two = pow(2, static_cast<int>(n));
    EXPECT_EQ(at(ctx, q, {{"n", n}}), two * (two - Rational(1)) * *Rational::fraction(Integer(1), Integer(2)));
  }
}

TEST(Faulhaber, ACoefficientMayReadParameters) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  expect_sum(ctx, formulas, "sum $k : Range N. M * $k + 1",
             [](std::int64_t k, std::int64_t m) { return Rational(m * k + 1); });
  expect_sum(ctx, formulas, "sum $k : Range N. (M + 1) * $k ^ 2 - M * $k + M ^ 2",
             [](std::int64_t k, std::int64_t m) { return Rational((m + 1) * k * k - m * k + m * m); });
}

TEST(Faulhaber, NestedSumsAndSeveralAxes) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  expect_sum(ctx, formulas, "sum $i : Range N. sum $k : Range M. $i * $k + $k",
             [](std::int64_t i, std::int64_t m) { return Rational(i * (m * (m - 1) / 2) + m * (m - 1) / 2); });
  expect_sum(ctx, formulas, "sum $i : Range M. sum $k : Range N. $i * $k",
             [](std::int64_t k, std::int64_t m) { return Rational(k * (m * (m - 1) / 2)); });
  // Σ over Range N * Range M, axis by axis: the product of the power sums.
  expect_sum(ctx, formulas, "sum $k : Range N * Range 3. $k.1 * $k.2 + $k.1 ^ 2",
             [](std::int64_t k, std::int64_t) { return Rational(3 * k + 3 * k * k); });
}

TEST(Faulhaber, AScalarBodyClosesToo) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  expect_sum(ctx, formulas, "sum $k : Range N. 0.5 * $k + 1 / 3",
             [](std::int64_t k, std::int64_t) { return *Rational::fraction(Integer(3 * k + 2), Integer(6)); });
}

TEST(Faulhaber, WhatIsNotAPolynomialInTheVariableStays) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  for (const char *text :
       {"sum $k : Range N. $k mod 2", "sum $k : Range N. $k div 2", "sum $k : Range N. ($k * (M + 1)) div 2",
        "sum $k : Range N. 2 ^ ($k * $k)", "sum $k : Range N. parity($k) + $k", "sum $k : Range N. [$k < M]"}) {
    EXPECT_TRUE(stays(ctx, canon(ctx, formulas, text))) << text;
  }
  // (2^k is geometric: Geometric.APowerLinearInTheVariable.) Only the part that is not a polynomial stays: (sum k)
  // + (sum k mod 2).
  const PolyId mixed = canon(ctx, formulas, "sum $k : Range N. $k + $k mod 2");
  EXPECT_TRUE(stays(ctx, mixed));
  EXPECT_TRUE(ctx.text(mixed).contains("N^2"));
}

// An extent that may be below 1 on the domain is no decided size: Faulhaber's S_a(E) is the sum for E >= 0 only, and
// the sum over an empty range is 0 (S_1(-3) = 6 is not), so the sum stays there and closes where the domain decides.
TEST(Faulhaber, AnExtentThatMayBeEmptyKeepsTheSum) {
  Formulas formulas;
  Context wide(domain_of("n >= 1"));
  Context narrow(domain_of("n >= 6"));
  const PolyId kept = canon(wide, formulas, "sum $k : Range (n - 5). $k");
  EXPECT_TRUE(stays(wide, kept)) << wide.text(kept);
  for (std::int64_t n : {1, 3, 5, 6, 9}) { // empty or negative extents evaluate to 0
    Rational expected(0);
    for (std::int64_t k = 0; k < n - 5; ++k) {
      expected = expected + Rational(k);
    }
    EXPECT_EQ(at(wide, kept, {{"n", n}}), expected) << n;
  }
  const PolyId closed = canon(narrow, formulas, "sum $k : Range (n - 5). $k");
  EXPECT_FALSE(stays(narrow, closed)) << narrow.text(closed);
  for (std::int64_t n = 6; n <= 12; ++n) {
    EXPECT_EQ(at(narrow, closed, {{"n", n}}), Rational((n - 5) * (n - 6) / 2)) << n;
  }
  // An extent below 1 on the whole domain is no Range: refused.
  Context positive(domain_of("n >= 1"));
  EXPECT_FALSE(
      canonical(positive, formulas, value_or_fail(parse_formula(formulas, "sum $k : Range (1 - n). $k"))).has_value());
}

// Past Budget::closed_sum_degree the sum stays (not a refusal): S_a(E) has degree a + 1 in E, so a body of degree 2
// closes at degree 3 and one of degree 3 does not.
TEST(Faulhaber, PastTheDegreeBudgetTheSumStays) {
  Formulas formulas;
  Context tight(domain_of("N >= 1"), Budget{.closed_sum_degree = 3});
  EXPECT_FALSE(stays(tight, canon(tight, formulas, "sum $k : Range N. $k ^ 2")));
  const std::expected<PolyId, Error> kept =
      canonical(tight, formulas, value_or_fail(parse_formula(formulas, "sum $k : Range N. $k ^ 3")));
  ASSERT_TRUE(kept.has_value());
  EXPECT_TRUE(stays(tight, *kept));
  // A coefficient's degree counts: N^2 k closes at degree 2 + 2 = 4 and not at 3.
  Context coefficient(domain_of("N >= 1"), Budget{.closed_sum_degree = 3});
  EXPECT_TRUE(stays(coefficient, canon(coefficient, formulas, "sum $k : Range N. N ^ 2 * $k")));
  Context roomy(domain_of("N >= 1"), Budget{.closed_sum_degree = 4});
  EXPECT_FALSE(stays(roomy, canon(roomy, formulas, "sum $k : Range N. N ^ 2 * $k")));
}

// Past Budget::value_size the sum stays too: (N + M + 1)^a summed has C(a + 4, 3)-ish terms.
TEST(Faulhaber, PastTheNodesBudgetTheSumStays) {
  Formulas formulas;
  Context roomy(domain_of("N >= 1, M >= 1"));
  const PolyId closed = canon(roomy, formulas, "sum $k : Range (N + M + 1). $k ^ 4");
  EXPECT_FALSE(stays(roomy, closed));
  const std::size_t terms = roomy.terms(closed).size();
  ASSERT_GT(terms, 4U);
  Context tight(domain_of("N >= 1, M >= 1"), Budget{.value_size = terms - 1});
  const std::expected<PolyId, Error> kept =
      canonical(tight, formulas, value_or_fail(parse_formula(formulas, "sum $k : Range (N + M + 1). $k ^ 4")));
  ASSERT_TRUE(kept.has_value());
  EXPECT_TRUE(stays(tight, *kept));
}

// The work charged: the Bernoulli numbers and the products are metered, and grow with the degree, not with the extent.
TEST(Faulhaber, TheClosedFormIsMetered) {
  const auto work = [](std::uint64_t degree, const char *extent) {
    return testing::work_of(
        [&](Context &ctx) {
          Formulas formulas;
          canon(ctx, formulas, std::format("sum $k : Range ({}). $k ^ {}", extent, degree));
        },
        domain_of("N >= 1, n >= 1"));
  };
  EXPECT_GT(work(8, "N"), work(2, "N"));
  EXPECT_LT(work(8, "2 ^ 100"), 2 * work(8, "2 ^ 10")); // the cost follows the degree, not the extent's value
  EXPECT_LT(work(8, "N"), work(64, "N"));
  EXPECT_LT(static_cast<double>(work(128, "N")) / static_cast<double>(work(64, "N")), testing::kCubic);
}

// Only the rows a sum needs are built, not every row to the top: x^3500, its
// degree and terms within the budgets, closes rather than refusing; a top exponent whose Bernoulli numbers alone pass
// the work left keeps the sum. The work grows with the degree, about quadratically.
TEST(Faulhaber, OnlyTheRowsASumNeeds) {
  // whether the sum closes, and the work it took
  const auto closing = [](std::uint64_t degree, const Budget &budget) {
    Context ctx(domain_of("N >= 1"), budget);
    Formulas formulas;
    std::expected<PolyId, Error> p = canonical(
        ctx, formulas, value_or_fail(parse_formula(formulas, std::format("sum $k : Range N. $k ^ {}", degree))));
    EXPECT_TRUE(p.has_value()) << degree << ": " << p.error().message;
    return std::pair(p.has_value() && !stays(ctx, *p), ctx.work_spent());
  };
  const auto [closed, work] = closing(3500, Budget{});
  EXPECT_TRUE(closed);
  EXPECT_LT(work, Budget{}.compilation_steps / 4);
  Budget small;
  small.compilation_steps = 20'000; // the Bernoulli numbers to 3501 alone pass it: the sum stays, not refused
  EXPECT_FALSE(closing(3500, small).first);
  EXPECT_LT(static_cast<double>(closing(1024, Budget{}).second) / static_cast<double>(closing(512, Budget{}).second),
            testing::kCubic);
}

} // namespace
} // namespace marble::math

namespace marble::math {
namespace {

// A geometric sum in closed form (CanonicalGeometric.cpp): Σ_{k<E} c^(a·k + b) over a size E,
// c an integer at least 2 and the exponent linear in k, against the sum iterated; its power a symbol in the sizes, so
// a sum over 2^n values is a form and no list of its terms. An Index sum closes where its form is an integer by its
// terms, (c^(a·E) − 1)/(c^a − 1) with c^a = 2; elsewhere (3^(2k + 1): (3^(2E + 1) − 3)/8) the canonical form cannot
// tell it integral, and the exact isum stays, its value the same.
TEST(Geometric, APowerLinearInTheVariable) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  Formulas formulas;
  expect_sum(ctx, formulas, "sum $k : Range N. 2 ^ $k",
             [](std::int64_t k, std::int64_t) { return pow(2, static_cast<int>(k)); });
  expect_sum(ctx, formulas, "sum $k : Range N. 3 * 2 ^ $k",
             [](std::int64_t k, std::int64_t) { return Rational(3) * pow(2, static_cast<int>(k)); });
  expect_sum(ctx, formulas, "sum $k : Range N. 2 ^ ($k + M)",
             [](std::int64_t k, std::int64_t m) { return pow(2, static_cast<int>(k + m)); });
  const PolyId odd = canon(ctx, formulas, "sum $k : Range N. 3 ^ (2 * $k + 1)");
  for (std::int64_t n = 1; n <= 6; ++n) {
    Rational expected(0);
    for (std::int64_t k = 0; k < n; ++k) {
      expected = expected + pow(3, static_cast<int>(2 * k + 1));
    }
    EXPECT_EQ(at(ctx, odd, {{"N", n}, {"M", 1}}), expected);
  }
}

TEST(Geometric, WhatIsNotGeometricStays) {
  Context ctx(domain_of("N >= 1"));
  Formulas formulas;
  EXPECT_TRUE(stays(ctx, canon(ctx, formulas, "sum $k : Range N. 2 ^ ($k * $k)"))); // not linear in k
  EXPECT_TRUE(stays(ctx, canon(ctx, formulas, "sum $k : Range N. $k * 2 ^ $k")));   // two factors read k
  // over 2^N values: 2^(2^N) is no polynomial's power, so the sum stays, its canonical form no refusal (its value at
  // a target: the scalar form's closed sum, ExactScalarForm.cpp)
  EXPECT_TRUE(stays(ctx, canon(ctx, formulas, "sum $k : Range (2 ^ N). 2 ^ $k")));
}

} // namespace
} // namespace marble::math
