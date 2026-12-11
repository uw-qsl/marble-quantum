// Powers of primes are Laurent powers: the edge cases.

#include <array>
#include <format>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Context.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

using testing::canonical;
using testing::read;
using testing::refused;
using testing::value_or_fail;

// Merged exponents can cancel to a constant: its number, computed under the bits budget in force and refused over it,
// as a refusal, not a broken invariant (a broken invariant would fail every later read); the refusal ends
// the compilation, every later operation of the Context refusing with it. Past
// kMostNumberBits, the default bits budget, the power itself, an atom: no exponent is refused for its size.
TEST(Laurent, AMergedConstantIsANumberOrAnAtom) {
  Context small(Domain(), Budget{.number_bits = 1000});
  EXPECT_TRUE(refused(small.parse("2^(n + 5000) * 2^(-n)"), "number_bits"));
  EXPECT_FALSE(small.internal_error().has_value());
  EXPECT_TRUE(refused(small.parse("n + 1"), "2^5000"));
  Context ctx;
  for (const char *text : {"2^(n + 20000000) * 2^(-n)", "2^(n + 1180591620717411303424) * 2^(-n)"}) {
    const PolyId p = value_or_fail(ctx.parse(text));
    EXPECT_FALSE(ctx.constant_value(p).has_value()) << text; // the atom 2^k, not the number
    EXPECT_EQ(read(ctx, ctx.text(p)), p) << text;
  }
  EXPECT_EQ(ctx.text(read(ctx, "2^(n + 20000000) * 2^(-n)")), "2^20000000");
  EXPECT_FALSE(ctx.internal_error().has_value());
  Context fresh;
  EXPECT_EQ(fresh.text(read(fresh, "2^(n + 5) * 2^(-n)")), "32");
  // Charged as any power: 3^8000000 was built unmetered at a work budget of 1,000.
  Context merged(Domain(), Budget{.compilation_steps = 1000});
  EXPECT_TRUE(refused(merged.parse("3^(n + 8000000) * 3^(-n)"), "steps of work"));
  Context negative(Domain(), Budget{.compilation_steps = 1000});
  EXPECT_TRUE(refused(negative.parse("3^(-8000000)"), "steps of work"));
}

// A product of Laurent powers can be a large number: Context::mul refuses it over its budget, where the unmetered
// product recorded a broken invariant and returned 0. Each factor's constant is its coefficient,
// within the budget; their product is not.
TEST(Laurent, AProductRefusesAMergedConstant) {
  Context ctx(Domain(), Budget{.number_bits = 1000});
  EXPECT_TRUE(refused(ctx.mul(read(ctx, "2^(n + 600)"), read(ctx, "2^(600 - n)")), "number_bits"));
  EXPECT_FALSE(ctx.internal_error().has_value());
  // 0, 1 and -1 have powers of one bit, charged as such: 1^-1000000 was refused at a work budget of 1,000.
  Context small(Domain(), Budget{.compilation_steps = 1000});
  EXPECT_EQ(small.text(testing::value_or_fail(small.parse("1^(-1000000)"))), "1");
}

// Constants past 64 bits are compared as integers: -2^63 was negated as an int64 (undefined behavior). A constant
// exponent past any number is the power itself.
TEST(Laurent, ExponentsPast64BitsAreAtomsOrDecided) {
  Context ctx;
  for (const char *text : {"2^(-9223372036854775808)", "2^(n - 9223372036854775808) * 2^(-n)"}) {
    const PolyId p = value_or_fail(ctx.parse(text));
    EXPECT_EQ(ctx.text(p), "2^(-9223372036854775808)") << text;
    EXPECT_EQ(read(ctx, ctx.text(p)), p) << text;
  }
  // A constant past kMaxSplitDegree stays in the exponent: nothing near
  // the bits budget is built (not the coefficient, which would be refused when read).
  Context kept;
  const PolyId far = value_or_fail(kept.parse("2^(n - 9223372036854775808) - 1"));
  EXPECT_EQ(kept.text(far), "2^(n - 9223372036854775808) - 1");
  EXPECT_EQ(read(kept, kept.text(far)), far);
  Context whole(testing::domain_of("n >= 5000")); // the shift's constant is past kMaxSplitDegree: bounded whole
  EXPECT_EQ(value_or_fail(sign(whole, read(whole, "3 * 2^n - 1"))).kind, SignKind::nonneg);
}

// A prime's power is positive whatever its exponent: the bound 1 + m + E of 3^(m - 5000) must not be negative where c^m
// > 0 decides (the parent decided (1/3^5000) * 3^m nonneg).
TEST(Laurent, APrimePowerIsPositive) {
  Context ctx;
  for (const char *text : {"1/3^5000 * 3^m", "3^(m - 4097)", "2^(-m)", "2^(n - m) * 5^(-k)"}) {
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, text))).kind, SignKind::nonneg) << text;
  }
  // The growth bound still decides what positivity alone does not: 2^(n - m) >= 1 + n - m.
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "2^(n - m) + m - n"))).kind, SignKind::nonneg);
}

// A substituted power is b^m exactly: a Laurent power where b and m make one, else pow(b, m)
// where m >= 0 is decided, else spow(b, m); pow alone, 0 below 0, would give d^-n with d := d + 1 0. An index value's
// image is an index value, refused (misuse) where it is no integer; an exponent too, as n / 2.
TEST(Laurent, ASubstitutedPowerIsExact) {
  Context ctx(testing::domain_of("d >= 1, n >= 1"));
  const auto substituted = [&](const char *p, const char *name, const char *value, Sort sort = Sort::scalar) {
    const std::array map = {std::pair{*ctx.param(name), read(ctx, value)}};
    return ctx.substitute(read(ctx, p, sort), map);
  };
  EXPECT_EQ(ctx.text(value_or_fail(substituted("2^n", "n", "$x"))), "pow(2, $x)"); // a variable is a natural
  EXPECT_EQ(ctx.text(value_or_fail(substituted("2^n", "n", "$x - 1"))), "spow(2, $x - 1)");
  EXPECT_EQ(ctx.text(value_or_fail(substituted("2^n", "n", "mod(m, 3)"))), "pow(2, mod(m, 3))");
  const PolyId reciprocal = value_or_fail(substituted("d^(-n)", "d", "d + 1"));
  Assignment at;
  at.set(*ctx.param("d"), Integer(2));
  at.set(*ctx.param("n"), Integer(1));
  EXPECT_EQ(value_or_fail(ctx.evaluate(reciprocal, at)), *Rational::fraction(Integer(1), Integer(3)));
  EXPECT_EQ(substituted("2^n", "n", "n / 2").error().code, ErrorCode::misuse);
  const std::expected<PolyId, Error> half = substituted("2^(n - 1)", "n", "m", Sort::index); // 1/2 at m = 0
  ASSERT_FALSE(half.has_value());
  EXPECT_EQ(half.error().code, ErrorCode::misuse) << half.error().message;
  // The domain mapped into itself (each image decided at least its parameter's minimum): an index value's image is one
  // with no test, which could not decide the merged power (n := n is not refused).
  const PolyId merged = value_or_fail(substituted("n * shl(2^(2 * n^2 - 2 * n), m^2)", "n", "n", Sort::index));
  EXPECT_EQ(ctx.sort(merged), Sort::index) << ctx.text(merged);
  const PolyId triangle = value_or_fail(substituted("n * (n + 1) / 2", "n", "m + 1", Sort::index));
  EXPECT_EQ(ctx.sort(triangle), Sort::index);
  EXPECT_EQ(triangle, read(ctx, "(m + 1) * (m + 2) / 2", Sort::index));
  EXPECT_FALSE(ctx.internal_error().has_value());
}

// A parameter nonzero on the domain (its minimum at least 1) has Laurent powers in scalar position:
// d^(L - 1) is created on L >= 0, scalar, and merges are unconditional; an integer, index, where the
// exponent is decided >= 0. In index position the convention makes d^e 0 below 0, so it stays the atom pow(d, e) there;
// and a base that may be 0 still needs its exponent decided.
TEST(Laurent, ANonzeroParametersPowersAreLaurent) {
  Context ctx(testing::domain_of("d >= 1"));
  const PolyId laurent = read(ctx, "d^(L - 1)");
  EXPECT_EQ(ctx.sort(laurent), Sort::scalar);
  EXPECT_EQ(ctx.text(read(ctx, "d^(L - 1) * d^(1 - L)")), "1");
  EXPECT_EQ(ctx.text(read(ctx, "d^(-2) * d^3")), "d");
  EXPECT_EQ(read(ctx, ctx.text(laurent), Sort::scalar), laurent);
  EXPECT_EQ(ctx.sort(read(ctx, "d^L")), Sort::index);
  Assignment at;
  at.set(*ctx.param("d"), Integer(2));
  at.set(*ctx.param("L"), Integer(0));
  EXPECT_EQ(value_or_fail(ctx.evaluate(laurent, at)), *Rational::fraction(Integer(1), Integer(2)));
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "d^(-L)"))).kind, SignKind::nonneg);
  EXPECT_EQ(ctx.text(read(ctx, "d^(L - 1)", Sort::index)), "pow(d, L - 1)");
  Formulas formulas; // the canonical form's too (spow(d, -L) * spow(d, L))
  const ExprId e = value_or_fail(parse_formula(formulas, "(d / 1)^(0 - L) * (d / 1)^L"));
  EXPECT_EQ(ctx.text(value_or_fail(canonical(ctx, formulas, e))), "1");
  Context zero;
  EXPECT_EQ(zero.parse("d^(L - 1)").error().code, ErrorCode::domain);
}

// A parameter's powers merge where their sum is decided >= 0 (or the base is nonzero on the domain), and stay apart
// where it is not, not a refusal, so every printed text reads back (d^L * d^((n - 2)^32) included).
TEST(Laurent, AParametersPowersMergeWhereTheSumIsDecided) {
  Context ctx(testing::domain_of("n >= 1"));
  const PolyId apart = read(ctx, "d^L * d^(n - 2)^32");
  EXPECT_EQ(ctx.factors(ctx.terms(apart)[0].monomial).size(), 2U) << ctx.text(apart);
  EXPECT_EQ(read(ctx, ctx.text(apart)), apart);
  // A power's repeats merge in a group kept apart: (d^L)^2 must print as d^(2 * L), not as d^L^2.
  const PolyId repeated = value_or_fail(ctx.mul(apart, read(ctx, "d^L")));
  EXPECT_EQ(read(ctx, ctx.text(repeated)), repeated) << ctx.text(repeated);
  EXPECT_NE(ctx.text(repeated).find("d^(2 * L)"), std::string::npos) << ctx.text(repeated);
  // A product of the group read at once, as the value was made: read a product at a time, d * d^B merged into
  // d^(B + 1), another id.
  const PolyId group = value_or_fail(ctx.mul(read(ctx, "d"), apart));
  EXPECT_EQ(read(ctx, ctx.text(group)), group) << ctx.text(group);
  const PolyId merged = read(ctx, "d^L * d^(n - 1) * d");
  EXPECT_EQ(ctx.text(merged), "d^(L + n)");
  EXPECT_EQ(read(ctx, ctx.text(merged)), merged);
}

// A sign at minima of 2^100 is answered, never refused: the witness search's points past the bits budget (2^n at
// n = 2^100) abandon it, unknown, rather than refusing the decision and ending the compilation.
// 2^n - 2^(n - 5000) keeps its two powers apart (their constants 5,000 apart): not decided, and
// the Context goes on.
TEST(Laurent, AHugeMinimumIsNoRefusal) {
  Context ctx(testing::domain_of("n >= 1267650600228229401496703205376"));
  for (const char *text : {"2^n - 2^(n - 5000)", "2^n - 3 * 2^(n - 5000) + n", "n - 5"}) {
    const std::expected<Sign, Error> answer = sign(ctx, read(ctx, text));
    ASSERT_TRUE(answer.has_value()) << text << ": " << answer.error().message;
    EXPECT_NE(answer->kind, SignKind::neg) << text;
  }
  EXPECT_TRUE(ctx.parse("n + 1").has_value());                                              // no refusal recorded
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "2^n - 2^(n - 1)"))).kind, SignKind::nonneg); // merged: 2^(n - 1)
}

// A constant power is built as a number only where even its most bits are within
// kMostNumberBits, a composite base's power past them its primes' powers, each a number or an atom by its own size
// (12^5000000 * 12^(-5000000) is 1); 0, 1 and -1 at any exponent are their value; an
// index constant past any number is an atom too; C(n, 70) * 2^n, its 2^67 from 70!, is an integer; and
// div(2^(n + 1), 2) is 2^n, one value.
TEST(Laurent, ConstantPowersOfAnySize) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "12^5000000 * 12^(-5000000)"), "1");
  const PolyId sixth = value_or_fail(ctx.parse("6^(-20000000)")); // 2^(-20000000) and 3^(-20000000), each an atom
  EXPECT_FALSE(ctx.constant_value(sixth).has_value());
  EXPECT_EQ(read(ctx, ctx.text(sixth)), sixth);
  EXPECT_EQ(canonical(ctx, "(-1)^(1267650600228229401496703205376)"), "1");
  EXPECT_EQ(canonical(ctx, "(-1)^(1267650600228229401496703205377)"), "-1");
  EXPECT_EQ(canonical(ctx, "0^(1267650600228229401496703205376)"), "0");
  EXPECT_EQ(canonical(ctx, "1^(1267650600228229401496703205376)"), "1");
  const PolyId index = read(ctx, "2^(2^100)", Sort::index);
  EXPECT_EQ(ctx.text(index), "2^1267650600228229401496703205376");
  EXPECT_EQ(read(ctx, ctx.text(index), Sort::index), index);
  std::string choose = "1"; // C(n, 70) = n (n - 1) ... (n - 69) / 70!, 70! with 2^67
  Integer factorial(1);
  for (int k = 0; k < 70; ++k) {
    choose += std::format(" * (n - {})", k);
    factorial *= Integer(k + 1);
  }
  EXPECT_EQ(ctx.sort(read(ctx, std::format("{} / {} * 2^n", choose, factorial.text()), Sort::index)), Sort::index);
  EXPECT_EQ(read(ctx, "div(2^(n + 1), 2)", Sort::index), read(ctx, "2^n", Sort::index));
}

} // namespace
} // namespace marble::math
