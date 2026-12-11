// evaluate: exact values with the denotation for opaque symbols, binders and table lookups.

#include <array>
#include <format>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

using testing::read;

Rational value_of(Context &ctx, std::string_view text,
                  std::initializer_list<std::pair<const char *, std::int64_t>> params,
                  std::initializer_list<std::pair<const char *, std::int64_t>> vars = {}) {
  const PolyId p = read(ctx, text);
  Assignment at;
  for (const auto &[name, value] : params) {
    at.set(*ctx.param(name), Integer(value));
  }
  for (const auto &[name, value] : vars) {
    at.set(*ctx.var(name), Integer(value));
  }
  const std::expected<Rational, Error> out = ctx.evaluate(p, at);
  EXPECT_TRUE(out.has_value()) << text << ": " << (out.has_value() ? "" : out.error().message);
  return out.has_value() ? *out : Rational(0);
}

TEST(Evaluate, OperationsOfTheDenotation) {
  Context ctx;
  EXPECT_EQ(value_of(ctx, "mod($i, N - 5) + div($i, N - 5)", {{"N", 2}}, {{"i", 7}}), Rational(-2 + -3));
  EXPECT_EQ(value_of(ctx, "mod($i, N) + div($i, N)", {{"N", 0}}, {{"i", 7}}), Rational(7));
  // A shift by an amount of unknown sign stays an atom, the denotation's (by a parameter or a variable, >= 0, it is a
  // product or a div). Parameters and variables are naturals, so negative operands
  // are offsets.
  EXPECT_EQ(value_of(ctx, "shr($i - 10, $k - 4) + shl($i - 10, $k - 4)", {}, {{"i", 5}, {"k", 2}}), Rational(-20 + -2));
  EXPECT_EQ(value_of(ctx, "parity($i - 10) + xor($i - 10, 3) + and($i - 10, 6)", {}, {{"i", 5}}), Rational(0 + -8 + 2));
  // an integer power below 0: the bases 1 and -1 keep their values, and every other is the convention, 0
  EXPECT_EQ(value_of(ctx, "pow($i - 3, $j - 4)", {}, {{"i", 2}, {"j", 1}}), Rational(-1));
  EXPECT_EQ(value_of(ctx, "pow($i - 3, $j - 3)", {}, {{"i", 2}, {"j", 1}}), Rational(1));
  EXPECT_EQ(value_of(ctx, "pow($i, $j - 2)", {}, {{"i", 0}, {"j", 1}}), Rational(0));
  EXPECT_EQ(value_of(ctx, "pow($i, $j - 2)", {}, {{"i", 1}, {"j", 0}}), Rational(1));
  for (const auto &[i, j] : {std::pair{2, 1}, std::pair{3, 0}, std::pair{2, 0}}) {
    EXPECT_EQ(value_of(ctx, "pow($i, $j - 2)", {}, {{"i", i}, {"j", j}}), Rational(0)) << i << ", " << j;
  }
  EXPECT_EQ(value_of(ctx, "pow(1, N) + pow(N^0, N)", {{"N", 0}}), Rational(2)); // 1^N is the number 1
  Context positive(testing::domain_of("n >= 1"));
  EXPECT_EQ(value_of(positive, "2^(n - 1) * 3^n", {{"n", 3}}), Rational(108)); // 2^2 * 3^3
  EXPECT_EQ(value_of(ctx, "d^L", {{"d", 0}, {"L", 0}}), Rational(1));
  EXPECT_EQ(value_of(ctx, "N^2 / 2 + 1/3", {{"N", 3}}), *Rational::fraction(Integer(29), Integer(6)));
}

// spow(s, e) is s^e for an index e, 1/s^-e below 0 and 1/0 = 0, exactly: -1 to a power past 2^63 by its parity.
TEST(Evaluate, ScalarPowers) {
  Context ctx;
  const std::array args = {ctx.constant(Rational(-1)), testing::read(ctx, "n")};
  const PolyId sign = value_or_fail(ctx.opaque(OpaqueOp::spow, args));
  const SymbolId n = *ctx.param("n");
  for (const auto &[exponent, value] : {std::pair{"18446744073709551616", 1}, std::pair{"18446744073709551617", -1}}) {
    Assignment at;
    at.set(n, Rational::from_text(exponent)->numerator());
    EXPECT_EQ(value_or_fail(ctx.evaluate(sign, at)), Rational(value)) << exponent;
  }
  const std::array half = {ctx.constant(*Rational::fraction(Integer(-3), Integer(2))), testing::read(ctx, "n - 4")};
  Assignment minus_two;
  minus_two.set(n, Integer(2));
  EXPECT_EQ(value_or_fail(ctx.evaluate(value_or_fail(ctx.opaque(OpaqueOp::spow, half)), minus_two)),
            *Rational::fraction(Integer(4), Integer(9)));
}

// A parameter is in the domain, which canonical forms take as given: evaluate refuses a value below its minimum
// (on n >= 1, shl(1, n - 1) is 2^(n - 1); at n = 0 it is refused, not the index value 1/2).
TEST(Evaluate, AParameterIsInTheDomain) {
  Context positive(testing::domain_of("n >= 1"));
  const PolyId shift = read(positive, "shl(1, n - 1)");
  Assignment zero;
  zero.set(*positive.param("n"), Integer(0));
  const std::expected<Rational, Error> refused = positive.evaluate(shift, zero);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().code, ErrorCode::domain);
  Assignment one;
  one.set(*positive.param("n"), Integer(1));
  EXPECT_EQ(value_or_fail(positive.evaluate(shift, one)), Rational(1));
}

TEST(Evaluate, Binders) {
  Context ctx;
  EXPECT_EQ(value_of(ctx, "isum[N]($1^2)", {{"N", 4}}), Rational(0 + 1 + 4 + 9));
  EXPECT_EQ(value_of(ctx, "iprod[3]($1 + 1)", {}), Rational(6));
  EXPECT_EQ(value_of(ctx, "isum[2, 3]($1.1 * $1.2)", {}), Rational(3));
  EXPECT_EQ(value_of(ctx, "isum[N](isum[$1 + 1]($1 + $2))", {{"N", 3}}), Rational(1 * 0 + 2 * 1 + 1 + 3 * 2 + 3));
  EXPECT_EQ(value_of(ctx, "isum[N]($1)", {{"N", 0}}), Rational(0));
}

TEST(Evaluate, Lookups) {
  Context ctx;
  const PolyId p = read(ctx, "lookup[t]($i) * 2 + lookup[t]($i + 5)");
  Assignment at;
  at.set(*ctx.var("i"), Integer(1));
  const auto table = [](std::string_view name, std::span<const Integer> index) -> std::expected<Rational, Error> {
    EXPECT_EQ(name, "t");
    const std::int64_t i = *index[0].as_int64_safe_to_add();
    return Rational(i < 3 ? 10 * i : 0); // a table on Range 3; 0 outside it
  };
  EXPECT_EQ(value_or_fail(ctx.evaluate(p, at, table)), Rational(20));
  const std::expected<Rational, Error> without = ctx.evaluate(p, at);
  ASSERT_FALSE(without.has_value());
  EXPECT_EQ(without.error().code, ErrorCode::misuse);
}

TEST(Evaluate, MissingValuesAndBudgets) {
  Context ctx;
  const std::expected<Rational, Error> missing = ctx.evaluate(read(ctx, "N + 1"), Assignment());
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().code, ErrorCode::misuse);
  Assignment at;
  at.set(*ctx.param("N"), Integer(1'000'000'000));
  // A body without a closed form here (a bitwise operation of the variable) iterates, refused over the budget.
  const std::expected<Rational, Error> huge = ctx.evaluate(read(ctx, "isum[N](parity($1))"), at);
  ASSERT_FALSE(huge.has_value());
  EXPECT_EQ(huge.error().code, ErrorCode::budget_exceeded);
  // three extents each within the work budget whose product is 2^64: refused, not wrapped to 0 values and summed to 0
  Context fresh; // ctx's meter refused above, which every later operation on it repeats
  const std::expected<Rational, Error> wrapped =
      fresh.evaluate(read(fresh, "isum[4194304, 2097152, 2097152](parity($1.1))"), Assignment());
  ASSERT_FALSE(wrapped.has_value());
  EXPECT_EQ(wrapped.error().code, ErrorCode::budget_exceeded);
}

// A sum iterated over more tuples than any work setting allows says so at every budget, the default and the largest:
// "beyond the maximum setting", never "Raise compilation_steps." (an advice that no setting can follow). An extent past
// 64 bits, and extents each within 64 bits whose tuples number 2^64. Within the settings, the advice is the number of
// tuples, not the last extent alone.
TEST(Evaluate, ASumPastEveryWorkSettingSaysSoAtEveryBudget) {
  const std::uint64_t most = budget_maximum("compilation_steps").value_or(0);
  for (const std::uint64_t work : {Budget{}.compilation_steps, most}) {
    for (const char *sum :
         {"isum[1267650600228229401496703205376](parity($1))", "isum[4294967296, 4294967296](parity($1.1))",
          "isum[4194304, 2097152, 2097152](parity($1.1))"}) {
      Context ctx(Domain(), Budget{.compilation_steps = work}); // a refusal ends its Context's compilation: one a sum
      const std::expected<Rational, Error> value = ctx.evaluate(read(ctx, sum), Assignment());
      ASSERT_TRUE(testing::refused(value, "values exceeds the budget")) << sum;
      ASSERT_TRUE(value.error().resource().has_value()) << sum;
      EXPECT_EQ(value.error().resource()->remedy.kind, BudgetRemedy::Kind::beyondMaximum) << sum << " at " << work;
      EXPECT_TRUE(value.error().message.contains("beyond the maximum setting")) << value.error().message;
      EXPECT_FALSE(value.error().message.contains("Raise ")) << value.error().message;
    }
  }
  Context small(Domain(), Budget{.compilation_steps = 1'000'000});
  const std::expected<Rational, Error> within =
      small.evaluate(read(small, "isum[65536, 65536](parity($1.1))"), Assignment());
  ASSERT_TRUE(testing::refused(within, "values exceeds the budget"));
  ASSERT_TRUE(within.error().resource().has_value());
  EXPECT_EQ(within.error().resource()->remedy.kind, BudgetRemedy::Kind::setting);
  EXPECT_EQ(within.error().resource()->remedy.need, "4294967296") << within.error().message; // 65536 · 65536 tuples
}

// Sums whose body is a polynomial in the bound variable are closed forms: a sum over Range(2^100) is exact within the
// work budget, which iterating would exceed by far (it took time linear in the extent), and so are bodies with mod, div
// and shifts of the variable by constants. Each is checked against the same sum iterated, forced by the factor 1 +
// mod($1^2, 1) = 1, a floor of a form that is not affine, which no closed form takes.
TEST(Evaluate, SumsInClosedForm) {
  Context ctx;
  const Integer n = *pow(Integer(2), 100, Budget{});
  Assignment big;
  big.set(*ctx.param("n"), Integer(100));
  EXPECT_EQ(value_or_fail(ctx.evaluate(read(ctx, "isum[2^n]($1)"), big)),
            *Rational::fraction(n * (n - Integer(1)), Integer(2)));
  const std::expected<Rational, Error> cubes = ctx.evaluate(read(ctx, "isum[2^n, 2^n]($1.1^3 * $1.2 + 1)"), big);
  ASSERT_TRUE(cubes.has_value());
  const Integer s1 = divexact(n * (n - Integer(1)), Integer(2));
  EXPECT_EQ(*cubes, Rational(s1 * s1 * s1 + n * n)); // sum x^3 * sum y + E^2, and sum x^3 = (sum x)^2
  Assignment huge;
  huge.set(*ctx.param("N"), *Integer::from_decimal("1" + std::string(30, '0')));
  EXPECT_EQ(value_or_fail(ctx.evaluate(read(ctx, "isum[N](mod($1, 3))"), huge)),
            Rational(*Integer::from_decimal(std::string(30, '9'))));
  // Binders raised to powers inside one another: the lowering stops at a piece of 13 dimensions, before it multiplies
  // them level by level (20,000 variables here), and the sum is iterated.
  Assignment three;
  three.set(*ctx.param("N"), Integer(3));
  EXPECT_TRUE(ctx.evaluate(read(ctx, "isum[N](isum[$1](isum[$1](isum[$1](isum[$1](div($1, 2))^12)^12)^12)^12)"), three)
                  .has_value());
  // Six sums over polytopes of three dimensions each: the dimension is a polytope's, not the lowering's.
  EXPECT_TRUE(ctx.evaluate(read(ctx, "isum[N](isum[$1](mod($1, 2)) + isum[$1](mod($1, 3)) + isum[$1](mod($1, 5)) + "
                                     "isum[$1](mod($1, 7)) + isum[$1](mod($1, 11)) + isum[$1](mod($1, 13)))"),
                           huge)
                  .has_value());
  for (const char *body :
       {"$1^3 - 2 * $1 + N", "isum[$1](isum[$1 + 1]($1 * $2 + $3))", "isum[$1, 3]($1.1 * $1.2)", "isum[$1 - 2]($1)",
        "isum[N - $1]($1 * $2)", "pow(2, $1) + $1", "mod($1, 3)", "div($1 + 2, 3) * $1",
        "mod($1 + 5, 4) * mod($1 - 1, 4) + div($1, 4)^2", "shr($1, 1) + shl($1, 2) + shr($1 + 3, -1)",
        "mod($1, N) + div($1, N + 1)", "isum[mod($1, 3)]($1 * $2)", "isum[$1](mod($1 + $2, 3))",
        "mod($1, 3) * mod($1, 5)", "isum[3, $1](div($1.2 - 1, 2) * $1.1)",
        "div($1, 7) * div($1, 11) * isum[4](mod($1, 3)) * mod($1, 5)", "isum[$1](mod($1, 2))^8 * mod($1, 3)"}) {
    for (const std::int64_t value : {0, 1, 2, 5, 9, 14}) {
      const std::string closed = std::format("isum[N]({})", body);
      const std::string iterated = std::format("isum[N](({}) * (1 + div($1, 2 * $1 + 1)))", body); // an opaque 0
      EXPECT_EQ(value_of(ctx, closed, {{"N", value}}), value_of(ctx, iterated, {{"N", value}}))
          << closed << " " << value;
    }
  }
}

// The brackets and 1/s are exact too (the obligations' witness search evaluates a path
// condition): [d = 0] and [d < 0] are 1 or 0, and 1/s is 0 at s = 0.
TEST(Evaluate, TheBracketsAndTheInverse) {
  Context ctx;
  Formulas formulas;
  const PolyId extent = ctx.constant(Rational(10));
  const Scope scope({{.name = "i", .extents = {extent}}, {.name = "j", .extents = {extent}}});
  const auto at = [&](std::string_view text, std::int64_t i, std::int64_t j) {
    const PolyId p = value_or_fail(canonical(ctx, formulas, value_or_fail(parse_formula(formulas, text)), scope));
    Assignment values;
    values.set(*ctx.var("i"), Integer(i));
    values.set(*ctx.var("j"), Integer(j));
    return value_or_fail(ctx.evaluate(p, values));
  };
  EXPECT_EQ(at("[$i == 2] * 3 + [$i < 2] * 5", 2, 0), Rational(3));
  EXPECT_EQ(at("[$i == 2] * 3 + [$i < 2] * 5", 1, 0), Rational(5));
  EXPECT_EQ(at("[$i == 2] * 3 + [$i < 2] * 5", 7, 0), Rational(0));
  EXPECT_EQ(at("[$i != $j] + [$i <= $j] * 10 + [$i >= $j] * 100", 3, 3), Rational(110));
  EXPECT_EQ(at("1 / ($i - 2)", 4, 0), *Rational::fraction(Integer(1), Integer(2)));
  EXPECT_EQ(at("1 / ($i - 2)", 2, 0), Rational(0));
}

} // namespace
} // namespace marble::math
