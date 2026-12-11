// Polynomials: canonical forms, powers, and the canonical order.

#include <array>
#include <format>
#include <random>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::canonical;
using testing::read;
using testing::value_or_fail;

TEST(Canonical, SpecExamples) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "(N + 1)^2 - N"), "N^2 + N + 1");
  EXPECT_EQ(canonical(ctx, "d^L * 2^n"), "2^n * d^L"); // prime bases before parameter bases
  EXPECT_EQ(canonical(ctx, "1 - 2 * N + N^2"), "N^2 - 2 * N + 1");
  EXPECT_EQ(canonical(ctx, "0"), "0");
  EXPECT_EQ(canonical(ctx, "-N - 1"), "-N - 1");
}

TEST(Canonical, TwoSpellingsAreOneId) {
  Context ctx;
  EXPECT_EQ(read(ctx, "(N + 1)^2 - N"), read(ctx, "N^2 + N + 1"));
  EXPECT_NE(read(ctx, "N^2 + N"), read(ctx, "N^2 + N + 1"));
  EXPECT_EQ(read(ctx, "(a + b) * (a - b)"), read(ctx, "a^2 - b^2"));
}

TEST(Canonical, GradedLexOrder) {
  Context ctx;
  // Higher total degree first, even when the higher-degree monomial has only later symbols (plain lexicographic
  // order would put a first).
  EXPECT_EQ(canonical(ctx, "a + b^2"), "b^2 + a");
  EXPECT_EQ(canonical(ctx, "x + x * y + y^3"), "y^3 + x * y + x");
  EXPECT_EQ(canonical(ctx, "1 + b + a + a * b + a^2"), "a^2 + a * b + a + b + 1");
  EXPECT_EQ(canonical(ctx, "b^3 + a * b * c + a^2 * c"), "a^2 * c + a * b * c + b^3");
  // Kinds: param < var < power < opaque.
  EXPECT_EQ(canonical(ctx, "mod($i, N) + 2^n + $i + N"), "N + $i + 2^n + mod($i, N)");
}

TEST(Opaque, ConstantArgumentsFold) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "mod(-7, 3)"), "2");
  EXPECT_EQ(canonical(ctx, "div(-7, 2)"), "-4");
  EXPECT_EQ(canonical(ctx, "mod(5, 0) + div(5, 0)"), "5");
  EXPECT_EQ(canonical(ctx, "xor(-1, 5) + and(-4, 7)"), "-2");
  EXPECT_EQ(canonical(ctx, "shr(-5, 1) + shl(3, -1)"), "-2");
  EXPECT_EQ(canonical(ctx, "parity(-7)"), "1");
  EXPECT_EQ(canonical(ctx, "mod($i + 1, N)"), "mod($i + 1, N)");
  EXPECT_EQ(canonical(ctx, "lookup[vel]($i.1, 2)"), "lookup[vel]($i.1, 2)");
}

// A shift by an amount of decided sign is a product or a div: x << k is
// x * 2^k and x >> k is x div 2^k where k >= 0, the other way where k <= 0; an amount of unknown sign stays an atom.
TEST(Opaque, ShiftsByADecidedAmountAreProductsAndDivs) {
  Context ctx(testing::domain_of("n >= 3"));
  EXPECT_EQ(read(ctx, "shl($i, n)"), read(ctx, "$i * 2^n", Sort::index));
  EXPECT_EQ(read(ctx, "shr($i, n - 3)"), read(ctx, "div($i, 2^(n - 3))", Sort::index));
  EXPECT_EQ(read(ctx, "shl($i, -2)"), read(ctx, "div($i, 4)", Sort::index));
  EXPECT_EQ(read(ctx, "shr($i, 3 - n)"), read(ctx, "$i * 2^(n - 3)", Sort::index));
  EXPECT_EQ(read(ctx, "shr(8 * $i, 3)"), read(ctx, "$i"));
  EXPECT_EQ(read(ctx, "shl($i, $k)"), read(ctx, "$i * pow(2, $k)", Sort::index)); // a variable is a natural
  EXPECT_NE(ctx.text(read(ctx, "shl($i, $k - 1)")).find("shl("), std::string::npos);
}

// A multiple of a constant m: div(a, m) = a / m and mod(a, m) = 0 where a / m is an integer at every point; & and xor
// commute.
TEST(Opaque, ExactQuotientsFoldAndBitOperationsCommute) {
  Context ctx;
  EXPECT_EQ(canonical(ctx, "div(6 * $i - 4 * N, -2) + mod(6 * $i - 4 * N, -2)"), "2 * N - 3 * $i");
  EXPECT_EQ(canonical(ctx, "div($i, 1) + mod(mod($i, N), 1) + div($i, 0) + mod($i, 0)"), "2 * $i");
  EXPECT_EQ(canonical(ctx, "div(2 * $i + 1, 2)"), "div(2 * $i + 1, 2)");
  EXPECT_EQ(canonical(ctx, "div(0, N) + mod(0, $i) + shr(0, n) + shl(0, $i - n)"), "0");
  EXPECT_EQ(canonical(ctx, "div(3 * N^n, 3)"), "N^n");
  // The quotient keeps each coefficient's denominator (2^n, 3 times too large), and folds
  // where it is an integer by its form.
  Context positive(testing::domain_of("n >= 1"));
  EXPECT_EQ(canonical(positive, "div(3 * 2^(n - 1), 3) + mod(3 * 2^(n - 1), 3)"), "2^(n - 1)");
  EXPECT_EQ(canonical(positive, "div(n * (n + 1) / 2, 1)"), "1/2 * n^2 + 1/2 * n");
  EXPECT_EQ(canonical(positive, "div(2^n + 6, 2) + mod(2^n, 2)"), "2^(n - 1) + 3");
  EXPECT_EQ(canonical(positive, "div(2^(n - 1), 2)"), "div(2^(n - 1), 2)"); // n - 2 >= 0 is not decided
  EXPECT_EQ(read(ctx, "and($j, $i) - and($i, $j) + xor(N, $i) - xor($i, N)"), ctx.constant(Rational(0)));
  EXPECT_EQ(canonical(ctx, "and(3, $i)"), "and($i, 3)");
  // However the symbol is built: bind renames $k to a bound variable, which takes its own place in the order.
  const PolyId n = read(ctx, "N");
  for (const char *body : {"xor($k, $a) + and($a, $k)", "xor($a, $k) + and($k, $a)"}) {
    EXPECT_EQ(*ctx.bind(OpaqueOp::isum, "k", std::span(&n, 1), read(ctx, body)),
              read(ctx, "isum[N](xor($1, $a) + and($a, $1))"));
  }
}

// Symbols nest as deep as the reader reads, through the API too: past that the passes over a value would recurse
// without bound (a chain built from Python could overflow the stack), and the text would not read back.
TEST(Opaque, NestAsDeepAsTheReaderReads) {
  Context ctx;
  // The deepest value, written as deep as text gets: each argument negated, and a power with a parenthesized
  // exponent at the leaf.
  PolyId deepest = read(ctx, "2^(n + 1)", Sort::index); // an index operation's argument is an index value
  std::expected<PolyId, Error> next = deepest;
  int levels = 0;
  while (next.has_value()) {
    deepest = *next;
    const std::expected<PolyId, Error> negated = ctx.neg(deepest);
    if (!negated.has_value()) {
      next = negated; // the nesting refused, as the next level's mod would be
      break;
    }
    const std::array<PolyId, 2> args = {*negated, read(ctx, "3", Sort::index)};
    next = ctx.opaque(OpaqueOp::mod, args);
    ++levels;
  }
  EXPECT_EQ(next.error().code, ErrorCode::budget_exceeded);
  EXPECT_EQ(levels, 199); // 2^(n + 1) is two levels: the power and its exponent's parameter
  Context again;          // the refusal ended ctx's compilation: the text reads back in another
  EXPECT_EQ(again.text(read(again, ctx.text(deepest))), ctx.text(deepest));
  // The reader builds binders itself, and checks them too: 202 of them nest past 200.
  std::string text;
  for (int i = 0; i < 202; ++i) {
    text += "isum[1](0 - ";
  }
  text += "N" + std::string(202, ')');
  Context reader;
  const std::expected<PolyId, Error> binders = reader.parse(text);
  ASSERT_FALSE(binders.has_value());
  EXPECT_NE(binders.error().message.find("nests deeper"), std::string::npos) << binders.error().message;
}

TEST(Binders, BoundVariableNamesDoNotMatter) {
  Context ctx;
  const PolyId n = read(ctx, "N");
  const SymbolId x = *ctx.var("x");
  const SymbolId y = *ctx.var("y");
  const PolyId sx =
      *ctx.bind(OpaqueOp::isum, "x", std::span(&n, 1), value_or_fail(ctx.mul(ctx.symbol(x), ctx.symbol(x))));
  const PolyId sy =
      *ctx.bind(OpaqueOp::isum, "y", std::span(&n, 1), value_or_fail(ctx.mul(ctx.symbol(y), ctx.symbol(y))));
  EXPECT_EQ(sx, sy);
  EXPECT_EQ(ctx.text(sx), "isum[N]($1^2)");
  EXPECT_EQ(read(ctx, "isum[N]($1^2)"), sx);
  EXPECT_EQ(canonical(ctx, "isum[N, M](isum[2]($1 * $2.1) + $1.2)"), "isum[N, M]($1.2 + isum[2]($1 * $2.1))");
}

TEST(Inspection, DegreeContentIntegral) {
  Context ctx;
  const PolyId p = read(ctx, "6 * N^3 * M + 4 * N + 2");
  EXPECT_EQ(ctx.degree(p), 4U);
  EXPECT_EQ(ctx.degree_in(p, *ctx.param("N")), 3U);
  EXPECT_EQ(ctx.content(p), Rational(2));
  EXPECT_TRUE(ctx.is_integral(p));
  EXPECT_FALSE(ctx.is_integral(read(ctx, "N / 2")));
  EXPECT_EQ(ctx.constant_value(read(ctx, "3/6")), *Rational::fraction(1, 2));
  EXPECT_FALSE(ctx.is_constant(p));
}

// reads_below_a_symbol: a symbol read in an operation's argument, a power's exponent or as a power's base, at any
// depth; never as a plain factor.
TEST(Inspection, ASymbolReadBelowAnother) {
  Context ctx;
  const SymbolId n = *ctx.param("N");
  const SymbolId m = *ctx.param("M");
  const auto below = [&](const char *text, SymbolId s) { return ctx.reads_below_a_symbol(read(ctx, text), s); };
  EXPECT_FALSE(below("6 * N^3 * M + 4 * N + 2", n)); // plain factors, to any degree
  EXPECT_FALSE(below("7", n));
  EXPECT_TRUE(below("2^N + M", n)); // an exponent
  EXPECT_FALSE(below("2^N + M", m));
  EXPECT_TRUE(below("M * mod(N + 1, 4)", n)); // an operation's argument
  EXPECT_FALSE(below("M * mod(N + 1, 4)", m));
  EXPECT_TRUE(below("N^M", n)); // a power's base
  EXPECT_TRUE(below("N^M", m));
  EXPECT_TRUE(below("mod(div(mod(N, 7), 2), 5)", n)); // three symbols down
  EXPECT_TRUE(below("pow(N + 1, K) + M", n));         // a power kept as an operation on its base and its exponent
  EXPECT_FALSE(below("pow(N + 1, K) + M", m));
}

TEST(Order, ComparesStructurally) {
  Context first;
  Context second;
  // Created in opposite orders, so the ids differ; the order does not.
  const PolyId a1 = read(first, "N");
  const PolyId b1 = read(first, "M");
  const PolyId b2 = read(second, "M");
  const PolyId a2 = read(second, "N");
  EXPECT_TRUE(first.compare(b1, a1) == second.compare(b2, a2));
  EXPECT_TRUE(first.compare(b1, a1) < 0);                               // M before N, in byte order
  EXPECT_TRUE(first.compare(read(first, "N^2"), read(first, "N")) < 0); // higher degree first
}

// A table name is one kind of table: a lookup of a scalar table, or of an index table over other axes, is misuse, so
// that a lookup's entries are integers where its table is an index table (mod(2 * lookup[u](0), 2) folded to 0).
TEST(Opaque, ATableNameIsOneKind) {
  Context ctx;
  ASSERT_TRUE(declare_table(ctx, Table{.name = "u", .sort = Sort::scalar, .shape = {*ctx.parse("2")}}).has_value());
  for (const char *text : {"mod(2 * lookup[u](0), 2)", "slookup[u](0, 1)"}) {
    const std::expected<PolyId, Error> p = ctx.parse(text);
    ASSERT_FALSE(p.has_value()) << text;
    EXPECT_NE(p.error().message.find("'u' names a scalar table over 1 axes"), std::string::npos) << p.error().message;
  }
  ASSERT_TRUE(ctx.parse("lookup[t](0)").has_value());
  EXPECT_FALSE(declare_table(ctx, Table{.name = "t", .sort = Sort::scalar, .shape = {*ctx.parse("2")}}).has_value());
  EXPECT_FALSE(declare_const(ctx, "t").has_value());
}

// A declared table stays where find_table found it as more are declared (it moved with a growing map: a use after
// free under ASan).
TEST(Opaque, ATablesAddressOutlivesLaterDeclarations) {
  Context ctx;
  ASSERT_TRUE(declare_table(ctx, Table{.name = "t", .sort = Sort::scalar, .shape = {ctx.constant(Rational(2))}}));
  const Table *t = find_table(ctx, "t");
  for (int i = 0; i < 100; ++i) {
    const Table more{.name = std::format("u{}", i), .sort = Sort::scalar, .shape = {ctx.constant(Rational(2))}};
    ASSERT_TRUE(declare_table(ctx, more));
  }
  EXPECT_EQ(t->name, "t");
  EXPECT_EQ(find_table(ctx, "t"), t);
}

} // namespace
} // namespace marble::math
