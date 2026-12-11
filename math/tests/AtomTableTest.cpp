// The atom table: each kind's ends decide what they should, and only what holds; and a
// decision through atoms costs what its atoms do, not what their subsets do.

#include <array>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Decide.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::domain_of;
using testing::growth;
using testing::kQuadratic;
using testing::read;
using testing::value_or_fail;
using testing::work_of;

SignKind kind_of(Context &ctx, const std::string &text) { return value_or_fail(sign(ctx, read(ctx, text))).kind; }

TEST(AtomTable, EachKindsEndsDecide) {
  Context ctx(domain_of("N >= 1, M >= 1"));
  for (const char *text : {"parity(N)", "1 - parity(N * M + 3)", "pow(3, N - 2)", "shl(N, M - 3)", "shr(N, M - 3)",
                           "and(N, M)", "N - and(N, N + M)", "M - and(M + N, M)", "xor(N, M)", "N + M - xor(N, M)",
                           "N - shr(N, M)", "mod(N, M + 1)", "M - mod(N, M + 1)"}) {
    EXPECT_EQ(kind_of(ctx, text), SignKind::nonneg) << text;
  }
  for (const char *text : {"-1 - parity(N)", "parity(N) - 2"}) {
    EXPECT_EQ(kind_of(ctx, text), SignKind::neg) << text;
  }
}

// inv(q) = 1/q (1/0 = 0): at least 0 where q is, at most 1 where q is at least 1 (the end of the monotone
// atom 1/x at the least value its argument is proved to have). 1/(n - 3) on n ≥ 1 is not defined at n = 3 and bounds
// nothing; 2/n − 1/n² = t(2 − t) for t = 1/n in [0, 1] is not decided: the ends are substituted atom by atom, which
// loses the correlation of t with t².
TEST(AtomTable, TheInverseOfAPositiveQuantityIsBounded) {
  Context ctx(domain_of("N >= 1"));
  for (const char *text : {"inv(N)", "1 - inv(N)", "1 + inv(N)", "inv(N + 1)", "1 - inv(N + 1)", "inv(N * N)",
                           "inv(N) + inv(N + 1) - inv(N) * inv(N + 1)"}) {
    EXPECT_EQ(kind_of(ctx, text), SignKind::nonneg) << text;
  }
  EXPECT_EQ(kind_of(ctx, "-1 - inv(N)"), SignKind::neg);
  for (const char *text : {"inv(N - 3)", "1 - inv(N - 3)", "inv(N) - 1/2"}) {
    EXPECT_NE(kind_of(ctx, text), SignKind::nonneg) << text; // undefined at N = 3, negative below it; 1/N is 1 at N = 1
  }
  Context two(domain_of("N >= 2"));
  EXPECT_EQ(kind_of(two, "1 - inv(N)"), SignKind::nonneg);
}

// An end holds only under its side condition: an operand that may be negative bounds nothing.
TEST(AtomTable, AnEndNeedsItsSideCondition) {
  Context ctx(domain_of("N >= 0"));
  for (const char *text : {"pow(N - 2, 3)", "shl(N - 2, 1)", "and(N - 2, 3)", "xor(N - 2, 3)"}) {
    EXPECT_NE(kind_of(ctx, text), SignKind::nonneg) << text;
  }
  EXPECT_NE(kind_of(ctx, "N - shl(N, 1)"), SignKind::nonneg); // a left shift is no smaller than its operand
}

// A lookup lies between its table's least and greatest constant entries, and 0 unless its index is inside the shape.
TEST(AtomTable, ALookupLiesAmongItsEntries) {
  Context ctx(domain_of("N >= 1"));
  const std::array entries = {ctx.constant(Rational(3)), ctx.constant(Rational(5)), ctx.constant(Rational(7))};
  ASSERT_TRUE(
      declare_table(
          ctx, Table{.name = "t", .shape = {ctx.constant(Rational(3))}, .entries = {entries.begin(), entries.end()}})
          .has_value());
  EXPECT_EQ(kind_of(ctx, "lookup[t](1) - 3"), SignKind::nonneg); // inside: 3 <= t[1] <= 7
  EXPECT_EQ(kind_of(ctx, "7 - lookup[t](mod(N, 3))"), SignKind::nonneg);
  EXPECT_EQ(kind_of(ctx, "lookup[t](N)"), SignKind::nonneg);     // maybe outside: 0 <= t[N] <= 7
  EXPECT_NE(kind_of(ctx, "lookup[t](N) - 3"), SignKind::nonneg); // t[N] is 0 for N >= 3
}

// A variable is a natural, below its extent where the scope gives it: steps 2 to 4 take it as a parameter of minimum 0,
// step 5b bounds it by its extent, and a witness lies inside the extents ($i - 1 over Range N
// must have a witness, the extent's N being a parameter of the question).
TEST(AtomTable, AVariableIsANaturalBelowItsExtent) {
  Context ctx(domain_of("N >= 1"));
  const SymbolId n_symbol = value_or_fail(ctx.param("N"));
  const PolyId n = ctx.symbol(n_symbol);
  const Scope scope({{.name = "i", .extents = {n}}, {.name = "j", .extents = {n}}});
  const auto sign_in = [&](const char *text, const Scope &in) { return value_or_fail(sign(ctx, read(ctx, text), in)); };
  EXPECT_EQ(sign_in("$i", {}).kind, SignKind::nonneg);
  EXPECT_EQ(sign_in("N - 1 - $i", scope).kind, SignKind::nonneg);
  EXPECT_EQ(sign_in("N - 1 - $i", {}).kind, SignKind::unknown); // no extent, no upper end
  EXPECT_EQ(sign_in("$i - N", scope).kind, SignKind::neg);
  const Sign mixed = sign_in("$i - $j", scope);
  ASSERT_EQ(mixed.kind, SignKind::mixed);
  ASSERT_TRUE(mixed.witness.has_value());
  const std::optional<SymbolId> j = ctx.as_symbol(read(ctx, "$j"));
  ASSERT_TRUE(j.has_value());
  const Integer *at_n = mixed.witness->find(n_symbol);
  const Integer *at_j = mixed.witness->find(*j);
  ASSERT_TRUE(at_n != nullptr && at_j != nullptr);
  EXPECT_LT(*at_j, *at_n); // inside Range N
  EXPECT_LT(value_or_fail(ctx.evaluate(read(ctx, "$i - $j"), *mixed.witness)).sign(), 0);
  EXPECT_EQ(sign_in("$i - 1", {}).kind, SignKind::unknown); // without an extent only $i = 0 is a point
}

// The weak ends of div and mod, 0 and a for a, m >= 0, decide what the defining inequalities do not; and's mean
// bounds a + b - 2 and(a, b); a sum or a product of a body at least 0 is at least 0.
TEST(AtomTable, WeakEndsMeansAndBinders) {
  Context ctx(domain_of("m >= 0, n >= 1"));
  for (const char *text : {"div($j, 2)", "div($j, m)", "$j - div($j, m)", "mod($j, m)", "$j - mod($j, m)",
                           "$j - 2 * and($j, 1) + 1", "$j + m - 2 * and($j, m)", "div($j, pow(2, $p))",
                           "and(div($j, pow(2, $p)), 1)", "isum[n](mod($1 + $j, 3))", "iprod[n]($1 + $j)"}) {
    EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, text))).kind, SignKind::nonneg) << text;
  }
}

// A witness evaluates a lookup from the declared table: t[$i] - 4 over t = (3, 5, 7) is mixed.
TEST(AtomTable, AWitnessReadsTheDeclaredTable) {
  Context ctx;
  const std::array entries = {ctx.constant(Rational(3)), ctx.constant(Rational(5)), ctx.constant(Rational(7))};
  ASSERT_TRUE(
      declare_table(
          ctx, Table{.name = "t", .shape = {ctx.constant(Rational(3))}, .entries = {entries.begin(), entries.end()}})
          .has_value());
  const Scope scope({{.name = "i", .extents = {ctx.constant(Rational(3))}}});
  const Sign answer = value_or_fail(sign(ctx, read(ctx, "lookup[t]($i) - 4"), scope));
  EXPECT_EQ(answer.kind, SignKind::mixed);
}

// A variable bound inside the question is no variable of it: the witness of a sum names none.
TEST(AtomTable, ABoundVariableIsNotAWitnessVariable) {
  Context ctx(domain_of("n >= 1"));
  const Sign answer = value_or_fail(sign(ctx, read(ctx, "isum[n]($1) - 1")));
  ASSERT_EQ(answer.kind, SignKind::mixed);
  ASSERT_TRUE(answer.witness.has_value());
  for (const Assignment::Entry &entry : answer.witness->entries()) {
    EXPECT_EQ(ctx.data(entry.symbol).kind, SymbolKind::param);
  }
}

// A product of atoms is signed by its factors, each proved once: proved whole, it set its atoms aside one at a time, a
// new polynomial for each subset.
TEST(AtomTable, AProductIsSignedByItsFactors) {
  const auto products = [](std::uint64_t k) {
    std::string product = "mod(n, 2)";
    std::string spread = "mod(n, m)";
    for (std::uint64_t i = 3; i <= k + 1; ++i) {
      product += " * mod(n, " + std::to_string(i) + ")";
      spread += " * mod(n + " + std::to_string(i) + ", m)";
    }
    return std::pair(product, spread);
  };
  const auto signs = [&](Context &ctx, std::uint64_t k) {
    const auto [product, spread] = products(k);
    EXPECT_EQ(kind_of(ctx, "-" + product + " - 1"), SignKind::neg);
    EXPECT_EQ(kind_of(ctx, spread), SignKind::nonneg);
    EXPECT_EQ(kind_of(ctx, "-" + spread), SignKind::unknown); // 0 or below: not decided either way
  };
  EXPECT_LT(growth(signs, 32, domain_of("n >= 0, m >= 1")), kQuadratic);
}

// A witness lies where its variables exist: Range (m n) is empty at m = 0, which the box holds (m n + $j - 1
// must not be mixed at $j = m = n = 0: it is at least 0 wherever $j exists).
TEST(AtomTable, AWitnessLiesInsideANonemptyExtent) {
  Context ctx(domain_of("m >= 0, n >= 0"));
  const Scope scope({{.name = "j", .extents = {read(ctx, "m * n")}}});
  EXPECT_NE(value_or_fail(sign(ctx, read(ctx, "m * n + $j - 1"), scope)).kind, SignKind::mixed);
  const Scope by_m({{.name = "j", .extents = {read(ctx, "m")}}});
  EXPECT_NE(value_or_fail(sign(ctx, read(ctx, "$j - 1 + m"), by_m)).kind, SignKind::mixed);
}

// A variable is a natural at the API too, which canonical forms take as given: substitute refuses an image not decided
// at least 0, and evaluate a negative value (shl($i, $k) is $i 2^$k, wrong at $k = -1).
TEST(AtomTable, AVariableIsANaturalAtTheApi) {
  Context ctx(domain_of("n >= 0"));
  const PolyId shift = read(ctx, "shl($i, $k)");
  const std::optional<SymbolId> k = ctx.as_symbol(read(ctx, "$k"));
  ASSERT_TRUE(k.has_value());
  const std::array below = {std::pair(*k, read(ctx, "n - 5"))};
  const std::expected<PolyId, Error> refused = ctx.substitute(shift, below);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().code, ErrorCode::domain);
  const std::array natural = {std::pair(*k, read(ctx, "n + 1"))};
  EXPECT_TRUE(ctx.substitute(shift, natural).has_value());
  Assignment at;
  at.set(*k, Integer(-1));
  const std::expected<Rational, Error> value = ctx.evaluate(read(ctx, "$k"), at);
  ASSERT_FALSE(value.has_value());
  EXPECT_EQ(value.error().code, ErrorCode::domain);
}

// A scope's extents are sizes in parameters, none a constant below 1, as a sum's: sign and nonneg check them as
// canonical forms do (an extent 7/2 would answer neg for $i - 3, which is 0 at $i = 3).
TEST(AtomTable, AScopesExtentsAreSizes) {
  Context ctx(domain_of("N >= 1"));
  for (const char *extent : {"7/2", "0", "-1", "$j", "N + $j", "-N", "1 - N"}) {
    const Scope scope({{.name = "i", .extents = {read(ctx, extent)}}});
    EXPECT_FALSE(sign(ctx, read(ctx, "$i - 3"), scope).has_value()) << extent;
    EXPECT_FALSE(nonneg(ctx, read(ctx, "$i - 3"), scope).has_value()) << extent;
  }
}

// A scope names its variables as formulas do, and a variable it bounds is read by a component of its axes there
// ('$i' must match the variable, and $i over two axes must be bounded).
TEST(AtomTable, AScopesVariablesAreReadByTheirAxes) {
  Context ctx(domain_of("N >= 1"));
  const Scope dollar({{.name = "$i", .extents = {read(ctx, "N")}}});
  EXPECT_FALSE(sign(ctx, read(ctx, "$i - N"), dollar).has_value());
  const Scope two({{.name = "i", .extents = {read(ctx, "N"), read(ctx, "N")}}});
  EXPECT_FALSE(sign(ctx, read(ctx, "$i - N"), two).has_value());
  EXPECT_FALSE(sign(ctx, read(ctx, "$i.3 - N"), two).has_value());
  EXPECT_EQ(value_or_fail(sign(ctx, read(ctx, "$i.2 - N"), two)).kind, SignKind::neg);
  const Scope none({{.name = "i", .extents = {}}});
  EXPECT_FALSE(sign(ctx, read(ctx, "$i"), none).has_value());
}

// A table's least and greatest entries are found once for the Context, not once per lookup:
// what twice the entries add is about the same for 400 lookups as for one, not 400 times it.
TEST(AtomTable, ATablesExtremesAreFoundOnce) {
  const auto lookups = [](std::int64_t size, int count) {
    return work_of([&](Context &ctx) {
      std::vector<PolyId> entries;
      entries.reserve(static_cast<std::size_t>(size));
      for (std::int64_t i = 0; i < size; ++i) {
        entries.push_back(ctx.constant(Rational(i % 7)));
      }
      ASSERT_TRUE(declare_table(ctx, Table{.name = "t", .shape = {ctx.constant(Rational(size))}, .entries = entries})
                      .has_value());
      std::string sum = "lookup[t](0)";
      for (int k = 1; k < count; ++k) {
        sum += " + lookup[t](" + std::to_string(k) + ")";
      }
      EXPECT_EQ(kind_of(ctx, sum), SignKind::nonneg);
    });
  };
  constexpr std::int64_t kEntries = 50'000;
  EXPECT_LT(lookups(2 * kEntries, 400) - lookups(kEntries, 400), 2 * (lookups(2 * kEntries, 1) - lookups(kEntries, 1)));
}

} // namespace
} // namespace marble::math
