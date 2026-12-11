// The exact denotation of formulas (ExactEval.h): the conventions on integers, and scalar values as closed exact
// expressions whose decisions agree with them.

#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/Canonical.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

constexpr std::int64_t kTwoTo20 = 1048576;
constexpr std::int64_t kTwoTo40 = 1099511627776;

class DenoterTest : public ::testing::Test {
protected:
  void SetUp() override {
    names.params.emplace("n", Integer(3));
    names.consts.emplace("c", exprs.number(*Rational::fraction(Integer(3), Integer(10))));
    names.tables.emplace("vel", Names::Table{.extents = {Integer(3)}, .entries = {read("1"), read("-1"), read("0")}});
    names.tables.emplace("w", Names::Table{.extents = {Integer(3)}, .entries = {read("1/4"), read("1/4"), read("1")}});
  }
  ExprId read(std::string_view text) { return value_or_fail(parse_formula(formulas, text)); }
  XId scalar(std::string_view text, const Denoter::Variables &at = {}) {
    Denoter denoter(exprs, names);
    return value_or_fail(denoter.scalar(read(text), at));
  }
  std::optional<Rational> rational(std::string_view text, const Denoter::Variables &at = {}) {
    return exprs.rational(scalar(text, at));
  }
  Integer integer(std::string_view text, const Denoter::Variables &at = {}) {
    Denoter denoter(exprs, names);
    const IndexValue v = value_or_fail(denoter.index(read(text), at));
    EXPECT_EQ(v.size(), 1U);
    return v.empty() ? Integer(0) : v[0];
  }

  Formulas formulas;
  Context ctx;
  ExactExprs exprs{ctx, formulas};
  Names names;
};

// A size that reads an index table (a map's constant, xor 1 << @j[0]) evaluates its lookup at the target with the
// table's entries, 0 outside the table (ExactExprs::at, Denoter::lookup).
TEST_F(DenoterTest, SizesReadTables) {
  ASSERT_TRUE(declare_table(ctx, Table{.name = "vel",
                                       .sort = Sort::index,
                                       .shape = {ctx.constant(Rational(3))},
                                       .entries = {ctx.constant(Rational(1)), ctx.constant(Rational(-1)),
                                                   ctx.constant(Rational(0))}})
                  .has_value());
  ASSERT_TRUE(ctx.param("n").has_value());
  const auto at = [&](std::string_view text) {
    const PolyId p = value_or_fail(canonical(ctx, formulas, read(text)));
    return value_or_fail(exprs.count(exprs.size(p), names));
  };
  EXPECT_EQ(at("1 << @vel[0]"), Integer(2));
  EXPECT_EQ(at("n + @vel[1]"), Integer(2));
  EXPECT_EQ(at("@vel[2] + 5"), Integer(5));
  EXPECT_EQ(at("@vel[7] + n"), Integer(3)); // outside the table: 0
  // an index in the parameters stays a lookup until the target (n = 3), where the callback reads the entry
  EXPECT_EQ(at("1 << @vel[n - 3]"), Integer(2));
  EXPECT_EQ(at("@vel[n - 2] + 2"), Integer(1));
  EXPECT_EQ(at("@vel[n] + 1"), Integer(1)); // outside: 0
}

// A size of 2^n at n = 2^100 is a power kept open, not an expansion past the bits budget (ExactSizeAt.cpp): the same
// polynomial at n = 3 is the number 8, the sum 2^n + 1 is open too, and a size that reads a table is the evaluator's.
TEST_F(DenoterTest, ASizePastTheBitsBudgetStaysAPower) {
  ASSERT_TRUE(ctx.param("n").has_value());
  const auto size = [&](std::string_view text, const Integer &n) {
    names.params.insert_or_assign("n", n);
    const PolyId p = value_or_fail(canonical(ctx, formulas, read(text)));
    return value_or_fail(exprs.at(exprs.size(p), names));
  };
  const Integer bits = power2(100);
  EXPECT_EQ(exprs.rational(size("2 ^ n", Integer(3))), Rational(8));
  EXPECT_FALSE(exprs.rational(size("2 ^ n", bits)).has_value());
  const auto beyond = exprs.open_power_limit(size("2 ^ n", bits), Powers::numbers);
  ASSERT_TRUE(beyond);
  EXPECT_EQ(beyond->kind, BudgetRemedy::Kind::beyondMaximum);
  EXPECT_EQ(beyond->need, (bits + Integer(1)).text());
  // the advice names the setting the input needs, not a count of what it holds (a count can be an upper bound)
  EXPECT_EQ(beyond->advice(),
            std::format("This input needs a number_bits setting of at least {}, beyond the maximum setting "
                        "of {}.",
                        beyond->need, beyond->maximum));
  const auto fixed = exprs.open_power_limit(size("2 ^ n", bits), Powers::open);
  ASSERT_TRUE(fixed);
  EXPECT_EQ(fixed->kind, BudgetRemedy::Kind::fixed);
  EXPECT_EQ(fixed->need, beyond->need);
  EXPECT_FALSE(exprs.open_power_limit(size("2 ^ n", Integer(3)), Powers::numbers));
  EXPECT_TRUE(exprs.open_power_limit(size("2 ^ n + 1", bits), Powers::numbers));
  EXPECT_EQ(exprs.less(exprs.number(Rational(0)), size("2 ^ n", bits)), Truth::yes);
  EXPECT_FALSE(exprs.count(size("2 ^ n", bits), names).has_value()) << "a count of it is not an integer to hold";
}

// A text's size is counted to a limit: a shared sum of 2^10 leaves (butterflies) passes 100 after 100 of them, without
// walking the rest, and a limit it does not pass gives the size as before.
TEST_F(DenoterTest, ATextSizeStopsAtItsLimit) {
  std::vector<XId> layer;
  layer.reserve(1024);
  for (int k = 0; k < 1024; ++k) {
    layer.push_back(exprs.sqrt(exprs.number(Rational(k + 2))));
  }
  while (layer.size() > 1) {
    std::vector<XId> next;
    for (std::size_t k = 0; k + 1 < layer.size(); k += 2) {
      next.push_back(exprs.butterfly(layer[k], layer[k + 1], false));
    }
    layer = std::move(next);
  }
  const TextSize whole = exprs.text_size(layer[0]);
  EXPECT_TRUE(whole.tree.exceeds(1024));
  const TextSize cut = exprs.text_size(layer[0], 100);
  EXPECT_TRUE(cut.tree.exceeds(100)); // a count past the limit, the sum so far
  EXPECT_LT(cut.dag, whole.dag);
  const std::optional<std::uint64_t> wholeTree = whole.tree.atMost(std::numeric_limits<std::uint64_t>::max());
  ASSERT_TRUE(wholeTree.has_value());
  EXPECT_EQ(exprs.text_size(layer[0], *wholeTree).tree.atMost(std::numeric_limits<std::uint64_t>::max()), wholeTree);
}

TEST_F(DenoterTest, IndexConventions) {
  EXPECT_EQ(integer("-7 div 2"), Integer(-4));
  EXPECT_EQ(integer("7 div 0"), Integer(0));
  EXPECT_EQ(integer("-7 mod 3"), Integer(2));
  EXPECT_EQ(integer("7 mod 0"), Integer(7));
  EXPECT_EQ(integer("(0 - 1) ^ (0 - 3)"), Integer(-1));
  EXPECT_EQ(integer("0 ^ (0 - 3)"), Integer(0)); // 1/0 = 0
  EXPECT_EQ(integer("5 xor 3"), Integer(6));
  EXPECT_EQ(integer("1 << (0 - 1)"), Integer(0));
  EXPECT_EQ(integer("parity(0 - 7)"), Integer(1));
  EXPECT_EQ(integer("2 ^ n - 1"), Integer(7));
  EXPECT_EQ(integer("@vel[$x]", {{"x", {Integer(1)}}}), Integer(-1));
  EXPECT_EQ(integer("@vel[$x]", {{"x", {Integer(5)}}}), Integer(0)); // outside the table: 0
  EXPECT_EQ(integer("sum $1 : Range n. $1 * $1"), Integer(5));
  EXPECT_EQ(integer("$a.2 + $a.1", {{"a", {Integer(4), Integer(10)}}}), Integer(14));
}

// The integer operations of numbers: a div m is floor(Re(a / m)), a mod m is a - m (a div m), the
// bitwise operations and parity take floors, a lookup at a number that is no integer is 0, a comparison of numbers is
// exact, and an integer power below 0 is a fraction, no integer: refused.
TEST_F(DenoterTest, IntegerOperationsOfNumbers) {
  EXPECT_EQ(integer("(7 / 2) div 1"), Integer(3));
  EXPECT_EQ(integer("(0 - 7 / 2) div 1"), Integer(-4));
  EXPECT_EQ(integer("(7 / 2) div (1 / 2)"), Integer(7));
  EXPECT_EQ(integer("7 div (2 / 3)"), Integer(10)); // floor(21/2)
  EXPECT_EQ(integer("(7 / 2) div 0"), Integer(0));
  EXPECT_EQ(integer("sqrt(2) div 1"), Integer(1));
  EXPECT_EQ(integer("(0 - sqrt(2)) div 1"), Integer(-2));
  EXPECT_EQ(integer("@c div (1 / 10)"), Integer(3)); // 3/10 over 1/10, exactly 3
  EXPECT_EQ(integer("(7 / 2) xor 1"), Integer(2));   // 3 xor 1
  EXPECT_EQ(integer("(7 / 2) & 6"), Integer(2));
  EXPECT_EQ(integer("parity(7 / 2)"), Integer(0)); // parity(3)
  EXPECT_EQ(integer("(13 / 2) >> 1"), Integer(3));
  EXPECT_EQ(integer("@vel[$x / 2]", {{"x", {Integer(2)}}}), Integer(-1)); // vel[1]
  EXPECT_EQ(integer("@vel[$x / 2]", {{"x", {Integer(1)}}}), Integer(0));  // at 1/2: no value of the table's
  EXPECT_EQ(integer("@vel[sqrt(4)]"), Integer(0));                        // vel[2]
  EXPECT_EQ(rational("(1 / 3) mod 1"), *Rational::fraction(Integer(1), Integer(3)));
  EXPECT_EQ(rational("(0 - 1 / 3) mod 1"), *Rational::fraction(Integer(2), Integer(3)));
  EXPECT_EQ(rational("(7 / 2) mod 0"), *Rational::fraction(Integer(7), Integer(2))); // a mod 0 = a
  EXPECT_EQ(rational("[1 / 2 < 1 / 3]"), Rational(0));
  EXPECT_EQ(rational("[1 / 3 <= 1 / 3]"), Rational(1));
  EXPECT_EQ(rational("[sqrt(2) < 3 / 2]"), Rational(1));
  EXPECT_EQ(rational("[sqrt(2) > 3 / 2]"), Rational(0));
  EXPECT_EQ(rational("[1 / 2 == 2 / 4]"), Rational(1));
  EXPECT_EQ(rational("[sqrt(4) == 2]"), Rational(1));
  EXPECT_EQ(rational("[$x == $y / 2]", {{"x", {Integer(1)}}, {"y", {Integer(2)}}}), Rational(1));
  EXPECT_EQ(rational("[$x == $y / 2]", {{"x", {Integer(1)}}, {"y", {Integer(3)}}}), Rational(0));
  EXPECT_EQ(exprs.equals(scalar("phase(1 / 2, 2)"), exprs.imag()), Truth::yes); // exp(2πi / 4)
  EXPECT_EQ(rational("phase(1 / 2, 0)"), Rational(1));
  EXPECT_EQ(rational("2.0 ^ (0 - 1)"), *Rational::fraction(Integer(1), Integer(2)));
  EXPECT_EQ(exprs.equals(scalar("2 ^ (1 / 2)"), scalar("sqrt(2)")), Truth::yes);
  EXPECT_EQ(exprs.equals(scalar("4 ^ (1 / 2)"), exprs.number(Rational(2))), Truth::yes);
  EXPECT_EQ(rational("0 ^ (1 / 2)"), Rational(0)); // 0^t = 0 for t != 0
  EXPECT_EQ(rational("0 ^ (sqrt(2) * im)"), Rational(0));
  // a complex root's parts, each decided: sqrt(im) is
  // (1 + im) / sqrt(2), and sqrt(im * sqrt(2)) has the real part 2^(-1/4)
  EXPECT_EQ(integer("sqrt(sqrt(0 - 1)) div 1"), Integer(0));
  EXPECT_EQ(integer("(4 * sqrt(sqrt(0 - 1))) div 1"), Integer(2));     // 4 / sqrt(2) = 2.83
  EXPECT_EQ(integer("(4 * sqrt(0 - sqrt(0 - 1))) div 1"), Integer(2)); // sqrt(-im) = (1 - im) / sqrt(2)
  EXPECT_EQ(rational("[sqrt(sqrt(0 - 2)) < 1]"), Rational(1));
  EXPECT_EQ(rational("[sqrt(sqrt(0 - 2)) > 4 / 5]"), Rational(1));
  // a complex form of a real value read by its parts, and 1^t = 1, both decided
  EXPECT_EQ(rational("[(im * sqrt(6) / 2) ^ 2 < 0 - 2]"), Rational(0));              // -3/2
  EXPECT_EQ(integer("((im * sqrt(6) / 2) ^ (0 - 1)) ^ (0 - 2) div 1"), Integer(-2)); // -3/2
  EXPECT_EQ(rational("1 ^ (sqrt(2) * im)"), Rational(1));
  EXPECT_EQ(rational("[2 < 2 ^ (sqrt(2) * im)]"), Rational(0));      // its real part is cos(sqrt(2) log 2), below 1
  EXPECT_EQ(integer("(10 * 2 ^ (sqrt(2) * im)) div 1"), Integer(5)); // 10 cos(0.980), 5.57
  // a negative base's principal power, by its parts: (-8)^(1/3) = 1 + im sqrt(3), its real part decided
  EXPECT_EQ(rational("[(0 - 8) ^ (1 / 3) > 0]"), Rational(1));
  EXPECT_EQ(integer("(10 * (0 - 8) ^ (1 / 3)) div 1"), Integer(10));
  // |x| of a closed real x of a decided sign is x or -x: (sqrt(2) - 1) / |sqrt(2) - 1| is 1
  EXPECT_EQ(exprs.rational(exprs.quotient(scalar("sqrt(2) - 1"), exprs.abs(scalar("sqrt(2) - 1")))), Rational(1));
  EXPECT_EQ(
      exprs.equals(exprs.quotient(scalar("1 - sqrt(2)"), exprs.abs(scalar("1 - sqrt(2)"))), exprs.number(Rational(-1))),
      Truth::yes);
  EXPECT_EQ(rational("8 ^ (1 / 3) * 1.0"), Rational(2)); // a perfect root, exactly
  EXPECT_EQ(rational("(4 / 9) ^ (3 / 2)"), *Rational::fraction(Integer(8), Integer(27)));
  // |s^t| of a complex t is no |s|^t: |(-1)^(-i sqrt(2))| is e^(pi sqrt(2)) = 85.02, not 1
  const XId power = scalar("(0 - 1) ^ (0 - sqrt(2) * im)");
  EXPECT_EQ(exprs.floor_of(exprs.abs(power)), Integer(85));
  EXPECT_EQ(exprs.floor_of(exprs.abs(scalar("(0 - 2) ^ (1 / 2)"))), Integer(1)); // |i sqrt(2)| = 1.41
  for (const char *text : {"2 ^ (0 - 1)", "3 ^ ($x - 2)"}) {
    Denoter denoter(exprs, names); // an Index power's convention
    const std::expected<IndexValue, Error> value = denoter.index(read(text), {{"x", {Integer(0)}}});
    ASSERT_TRUE(value.has_value()) << text;
    EXPECT_EQ(*value, IndexValue{Integer(0)}) << text;
  }
}

TEST_F(DenoterTest, ScalarConventionsAndForms) {
  EXPECT_EQ(exprs.equals(scalar("phase($i * $j, 2 ^ n)", {{"i", {Integer(1)}}, {"j", {Integer(2)}}}), exprs.imag()),
            Truth::yes);
  EXPECT_EQ(rational("phase(5, 0)"), Rational(1));
  EXPECT_EQ(rational("1 / ($i - $j)", {{"i", {Integer(2)}}, {"j", {Integer(2)}}}), Rational(0)); // s / 0 = 0
  EXPECT_EQ(rational("log(0)"), Rational(0));
  EXPECT_EQ(rational("[$i == $j] * 3 + [$i < $j]", {{"i", {Integer(1)}}, {"j", {Integer(2)}}}), Rational(1));
  EXPECT_EQ(rational("[$a == $b]", {{"a", {Integer(1), Integer(2)}}, {"b", {Integer(1), Integer(2)}}}), Rational(1));
  EXPECT_EQ(rational("@w{$t} * @c", {{"t", {Integer(2)}}}), *Rational::fraction(Integer(3), Integer(10)));
  EXPECT_EQ(rational("if $i < 2 then 5 else 7", {{"i", {Integer(3)}}}), Rational(7));
  EXPECT_EQ(rational("conj(im) * im"), Rational(1));
  EXPECT_EQ(exprs.equals(scalar("sqrt(2 ^ n) * sqrt(2 ^ n)"), exprs.number(Rational(8))), Truth::yes);
  EXPECT_EQ(rational("sum $1 : Range 3. @w{$1}"), *Rational::fraction(Integer(3), Integer(2)));
  EXPECT_EQ(rational("(1/2) ^ (0 - 2)"), Rational(4));
  EXPECT_EQ(rational("0 ^ (0 - 2) * 1.0"), Rational(0)); // a negative power of 0 is 0
  // A quotient by a value that is 0 but not a rational by its form: the convention decided where it is asked.
  const XId q = scalar("1 / (sqrt(2) * sqrt(2) - 2)");
  EXPECT_EQ(exprs.is_zero(q), Truth::yes);
}

TEST_F(DenoterTest, NamesWithoutValuesAreMisuse) {
  Denoter denoter(exprs, names);
  EXPECT_EQ(denoter.scalar(read("@d"), {}).error().code, ErrorCode::misuse);
  EXPECT_EQ(denoter.index(read("$q"), {}).error().code, ErrorCode::misuse);
  EXPECT_EQ(denoter.index(read("m"), {}).error().code, ErrorCode::misuse);
}

// a mod m by a's residues (Denoter::residue): the same value as a's own mod m, and a
// power's residue by modular exponentiation, so 2^(2^100) mod 7 is a few steps where 2^(2^100) is past any number.
TEST_F(DenoterTest, AModuloIsItsResidues) {
  for (const auto &[a, m] :
       {std::pair("2 ^ 20 + 5", "7"), std::pair("(0 - 3) ^ 7", "5"), std::pair("3 * n - 2 ^ n", "0 - 4"),
        std::pair("(0 - 1) ^ (0 - 2) + 6", "4"), std::pair("(n + 1) * (n - 7)", "6"), std::pair("5 xor 3", "4"),
        std::pair("0 ^ 0", "1"), std::pair("(0 - 1) ^ (0 - 3) * 5", "3")}) {
    const std::string text = std::format("({}) mod ({})", a, m);
    EXPECT_EQ(integer(text), denotation::mod(integer(a), integer(m))) << text;
  }
  const std::uint64_t before = ctx.work_spent();
  EXPECT_EQ(integer("2 ^ (2 ^ 100) mod 7"), Integer(2)); // 2^100 mod 3 is 1, and 2^3 mod 7 is 1
  EXPECT_EQ(integer("(2 ^ (2 ^ 100) + 3 ^ (2 ^ 90)) * n mod 1000003"), Integer(82111));
  EXPECT_LT(ctx.work_spent() - before, 20'000U);
}

// A power past the bits budget is refused at once, uncharged (2^K div 3 is not charged steps
// linear in K before its refusal).
TEST(DenoterWork, APowerPastTheBitsIsRefusedUncharged) {
  for (const char *text : {"2 ^ 1073741824 div 3", "2 ^ 4294967296 xor 1", "(2 ^ 2147483648 + 1) div 5"}) {
    Formulas formulas;
    Context ctx;
    ExactExprs exprs{ctx, formulas};
    const Names names;
    Denoter denoter(exprs, names);
    const std::uint64_t before = ctx.work_spent();
    const std::expected<IndexValue, Error> v = denoter.index(value_or_fail(parse_formula(formulas, text)), {});
    ASSERT_FALSE(v.has_value()) << text;
    EXPECT_EQ(v.error().code, ErrorCode::budget_exceeded) << text;
    EXPECT_LT(ctx.work_spent() - before, 1'000U) << text;
  }
}

// A binder whose points are visited (a body its canonical form keeps open, a residue of the bound variable) is charged
// a point at a time; one closed by its canonical form is not visited at all (ANestOfSumsCostsItsDepthNotItsPoints).
TEST_F(DenoterTest, BindersAreChargedToTheMeter) {
  const std::uint64_t before = ctx.work_spent();
  EXPECT_EQ(integer("sum $1 : Range 100. $1 mod 7"), Integer(295)); // 14 cycles of 0..6, then 0 and 1
  EXPECT_GE(ctx.work_spent() - before, 100U);
}

// The numbers an evaluation builds are charged and held by their size (ExactExprs::make): Σ 0.5^(k²) over Range 2^40,
// whose points are visited (no closed form reads it), would build numbers of up to 2^80 bits, and is refused by a
// budget before its points are. A short one is the exact value, its work by its terms'. Σ 0.5^k over Range 2^40 is its
// geometric sum's closed form, 2 − 2·0.5^(2^40), its power kept open past the bits budget (ExactBinders.cpp).
TEST_F(DenoterTest, NumbersAreChargedByTheirSize) {
  EXPECT_EQ(rational("sum $1 : Range 8. 0.5 ^ $1"), *Rational::fraction(Integer(255), Integer(128)));
  {
    // a work budget of its own, so the refusal comes soon
    Context small(Domain{}, Budget{.compilation_steps = 100'000});
    ExactExprs within{small, formulas};
    const Names none;
    Denoter denoter(within, none);
    const std::expected<XId, Error> long_sum = denoter.scalar(read("sum $1 : Range (2 ^ 40). 0.5 ^ ($1 * $1)"), {});
    ASSERT_FALSE(long_sum.has_value());
    EXPECT_EQ(long_sum.error().code, ErrorCode::budget_exceeded) << long_sum.error().message;
    EXPECT_LT(within.size(), std::size_t{1} << 16U); // nodes made before the refusal: far below the range's 2^40
  }
  Context small(Domain{}, Budget{.compilation_steps = 100'000});
  ExactExprs within{small, formulas};
  const Names none;
  Denoter denoter(within, none);
  const XId geometric = value_or_fail(denoter.scalar(read("sum $1 : Range (2 ^ 40). 0.5 ^ $1"), {}));
  const XId half = within.number(*Rational::fraction(Integer(1), Integer(2)));
  const XId tail = within.pow(half, within.number(Rational(power2(40))));
  const XId want = within.sub(within.number(Rational(2)), within.mul(within.number(Rational(2)), tail));
  EXPECT_EQ(within.equals(geometric, want), Truth::yes) << within.text(geometric);
}

// A binder whose points are visited (a body its canonical form keeps open, a residue of the bound variable) is refused
// before the first is visited where its points pass the work left, as each would spend one (a sum over 2^100 points
// visits none before its refusal); within it, each is visited. A body its canonical form closes is never visited: a
// sum of 1 over 2^100 points is 2^100.
TEST(DenoterWork, ABinderPastTheWorkLeftIsRefusedAtOnce) {
  for (const char *text : {"sum $1 : Range (2 ^ 100). $1 mod 7", "sum $1 : Range 20000000. $1 mod 7",
                           "sum $1 : Range 3. sum $2 : Range (2 ^ 64). $2 mod 7"}) {
    Formulas formulas;
    Context ctx;
    ExactExprs exprs{ctx, formulas};
    const Names names;
    Denoter denoter(exprs, names);
    const std::uint64_t before = ctx.work_spent();
    const std::expected<IndexValue, Error> v = denoter.index(value_or_fail(parse_formula(formulas, text)), {});
    ASSERT_FALSE(v.has_value()) << text;
    EXPECT_EQ(v.error().code, ErrorCode::budget_exceeded) << text;
    EXPECT_LT(ctx.work_spent() - before, 1'000U) << text; // an inner binder's at the first point of the outer
  }
  Formulas formulas;
  Context ctx;
  ExactExprs exprs{ctx, formulas};
  const Names names;
  Denoter denoter(exprs, names);
  const std::expected<IndexValue, Error> v =
      denoter.index(value_or_fail(parse_formula(formulas, "sum $1 : Range 1000. sum $2 : Range 1000. $2 mod 7")), {});
  ASSERT_TRUE(v.has_value()) << v.error().message;
  EXPECT_EQ((*v)[0], Integer(2'997'000)); // 1000 times 142 cycles of 0..6 and 0..5
  const std::uint64_t before = ctx.work_spent();
  const std::expected<IndexValue, Error> closed =
      denoter.index(value_or_fail(parse_formula(formulas, "sum $1 : Range (2 ^ 100). 1")), {});
  ASSERT_TRUE(closed.has_value()) << closed.error().message;
  EXPECT_EQ(closed->front(), power2(100));
  EXPECT_LT(ctx.work_spent() - before, 1'000U);
}

// A power is charged before it is made: 3^1000000, 1.6 million bits, about 6,000 steps, is refused
// within 1,000, not made uncharged with only its keeping counted (about 400 steps); within the budget it is
// made.
TEST(DenoterWork, APowerIsChargedBeforeItIsMade) {
  for (const std::uint64_t work : {std::uint64_t{1'000}, Budget{}.compilation_steps}) {
    Formulas formulas;
    Context ctx(Domain(), Budget{.compilation_steps = work});
    ExactExprs exprs{ctx, formulas};
    const Names names;
    Denoter denoter(exprs, names);
    std::expected<IndexValue, Error> v = denoter.index(value_or_fail(parse_formula(formulas, "3 ^ 1000000")), {});
    if (work == Budget{}.compilation_steps) {
      ASSERT_TRUE(v.has_value());
      ASSERT_EQ(v->size(), 1U);
      EXPECT_EQ((*v)[0].bits(), 1'584'963U);
      continue;
    }
    ASSERT_FALSE(v.has_value());
    EXPECT_EQ(v.error().code, ErrorCode::budget_exceeded);
  }
}

// Exact folds, each an identity of the values, without which an angle or a floor stays undecided and no circuit is
// written: x / max(…, x, …) <= 1 though another item equals x in another form;
// (c·b) / b = c; log q = −log(1/q) for 0 < q < 1; log(e^y) = y for a real y; e^a·e^b = e^(a + b); |√z| = √|z|;
// |e^z| = e^(Re z).
TEST_F(DenoterTest, TheExactFoldsOfTheNumbersFuzzer) {
  const auto q = [](std::int64_t a, std::int64_t b) { return *Rational::fraction(Integer(a), Integer(b)); };
  const XId one = exprs.number(Rational(1));
  // |−3 − ω| and |−3 + ω³| for ω = e^(iπ/4): conjugates, one value; each over their max is at most 1
  const XId first = exprs.abs(exprs.add(exprs.number(Rational(-3)), exprs.neg(exprs.root(q(1, 8)))));
  const XId second = exprs.abs(exprs.add(exprs.number(Rational(-3)), exprs.root(q(3, 8))));
  const XId top = exprs.max(first, second);
  EXPECT_EQ(exprs.less(one, exprs.quotient(first, top)), Truth::no);
  EXPECT_EQ(exprs.less(one, exprs.quotient(second, top)), Truth::no);
  EXPECT_EQ(exprs.is_real(exprs.acos(exprs.quotient(first, top))), Truth::yes);
  // (−2 + log 3) / (2 − log 3) is −1; over 3 − log 3 it is no number
  const XId log3 = exprs.log(exprs.number(Rational(3)));
  const XId below = exprs.add(exprs.number(Rational(-2)), log3);
  EXPECT_EQ(exprs.rational(exprs.quotient(below, exprs.sub(exprs.number(Rational(2)), log3))), Rational(-1));
  EXPECT_EQ(exprs.rational(exprs.quotient(below, exprs.sub(exprs.number(Rational(3)), log3))), std::nullopt);
  EXPECT_EQ(exprs.rational(exprs.quotient(exprs.mul(exprs.number(Rational(3)), below), below)), Rational(3));
  // log(1/2) is −log 2, so max(log 2, −log(1/2)) is log 2
  const XId log2 = exprs.log(exprs.number(Rational(2)));
  EXPECT_EQ(exprs.log(exprs.number(q(1, 2))), exprs.neg(log2));
  EXPECT_EQ(exprs.max(log2, exprs.neg(exprs.log(exprs.number(q(1, 2))))), log2);
  // log(e^3) = 3, its floor 3; log(e^(3πi)) is no 3πi (the principal branch: πi)
  EXPECT_EQ(integer("log(exp(3)) div 1"), Integer(3));
  EXPECT_EQ(integer("(exp(1) * exp(-1)) div 1"), Integer(1));
  EXPECT_NE(exprs.log(exprs.exp(exprs.mul(std::vector<XId>{exprs.number(Rational(3)), exprs.pi(), exprs.imag()}))),
            exprs.mul(std::vector<XId>{exprs.number(Rational(3)), exprs.pi(), exprs.imag()}));
  // |√(e^(2πi/3) + 1)| = √|e^(2πi/3) + 1| = 1, and |e^(iπ√2)| = 1
  const XId z = exprs.add(exprs.root(q(1, 3)), one);
  EXPECT_EQ(exprs.abs(exprs.sqrt(z)), exprs.sqrt(exprs.abs(z)));
  EXPECT_EQ(exprs.equals(exprs.abs(exprs.sqrt(z)), one), Truth::yes);
  const XId turn = exprs.mul(std::vector<XId>{exprs.imag(), exprs.pi(), exprs.sqrt(exprs.number(Rational(2)))});
  EXPECT_EQ(exprs.equals(exprs.abs(exprs.exp(turn)), one), Truth::yes);
}

// 0^t is 0 only where t is decided nonzero (0^(log 4 − 2 log 2) − 0.5 is 1 − 0.5: its exponent is exactly 0, and
// a rational's log is its primes', so it is 0 by its form);
// (b^t)^k = b^(t·k) for an integer k; |b^z| = |b|^Re z · e^(−Im z · arg b) of a real b ≠ 0; the logs of rationals.
TEST_F(DenoterTest, TheExactFoldsOfTheCommitsReview) {
  const auto q = [](std::int64_t a, std::int64_t b) { return *Rational::fraction(Integer(a), Integer(b)); };
  const XId one = exprs.number(Rational(1));
  const XId zero = exprs.number(Rational(0));
  // a sum of rational multiples of rationals' logs is decided by their powers' product: log 4 − 2 log 2 = 0, log 6 −
  // log 2 − log 3 = 0, log(1/8) = −3 log 2, (1/2) log 9 = log 3, and log 2 + log 3 ≠ log 5 (each without a factoring)
  const XId log2 = exprs.log(exprs.number(Rational(2)));
  const XId log3 = exprs.log(exprs.number(Rational(3)));
  EXPECT_EQ(exprs.is_zero(exprs.sub(exprs.log(exprs.number(Rational(4))), exprs.mul(exprs.number(Rational(2)), log2))),
            Truth::yes);
  EXPECT_EQ(exprs.is_zero(exprs.sub(exprs.log(exprs.number(Rational(6))), exprs.add(log2, log3))), Truth::yes);
  EXPECT_EQ(exprs.equals(exprs.log(exprs.number(q(1, 8))), exprs.mul(exprs.number(Rational(-3)), log2)), Truth::yes);
  EXPECT_EQ(exprs.equals(exprs.mul(exprs.number(q(1, 2)), exprs.log(exprs.number(Rational(9)))), log3), Truth::yes);
  EXPECT_EQ(exprs.equals(exprs.add(log2, log3), exprs.log(exprs.number(Rational(5)))), Truth::no);
  // e^(c·log q) = q^c: e^(−log 12) is 1/12, e^((1/2) log 4) is 2
  EXPECT_EQ(exprs.rational(exprs.exp(exprs.neg(exprs.log(exprs.number(Rational(12)))))), q(1, 12));
  EXPECT_EQ(exprs.rational(exprs.exp(exprs.mul(exprs.number(q(1, 2)), exprs.log(exprs.number(Rational(4)))))),
            Rational(2));
  // 0^t: 1 at t = 0 by its form or a decision, 0 at a t decided nonzero, undecided (no ball claims 0) where t is not
  // decided
  EXPECT_EQ(rational("0 ^ (log(4) - 2 * log(2)) - 1 / 2"), q(1, 2));
  EXPECT_EQ(rational("0 ^ log(2)"), Rational(0));
  const XId t = exprs.sub(exprs.log(exprs.mul(exprs.number(Rational(2)), exprs.pi())),
                          exprs.add(log2, exprs.log(exprs.pi()))); // 0, by no form
  EXPECT_EQ(exprs.is_zero(exprs.pow(zero, t)), Truth::unknown);
  EXPECT_EQ(exprs.less(exprs.pow(zero, t), exprs.number(q(1, 2))), Truth::unknown);
  // ((−2)^(1/3))^3 = −2, ((−2)^(3/4))^4 = −8, ((−2)^(1/3))^(−3) = −1/2
  const XId minus2 = exprs.number(Rational(-2));
  EXPECT_EQ(exprs.rational(exprs.pow(exprs.pow(minus2, exprs.number(q(1, 3))), exprs.number(Rational(3)))),
            Rational(-2));
  EXPECT_EQ(exprs.rational(exprs.pow(exprs.pow(minus2, exprs.number(q(3, 4))), exprs.number(Rational(4)))),
            Rational(-8));
  EXPECT_EQ(exprs.rational(exprs.pow(exprs.pow(minus2, exprs.number(q(1, 3))), exprs.number(Rational(-3)))), q(-1, 2));
  // |2^(3i)| = 1, |(1/2)^(i·√2)| = 1, |(−1/2)^(2 + i)| = (1/4)·e^(−π)
  const XId i3 = exprs.mul(exprs.number(Rational(3)), exprs.imag());
  EXPECT_EQ(exprs.equals(exprs.abs(exprs.pow(exprs.number(Rational(2)), i3)), one), Truth::yes);
  const XId irrational = exprs.mul(exprs.imag(), exprs.sqrt(exprs.number(Rational(2))));
  EXPECT_EQ(exprs.equals(exprs.abs(exprs.pow(exprs.number(q(1, 2)), irrational)), one), Truth::yes);
  const XId z = exprs.add(exprs.number(Rational(2)), exprs.imag());
  EXPECT_EQ(exprs.equals(exprs.abs(exprs.pow(exprs.number(q(-1, 2)), z)),
                         exprs.mul(exprs.number(q(1, 4)), exprs.exp(exprs.neg(exprs.pi())))),
            Truth::yes);
}

// A number's mod reads each operand once: a nesting of k mods costs about k evaluations, not 2^k.
// An index whose value is longer than a power is written out to is read as a value where the Denoter keeps powers
// open: a comparison against a residue modulo 2^n, a quotient by 2^n, an order against 2^n and a tuple holding one.
// Each agrees with the Denoter that writes digits at n = 2,000 (where both read it), and at n = 2^20 and n = 2^40,
// where the digits would have 2^20 and 2^40 bits, has the value it has at 2,000 and costs the same work at both.
TEST_F(DenoterTest, ALongIndexIsReadAsAValueNotByItsDigits) {
  const std::vector<std::string> brackets{"[$i == ($j + 2 ^ n - 1) mod 2 ^ n]",
                                          "[$i == ($j + 1) mod 2 ^ n]",
                                          "[($j + 2 ^ n) div 2 ^ n == 1]",
                                          "[$i < 2 ^ n - $j]",
                                          "[3 * 2 ^ n + $i > 2 ^ (n + 1)]",
                                          "[$i == 2 ^ n - 1 - $j]",
                                          "[($i, $j) == (($j + 2 ^ n - 1) mod 2 ^ n, $j)]",
                                          "[($j - 1) mod 2 ^ n == 2 ^ n - 1]",
                                          "[$i + ($j * 2 ^ n) div 2 ^ (n - 1) == 2 * $j + $i]"};
  const std::vector<std::pair<std::int64_t, std::int64_t>> points{{0, 0}, {0, 1}, {4, 5}, {5, 4}, {7, 0}};
  const auto read = [&](const std::string &text, std::int64_t n, std::pair<std::int64_t, std::int64_t> at,
                        Powers powers, std::uint64_t *steps = nullptr) {
    names.params.insert_or_assign("n", Integer(n));
    Denoter denoter(exprs, names, powers);
    const std::uint64_t before = ctx.work_spent();
    const std::expected<XId, Error> value =
        denoter.scalar(this->read(text), {{"i", {Integer(at.first)}}, {"j", {Integer(at.second)}}});
    if (steps != nullptr) {
      *steps = ctx.work_spent() - before;
    }
    EXPECT_TRUE(value.has_value()) << text << " at n = " << n << ": "
                                   << (value.has_value() ? "" : value.error().message);
    return value.has_value() ? exprs.rational(*value) : std::nullopt;
  };
  for (const std::string &text : brackets) {
    for (const auto &at : points) {
      const std::string where = std::format("{} at i = {}, j = {}", text, at.first, at.second);
      const std::optional<Rational> written = read(text, 2000, at, Powers::numbers);
      ASSERT_TRUE(written.has_value()) << where;
      EXPECT_EQ(read(text, 2000, at, Powers::open), written) << where;
      std::uint64_t first = 0; // a first read at each n interns its nodes; the second is the read's own work
      std::uint64_t second = 0;
      read(text, kTwoTo20, at, Powers::open);
      EXPECT_EQ(read(text, kTwoTo20, at, Powers::open, &first), written) << where;
      read(text, kTwoTo40, at, Powers::open);
      EXPECT_EQ(read(text, kTwoTo40, at, Powers::open, &second), written) << where;
      // the same work at both, a decision kept from an earlier read apart: never the bits of 2^n
      EXPECT_LE(second, 2 * first + 4) << where << ": the steps at n = 2^40 against n = 2^20";
      EXPECT_LE(first, 2 * second + 4) << where << ": the steps at n = 2^20 against n = 2^40";
    }
  }
  names.params.insert_or_assign("n", Integer(3));
}

// A power is kept open exactly where ExactExprs::pow_open keeps it, whatever its base: 10^320 has 1,064 bits though
// 2^(3·320) < 10^320 bounds it from below by 961, and 10^300 has 997 and is written.
TEST_F(DenoterTest, APowerIsKeptOpenWherePowOpenKeepsIt) {
  Denoter open(exprs, names, Powers::open);
  for (const auto &[text, base, exponent] : {std::tuple{"10 ^ 320", 10, 320}, std::tuple{"10 ^ 300", 10, 300},
                                             std::tuple{"3 ^ 700", 3, 700}, std::tuple{"7 ^ 365", 7, 365}}) {
    const XId wanted = exprs.pow_open(exprs.number(Rational(base)), exprs.number(Rational(exponent)));
    EXPECT_EQ(value_or_fail(open.scalar(read(text), {})), wanted) << text;
    const std::string under = std::format("sqrt(2) / {}", text);
    EXPECT_EQ(value_or_fail(open.scalar(read(under), {})),
              exprs.quotient(exprs.sqrt(exprs.number(Rational(2))), wanted))
        << under;
  }
}

// A reader of bits (a bit operation, a shift down) asks for digits: under it a long shift or power is made as the
// number it is, where the Denoter keeps powers open too. The values the Denoter that writes digits has, at an n whose
// power is longer than an open power is written out to.
TEST_F(DenoterTest, AReaderOfBitsGetsDigitsWhereTheDenoterKeepsPowersOpen) {
  names.params.insert_or_assign("n", Integer(2000));
  const Denoter::Variables at{{"i", {Integer(6)}}, {"j", {Integer(5)}}};
  for (const std::string text :
       {"[($j xor 1 << n) > 2 ^ n]", "[($j xor 1 << n) == 2 ^ n + $j]", "[(2 ^ n + $j & 7) == $j]",
        "[2 ^ n >> n - 3 == 8]", "[($i xor 1 << n xor 1 << n - 1) - 3 * 2 ^ (n - 1) == $i]",
        "[(1 << n >> n - 1 xor $j) == 7]"}) {
    Denoter digits(exprs, names);
    Denoter open(exprs, names, Powers::open);
    const std::expected<XId, Error> written = digits.scalar(read(text), at);
    const std::expected<XId, Error> kept = open.scalar(read(text), at);
    ASSERT_TRUE(written.has_value()) << text << ": " << written.error().message;
    ASSERT_TRUE(kept.has_value()) << text << ": " << kept.error().message;
    EXPECT_EQ(exprs.rational(*kept), exprs.rational(*written)) << text;
    EXPECT_EQ(exprs.rational(*kept), Rational(1)) << text;
  }
  names.params.insert_or_assign("n", Integer(3));
}

// A comparison the forms do not decide is the digits' (as numbers are compared), and a component proved different
// settles a tuple whatever another leaves open. A = 2^n + 3^n + k + 1 to the twelfth against its multinomial
// expansion E, at n = 100,001, where each has some 1.9 million bits and no enclosure separates A^12 from E + 1.
TEST_F(DenoterTest, AComparisonTheFormsLeaveOpenIsDecidedByTheDigits) {
  names.params.insert_or_assign("n", Integer(100001));
  const std::string a = "(2 ^ n + 3 ^ n + $k + 1)";
  constexpr int kPower = 12;
  std::string expansion;
  std::vector<std::int64_t> factorial{1};
  for (int k = 1; k <= kPower; ++k) {
    factorial.push_back(factorial.back() * k);
  }
  const auto of = [&](int k) { return factorial[static_cast<std::size_t>(k)]; };
  for (int i = 0; i <= kPower; ++i) {
    for (int j = 0; i + j <= kPower; ++j) {
      const int l = kPower - i - j;
      const std::int64_t coefficient = of(kPower) / (of(i) * of(j) * of(l));
      expansion += std::format("{}{} * 2 ^ (n * {}) * 3 ^ (n * {}) * ($k + 1) ^ {}", expansion.empty() ? "" : " + ",
                               coefficient, i, j, l);
    }
  }
  // each on expressions of its own: one comparison's work is most of a compilation's allowance
  const std::vector<std::pair<std::string, int>> brackets{
      {std::format("[{} ^ 12 < {} + 1]", a, expansion), 1},
      {std::format("[({} ^ 12, 0) == ({}, 1)]", a, expansion), 0},
      {std::format("[({} ^ 12, 1) == ({}, 1)]", a, expansion), 1},
  };
  for (const auto &[text, holds] : brackets) {
    Formulas own;
    Context context;
    ExactExprs expressions(context, own);
    Denoter denoter(expressions, names, Powers::open);
    const std::expected<XId, Error> value =
        denoter.scalar(value_or_fail(parse_formula(own, text)), {{"k", {Integer(5)}}});
    ASSERT_TRUE(value.has_value()) << text.substr(0, 60) << ": " << value.error().message;
    EXPECT_EQ(expressions.rational(*value), Rational(holds)) << text.substr(0, 60);
  }
  names.params.insert_or_assign("n", Integer(3));
}

// A scalar's value under a bit operation is read as a value: ((2^n + 1/2) div (2^m + 1/2)) & 1 is 1 at n = m past
// the bits a number may have, its quotient's floor decided from the forms (no digit of 2^n is asked for).
TEST_F(DenoterTest, AScalarUnderABitOperationIsReadAsAValue) {
  names.params.insert_or_assign("n", Integer(16777217));
  names.params.insert_or_assign("m", Integer(16777217));
  for (const Powers powers : {Powers::numbers, Powers::open}) {
    Denoter denoter(exprs, names, powers);
    const std::expected<XId, Error> value = denoter.scalar(read("1 + (((2 ^ n + 1 / 2) div (2 ^ m + 1 / 2)) & 1)"), {});
    ASSERT_TRUE(value.has_value()) << value.error().message;
    EXPECT_EQ(exprs.rational(*value), Rational(2));
  }
  names.params.insert_or_assign("n", Integer(3));
  names.params.erase("m");
}

// An operand is read once: a nest of remainders, of quotients, or of squares under a bit operation costs its depth,
// not 2^depth (each operand was read as a value and then again for its digits). And a flat sum of distinct open terms
// is added once, not a prefix at a time.
TEST_F(DenoterTest, ANestOfIndexOperationsCostsItsDepthAndAFlatSumItsTerms) {
  const auto steps = [&](const std::string &text, Powers powers) {
    Formulas own;
    Context context;
    ExactExprs expressions(context, own);
    Names at;
    at.params.emplace("n", Integer(2000));
    Denoter denoter(expressions, at, powers);
    const std::uint64_t before = context.work_spent();
    EXPECT_TRUE(denoter.scalar(value_or_fail(parse_formula(own, text)), {{"i", {Integer(1)}}}).has_value()) << text;
    return context.work_spent() - before;
  };
  const auto nest = [](const std::string &seed, const std::string &before, const std::string &after, int depth) {
    std::string text;
    for (int k = 0; k < depth; ++k) {
      text += before;
    }
    text += seed;
    for (int k = 0; k < depth; ++k) {
      text += after;
    }
    return "[" + text + " >= 0]";
  };
  for (const Powers powers : {Powers::numbers, Powers::open}) {
    for (const auto &[seed, before, after] :
         {std::tuple{"($i + 2) ^ 3", "19 mod (", " + 2)"},      // the modulus read twice
          std::tuple{"($i + 2) ^ 3", "(", " + 3) mod 1000003"}, // the dividend's residue
          std::tuple{"3 ^ 40 + $i", "((", ") ^ 2 & 1)"},        // a power's base under a bit operation
          std::tuple{"3 ^ 40 + $i", "((", " + 3) div 2)"}}) {   // a quotient's operands
      const std::uint64_t shallow = steps(nest(seed, before, after, 8), powers);
      const std::uint64_t deep = steps(nest(seed, before, after, 16), powers);
      EXPECT_LE(deep, 3 * shallow + 64) << before << "…" << after << ": depth 16 against depth 8";
    }
  }
  const auto sumOfOpenTerms = [](int terms) { // p^(n + t) for the odd numbers p = 3, 5, 7, …: no two terms merge
    std::string text;
    for (int t = 0; t < terms; ++t) {
      text += std::format("{}{} ^ (n + {})", t == 0 ? "" : " + ", 2 * t + 3, t);
    }
    return "[" + text + " > 0]";
  };
  const std::uint64_t few = steps(sumOfOpenTerms(128), Powers::open);
  const std::uint64_t many = steps(sumOfOpenTerms(256), Powers::open);
  EXPECT_LE(2 * many, 5 * few) << "256 open terms against 128: twice the steps, where a prefix at a time takes three";
}

// A binder whose extent is kept open but is a short value is its few points: 1 + (9^n − 3^m)^2 at m = 2n is 1.
TEST_F(DenoterTest, ABinderOverAnOpenExtentOfAShortValueVisitsItsPoints) {
  names.params.insert_or_assign("n", Integer(2000));
  names.params.insert_or_assign("m", Integer(4000));
  Denoter denoter(exprs, names, Powers::open);
  const Denoter::Variables at{{"i", {Integer(2)}}};
  EXPECT_EQ(exprs.rational(
                value_or_fail(denoter.scalar(read("prod $k : Range (1 + (9 ^ n - 3 ^ m) ^ 2). ($k + $i + 1)"), at))),
            Rational(3));
  EXPECT_EQ(
      exprs.rational(value_or_fail(denoter.scalar(read("sum $k : Range (1 + (9 ^ n - 3 ^ m) ^ 2). [$k == 0]"), at))),
      Rational(1));
  names.params.insert_or_assign("n", Integer(3));
  names.params.erase("m");
}

// A binder whose extent is longer than a power is written out to is refused before the extent is written, as one past
// the work left is: the same steps at n = 2^20 and n = 2^40.
TEST_F(DenoterTest, ABinderOverALongExtentIsRefusedBeforeItsExtentIsWritten) {
  const auto steps = [&](std::int64_t n) {
    Formulas own;
    Context context;
    ExactExprs expressions(context, own);
    Names at;
    at.params.emplace("n", Integer(n));
    Denoter denoter(expressions, at, Powers::open);
    const std::uint64_t before = context.work_spent();
    const std::expected<XId, Error> value =
        denoter.scalar(value_or_fail(parse_formula(own, "sum $k : Range (2 ^ n). [$k mod 3 == 1]")), {});
    EXPECT_FALSE(value.has_value());
    if (!value.has_value()) { // the binder's own refusal, of its points
      EXPECT_EQ(value.error().code, ErrorCode::budget_exceeded) << value.error().message;
      EXPECT_NE(value.error().message.find("binder"), std::string::npos) << value.error().message;
    }
    return context.work_spent() - before;
  };
  EXPECT_EQ(steps(kTwoTo20), steps(kTwoTo40));
}

TEST_F(DenoterTest, ANestingOfModsCostsItsDepth) {
  const auto cost = [&](int depth) { // the work of (…((1/3) mod (1/2))…) mod (1/2), depth mods, whose value is 1/3
    std::string text(static_cast<std::size_t>(depth), '(');
    text += "1 / 3";
    for (int k = 0; k < depth; ++k) {
      text += ") mod (1 / 2)";
    }
    const std::uint64_t before = ctx.work_spent();
    EXPECT_EQ(rational(text), *Rational::fraction(Integer(1), Integer(3)));
    return ctx.work_spent() - before;
  };
  const std::uint64_t eight = cost(8);
  EXPECT_GT(eight, 0U);
  EXPECT_LE(cost(16), 3 * eight); // about twice: linear in the depth, not 2^8 times
}

// A sum over a box is its closed form where its canonical form at the point is a number, its points never visited:
// k nested sums over Range 2 of a₀ + … + a_{k−1} (k·2^(k−1)), as an index and as a scalar, at a point of free
// variables too (Σ (a + i) over Range 2 is 2i + 1). A body its canonical form keeps open (a residue of the bound
// variable) is still summed point by point, to the same value. The work is the canonical form's, polynomial in k where
// the points are 2^k: each of the k sums rescales the k terms its body holds (k^2; linear would take the nest as one
// sum over its box, an open item), so it is held to at most quadratic; tests/test_nest_of_sums_work.py keeps the
// compile's linear work as a strict expected failure.
TEST_F(DenoterTest, ANestOfSumsCostsItsDepthNotItsPoints) {
  const auto nest = [](int depth, std::string_view extra) {
    std::string text;
    std::string body;
    for (int k = 1; k <= depth; ++k) {
      text += std::format("sum ${} : Range 2. ", k);
      body += std::format("{}${}", k == 1 ? "" : " + ", k);
    }
    return text + body + std::string(extra);
  };
  const auto cost = [&](int depth, bool asScalar) {
    const std::uint64_t before = ctx.work_spent();
    Integer want(depth); // depth·2^(depth − 1)
    for (int k = 1; k < depth; ++k) {
      want = want * Integer(2);
    }
    if (asScalar) {
      EXPECT_EQ(rational("(" + nest(depth, "") + ") + 1 / 2"),
                Rational(want) + *Rational::fraction(Integer(1), Integer(2)))
          << depth;
    } else {
      EXPECT_EQ(integer(nest(depth, "")), want) << depth;
    }
    return ctx.work_spent() - before;
  };
  for (const bool asScalar : {false, true}) {
    std::vector<std::pair<int, std::uint64_t>> ladder;
    for (const int depth : {8, 16, 24, 32, 40, 48}) {
      ladder.emplace_back(depth, cost(depth, asScalar));
    }
    // depth 48 against 24: at most quadratic (4 times), with slack for the numbers' bits; 2^24 times by its points
    EXPECT_LE(ladder.back().second, 5 * ladder[2].second) << asScalar;
  }
  EXPECT_EQ(integer("sum $1 : Range 2. $1 + $i", {{"i", {Integer(5)}}}), Integer(11));
  EXPECT_EQ(integer("sum $1 : Range 3. $1 mod $i", {{"i", {Integer(2)}}}), Integer(1)); // its points visited
  EXPECT_EQ(integer("sum $1 : Range n. sum $2 : Range n. $1 * $2"), Integer(9));        // n = 3
}

} // namespace
} // namespace marble::math
