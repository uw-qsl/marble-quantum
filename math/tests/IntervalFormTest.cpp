// The written forms of an interval's ends (Interval.h): each form, canonicalized, is its end's
// polynomial; a power of a sum stays a power in the width; and the neighbours: a product of powers, a power of a
// product, a power with an unaffordable expansion, and an end a minimum or maximum chose.

#include "marble/math/TraversalFrame.h"

#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "FormulaFixture.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

class IntervalForms : public testing::FormulaFixture {
protected:
  // The interval of `source`, which the test knows is known.
  Interval known(std::string_view source) {
    const std::optional<Interval> r = value_or_fail(interval(ctx, formulas, read(source), scope));
    EXPECT_TRUE(r.has_value()) << source;
    return r.value_or(Interval{});
  }

  PolyId canonical_form(PolyId endpoint) {
    const ExprId exact = value_or_fail(formula_of(ctx, formulas, endpoint));
    return value_or_fail(canonical(ctx, formulas, exact, scope));
  }

  // The forms of `source`'s interval agree with its polynomials: every end's kept form, as interval() made it (not
  // end_formula's choice, which writes the polynomial where no power of a sum is in the form), canonicalizes to the
  // end.
  void expect_forms_agree(std::string_view source) {
    const std::optional<Interval> r = value_or_fail(interval(ctx, formulas, read(source), scope));
    if (!r.has_value()) {
      return;
    }
    for (const Bound end : {Bound::lo, Bound::hi}) {
      const std::optional<ExprId> kept = end == Bound::lo ? r->lo_form : r->hi_form;
      if (!kept.has_value()) {
        continue;
      }
      const ExprId form = *kept;
      const PolyId again = value_or_fail(canonical(ctx, formulas, form, scope));
      const PolyId value = end == Bound::lo ? r->lo : r->hi;
      EXPECT_EQ(again, canonical_form(value)) << source << (end == Bound::lo ? ": lo " : ": hi ") << print(form);
    }
  }
};

TEST_F(IntervalForms, EveryFormIsItsPolynomial) {
  for (const char *source : {"$x",
                             "$x + 1",
                             "$x - $y",
                             "-$t",
                             "2 * $x",
                             "($t - 1) * ($t - 2)",
                             "($t - 1) ^ 2",
                             "($t - 3) ^ 2",
                             "($t - 1) ^ 3",
                             "($t - 1) * ($t - 1) * ($t - 2)",
                             "2 ^ $t",
                             "d ^ $t",
                             "(n - 1) ^ 20 * $x",
                             "((n + 1) * (N + 2)) ^ 6",
                             "(n + 1) ^ 5 * (N + 2) ^ 3",
                             "sum $k : Range n. ($k + 1)",
                             "@vel[$t] + 2",
                             "($x - $y) * ($x + 1)",
                             "($x - $y) ^ 4",
                             "$x mod 4",
                             "$x div 2",
                             "$t >> 1"}) {
    expect_forms_agree(source);
  }
}

// Random sums, differences, products and small powers of the leaves, the least depth that mixes the rules.
std::string random_formula(std::mt19937 &gen, int depth) {
  using Walk = TraversalFrame<int, std::string>;
  return Walk::run(depth, [&](int remaining) -> Walk {
    const std::vector<std::string> leaves = {"$x", "$y", "$t", "n", "N", "d", "2", "3", "1"};
    const auto pick = [&](std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(gen); };
    if (remaining == 0) {
      co_return leaves[pick(leaves.size())];
    }
    const std::string a = (co_await (remaining - 1));
    const std::string b = (co_await (remaining - 1));
    switch (pick(5)) {
    case 0:
      co_return "(" + a + " + " + b + ")";
    case 1:
      co_return "(" + a + " - " + b + ")";
    case 2:
      co_return "(" + a + " * " + b + ")";
    case 3:
      co_return "(" + a + ") ^ " + std::to_string(2 + pick(3));
    default:
      co_return "(" + a + " + 1) * (" + b + " - 1)";
    }
  });
}

TEST_F(IntervalForms, EveryFormOfARandomIntervalIsItsPolynomial) {
  std::mt19937 gen(48); // NOLINT(bugprone-random-generator-seed): a fixed seed, the same intervals each run
  int known = 0;
  for (int i = 0; i < 300; ++i) {
    const std::string source = random_formula(gen, 1 + i % 3);
    const std::optional<Interval> r = value_or_fail(interval(ctx, formulas, read(source), scope));
    known += r.has_value() ? 1 : 0;
    expect_forms_agree(source);
  }
  EXPECT_GT(known, 100); // the generator reaches intervals, not only unknowns
}

TEST_F(IntervalForms, APowerOfASumStaysAPower) {
  const Interval r = known("(n - 1) ^ 200 * $x");
  const ExprId width = value_or_fail(width_formula(ctx, formulas, r));
  EXPECT_EQ(print(width), "(n - 1) ^ 200 * (N - 1) + 1");
  EXPECT_FALSE(text_size(formulas, width).tree.exceeds(29));
  const ExprId symbolic = value_or_fail(formula_of(ctx, formulas, r.hi));
  EXPECT_FALSE(text_size(formulas, symbolic).tree.exceeds(29));
  const PolyId base = testing::read(ctx, "n - 1", Sort::index);
  const PolyId repetitions = value_or_fail(ctx.pow(base, 200));
  const PolyId expanded = value_or_fail(ctx.mul(repetitions, testing::read(ctx, "N - 1", Sort::index)));
  const ExprId polynomial = value_or_fail(formula_of(ctx, formulas, expanded));
  EXPECT_TRUE(text_size(formulas, polynomial).tree.exceeds(400));
  const PolyId exact = value_or_fail(ctx.add(r.hi, ctx.constant(Rational(1), Sort::index)));
  EXPECT_EQ(value_or_fail(canonical(ctx, formulas, width, scope)), canonical_form(exact));
}

// A constant low end folds into the width's one literal (a form (n − 1)^3·(N − 1) + 1 − 1 + 1 is never
// written for a range from 1), and the width is a size of the language.
TEST_F(IntervalForms, AConstantLowEndIsOneLiteralOfTheWidth) {
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"(n - 1) ^ 3 * $x + 1", "(n - 1) ^ 3 * (N - 1) + 1"}, // from 1: hi itself
           {"(n - 1) ^ 3 * $x + 3", "(n - 1) ^ 3 * (N - 1) + 3 - 2"},
           {"(n - 1) ^ 3 * $x - 2", "(n - 1) ^ 3 * (N - 1) - 2 + 3"},
           {"(n - 1) ^ 200 * $x", "(n - 1) ^ 200 * (N - 1) + 1"}, // from 0
       }) {
    const Interval r = known(in);
    const ExprId width = value_or_fail(width_formula(ctx, formulas, r));
    EXPECT_EQ(print(width), out) << in;
    EXPECT_TRUE(is_size(formulas, width)) << in;
    const PolyId delta = value_or_fail(ctx.sub(r.hi, r.lo));
    const PolyId exact = value_or_fail(ctx.add(delta, ctx.constant(Rational(1), Sort::index)));
    EXPECT_EQ(value_or_fail(canonical(ctx, formulas, width, scope)), canonical_form(exact)) << in;
  }
}

TEST_F(IntervalForms, ProductsOfPowersAndPowersOfProductsStayWritten) {
  const Interval product = known("(n + 1) ^ 5 * (N + 2) ^ 3");
  EXPECT_EQ(print(value_or_fail(end_formula(ctx, formulas, product, Bound::hi))), "(n + 1) ^ 5 * (N + 2) ^ 3");
  const Interval outer = known("((n + 1) * (N + 2)) ^ 6");
  EXPECT_EQ(print(value_or_fail(end_formula(ctx, formulas, outer, Bound::hi))), "((n + 1) * (N + 2)) ^ 6");
}

TEST_F(IntervalForms, AMinimumOrMaximumEndKeepsTheFormOfTheEndItPicked) {
  // ($x - $y) * ($x + 1): the corners are mixed in sign, so the ends are a minimum and a maximum of four products.
  const Interval r = known("($x - $y) * ($x + 1)");
  ASSERT_TRUE(r.lo_form.has_value() && r.hi_form.has_value());
  expect_forms_agree("($x - $y) * ($x + 1)");
  EXPECT_NE(print(*r.lo_form), print(*r.hi_form));
}

TEST_F(IntervalForms, AnEndWithoutAFormIsItsPolynomialsFormula) {
  const Interval r = known("$x"); // a variable: no form kept
  EXPECT_FALSE(r.hi_form.has_value());
  EXPECT_EQ(print(value_or_fail(width_formula(ctx, formulas, r))), "N"); // as formula_of(hi - lo + 1)
  EXPECT_EQ(print(value_or_fail(end_formula(ctx, formulas, r, Bound::hi))), "N - 1");
}

TEST_F(IntervalForms, AnIntervalCanKeepAPowerWhoseExplicitExpansionWouldBeRefused) {
  const Domain domain = testing::domain_of("n >= 1");
  const Budget budget{.value_size = 20};
  Context small(domain, budget);
  Formulas own;
  const ExprId power = value_or_fail(parse_formula(own, "(n + 1) ^ 40"));
  const std::optional<Interval> range = value_or_fail(interval(small, own, power));
  ASSERT_TRUE(range);
  EXPECT_EQ(range->lo, range->hi);
  EXPECT_EQ(small.text(range->hi), "pow(n + 1, 40)");

  const PolyId base = testing::read(ctx, "n + 1", Sort::index);
  const PolyId polynomial = value_or_fail(ctx.pow(base, 40));
  for (std::int64_t n : {1, 2, 5, 12}) {
    Assignment values;
    values.set(*small.param("n"), Integer(n));
    Assignment exact;
    exact.set(*ctx.param("n"), Integer(n));
    EXPECT_EQ(value_or_fail(small.evaluate(range->hi, values)), value_or_fail(ctx.evaluate(polynomial, exact)));
  }

  Context explicitPower(domain, budget);
  const PolyId explicitBase = testing::read(explicitPower, "n + 1", Sort::index);
  EXPECT_TRUE(testing::refused(explicitPower.pow(explicitBase, 40), "value_size"));
}

// A message prints a formula as the program writes it (Formula.h, source_text): no `$` and no `@`, both tables as
// t[...], and a bound variable by its level.
TEST_F(IntervalForms, TheSourceSpellingHasNoSigils) {
  EXPECT_EQ(source_text(formulas, read("sum $k : Range n. $x + @c + @vel[$t] + @w{$t} * $k")),
            "sum _1 : Range n. x + c + vel[t] + w[t] * _1");
  EXPECT_EQ(source_text(formulas, read("[$x.2 < N] * 1")), "[x.2 < N] * 1");
  // a number as the program writes it, not as the front end makes it one: 1.0 * x is x, and a
  // number power's integer literal base, 2.0, is 2
  EXPECT_EQ(source_text(formulas, read("(1.0 * $x) ^ ($x - 1)")), "x ^ (x - 1)");
  EXPECT_EQ(source_text(formulas, read("(1.0 * ($x + 1)) ^ ($x - 1)")), "(x + 1) ^ (x - 1)");
  EXPECT_EQ(source_text(formulas, read("1.0 * $x")), "x"); // the front end's conversion of an integer to a number
  EXPECT_EQ(source_text(formulas, read("2.0 ^ (0 - $x)")), "2 ^ (0 - x)");
  EXPECT_EQ(source_text(formulas, read("0.0 ^ (0 - $x)")), "0 ^ (0 - x)");
  EXPECT_EQ(source_text(formulas, read("0.5 ^ $x")), "0.5 ^ x");
  EXPECT_EQ(source_text(formulas, read("[1.0 * ($x - $y) != 0]")), "[x - y != 0]");
  EXPECT_EQ(text(formulas, read("(1.0 * $x) ^ ($x - 1)")), "(1.0 * $x) ^ ($x - 1)"); // the dialect's text reads back
}

// A message may name a variable otherwise: the names given are used for free variables, components kept;
// every other variable, a bound one, and a parameter are as before; no names given is the plain spelling.
TEST_F(IntervalForms, TheSourceSpellingTakesGivenNames) {
  const VariableNames names = {{"b0", "sum#1"}, {"b1", "prod#2"}};
  const ExprId e = read("1 / ($b0 + $b1.2 - $i + N) + (sum $k : Range n. $b0 + $k)");
  EXPECT_EQ(source_text(formulas, e, {}, names), "1 / (sum#1 + prod#2.2 - i + N) + (sum _1 : Range n. sum#1 + _1)");
  EXPECT_EQ(source_text(formulas, e), "1 / (b0 + b1.2 - i + N) + (sum _1 : Range n. b0 + _1)");
  EXPECT_EQ(source_text(formulas, e, {}, {}), source_text(formulas, e));
}

} // namespace
} // namespace marble::math
