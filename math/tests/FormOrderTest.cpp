// The order of two forms by how each is written (Formula.h's order_by_forms of two formulas, ExactExprs::order_by_forms
// of two exact values): a strict total order that agrees with the forms written out as trees, that reads one path of
// the two forms, not the whole of them, and that reads no leaf's place in its table.

#include <algorithm>
#include <charconv>
#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"

#include "ExactAlgebraic.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using testing::read;
using testing::value_or_fail;

// The value at each level of a tower on `base`: every level is the cosine plus the sine of the level below, so a level
// is a few nodes, and the tree of the value at level k written out has more than 2^k parts, since each level is read
// twice.
std::vector<XId> towerLevels(ExactExprs &exprs, XId base, std::uint64_t levels) {
  std::vector<XId> values;
  XId top = base;
  for (std::uint64_t level = 0; level < levels; ++level) {
    top = exprs.add(exprs.cos(top), exprs.sin(top));
    values.push_back(top);
  }
  return values;
}

// The question is asked this many times over where a test reads the meter, so that the meter's steps resolve its work.
constexpr int kTimesAsked = 64;

class FormOrderTest : public ::testing::Test {
protected:
  XId size(std::string_view text) { return exprs.size(read(ctx, text, Sort::index)); }
  XId number(std::int64_t value) { return exprs.number(Rational(value)); }
  XId fraction(std::int64_t numerator, std::int64_t denominator) {
    return exprs.number(*Rational::fraction(Integer(numerator), Integer(denominator)));
  }
  // The scalar formula `text` reads as, held as one leaf whatever its form.
  XId scalarLeaf(std::string_view text) { return exprs.opaque_scalar(value_or_fail(parse_formula(formulas, text))); }
  // The algebraic number or the part of one that `text` names (`alg[c0, c1, …; k]`: the k-th root of the polynomial).
  XId algebraicNumber(std::string_view text) { return value_or_fail(exprs.parse(text)); }
  // A call of the function the host registers as `name`, open at an argument that is no number.
  XId callOf(const std::string &name, XId argument) {
    const std::uint32_t function =
        exprs.function(name, [](std::span<const Integer>, const Context &) { return std::optional<Integer>(); });
    functionNames.insert_or_assign(function, name);
    return value_or_fail(exprs.call(function, std::vector{argument}));
  }

  // Values of every kind of form, each once: numbers, every kind of leaf, and forms built on them. The leaves of a
  // kind are made in an order that is not their order by form (p's function before N's, zeta before alpha, @b before
  // @a), so an order that read a leaf's place in its table would not pass for the order of the forms.
  std::vector<XId> valuesOfEveryKind() {
    const XId rootP = exprs.sqrt(size("p"));
    const XId rootN = exprs.sqrt(size("N"));
    const XId onZeta = callOf("zeta", size("N"));
    const XId onAlpha = callOf("alpha", size("N"));
    const XId constB = scalarLeaf("@b");
    const XId constA = scalarLeaf("@a");
    const XId complexCubeRoot = algebraicNumber("alg[-2, 0, 0, 1; 1]");
    const XId realCubeRoot = algebraicNumber("alg[-2, 0, 0, 1; 0]");
    const std::vector<XId> made = {
        number(0),
        number(1),
        number(-3),
        fraction(1, 2),
        fraction(-7, 3),
        exprs.number(Rational(power2(200))),
        size("N"),
        size("p"),
        size("N + 1"),
        size("2^n"),
        size("N * p + 3"),
        exprs.pi(),
        exprs.root(*Rational::fraction(Integer(1), Integer(4))),
        exprs.root(*Rational::fraction(Integer(1), Integer(3))),
        rootN,
        rootP,
        exprs.add(rootN, rootP),
        exprs.add(rootN, number(1)),
        exprs.mul(rootN, rootP),
        exprs.mul(rootN, exprs.pi()),
        exprs.quotient(rootN, rootP),
        exprs.quotient(rootP, rootN),
        exprs.max(rootN, rootP),
        exprs.width(size("N")),
        exprs.width(size("p")),
        exprs.tz(size("N")),
        exprs.popcount(size("N")),
        exprs.exp(rootN),
        exprs.exp(rootP),
        exprs.acos(fraction(1, 3)),
        exprs.acos(fraction(1, 5)),
        exprs.found(1),
        exprs.found(2),
        exprs.found(10),
        exprs.sqrt(exprs.add(rootN, number(1))),
        exprs.sqrt(exprs.add(rootP, number(1))),
        exprs.add(exprs.sqrt(rootN), exprs.pi()),
        exprs.max(exprs.exp(rootN), exprs.exp(rootP)),
        constA,
        constB,
        scalarLeaf("@a + 1"),
        scalarLeaf("@a * @b + 1"),
        scalarLeaf("exp(@a)"),
        scalarLeaf("exp(@b)"),
        scalarLeaf("sqrt(@a + 1)"),
        scalarLeaf("sqrt(@b + 1)"),
        scalarLeaf("$x + @a"),
        scalarLeaf("$y + @a"),
        scalarLeaf("$x.2 + @a"),
        scalarLeaf("@a + 3/7"),
        scalarLeaf("@a + 2/7"),
        scalarLeaf("sum $1 : Range N. $1 * @a"),
        scalarLeaf("sum $1 : Range M. $1 * @a"),
        scalarLeaf("sum $1 : Range N. sum $2 : Range N. ($1 + $2) * @a"),
        exprs.add(constA, rootN),
        exprs.add(constB, rootN),
        realCubeRoot,
        complexCubeRoot,
        algebraicNumber("alg[-2, 0, 0, 1; 2]"),
        algebraicNumber("algre[-2, 0, 0, 1; 1]"),
        algebraicNumber("algim[-2, 0, 0, 1; 1]"),
        algebraicNumber("algmod[-2, 0, 0, 1; 1]"),
        algebraicNumber("alg[-3, 0, 0, 1; 0]"),
        algebraicNumber("alg[-1, -1, 0, 0, 0, 1; 0]"),
        exprs.mul(realCubeRoot, rootN),
        exprs.mul(complexCubeRoot, rootN),
        onZeta,
        onAlpha,
        callOf("alpha", size("p")),
        exprs.add(onZeta, rootN),
        exprs.add(onAlpha, rootN),
    };
    std::set<std::uint32_t> seen;
    std::vector<XId> distinct;
    for (const XId value : made) {
      if (value != XId{} && seen.insert(value.value).second) {
        distinct.push_back(value);
      }
    }
    return distinct;
  }

  // ---- The order of two forms written out as trees: what order_by_forms must agree with. It writes every node at
  // each place it is read, a node before its arguments, so it reads the whole of each value, where order_by_forms
  // reads one path. A tree written this way reads back in one way only, so two trees are ordered as their lists of
  // parts are.

  // One part of a value's tree: a node's operation, its number, its leaf, and how many arguments follow.
  struct Part {
    XOp operation = XOp::number;
    Rational number;
    std::uint32_t leaf = 0;
    std::size_t arguments = 0;
  };
  std::vector<Part> writtenAsATree(XId value) {
    std::vector<Part> parts;
    std::vector<XId> unread{value};
    while (!unread.empty()) {
      const XId at = unread.back();
      unread.pop_back();
      const ExactExprs::Node &node = exprs.node(at);
      parts.push_back({.operation = node.op, .number = node.number, .leaf = node.leaf, .arguments = node.args.size()});
      unread.insert(unread.end(), node.args.rbegin(), node.args.rend());
    }
    return parts;
  }

  // One part of a formula's tree: all its node holds but its arguments and its shape's extents, which follow it.
  using FormulaPart =
      std::tuple<FormulaOp, std::string, std::uint32_t, std::vector<std::uint32_t>, Rational, std::size_t, std::size_t>;
  std::vector<FormulaPart> formulaWrittenAsATree(ExprId formula) {
    std::vector<FormulaPart> parts;
    std::vector<ExprId> unread{formula};
    while (!unread.empty()) {
      const ExprId at = unread.back();
      unread.pop_back();
      const Formula &node = math::node(formulas, at);
      parts.emplace_back(node.op, node.name, node.bound, node.path, node.number, node.args.size(), node.shape.size());
      unread.insert(unread.end(), node.shape.rbegin(), node.shape.rend());
      unread.insert(unread.end(), node.args.rbegin(), node.args.rend());
    }
    return parts;
  }

  // An algebraic number as its text names it (`algre[c0, c1, …; k]`): what it is of its root (the root, its real
  // part, its imaginary part, its squared modulus), the polynomial's degree and coefficients, and the root's place
  // among the polynomial's roots, which the text finds by isolating them all.
  using AlgebraicName = std::tuple<std::size_t, std::size_t, std::vector<std::int64_t>, std::int64_t>;
  AlgebraicName algebraicNameOf(std::uint32_t entry) {
    const std::string text = exprs.algebraic().text(entry);
    const std::vector<std::string_view> words = {"alg", "algre", "algim", "algmod"};
    const std::size_t open = text.find('[');
    const std::size_t semicolon = text.find(';');
    const auto word = std::ranges::find(words, std::string_view(text).substr(0, open));
    EXPECT_NE(word, words.end()) << text;
    const auto numberAt = [&](std::size_t from, std::size_t to) {
      std::int64_t value = 0;
      while (from < to && text[from] == ' ') {
        ++from;
      }
      EXPECT_EQ(std::from_chars(text.data() + from, text.data() + to, value).ec, std::errc()) << text;
      return value;
    };
    std::vector<std::int64_t> coefficients;
    for (std::size_t from = open + 1; from < semicolon;) {
      const std::size_t comma = std::min(text.find(',', from), semicolon);
      coefficients.push_back(numberAt(from, comma));
      from = comma + 1;
    }
    return {static_cast<std::size_t>(word - words.begin()), coefficients.size(), coefficients,
            numberAt(semicolon + 1, text.size() - 1)};
  }

  std::strong_ordering orderOfLeaves(XOp operation, std::uint32_t a, std::uint32_t b) {
    if (operation == XOp::size) {
      return ctx.compare(PolyId(a), PolyId(b)); // the library's canonical order of polynomials
    }
    if (operation == XOp::scalar) {
      return formulaWrittenAsATree(ExprId(a)) <=> formulaWrittenAsATree(ExprId(b));
    }
    if (operation == XOp::algebraic) {
      return algebraicNameOf(a) <=> algebraicNameOf(b);
    }
    if (operation == XOp::call) {
      return functionNames.at(a) <=> functionNames.at(b);
    }
    return a <=> b;
  }
  std::strong_ordering orderOfWrittenTrees(XId a, XId b) {
    const std::vector<Part> left = writtenAsATree(a);
    const std::vector<Part> right = writtenAsATree(b);
    return std::lexicographical_compare_three_way(
        left.begin(), left.end(), right.begin(), right.end(), [&](const Part &x, const Part &y) {
          if (const auto order = std::tie(x.operation, x.number) <=> std::tie(y.operation, y.number); order != 0) {
            return order;
          }
          if (const std::strong_ordering order = orderOfLeaves(x.operation, x.leaf, y.leaf); order != 0) {
            return order;
          }
          return x.arguments <=> y.arguments;
        });
  }

  void SetUp() override { exprs.declare_size_params({"N", "p"}); }

  Context ctx;
  Formulas formulas;
  ExactExprs exprs{ctx, formulas};
  std::map<std::uint32_t, std::string> functionNames; // callOf's, by the number the host's registration gave
};

TEST_F(FormOrderTest, AValueIsEqualToItselfAndToNoOther) {
  const std::vector<XId> values = valuesOfEveryKind();
  ASSERT_GE(values.size(), 60U);
  for (const XId a : values) {
    for (const XId b : values) {
      EXPECT_EQ(exprs.order_by_forms(a, b) == 0, a == b) << exprs.text(a) << " and " << exprs.text(b);
    }
  }
}

// The trees' order is a strict total order (a lexicographic order of parts whose own order is one), so agreeing with it
// for every pair is being one too.
TEST_F(FormOrderTest, TwoValuesAreOrderedAsTheirFormsWrittenOutAsTrees) {
  const std::vector<XId> values = valuesOfEveryKind();
  for (const XId a : values) {
    for (const XId b : values) {
      EXPECT_EQ(exprs.order_by_forms(a, b), orderOfWrittenTrees(a, b)) << exprs.text(a) << " and " << exprs.text(b);
    }
  }
}

// Formulas of every kind of node, each once: literals, variables free and bound, consts, lookups, binders with their
// shapes, and operations on them.
TEST_F(FormOrderTest, TwoFormulasAreOrderedAsTheirFormsWrittenOutAsTrees) {
  std::vector<ExprId> written;
  for (const std::string_view text : {"0",
                                      "1",
                                      "-3",
                                      "2/7",
                                      "3/7",
                                      "pi",
                                      "im",
                                      "$x",
                                      "$y",
                                      "$x.1",
                                      "$x.2",
                                      "@a",
                                      "@b",
                                      "N",
                                      "M",
                                      "@a + 1",
                                      "@b + 1",
                                      "@a * @b",
                                      "@a * @b + 1",
                                      "@a / @b",
                                      "@b / @a",
                                      "exp(@a)",
                                      "exp(@b)",
                                      "sqrt(@a + 1)",
                                      "sqrt(@b + 1)",
                                      "$x + @a",
                                      "$y + @a",
                                      "[$x == $y]",
                                      "[$x < $y]",
                                      "[$x <= $y]",
                                      "$x >> 1 & 1",
                                      "$x xor 1 << 2",
                                      "@t[0]",
                                      "@t[1]",
                                      "@u{$x}",
                                      "phase($x, 8)",
                                      "phase($y, 8)",
                                      "sum $1 : Range N. $1 * @a",
                                      "sum $1 : Range M. $1 * @a",
                                      "sum $1 : Range N * Range 3. $1.1 + $1.2",
                                      "sum $1 : Range N. sum $2 : Range N. ($1 + $2) * @a",
                                      "sum $1 : Range N. sum $2 : Range N. ($1 + $1) * @a",
                                      "prod $1 : Range N. $1 + @a"}) {
    const ExprId made = value_or_fail(parse_formula(formulas, text));
    if (std::ranges::find(written, made) == written.end()) {
      written.push_back(made);
    }
  }
  ASSERT_GE(written.size(), 40U);
  for (const ExprId a : written) {
    for (const ExprId b : written) {
      const std::strong_ordering order = order_by_forms(ctx, formulas, a, b);
      const std::string both = text(formulas, a) + " and " + text(formulas, b);
      EXPECT_EQ(order == 0, a == b) << both;
      EXPECT_EQ(order, 0 <=> order_by_forms(ctx, formulas, b, a)) << both;
      EXPECT_EQ(order, formulaWrittenAsATree(a) <=> formulaWrittenAsATree(b)) << both;
    }
  }
}

TEST_F(FormOrderTest, TwoNumbersAreOrderedByTheirValues) {
  EXPECT_TRUE(std::is_lt(exprs.order_by_forms(number(-3), number(2))));
  EXPECT_TRUE(std::is_lt(exprs.order_by_forms(fraction(1, 3), fraction(1, 2))));
  EXPECT_TRUE(std::is_gt(exprs.order_by_forms(exprs.number(Rational(power2(200))), number(7))));
}

TEST_F(FormOrderTest, TwoTowersOnDifferentLeavesAreOrderedAsTheLeavesAre) {
  const XId rootN = exprs.sqrt(size("N"));
  const XId rootP = exprs.sqrt(size("p"));
  // the towers are what the test says: a few nodes a level, a tree that doubles with every level
  const std::size_t nodesBefore = exprs.size();
  const XId onN = towerLevels(exprs, rootN, 12).back();
  EXPECT_LT(exprs.size() - nodesBefore, 100U);
  EXPECT_GT(writtenAsATree(onN).size(), std::size_t{1} << 12U);
  const XId onP = towerLevels(exprs, rootP, 12).back();
  ASSERT_NE(onN, onP);
  EXPECT_EQ(exprs.order_by_forms(onN, onP), exprs.order_by_forms(size("N"), size("p")));
  EXPECT_EQ(exprs.order_by_forms(onN, onP), orderOfWrittenTrees(onN, onP));
}

// A development check's forms are kept apart from the compilation's (ApartTable.h), so a form made in a check and
// made again outside it has two numbers. Where the copy's arguments are the same forms in the same order, the two are
// equal in the order; each pair of copies is read once, so the work of comparing two copies of a tower grows with its
// levels (every level is read twice: each pair read where it is met would double the work with every level); and the
// order of two forms that hold the copies goes on at the arguments after them.
TEST_F(FormOrderTest, AFormMadeInADevelopmentCheckAndAgainOutsideItIsOneForm) {
  const XId rootN = exprs.sqrt(size("N"));
  const XId rootP = exprs.sqrt(size("p"));
  const std::uint64_t levels = 20;
  std::vector<XId> inCheck;
  {
    const MeterScope check(ctx, ScopeKind::check, ctx.budget().compilation_steps);
    inCheck = towerLevels(exprs, rootN, levels);
  }
  const std::vector<XId> own = towerLevels(exprs, rootN, levels);
  ASSERT_NE(inCheck.back(), own.back());
  const MeterScope check(ctx, ScopeKind::check, ctx.budget().compilation_steps);
  const auto workOfComparingCopiesAt = [&](std::uint64_t level) {
    const std::uint64_t before = check.spent();
    for (int asked = 0; asked < kTimesAsked; ++asked) {
      EXPECT_TRUE(std::is_eq(exprs.order_by_forms(inCheck[level - 1], own[level - 1])));
      EXPECT_TRUE(std::is_eq(exprs.order_by_forms(own[level - 1], inCheck[level - 1])));
    }
    return check.spent() - before;
  };
  const std::uint64_t half = workOfComparingCopiesAt(levels / 2);
  const std::uint64_t whole = workOfComparingCopiesAt(levels);
  ASSERT_GT(half, 0U);
  EXPECT_LT(static_cast<double>(whole) / static_cast<double>(half), testing::kLinear) << half << " to " << whole;
  // one form first, under its two numbers, then two forms: the second arguments decide
  const XId overN = exprs.quotient(inCheck.back(), exprs.sin(rootN));
  const XId overP = exprs.quotient(own.back(), exprs.sin(rootP));
  ASSERT_EQ(exprs.node(overN).op, XOp::quotient);
  ASSERT_EQ(exprs.node(overP).op, XOp::quotient);
  ASSERT_EQ(exprs.node(overN).args.front(), inCheck.back());
  ASSERT_EQ(exprs.node(overP).args.front(), own.back());
  EXPECT_EQ(exprs.order_by_forms(overN, overP), exprs.order_by_forms(exprs.sin(rootN), exprs.sin(rootP)));
  EXPECT_TRUE(std::is_neq(exprs.order_by_forms(overN, overP)));
}

// Two forms that differ at one leaf, under `levels` levels that each read the level below twice: the order follows the
// one path to that leaf. Its work grows with the levels, not with the 2^levels nodes of the forms written out.
TEST(FormOrderWork, TheOrderReadsOnePathOfTheTwoValues) {
  const auto orderOfTowers = [](Context &ctx, std::uint64_t levels) {
    Formulas formulas;
    ExactExprs exprs(ctx, formulas);
    exprs.declare_size_params({"N", "p"});
    const auto tower = [&](std::string_view leaf) {
      return towerLevels(exprs, exprs.sqrt(exprs.size(read(ctx, leaf, Sort::index))), levels).back();
    };
    const XId onN = tower("N");
    const XId onP = tower("p");
    return testing::work_in(ctx, [&] {
      for (int asked = 0; asked < kTimesAsked; ++asked) {
        EXPECT_TRUE(std::is_neq(exprs.order_by_forms(onN, onP)));
      }
    });
  };
  for (const std::uint64_t levels : {64U, 512U, 4096U}) {
    EXPECT_LT(testing::growth(orderOfTowers, levels), testing::kLinear) << levels;
  }
}

// The same for two scalar leaves whose formulas differ at one const under such levels (a formula nests at most 400
// deep, two a level here): one path of the two formulas.
TEST(FormOrderWork, TheOrderReadsOnePathOfTwoFormulas) {
  const auto orderOfTowers = [](Context &ctx, std::uint64_t levels) {
    Formulas formulas;
    ExactExprs exprs(ctx, formulas);
    const auto tower = [&](std::string_view constant) {
      ExprId top = value_or_fail(parse_formula(formulas, constant));
      for (std::uint64_t level = 0; level < levels; ++level) {
        const ExprId root = value_or_fail(formula(formulas, Formula{.op = FormulaOp::sqrt, .args = {top}}));
        const ExprId power = value_or_fail(formula(formulas, Formula{.op = FormulaOp::exp, .args = {top}}));
        top = value_or_fail(formula(formulas, Formula{.op = FormulaOp::quotient, .args = {power, root}}));
      }
      return top;
    };
    const ExprId onA = tower("@a");
    const ExprId onB = tower("@b");
    const XId leafOnA = exprs.opaque_scalar(onA);
    const XId leafOnB = exprs.opaque_scalar(onB);
    EXPECT_EQ(exprs.node(leafOnA).op, XOp::scalar);
    EXPECT_NE(leafOnA, leafOnB);
    return testing::work_in(ctx, [&] {
      for (int asked = 0; asked < kTimesAsked; ++asked) {
        EXPECT_TRUE(std::is_neq(order_by_forms(ctx, formulas, onA, onB)));
        EXPECT_EQ(exprs.order_by_forms(leafOnA, leafOnB), order_by_forms(ctx, formulas, onA, onB));
      }
    });
  };
  for (const std::uint64_t levels : {16U, 32U, 64U}) {
    EXPECT_LT(testing::growth(orderOfTowers, levels), testing::kLinear) << levels;
  }
}

} // namespace
} // namespace marble::math
