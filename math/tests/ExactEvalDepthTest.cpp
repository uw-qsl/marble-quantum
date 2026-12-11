// The exact denotation (ExactEval.h) of formulas nested as deep as a formula can be (kMaxFormulaDepth, Store.h: every
// formula, read or built, is at most that deep), and of a chain of table entries of any length (the C++ API's Names
// lets an entry read a table; the compiler's verifier does not), on a thread whose stack is as small as a secondary
// thread's on macOS (512 KiB, the least MARBLE is built for). The evaluator and the binder engine read each level on
// the explicit stack (TraversalFrame.h), so no nesting ends the process: each case runs in a child process, where a
// stack overflow fails the case alone.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <variant>

#include <gtest/gtest.h>

#include "IsolatedTest.h"
#include "SmallStack.h"
#include "Store.h"
#include "TestUtil.h"
#include "marble/math/Assignment.h"
#include "marble/math/Canonical.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

using test::runOnASmallStack;
using testing::value_or_fail;

// The parameter n's value: a binder over Range n has more points than any body here has nodes.
constexpr std::int64_t kN = 1000000;

std::string repeated(std::string_view part, std::size_t times) {
  std::string out;
  for (std::size_t i = 0; i < times; ++i) {
    out += part;
  }
  return out;
}

// A way of nesting a formula a level deeper, its value at n = kN and $i = 0, and whether it is an index formula.
struct Nesting {
  std::string_view construct;
  std::function<std::string(std::size_t levels)> text;
  // the value it must have at `levels`: an index's integer, or a scalar's expression made directly
  std::function<std::variant<Integer, XId>(ExactExprs &exprs, std::size_t levels)> value;
  // its canonical form's text at `levels`; or kRefused and the start of the refusal's message, where its symbols nest
  // past kMaxDepth (Store.h) or its formula past kMaxFormulaDepth
  std::function<std::string(std::size_t levels)> canonical;
};

constexpr std::string_view kRefused = "refused: ";
std::string refused(std::string_view message) { return std::string(kRefused) + std::string(message); }
const std::string kSymbolsTooDeep = refused("the expression nests deeper than 200 levels");

Integer twoTo(std::size_t levels) { return power2(levels); }

const std::vector<Nesting> &nestings() {
  static const std::vector<Nesting> all = {
      {.construct = "signs",
       .text = [](std::size_t n) { return repeated("-", n) + "n"; },
       .value = [](ExactExprs &, std::size_t n) { return Integer(n % 2 == 1 ? -kN : kN); },
       .canonical = [](std::size_t n) { return std::string(n % 2 == 1 ? "-n" : "n"); }},
      {.construct = "exponents",
       .text = [](std::size_t n) { return repeated("1 ^ ", n) + "n"; },
       .value = [](ExactExprs &, std::size_t) { return Integer(1); },
       .canonical = [](std::size_t) { return std::string("1"); }},
      {.construct = "shifts",
       .text = [](std::size_t n) { return repeated("(", n) + "n" + repeated(" >> 1)", n); },
       .value =
           [](ExactExprs &, std::size_t n) {
             Integer v(kN);
             for (std::size_t k = 0; k < n; ++k) {
               v = denotation::div(v, Integer(2));
             }
             return v;
           },
       .canonical = [](std::size_t) { return kSymbolsTooDeep; }},
      {.construct = "residues",
       .text = [](std::size_t n) { return repeated("(", n) + "n" + repeated(" mod 7 * 2)", n); },
       .value =
           [](ExactExprs &, std::size_t n) {
             Integer v(kN);
             for (std::size_t k = 0; k < n; ++k) {
               v = denotation::mod(v, Integer(7)) * Integer(2);
             }
             return v;
           },
       .canonical =
           [](std::size_t) {
             // a polynomial of 20,101 distinct nodes, a tree too large to print: its value is checked instead
             return std::string("<not printed: a tree of more than can be counted nodes on 20101 distinct ones, past "
                                "the text budget of 100000>");
           }},
      {.construct = "lookups",
       .text = [](std::size_t n) { return repeated("@t[", n) + "0" + repeated("]", n); },
       .value = [](ExactExprs &, std::size_t) { return Integer(0); },
       .canonical = [](std::size_t) { return kSymbolsTooDeep; }},
      {.construct = "calls",
       .text = [](std::size_t n) { return repeated("exp(", n) + "0" + repeated(")", n); },
       .value =
           [](ExactExprs &exprs, std::size_t n) {
             XId v = exprs.number(Rational(0));
             for (std::size_t k = 0; k < n; ++k) {
               v = exprs.exp(v);
             }
             return v;
           },
       .canonical = [](std::size_t) { return kSymbolsTooDeep; }},
      {.construct = "brackets",
       .text = [](std::size_t n) { return repeated("[", n) + "$i == 0" + repeated("] == 0", n - 1) + "]"; },
       .value = [](ExactExprs &exprs, std::size_t n) { return exprs.number(Rational(n % 2 == 1 ? 1 : 0)); },
       .canonical = [](std::size_t) { return kSymbolsTooDeep; }},
      {.construct = "branches",
       .text = [](std::size_t n) { return repeated("if $i == 0 then ", n) + "$i" + repeated(" else 0", n); },
       .value = [](ExactExprs &exprs, std::size_t) { return exprs.number(Rational(0)); },
       .canonical = [](std::size_t) { return refused("a formula nests deeper than 400 levels"); }},
      // each body reads no variable of its binder: closed as E·v (Denoter::closedBinder)
      {.construct = "binders",
       .text = [](std::size_t n) { return repeated("sum $k : Range 2. ", n) + "n"; },
       .value = [](ExactExprs &, std::size_t n) { return twoTo(n) * Integer(kN); },
       .canonical = [](std::size_t n) { return twoTo(n).text() + " * n"; }},
      {.construct = "scalar binders",
       .text = [](std::size_t n) { return repeated("sum $k : Range 2. ", n) + "(n / 3)"; },
       .value =
           [](ExactExprs &exprs, std::size_t n) {
             return exprs.number(value_or_fail(Rational::fraction(twoTo(n) * Integer(kN), Integer(3))));
           },
       .canonical = [](std::size_t n) { return twoTo(n).text() + "/3 * n"; }},
      // each body reads its variable through a lookup, which no closed form takes: its point is visited
      {.construct = "visited binders",
       .text = [](std::size_t n) { return repeated("sum $k : Range 1. (@t[$k] + (", n) + "0" + repeated("))", n); },
       .value = [](ExactExprs &, std::size_t) { return Integer(0); },
       .canonical = [](std::size_t n) { return std::to_string(n) + " * isum[1](lookup[t]($1))"; }},
      // each body a sum of a bracket and the next binder: each term's sum read on its own (Denoter::closedBinder), the
      // bracket's in its pieces and the binder, which reads no variable of the one around it, as E times its value
      {.construct = "summed terms",
       .text = [](std::size_t n) { return repeated("sum $k : Range n. ([$k < 3] + (", n) + "0" + repeated("))", n); },
       .value =
           [](ExactExprs &, std::size_t n) {
             Integer sum(0); // 3 + n·(3 + n·(...))
             for (std::size_t level = 0; level < n; ++level) {
               sum = Integer(3) + Integer(kN) * sum;
             }
             return sum;
           },
       .canonical =
           [](std::size_t n) {
             std::string form; // isum[n](lt($1 − 3))·(isum[n](1)^(n − 1) + … + 1)
             for (std::size_t power = n - 1; power > 1; --power) {
               form += "isum[n](lt($1 - 3)) * isum[n](1)^" + std::to_string(power) + " + ";
             }
             return form + "isum[n](lt($1 - 3)) * isum[n](1) + isum[n](lt($1 - 3))";
           }},
      // a body of one variable read in pieces by its forms (BinderForms): shifts of it, an index form at each level
      {.construct = "index forms",
       .text = [](std::size_t n) { return "sum $k : Range n. " + repeated("(", n) + "$k" + repeated(" << 1)", n); },
       .value = [](ExactExprs &,
                   std::size_t n) { return divexact(Integer(kN) * Integer(kN - 1), Integer(2)) * twoTo(n); },
       .canonical = [](std::size_t n) { return twoTo(n).text() + " * isum[n]($1)"; }},
      // and arithmetic on it, a polynomial wave at each level
      {.construct = "waves",
       .text =
           [](std::size_t n) {
             return "sum $k : Range n. " + repeated("(1 + 2 * ", n) + "($k << 1)" + repeated(")", n);
           },
       .value =
           [](ExactExprs &, std::size_t n) {
             // each point 2^n − 1 + 2^n·2k
             return Integer(kN) * (twoTo(n) - Integer(1)) + twoTo(n) * Integer(kN) * Integer(kN - 1);
           },
       .canonical =
           [](std::size_t n) {
             return twoTo(n + 1).text() + " * isum[n]($1) + " + (twoTo(n) - Integer(1)).text() + " * isum[n](1)";
           }},
  };
  return all;
}

class DeepestFormulaDeathTest : public ::testing::TestWithParam<std::size_t> {};

// The formula is read on the process's main thread (the reader has its own test of depth); the evaluation runs on the
// small stack.
TEST_P(DeepestFormulaDeathTest, IsEvaluatedOnASmallStack) {
  const Nesting &nesting = nestings()[GetParam()];
  test::expectChildSuccess([&] {
    Formulas formulas;
    Context ctx;
    ExactExprs exprs(ctx, formulas);
    Names names;
    names.params.emplace("n", Integer(kN));
    names.tables.emplace(
        "t", Names::Table{.extents = {Integer(1)}, .entries = {value_or_fail(parse_formula(formulas, "0"))}});
    // the deepest the reader reads (a formula built through formula() is no deeper)
    std::size_t levels = detail::kMaxFormulaDepth;
    std::expected<ExprId, Error> deepest = parse_formula(formulas, nesting.text(levels));
    for (; !deepest.has_value() && levels > 1; deepest = parse_formula(formulas, nesting.text(--levels))) {
    }
    ASSERT_TRUE(deepest.has_value()) << nesting.construct;
    EXPECT_GE(levels, detail::kMaxFormulaDepth / 3) << nesting.construct; // a level is a node or two
    Denoter denoter(exprs, names);
    const Denoter::Variables variables{{"i", IndexValue{Integer(0)}}};
    const std::variant<Integer, XId> expected = nesting.value(exprs, levels);
    runOnASmallStack([&] {
      if (const Integer *integer = std::get_if<Integer>(&expected)) {
        const std::expected<IndexValue, Error> value = denoter.index(*deepest, variables);
        ASSERT_TRUE(value.has_value()) << nesting.construct << ": " << value.error().message;
        EXPECT_EQ(*value, IndexValue{*integer}) << nesting.construct << " at " << levels;
      } else {
        const std::expected<XId, Error> value = denoter.scalar(*deepest, variables);
        ASSERT_TRUE(value.has_value()) << nesting.construct << ": " << value.error().message;
        EXPECT_EQ(*value, std::get<XId>(expected)) << nesting.construct << " at " << levels;
      }
    });
  });
}

// The canonical form of the same formula (Canonical.h): its canonicalizer and range analysis read each level on the
// explicit stack too. Read on the main thread; the form is made on the small stack, or refused by a budget that
// exists (the symbols' nesting, Store.h: kMaxDepth). Before, the canonicalizer needed up to 1.35 MB.
TEST_P(DeepestFormulaDeathTest, HasItsCanonicalFormOnASmallStack) {
  const Nesting &nesting = nestings()[GetParam()];
  test::expectChildSuccess([&] {
    Formulas formulas;
    Context ctx;
    ExactExprs exprs(ctx, formulas);
    const SymbolId n = value_or_fail(ctx.param("n"));
    ASSERT_TRUE(declare_table(ctx, Table{.name = "t",
                                         .sort = Sort::index,
                                         .shape = {ctx.constant(Rational(1))},
                                         .entries = {ctx.constant(Rational(0))}})
                    .has_value());
    std::size_t levels = detail::kMaxFormulaDepth;
    std::expected<ExprId, Error> deepest = parse_formula(formulas, nesting.text(levels));
    for (; !deepest.has_value() && levels > 1; deepest = parse_formula(formulas, nesting.text(--levels))) {
    }
    ASSERT_TRUE(deepest.has_value()) << nesting.construct;
    const std::string expected = nesting.canonical(levels);
    const std::variant<Integer, XId> value = nesting.value(exprs, levels);
    runOnASmallStack([&] {
      const std::expected<PolyId, Error> form = canonical(ctx, formulas, *deepest);
      if (expected.starts_with(kRefused)) {
        ASSERT_FALSE(form.has_value()) << nesting.construct << ": " << ctx.text(*form);
        EXPECT_EQ(form.error().code, ErrorCode::budget_exceeded) << form.error().message;
        EXPECT_TRUE(form.error().message.starts_with(expected.substr(kRefused.size()))) << form.error().message;
        return;
      }
      ASSERT_TRUE(form.has_value()) << nesting.construct << ": " << form.error().message;
      EXPECT_EQ(ctx.text(*form), expected) << nesting.construct;
      // a form of the parameter alone is the value at n = kN that the evaluation gives
      if (const Integer *integer = std::get_if<Integer>(&value); integer && !expected.contains("isum")) {
        Assignment at;
        at.set(n, Integer(kN));
        EXPECT_EQ(value_or_fail(ctx.evaluate(*form, at)), Rational(*integer)) << nesting.construct;
      }
    });
  });
}

INSTANTIATE_TEST_SUITE_P(EveryNesting, DeepestFormulaDeathTest, ::testing::Range<std::size_t>(0, nestings().size()),
                         [](const ::testing::TestParamInfo<std::size_t> &info) {
                           std::string name;
                           for (const char c : nestings()[info.param].construct) {
                             name += c == ' ' ? '_' : c;
                           }
                           return name;
                         });

// A table whose entry k reads entry k − 1: the evaluation follows the chain, as long as it is, on the explicit stack.
TEST(TableLookupDepthDeathTest, AnIndexChainOfAnyLengthIsEvaluatedOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::size_t kEntries = 100000;
    Formulas formulas;
    Context ctx;
    ExactExprs exprs(ctx, formulas);
    Names names;
    Names::Table table{.extents = {Integer(static_cast<std::int64_t>(kEntries))}, .entries = {}};
    table.entries.push_back(value_or_fail(parse_formula(formulas, "0")));
    for (std::size_t k = 1; k < kEntries; ++k) {
      table.entries.push_back(value_or_fail(parse_formula(formulas, "@t[" + std::to_string(k - 1) + "] + 1")));
    }
    names.tables.emplace("t", std::move(table));
    Denoter denoter(exprs, names);
    const ExprId last = value_or_fail(parse_formula(formulas, "@t[" + std::to_string(kEntries - 1) + "]"));
    runOnASmallStack([&] {
      const std::expected<IndexValue, Error> value = denoter.index(last, {});
      ASSERT_TRUE(value.has_value()) << value.error().message;
      EXPECT_EQ(*value, IndexValue{Integer(static_cast<std::int64_t>(kEntries - 1))});
    });
  });
}

TEST(TableLookupDepthDeathTest, AScalarChainOfAnyLengthIsEvaluatedOnASmallStack) {
  test::expectChildSuccess([] {
    constexpr std::size_t kEntries = 100000;
    Formulas formulas;
    Context ctx;
    ExactExprs exprs(ctx, formulas);
    Names names;
    Names::Table table{.extents = {Integer(static_cast<std::int64_t>(kEntries))}, .entries = {}};
    table.entries.push_back(value_or_fail(parse_formula(formulas, "1/2")));
    for (std::size_t k = 1; k < kEntries; ++k) {
      table.entries.push_back(value_or_fail(parse_formula(formulas, "@u{" + std::to_string(k - 1) + "} + 1/2")));
    }
    names.tables.emplace("u", std::move(table));
    Denoter denoter(exprs, names);
    const ExprId last = value_or_fail(parse_formula(formulas, "@u{" + std::to_string(kEntries - 1) + "}"));
    runOnASmallStack([&] {
      const std::expected<XId, Error> value = denoter.scalar(last, {});
      ASSERT_TRUE(value.has_value()) << value.error().message;
      EXPECT_EQ(exprs.rational(*value), value_or_fail(Rational::fraction(Integer(kEntries), Integer(2))));
    });
  });
}

// A table whose entry reads itself, which the C++ interface allows (the compiler's verifier refuses it), has no value:
// its read is refused, naming the entries from the one read again to its read, and leaves the Denoter as it found it.
// Before, each read made a frame for the same entry again, with no charge, until memory ran out. A cycle through
// 100,000 entries is refused as soon as it closes, its message naming its length.
TEST(TableLookupDepthDeathTest, AnEntryThatReadsItselfIsRefusedWithTheEntriesOnItsWay) {
  test::expectChildSuccess([] {
    constexpr std::size_t kEntries = 100000;
    Formulas formulas;
    Context ctx;
    ExactExprs exprs(ctx, formulas);
    const auto read = [&](std::string_view text) { return value_or_fail(parse_formula(formulas, text)); };
    Names names;
    names.tables.emplace("t", Names::Table{.extents = {Integer(1)}, .entries = {read("@u[1] + 1")}});
    names.tables.emplace("u", Names::Table{.extents = {Integer(2)}, .entries = {read("0"), read("2 * @t[0]")}});
    names.tables.emplace("s", Names::Table{.extents = {Integer(1)}, .entries = {read("@s{0} + 1/2")}});
    names.tables.emplace("w", Names::Table{.extents = {Integer(1)}, .entries = {read("@w[0]")}});
    names.tables.emplace("v", Names::Table{.extents = {Integer(1)}, .entries = {read("5")}});
    Names::Table ring{.extents = {Integer(static_cast<std::int64_t>(kEntries))}, .entries = {}};
    ring.entries.push_back(read("@r[" + std::to_string(kEntries - 1) + "] + 1"));
    for (std::size_t k = 1; k < kEntries; ++k) {
      ring.entries.push_back(read("@r[" + std::to_string(k - 1) + "] + 1"));
    }
    names.tables.emplace("r", std::move(ring));
    Denoter denoter(exprs, names);
    const auto refused = [&](const auto &value, std::string_view way) {
      ASSERT_FALSE(value.has_value()) << way;
      EXPECT_EQ(value.error().code, ErrorCode::misuse) << value.error().message;
      EXPECT_NE(value.error().message.find(std::string("a table's entry reads itself: ") + std::string(way)),
                std::string::npos)
          << value.error().message;
    };
    runOnASmallStack([&] {
      refused(denoter.index(read("@w[0]"), {}), "w[0] reads w[0]");
      refused(denoter.index(read("@t[0]"), {}), "t[0] reads u[1] reads t[0]");
      refused(denoter.index(read("@u[1] + 3"), {}), "u[1] reads t[0] reads u[1]");
      refused(denoter.scalar(read("@s{0}"), {}), "s{0} reads s{0}");
      refused(denoter.scalar(read("@w[0] + 1/2"), {}), "w[0] reads w[0]");
      refused(denoter.lookup("w", std::vector{Integer(0)}), "w[0] reads w[0]");
      refused(denoter.index(read("@r[7]"), {}),
              "r[7] reads r[6] reads r[5] reads r[4] reads … 99994 more … reads r[9] reads r[8] reads r[7]");
      // nothing of a refused read stays: an entry read after it, and the same refusal again
      EXPECT_EQ(value_or_fail(denoter.index(read("@v[0] + @u[0]"), {})), IndexValue{Integer(5)});
      refused(denoter.index(read("@w[0]"), {}), "w[0] reads w[0]");
    });
  });
}

} // namespace
} // namespace marble::math
