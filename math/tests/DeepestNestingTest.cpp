// The readers bound the levels of nesting they read (Store.h: kMaxDepth for a value's symbols, kMaxFormulaDepth for a
// formula's tree and an exact expression; the polynomial reader's own count follows from kMaxDepth), and the printers
// walk what the readers build as deep. The readers, and the walkers tested here after them, read each level on one
// explicit stack (TraversalFrame.h): the deepest text of each way of nesting is read, printed and read back on a small
// stack, in a child process, and one level more is refused, never a crash.

#include <array>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <pthread.h>

#include <gtest/gtest.h>

#include "IsolatedTest.h"
#include "Metered.h"
#include "Store.h"
#include "TestUtil.h"
#include "marble/math/Context.h"
#include "marble/math/Decide.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"
#include "marble/math/ThreadCaches.h"

// A sanitizer's build, where the compiler says so (GCC's and Clang's macros, Clang's __has_feature).
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define MARBLE_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define MARBLE_TEST_SANITIZED 1
#endif
#endif
// A build users run: without assertions (NDEBUG, the standard's), optimized (__OPTIMIZE__, where the compiler defines
// it) and without a sanitizer. A build that cannot be told so is taken as any other.
#if defined(NDEBUG) && defined(__OPTIMIZE__) && !defined(MARBLE_TEST_SANITIZED)
#define MARBLE_TEST_BUILD_USERS_RUN 1
#endif

namespace marble::math {
namespace {

using detail::kMaxDepth;
using detail::kMaxFormulaDepth;
using testing::value_or_fail;

constexpr std::size_t kMebibyte = std::size_t{1} << 20U;
// The default stack of a main thread on Linux and macOS, the platforms MARBLE is built for. marble_math reads on its
// caller's thread.
constexpr std::size_t kDefaultMainThreadStack = 8 * kMebibyte;
// The stack within which the deepest text a reader accepts must be read. A build users run gets half the default
// main-thread stack of Linux and macOS: the other half is the host's. Any other build (a sanitizer's, one with
// assertions or without optimization, one this file cannot classify) has frames larger by a factor that depends on the
// build, and gets the whole default main-thread stack of Linux and macOS.
// The formula reader and the polynomial reader read without native recursion, and are tested on a small stack.
#if defined(MARBLE_TEST_BUILD_USERS_RUN)
constexpr std::size_t kStackBudget = kDefaultMainThreadStack / 2;
#else
constexpr std::size_t kStackBudget = kDefaultMainThreadStack;
#endif

// A secondary thread's stack on macOS, the least stack a platform MARBLE is built for gives a thread: what a reader
// without native recursion reads its deepest text within, in any build.
constexpr std::size_t kSmallStack = std::size_t{512} << 10U;

// Runs `body` to its end on a new thread whose stack is `stack` long (POSIX threads, as the compiler's own deep work
// runs: Support/DeepNesting.h).
void run_within_the_stack_budget(std::function<void()> body, std::size_t stack = kStackBudget) {
  pthread_attr_t attributes;
  ASSERT_EQ(pthread_attr_init(&attributes), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attributes, stack), 0);
  pthread_t thread{};
  const auto run = [](void *function) -> void * {
    (*static_cast<std::function<void()> *>(function))();
    release_number_caches_of_this_thread(); // per thread, freed only by the thread that made them
    return nullptr;
  };
  ASSERT_EQ(pthread_create(&thread, &attributes, run, &body), 0);
  EXPECT_EQ(pthread_join(thread, nullptr), 0);
  EXPECT_EQ(pthread_attr_destroy(&attributes), 0);
}

std::string repeated(std::string_view part, std::size_t times) {
  std::string out;
  for (std::size_t i = 0; i < times; ++i) {
    out += part;
  }
  return out;
}

// One way of nesting a text a level deeper, and the deepest level count its reader accepts.
struct Nesting {
  std::string_view construct;
  std::function<std::string(std::size_t levels)> text;
  std::size_t deepest;
};

// Every way of nesting of the formula reader (FormulaReader.h): the reader reads kMaxFormulaDepth levels, and formula()
// builds a tree kMaxFormulaDepth deep, so a construct that makes a node per level reaches one level fewer (the leaf is
// the tree's first level), and two fewer over the condition $i == 0. The reader reads on its explicit stack, so the
// deepest text is read, printed and read back on a small stack (512 KiB), in a child process where an overflow fails
// this test alone; before, it needed up to 1.2 MB.
TEST(DeepestNestingDeathTest, EveryFormulaIsReadOnASmallStack) {
  const std::vector<Nesting> nestings = {
      {.construct = "parentheses",
       .text = [](std::size_t n) { return repeated("(", n) + "$i" + repeated(")", n); },
       .deepest = kMaxFormulaDepth},
      {.construct = "calls",
       .text = [](std::size_t n) { return repeated("exp(", n) + "$i" + repeated(")", n); },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "lookups",
       .text = [](std::size_t n) { return repeated("@t[", n) + "$i" + repeated("]", n); },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "signs",
       .text = [](std::size_t n) { return repeated("-", n) + "$i"; },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "exponents",
       .text = [](std::size_t n) { return repeated("$i ^ ", n) + "$i"; },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "binders",
       .text = [](std::size_t n) { return repeated("sum $k : Range N. ", n) + "$k"; },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "brackets",
       .text = [](std::size_t n) { return repeated("[", n) + "$i == 0" + repeated("] == 0", n - 1) + "]"; },
       .deepest = kMaxFormulaDepth - 1},
      // the bracket around them is a level
      {.construct = "parenthesized conditions",
       .text = [](std::size_t n) { return "[" + repeated("(", n) + "$i == 0" + repeated(")", n) + "]"; },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "negations",
       .text = [](std::size_t n) { return "[" + repeated("not ", n) + "$i == 0]"; },
       .deepest = kMaxFormulaDepth - 2},
      {.construct = "branches",
       .text = [](std::size_t n) { return repeated("if $i == 0 then ", n) + "$i" + repeated(" else 0", n); },
       .deepest = kMaxFormulaDepth - 2},
  };
  test::expectChildSuccess([&] {
    run_within_the_stack_budget(
        [&] {
          for (const Nesting &nesting : nestings) {
            Formulas formulas;
            const std::expected<ExprId, Error> deepest = parse_formula(formulas, nesting.text(nesting.deepest));
            ASSERT_TRUE(deepest.has_value()) << nesting.construct << ": " << deepest.error().message;
            EXPECT_EQ(value_or_fail(parse_formula(formulas, text(formulas, *deepest))), *deepest) << nesting.construct;
            const std::expected<ExprId, Error> deeper = parse_formula(formulas, nesting.text(nesting.deepest + 1));
            ASSERT_FALSE(deeper.has_value()) << nesting.construct;
            EXPECT_NE(deeper.error().message.find("nests deeper"), std::string::npos) << deeper.error().message;
          }
        },
        kSmallStack);
  });
}

// Every way of nesting of the polynomial reader (Parse.cpp): it reads 2 kMaxDepth + 3 levels (PolyReader.h), the leaf
// one of them; operations and binders build symbols, which nest kMaxDepth deep (2^(n + 1) is two levels of them: the
// power and its exponent's parameter). The deepest value prints as the reader's deepest text: each argument negated.
// The reader reads on its explicit stack: the deepest text is read, printed and read back on a small stack (512 KiB),
// in a child process where an overflow fails this test alone.
TEST(DeepestNestingDeathTest, EveryPolynomialIsReadOnASmallStack) {
  const std::vector<Nesting> nestings = {
      {.construct = "parentheses",
       .text = [](std::size_t n) { return repeated("(", n) + "N" + repeated(")", n); },
       .deepest = (2 * kMaxDepth) + 2},
      {.construct = "signs",
       .text = [](std::size_t n) { return repeated("-", n) + "N"; },
       .deepest = (2 * kMaxDepth) + 2},
      {.construct = "exponents",
       .text = [](std::size_t n) { return repeated("1^", n) + "1"; },
       .deepest = (2 * kMaxDepth) + 2},
      {.construct = "operations",
       .text = [](std::size_t n) { return repeated("mod(-", n) + "2^(n + 1)" + repeated(", 3)", n); },
       .deepest = kMaxDepth - 2},
      // calls whose arguments are numbers fold as they are read, so they build no symbol and nest as deep as the reader
      // reads: its costliest accepted text
      {.construct = "folded calls",
       .text = [](std::size_t n) { return repeated("mod(", n) + "1" + repeated(", 3)", n); },
       .deepest = (2 * kMaxDepth) + 2},
      {.construct = "binders",
       .text = [](std::size_t n) { return repeated("isum[1](0 - ", n) + "N" + repeated(")", n); },
       .deepest = kMaxDepth - 1},
  };
  test::expectChildSuccess([&] {
    run_within_the_stack_budget(
        [&] {
          for (const Nesting &nesting : nestings) {
            Context ctx;
            const std::expected<PolyId, Error> deepest = ctx.parse(nesting.text(nesting.deepest));
            ASSERT_TRUE(deepest.has_value()) << nesting.construct << ": " << deepest.error().message;
            EXPECT_EQ(value_or_fail(ctx.parse(ctx.text(*deepest))), *deepest) << nesting.construct;
            Context refusing; // a refusal ends its Context's compilation
            const std::expected<PolyId, Error> deeper = refusing.parse(nesting.text(nesting.deepest + 1));
            ASSERT_FALSE(deeper.has_value()) << nesting.construct;
            EXPECT_NE(deeper.error().message.find("nests deeper"), std::string::npos) << deeper.error().message;
          }
        },
        kSmallStack);
  });
}

// Every way of nesting of the exact expressions' reader (ExactParse.cpp): kMaxFormulaDepth levels, the leaf one of
// them, and one more refused. The reader reads on its explicit stack: the deepest text is read, printed and read back
// on a small stack (512 KiB), in a child process where an overflow fails this test alone.
TEST(DeepestNestingDeathTest, EveryExactExpressionIsReadOnASmallStack) {
  const std::vector<Nesting> nestings = {
      {.construct = "parentheses",
       .text = [](std::size_t n) { return repeated("(", n) + "1" + repeated(")", n); },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "signs",
       .text = [](std::size_t n) { return repeated("-", n) + "1"; },
       .deepest = kMaxFormulaDepth - 1},
      {.construct = "calls",
       .text = [](std::size_t n) { return repeated("abs(", n) + "2" + repeated(")", n); },
       .deepest = kMaxFormulaDepth - 1},
  };
  // each one's value: 1, (−1)^levels, and |…|2| = 2
  const std::array values = {Rational(1), Rational((kMaxFormulaDepth - 1) % 2 == 0 ? 1 : -1), Rational(2)};
  test::expectChildSuccess([&] {
    run_within_the_stack_budget(
        [&] {
          for (std::size_t k = 0; k < nestings.size(); ++k) {
            const Nesting &nesting = nestings[k];
            Context ctx;
            Formulas formulas;
            ExactExprs exprs(ctx, formulas);
            const std::expected<XId, Error> deepest = exprs.parse(nesting.text(nesting.deepest));
            ASSERT_TRUE(deepest.has_value()) << nesting.construct << ": " << deepest.error().message;
            EXPECT_EQ(exprs.rational(*deepest), values[k]) << nesting.construct;
            EXPECT_EQ(value_or_fail(exprs.parse(exprs.text(*deepest))), *deepest) << nesting.construct;
            const std::expected<XId, Error> deeper = exprs.parse(nesting.text(nesting.deepest + 1));
            ASSERT_FALSE(deeper.has_value()) << nesting.construct;
            EXPECT_NE(deeper.error().message.find("levels of nesting"), std::string::npos) << deeper.error().message;
          }
        },
        kSmallStack);
  });
}

// The canonical order of two values nested kMaxDepth deep that differ only at the bottom: the comparison walks down
// every level, on the explicit stack (Order.cpp). Before, it needed 57 to 66 KB of native stack; it is run on a stack
// of 32 KiB, a sixteenth of the smallest a platform gives a thread, in a child process.
TEST(DeepestNestingDeathTest, TheDeepestValuesAreOrderedOnASixteenthOfASmallStack) {
  test::expectChildSuccess([&] {
    Context ctx;
    const std::size_t n = kMaxDepth - 2;
    const PolyId lower = value_or_fail(ctx.parse(repeated("mod(-", n) + "2^(n + 1)" + repeated(", 3)", n)));
    const PolyId higher = value_or_fail(ctx.parse(repeated("mod(-", n) + "2^(n + 2)" + repeated(", 3)", n)));
    run_within_the_stack_budget(
        [&] {
          EXPECT_TRUE(ctx.compare(lower, higher) < 0);
          EXPECT_TRUE(ctx.compare(higher, lower) > 0);
          EXPECT_TRUE(ctx.compare(lower, lower) == 0);
        },
        kSmallStack / 16);
  });
}

// conj pushed through the deepest formula as it is read (FormulaReal.cpp: conjugated): conj(exp(exp(...i...))) is
// exp(exp(...−i...)), the conjugate of every level asked of an explicit stack. Before, 2.4 KB of native stack a level.
TEST(DeepestNestingDeathTest, TheConjugateOfTheDeepestFormulaIsPushedOnASmallStack) {
  test::expectChildSuccess([&] {
    Formulas formulas;
    std::size_t levels = kMaxFormulaDepth;
    const auto conjugate = [](std::size_t n) { return "conj(" + repeated("exp(", n) + "im" + repeated(")", n) + ")"; };
    const auto pushed = [](std::size_t n) { return repeated("exp(", n) + "-im" + repeated(")", n); };
    for (; levels > 1 && !parse_formula(formulas, pushed(levels)).has_value(); --levels) {
    }
    const ExprId expected = value_or_fail(parse_formula(formulas, pushed(levels)));
    run_within_the_stack_budget([&] { EXPECT_EQ(value_or_fail(parse_formula(formulas, conjugate(levels))), expected); },
                                kSmallStack);
  });
}

// The opaque atoms' rules that call one another a fixed number of times (Opaque.cpp): a floor of a fraction over a
// constant and a shift by an amount of decided sign each build a div, which builds no floor and no shift. Driven to
// that bound on a stack of 32 KiB, a sixteenth of a small one.
TEST(DeepestNestingDeathTest, TheOpaqueRulesStopAfterAFixedNumberOfLevels) {
  test::expectChildSuccess([&] {
    Context ctx;
    const PolyId n = value_or_fail(ctx.parse("n", Sort::index));
    const PolyId half = value_or_fail(ctx.parse("n / 2"));
    const PolyId expected = value_or_fail(ctx.parse("div(n, 2)", Sort::index));
    detail::Meter &meter = detail::meter_of(ctx);
    run_within_the_stack_budget(
        [&] {
          const std::array floor_args = {half};
          EXPECT_EQ(value_or_fail(detail::opaque_within(ctx, OpaqueOp::floor, floor_args, {}, meter)), expected);
          const std::array shift_args = {n, ctx.constant(Rational(1))};
          EXPECT_EQ(value_or_fail(detail::opaque_within(ctx, OpaqueOp::shr, shift_args, {}, meter)), expected);
        },
        kSmallStack / 16);
  });
}

// The decider's proof through atoms (step 5b: AtomBounds.h) on the deepest value whose atoms' ranges each read the
// next atom's: n - 1 - div(...div(n, 2)..., 2), each div's end proved by the quick range of the div it holds, one level
// of the proof a level of the value, on the explicit stack. Mixed in sign (-1 at n = 0), so not proved at least 0.
// Before, 572 KB of native stack in a build users run and 610 KB with assertions, past a small stack (512 KiB), here
// in a child process.
TEST(DeepestNestingDeathTest, TheQuickRangesOfTheDeepestAtomsAreReadOnASmallStack) {
  test::expectChildSuccess([&] {
    Context ctx;
    ASSERT_TRUE(ctx.param("n").has_value());
    const std::size_t levels = kMaxDepth - 1;
    const PolyId e = value_or_fail(ctx.parse("n - 1 - " + repeated("div(", levels) + "n" + repeated(", 2)", levels)));
    run_within_the_stack_budget([&] { EXPECT_EQ(value_or_fail(nonneg(ctx, e)), Tri::unknown); }, kSmallStack);
  });
}

// The decider's proofs through atoms nested as deep as a value's atoms: in div(n, pow(2, div(n, pow(2, ...)) - 1)),
// each div's divisor is proved at least 1 inside the proof that needs it, which proves the pow's exponent at least 0
// inside its own (two nested proofs a level), each on the explicit stack. Before, 560 KB of native stack in a build
// users run and 596 KB with assertions, past a small stack (512 KiB), here in a child process.
TEST(DeepestNestingDeathTest, TheDecidersNestedProofsThroughTheDeepestAtomsRunOnASmallStack) {
  test::expectChildSuccess([&] {
    Context ctx;
    ASSERT_TRUE(ctx.param("n").has_value());
    const std::size_t levels = (kMaxDepth - 1) / 2; // a div and a pow a level
    const PolyId e = value_or_fail(ctx.parse(repeated("div(n, pow(2, ", levels) + "n" + repeated(") - 1)", levels)));
    run_within_the_stack_budget([&] { EXPECT_EQ(value_or_fail(nonneg(ctx, e)), Tri::true_); }, kSmallStack);
  });
}

std::uint64_t enclosure_work(std::size_t depth) {
  Context ctx;
  Formulas formulas;
  ExactExprs expressions(ctx, formulas);
  XId value = expressions.number(Rational(2));
  for (std::size_t level = 0; level < depth; ++level) {
    value = expressions.exp(value);
  }
  // The exponentials need not have an enclosure at the requested precision.
  (void)expressions.evaluable(value);
  return expressions.enclosures_made();
}

TEST(DeepExactValueDeathTest, EnclosureWorkIsLinearInTheNumberOfNodes) {
  EXPECT_EXIT(
      {
        constexpr std::size_t depth = 100'000;
        const std::uint64_t shallow = enclosure_work(depth / 2);
        const std::uint64_t deep = enclosure_work(depth);
        std::_Exit(shallow != 0 && deep > shallow && deep <= 3 * shallow ? EXIT_SUCCESS : EXIT_FAILURE);
      },
      ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

} // namespace
} // namespace marble::math
