// The exact expressions of a transform's angles (ExactExpr.h): a shared sum (butterfly) is one node to everything that
// scales it, adds it or prints it, not its n leaves; and the identities that make an angle's value a number by its
// form: a root squared, a number out of a root, a factor shared by a quotient's two parts, a rotation's multiple.

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "TestUtil.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using testing::read;

class SharedSumsTest : public ::testing::Test {
protected:
  XId n(std::int64_t v) { return x.number(Rational(v)); }
  XId q(std::int64_t p, std::int64_t r) { return x.number(*Rational::fraction(Integer(p), Integer(r))); }
  // The Walsh–Hadamard butterflies of `leaves` values (a power of 2), the last stage's outputs.
  std::vector<XId> transform(std::uint64_t leaves) {
    std::vector<XId> w;
    w.reserve(leaves);
    for (std::uint64_t j = 0; j < leaves; ++j) {
      w.push_back(x.acos(q(static_cast<std::int64_t>(j) + 1, static_cast<std::int64_t>(leaves) + 1)));
    }
    for (std::uint64_t h = 1; h < leaves; h *= 2) {
      for (std::uint64_t i = 0; i < leaves; i += 2 * h) {
        for (std::uint64_t j = i; j < i + h; ++j) {
          const XId a = w[j];
          const XId b = w[j + h];
          w[j] = x.butterfly(a, b, false);
          w[j + h] = x.butterfly(a, b, true);
        }
      }
    }
    return w;
  }
  // An entry under the root: (1 + s/6)·(3/7 + s/11) / (3 + s/2), s = √(171 + 15·√89), positive by its form.
  XId radical() {
    const XId s = x.sqrt(x.add(n(171), x.mul(n(15), x.sqrt(n(89)))));
    const XId top = x.mul(x.add(n(1), x.mul(q(1, 6), s)), x.add(q(3, 7), x.mul(q(1, 11), s)));
    return x.quotient(top, x.add(n(3), x.mul(q(1, 2), s)));
  }

  Context ctx;
  Formulas formulas;
  ExactExprs x{ctx, formulas};
};

// A number times a transform's sum, a sum of two of them, a negation: a node or two each, where distributing them
// would flatten the sum into its 2^10 leaves (as the angle writer would, for each of n angles).
TEST_F(SharedSumsTest, AScaledSharedSumIsNotFlattened) {
  const std::vector<XId> w = transform(1024);
  const std::size_t before = x.size();
  const XId half = x.mul(q(1, 2), w[5]);
  const XId negated = x.sub(n(1), w[5]);
  const XId both = x.add(w[5], w[6]);
  EXPECT_LE(x.size() - before, 8U);
  EXPECT_EQ(x.node(half).args.size(), 2U);
  EXPECT_EQ(x.node(negated).args.size(), 2U);
  EXPECT_EQ(x.node(both).args.size(), 2U);
  // the value is the same, and an enclosure reads the graph once for all of them
  EXPECT_NEAR(x.approx(half).real(), 0.5 * x.approx(w[5]).real(), 1e-9);
  EXPECT_NEAR(x.approx(both).real(), x.approx(w[5]).real() + x.approx(w[6]).real(), 1e-9);
}

// Equal shared sums are one node, and a ± a folds: the butterfly of a value with itself.
TEST_F(SharedSumsTest, SharedSumsAreInternedAndFold) {
  const XId a = x.acos(q(1, 3));
  const XId b = x.acos(q(1, 5));
  EXPECT_EQ(x.butterfly(a, b, false), x.butterfly(a, b, false));
  EXPECT_NE(x.butterfly(a, b, false), x.add(a, b)); // a different node, an equal value
  EXPECT_EQ(x.equals(x.butterfly(a, b, false), x.add(a, b)), Truth::yes);
  EXPECT_EQ(x.butterfly(a, a, true), n(0));
  EXPECT_EQ(x.equals(x.butterfly(a, b, true), x.sub(a, b)), Truth::yes);
}

// A rotation's multiple of π/4 is given with its class: the file's writer reads it, and proves nothing again.
TEST_F(SharedSumsTest, ARotationClassCarriesItsQuarters) {
  for (const std::int64_t k : {0, 1, 3, -2, 7, 12}) {
    const RotationClass c = x.rotation(x.mul(q(k, 4), x.pi()));
    ASSERT_TRUE(c.decided) << k;
    EXPECT_EQ(c.quarters, std::optional(Integer(k))) << k;
  }
  // an angle whose form is not a multiple, 3π/4 as arccos(−1/√2), and a sum of arccos that cancels to one
  const XId third = x.acos(x.mul(n(-1), x.sqrt(q(1, 2))));
  const RotationClass c = x.rotation(third);
  EXPECT_EQ(c.rotation, Rotation::t);
  EXPECT_EQ(c.quarters, std::optional(Integer(3)));
  EXPECT_EQ(x.rotation(x.acos(q(1, 3))).rotation, Rotation::r);
}

// √a·√a = a for any a, a power of the root by pairs, and a quotient of roots: R00's loader entry √P / √(2·√P·√P) is
// 1/√2, so its arccos is π/4 and the angle −π/32 + (arccos + arccos)/16 is the number 0.
TEST_F(SharedSumsTest, ARootSquaredIsItsRadicand) {
  const XId p = radical();
  const XId root = x.sqrt(p);
  EXPECT_EQ(x.mul(root, root), p);
  EXPECT_EQ(x.equals(x.mul(std::vector<XId>{root, root, root}), x.mul(p, root)), Truth::yes);
  EXPECT_EQ(x.equals(x.mul(std::vector<XId>{root, root, root, root}), x.mul(p, p)), Truth::yes);
  const XId minus = n(-3); // the principal root of a negative radicand squares back too
  EXPECT_EQ(x.mul(x.sqrt(x.sub(minus, x.sqrt(n(5)))), x.sqrt(x.sub(minus, x.sqrt(n(5))))), x.sub(minus, x.sqrt(n(5))));
  EXPECT_EQ(x.sqrt(x.mul(n(4), p)), x.mul(n(2), root)); // a number out of the root
  EXPECT_EQ(x.equals(x.mul(x.sqrt(n(2)), x.sqrt(p)), x.sqrt(x.mul(n(2), p))), Truth::yes);
}

// A shared sum conjugated (a complex loader's real form) stays a node: its operands are real, so it is itself.
TEST_F(SharedSumsTest, AConjugatedSharedSumIsNotFlattened) {
  std::vector<XId> w; // real by their form: square roots of rationals
  w.reserve(1024);
  for (std::int64_t j = 0; j < 1024; ++j) {
    w.push_back(x.sqrt(n(j + 2)));
  }
  for (std::uint64_t h = 1; h < 1024; h *= 2) {
    for (std::uint64_t i = 0; i < 1024; i += 2 * h) {
      for (std::uint64_t j = i; j < i + h; ++j) {
        const XId a = w[j];
        const XId b = w[j + h];
        w[j] = x.butterfly(a, b, false);
        w[j + h] = x.butterfly(a, b, true);
      }
    }
  }
  // the conjugate of every one of the 1024 outputs: the graph's nodes once (a rebuilt node is a shared sum again), not
  // the leaves of each output's tree.
  const std::size_t before = x.size();
  for (const XId angle : w) {
    const XId c = x.conj(angle);
    EXPECT_TRUE(x.shared_sum(c) || x.node(c).op != XOp::add);
  }
  EXPECT_LE(x.size() - before, 4U * 1024 * 11);
  EXPECT_NEAR(x.approx(x.conj(w[5])).real(), x.approx(w[5]).real(), 1e-9);
  const std::size_t again = x.size();
  EXPECT_NE(x.conj(w[5]), XId{});
  EXPECT_EQ(x.size(), again); // memoized: nothing walked
}

// A product whose pair of roots gives back a radicand with roots of its own folds them too: √Y·√Y·√2 with Y = √2·π is
// Y·√2 = 2π, not √2·√2·π left unfolded.
TEST_F(SharedSumsTest, TheRootsOfARadicandAreFoldedToo) {
  const XId y = x.mul(x.sqrt(n(2)), x.pi());
  EXPECT_EQ(x.mul(std::vector<XId>{x.sqrt(y), x.sqrt(y), x.sqrt(n(2))}), x.mul(n(2), x.pi()));
}

TEST_F(SharedSumsTest, AFactorTheQuotientsPartsShareCancelsWhereItIsNonzero) {
  const XId p = radical();
  const XId root = x.sqrt(p);
  const XId entry = x.quotient(root, x.sqrt(x.mul(std::vector<XId>{n(2), root, root})));
  ASSERT_EQ(x.text(entry), "1/2 * sqrt(2)"); // 1/√2
  EXPECT_EQ(x.acos(entry), x.mul(q(1, 4), x.pi()));
  const XId a = x.add(x.mul(q(1, 6), x.sqrt(n(171))), n(1));
  EXPECT_EQ(x.mul(x.acos(entry), n(1)), x.mul(q(1, 4), x.pi()));
  // the angle of R00's block, a number
  const XId angle =
      x.add(std::vector<XId>{x.mul(q(-1, 32), x.pi()), x.mul(q(1, 16), x.acos(entry)), x.mul(q(1, 16), x.acos(entry))});
  EXPECT_EQ(x.is_zero(angle), Truth::yes);
  EXPECT_EQ(x.rotation(angle).rotation, Rotation::clifford);
  // a factor that is zero is not cancelled: (0·a) / (0·b) = 0, and a factor not decided nonzero stays
  EXPECT_EQ(x.quotient(x.mul(n(0), a), x.mul(n(0), root)), n(0));
  const XId zero = x.sub(x.sqrt(n(2)), x.sqrt(n(2)));
  EXPECT_EQ(x.quotient(x.mul(zero, a), x.mul(zero, root)), n(0));
  // a factor not closed, N − 1, is 0 at N = 1: it is not decided nonzero, and not cancelled
  const XId open = x.sub(x.size(read(ctx, "N", Sort::index)), n(1));
  EXPECT_NE(x.is_zero(open), Truth::no);
  const XId kept = x.quotient(x.mul(open, a), x.mul(open, root));
  EXPECT_EQ(x.node(kept).op, XOp::quotient);
  EXPECT_EQ(x.node(kept).args[0], x.mul(open, a));
  // a shared factor in just one part
  EXPECT_EQ(x.quotient(x.mul(root, a), root), a);
}

// The shared text of many angles over one graph (a transform's n angles, each a tree of n leaves): the sizes are read
// from one memo, and the trees printed together stay within the text budget, the rest marked as a text not printed.
TEST(SharedTextBudget, TreesPrintedTogetherStayWithinTheTextBudget) {
  const Budget budget{.value_size = 100'000, .text_size = 150};
  Context ctx(Domain(), budget);
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  std::vector<XId> w;
  w.reserve(64);
  for (std::uint64_t j = 0; j < 64; ++j) {
    w.push_back(x.acos(x.number(*Rational::fraction(Integer(static_cast<std::int64_t>(j) + 1), Integer(97)))));
  }
  for (std::uint64_t h = 1; h < 64; h *= 2) {
    for (std::uint64_t i = 0; i < 64; i += 2 * h) {
      for (std::uint64_t j = i; j < i + h; ++j) {
        const XId a = w[j];
        const XId b = w[j + h];
        w[j] = x.butterfly(a, b, false);
        w[j + h] = x.butterfly(a, b, true);
      }
    }
  }
  const ExactExprs::SharedText text = x.shared_text(w);
  ASSERT_EQ(text.roots.size(), 64U);
  std::uint64_t printed = 0;
  std::size_t marked = 0;
  for (std::size_t k = 0; k < w.size(); ++k) {
    if (text.roots[k].starts_with("<not printed")) {
      ++marked;
    } else {
      const std::optional<std::uint64_t> size =
          x.text_size(w[k]).tree.atMost(std::numeric_limits<std::uint64_t>::max());
      ASSERT_TRUE(size.has_value());
      printed += *size;
    }
  }
  EXPECT_LE(printed, budget.text_size);
  EXPECT_GT(marked, 0U);
}

TEST_F(SharedSumsTest, ClosedValuesKeepTheirValueAcrossArenas) {
  Context destinationContext;
  Formulas destinationFormulas;
  ExactExprs destination(destinationContext, destinationFormulas);
  const auto readDestination = [&](std::string_view source) {
    return testing::value_or_fail(destination.parse(source));
  };
  for (const std::string_view text :
       {"0", "-17/193", "3/19", "sqrt(2)", "exp(1) + pi", "alg[-2, 0, 0, 1; 0]", "2^100 - 1"}) {
    const XId oracle = readDestination(text);
    const XId copied = testing::value_or_fail(destination.adopt(x, testing::value_or_fail(x.parse(text))));
    EXPECT_EQ(destination.equals(copied, oracle), Truth::yes) << text;
  }
}

TEST_F(SharedSumsTest, AdoptingSharedExpressionsFollowsTheirWrittenGraph) {
  std::vector<std::uint64_t> work;
  for (const unsigned depth : {32U, 64U, 128U, 256U}) {
    XId a = x.pi();
    XId b = x.sqrt(n(2));
    for (unsigned level = 0; level < depth; ++level) {
      const XId left = x.butterfly(a, b, false);
      b = x.butterfly(a, b, true);
      a = left;
    }
    Context destinationContext;
    Formulas destinationFormulas;
    ExactExprs destination(destinationContext, destinationFormulas);
    const std::size_t before = destination.size();
    work.push_back(testing::steps_in(destinationContext, [&] {
      const XId copied = testing::value_or_fail(destination.adopt(x, a));
      EXPECT_TRUE(destination.shared_sum(copied));
    }));
    EXPECT_LE(destination.size() - before, 4 * depth + 8);
  }
  ASSERT_GT(work[2], 0U);
  EXPECT_LE(work[3], 3 * work[2]);
}

} // namespace
} // namespace marble::math
