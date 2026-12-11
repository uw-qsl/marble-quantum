// The certificate's reader of exact expressions as quotients of polynomials (RationalFunction.h): a node shared by
// several parents is read once, and the reading is charged whether or not the Context's memo answers its products. A
// chain of k sums whose two terms each read the sum below, c_j = (N − 1)·c_(j−1) + (N + 1)·c_(j−1), is a DAG of about
// 3k nodes whose tree has 2^k paths: the form of a witness pushed through k factors of a·I − D has such coefficients
// (a sum times a non-number is not distributed by ExactExprs).

#include <cstdint>
#include <optional>
#include <tuple>

#include <gtest/gtest.h>

#include "Certify/Failures.h"
#include "Certify/RationalFunction.h"
#include "marble/math/Context.h"
#include "marble/math/Domain.h"
#include "marble/math/ExactExpr.h"

namespace marble::certify {
namespace {

using math::Integer;
using math::PolyId;
using math::Rational;
using math::XId;

struct World {
  math::Context ctx{*math::Domain::parse("N >= 1")};
  math::Formulas formulas;
  math::ExactExprs x{ctx, formulas};
  PolyId n = ctx.symbol(*ctx.param("N"));
  Failures failures;

  // c_k of the chain above, from c_0 = N: (2N)^k·N as a value
  XId nested(int k) {
    const XId size = x.size(n);
    const XId below = x.add(size, x.number(Rational(-1)));
    const XId above = x.add(size, x.number(Rational(1)));
    XId c = size;
    for (int j = 0; j < k; ++j) {
      c = x.add(x.mul(below, c), x.mul(above, c));
    }
    return c;
  }
  Rational at(PolyId p, std::int64_t value) {
    math::Assignment a;
    a.set(*ctx.param("N"), Integer(value));
    return *ctx.evaluate(p, a);
  }
  // the steps the reading of e by a new reader is charged, its reading through out
  std::uint64_t charged(XId e, std::optional<Fraction> &out) {
    ctx.settle_work();
    const std::uint64_t before = ctx.work_spent();
    FractionReader reader(x, failures);
    out = reader.read(e);
    ctx.settle_work();
    return ctx.work_spent() - before;
  }
};

// c_48's tree has 2^48 paths, and the reader reads its 3·48 nodes once each: (2N)^48·N, at N = 3 the number 6^48·3.
TEST(FractionReaderTest, ASharedNodeIsReadOnce) {
  World w;
  std::optional<Fraction> f;
  std::ignore = w.charged(w.nested(48), f);
  ASSERT_TRUE(f.has_value());
  Rational expected(3);
  for (int j = 0; j < 48; ++j) {
    expected = expected * Rational(6);
  }
  EXPECT_TRUE(w.at(f->num, 3) == expected * w.at(f->den, 3));
  EXPECT_FALSE(w.failures.first().has_value());
}

// The second reading of an expression finds every product in the Context's memo, which charges nothing; the reader
// still charges its reading, and more for a larger expression.
TEST(FractionReaderTest, AReadingIsChargedWhereTheMemoAnswersItsProducts) {
  World w;
  const XId small = w.nested(12);
  const XId large = w.nested(48);
  std::optional<Fraction> f;
  std::ignore = w.charged(small, f);
  std::ignore = w.charged(large, f);
  const std::uint64_t again = w.charged(small, f);
  ASSERT_TRUE(f.has_value());
  const std::uint64_t againLarge = w.charged(large, f);
  ASSERT_TRUE(f.has_value());
  EXPECT_GT(again, 0U);
  EXPECT_GT(againLarge, again);
}

} // namespace
} // namespace marble::certify
