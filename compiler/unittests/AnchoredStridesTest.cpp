// Anchors at different strides under one family: X at 2r beside X at (r + 1) mod N and the like
// meet at some index, and a term whose two bits are one is the identity there. The distinctness check of the dense
// window holds only where the strides are equal; here no dense window is made (the frontier has none).

#include "AnchoredFixture.h"

namespace marble::compile::testing {
namespace {

// Σ_(r : Range N) [i == j xor (1 << a(r)) xor (1 << b(r))] on 2^bits, its bits positions the formulas give
std::string flips(const std::string &condition, const std::string &bits, const std::string &a, const std::string &b) {
  const std::string type = typeOf("2^(" + bits + ")");
  return "marble.program \"" + condition +
         "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"sum $1 : Range N. "
         "[$i == $j xor (1 << " +
         a + ") xor (1 << " + b + ")]\">) : " + type + "\n  marble.return %0 : " + type + "\n}";
}

class Strides : public AnchoredTest {
protected:
  // no result of the frontier is a dense window: the anchors of two strides meet at some index, and the window would
  // have called them distinct (the decline is the loader, whose circuit is the operator by construction)
  void expectNoWindow(const std::string &text, std::int64_t n) {
    const std::vector<compiler::ResultReport> frontier = frontierAt(text, {{"N", std::to_string(n)}});
    ASSERT_FALSE(frontier.empty()) << diagnostics_;
    for (const compiler::ResultReport &r : frontier) {
      EXPECT_EQ(r.realization.find("dense window"), std::string::npos) << "N = " << n << ": " << r.realization;
    }
  }
};

// both anchors are qubit 2 at r = 1: that term is the identity
TEST_F(Strides, TwoStridesMeetAtOneIndex) {
  for (const std::int64_t n : {3, 4}) {
    expectNoWindow(flips("N >= 3", "2 * N", "2 * $1", "($1 + 1) mod N"), n);
  }
}

// 3r and r + N meet at r = N/2
TEST_F(Strides, ThreeAndOneMeetAtHalf) {
  for (const std::int64_t n : {2, 4}) {
    expectNoWindow(flips("N >= 2", "3 * N", "3 * $1", "$1 + N"), n);
  }
}

// strides 2 and 1 on one register, meeting at r = 0
TEST_F(Strides, TwoAndOneMeetAtZero) {
  for (const std::int64_t n : {2, 3, 5}) {
    expectNoWindow(flips("N >= 2", "2 * N", "2 * $1", "$1"), n);
  }
}

} // namespace
} // namespace marble::compile::testing
