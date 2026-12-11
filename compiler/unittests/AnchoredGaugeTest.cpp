// A digit of a second register raised or lowered under a family, beside a hop on a first (the gauge couplings):
// the family read as one dense window across the two registers,
// the circuit simulated against the operator by hand, the lemma's counts the circuit's.

#include "AnchoredFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// Σ_r x·([bit r of f = 0, bit r + 1 = 1]·raise + [1, 0]·lower), the fermion register f flipped at r and r + 1, the slot
// digit r (base `base`, `bits` bits) of the register l moved by `up` or `down`
std::string gauge(std::int64_t base, const std::string &up, const std::string &down) {
  const std::string b = std::to_string(base);
  const std::string digit = "$j.2 div " + b + " ^ $1 mod " + b;
  const auto map = [&](const std::string &moved) {
    return "[$i.2 == $j.2 - (" + digit + " * " + b + " ^ $1) + (((" + digit + ") " + moved + ") mod " + b + " * " + b +
           " ^ $1)]";
  };
  const std::string entry = "sum $1 : Range (N - 1). @x * [$i.1 == $j.1 xor 3 << $1] * ([$j.1 >> $1 & 1 == 0 and $j.1 "
                            ">> $1 + 1 & 1 == 1] * " +
                            map(up) + " + [$j.1 >> $1 & 1 == 1 and $j.1 >> $1 + 1 & 1 == 0] * " + map(down) + ")";
  const std::string slot = "2^(" + std::to_string(std::bit_width(static_cast<std::uint64_t>(base - 1))) + " * N - " +
                           std::to_string(std::bit_width(static_cast<std::uint64_t>(base - 1))) + ")";
  const std::string type = R"(!marble.matrix<["2^N", ")" + slot + R"("], ["2^N", ")" + slot + R"("]>)";
  return "marble.program \"N >= 2\" {\n  marble.const @x\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + entry +
         "\">) : " + type + "\n  marble.return %0 : " + type + "\n}";
}

Matrix oracle(std::int64_t n, std::int64_t base, double x) {
  return [=](const Value &row, const Value &col) -> std::complex<double> {
    double total = 0;
    for (std::int64_t r = 0; r + 1 < n; ++r) {
      std::int64_t weight = 1;
      for (std::int64_t k = 0; k < r; ++k) {
        weight *= base;
      }
      const std::int64_t digit = (col[1] / weight) % base;
      const bool up = !bitOf(col[0], r) && bitOf(col[0], r + 1);
      const bool down = bitOf(col[0], r) && !bitOf(col[0], r + 1);
      const std::int64_t moved = col[1] - (digit * weight) + ((((digit + (up ? 1 : base - 1)) % base)) * weight);
      if ((up || down) && row[0] == bitxor(col[0], pow2(r) * 3) && row[1] == moved) {
        total += x;
      }
    }
    return total;
  };
}

TEST_F(AnchoredTest, GaugeCouplingsAreADenseWindowAcrossTwoRegisters) {
  consts_ = {{"x", "5/2"}};
  for (const std::int64_t n : {2, 3, 4}) {
    const std::int64_t rows = pow2(n);
    const std::int64_t slots4 = pow2(2 * (n - 1));
    expectEncodesAt(gauge(4, "+ 1", "+ 4 - 1"), {{"N", n}}, {rows, slots4}, {rows, slots4}, oracle(n, 4, 2.5),
                    n == 2 ? std::vector<std::uint64_t>{} : std::vector<std::uint64_t>{0, 5, 77, 100, 127});
    const std::optional<compiler::ResultReport> r = report(gauge(4, "+ 1", "+ 4 - 1"), {{"N", std::to_string(n)}});
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), 2.5 * static_cast<double>(n - 1), 1e-8) << "N = " << n;
    EXPECT_NE(r->realization.find("dense window"), std::string::npos) << r->realization;
  }
}

// the lemma's counts the circuit's at N = 4 and 6, where the unary iteration's and the R terms are nonzero (a block of
// 2^32 entries at N = 6 is past the simulator: the counts are checked against the circuit, not its matrix)
TEST_F(AnchoredTest, TheGaugeLemmaCountsTheCircuitAtLargerN) {
  consts_ = {{"x", "5/2"}};
  for (const std::string n : {"4", "5", "6"}) {
    const std::optional<compiler::ResultReport> r = reportCounted(gauge(4, "+ 1", "+ 4 - 1"), {{"N", n}});
    ASSERT_TRUE(r.has_value());
    EXPECT_NE(r->realization.find("dense window"), std::string::npos) << "N = " << n;
  }
}

TEST_F(AnchoredTest, AnotherBaseOfTheSlot) {
  consts_ = {{"x", "5/2"}};
  expectEncodesAt(gauge(8, "+ 1", "+ 8 - 1"), {{"N", 2}}, {4, 8}, {4, 8}, oracle(2, 8, 2.5));
}

// the e-graph is the same at 100 sites and at 400, and the work grows no faster than the numbers' lengths (400's are
// 4 times 100's: expectWorkAsSmall's factor). At 1,000 sites the work that does not grow dominates the ratio, so the
// comparison is not made there.
TEST_F(AnchoredTest, TheGaugeWorkGrowsNoFasterThanItsNumbers) {
  consts_ = {{"x", "5/2"}};
  const std::string text = gauge(4, "+ 1", "+ 4 - 1");
  ASSERT_TRUE(report(text, {{"N", "100"}}).has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  ASSERT_TRUE(report(text, {{"N", "400"}}).has_value()) << diagnostics_;
  expectWorkAsSmall(smallWork);
}

// a digit map that is not a permutation is no window of this kind
TEST_F(AnchoredTest, ADigitMapThatIsNoPermutationIsDeclined) {
  consts_ = {{"x", "5/2"}};
  for (const compiler::ResultReport &r : frontierAt(gauge(4, "div 2", "div 2"), {{"N", "3"}})) {
    EXPECT_EQ(r.realization.find("dense window"), std::string::npos) << r.realization;
  }
}

} // namespace
} // namespace marble::compile::testing
