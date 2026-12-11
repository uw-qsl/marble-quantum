// A size that counts bits, at 2^100: the register of 2^(2^100) values is never built. The
// target is sized as an expression (a power past the bits budget stays open), α is priced and reported exact, the costs
// are valued by the power's exponent as a number's would be (T = 4b − 4: w(2^b) is b), the verdicts are decided from
// the forms; and the work (the e-graph, marble_math's steps) is the same at 2^8 and 2^100.

#include <string>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

constexpr const char *kBits100 = "1267650600228229401496703205376"; // 2^100, the bits of a register of 2^(2^100)
constexpr std::uint64_t kWidthOfBits100 = 101;                      // the bits of that number

// A shift by one, scaled by the const @c, on Qubits b: α = |@c|.
const std::string kShift = R"mb(marble.program "b >= 1" {
  marble.const @c
  %0 = marble.comp "i", "j" (#marble.scalar<"@c * [$i == $j + 1]">) : !marble.matrix<["2^b"], ["2^b"]>
  marble.return %0 : !marble.matrix<["2^b"], ["2^b"]>
})mb";

class ReportOnlyTest : public CompileFixture {
protected:
  ReportOnlyTest() { consts_ = {{"c", "3/2"}}; }
  // kShift compiled at b, lowering off; null (and a failure) where it does not compile.
  std::unique_ptr<Compiled> built(const std::string &b) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"b", b}});
    std::optional<std::unique_ptr<Compiled>> c = compile(kShift, request);
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return nullptr;
    }
    return std::move(*c);
  }
};

TEST_F(ReportOnlyTest, ARegisterOf2ToThe2To100ValuesIsSizedAsAnExpression) {
  const std::unique_ptr<Compiled> compiled = built(kBits100);
  ASSERT_NE(compiled, nullptr);
  const compiler::Report &report = compiled->report();
  ASSERT_FALSE(report.frontier.empty());
  const compiler::ResultReport &head = report.frontier.front();
  EXPECT_EQ(head.alpha.at.front(), "3/2") << "α is exact where the costs are past a budget";
  EXPECT_EQ(head.alpha.decimal.front(), "1.500000000");
  EXPECT_FALSE(head.t.expression.empty());
  EXPECT_EQ(head.t.at.front(), "5070602400912917605986812821500") << "T = 4b − 4, polylog in the size: a value";
  EXPECT_NE(head.qubits.at.front(), compiler::kUnknown);
  EXPECT_TRUE(report.refusals.empty());
}

// The pieces whose matches reach 2^(2^100): the identity, a shift modulo the register and a parity mask, on Qubits b
// at b = 2^100. Deciding whether a size is bounded below is asked in its own scope, so a size too large to evaluate has
// no known least value there, and nothing else is refused. Each compiles, α exact, the work that of b = 8.
TEST_F(ReportOnlyTest, TheIdentityAShiftAndAParityMaskAreSizedAsExpressions) {
  consts_.clear(); // these programs have none
  const std::string type = R"(!marble.matrix<["2^b"], ["2^b"]>)";
  for (const auto &[weight, alpha] : {std::pair<std::string, std::string>{"[$i == $j]", "1"},
                                      {"[$i == ($j - 1) mod 2 ^ b]", "1"},
                                      {"[$j mod 2 == 1] * [$i == $j]", "1"},
                                      {"[$i == $j] - 2 * [$i == ($j + 1) mod 2 ^ b]", "3"}}) {
    std::string text = R"(marble.program "b >= 1" {
  %0 = marble.comp "i", "j" (#marble.scalar<")";
    text += weight;
    text += R"(">) : )";
    text += type;
    text += "\n  marble.return %0 : ";
    text += type;
    text += "\n}";
    Compiled::Work small;
    for (const std::string &b : {std::string("3"), std::string(kBits100)}) {
      Request request;
      request.lower = false;
      request.targets.push_back({{"b", b}});
      std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
      ASSERT_TRUE(c.has_value()) << weight << " at " << b << ": " << diagnostics_;
      const compiler::Report &report = (*c)->report();
      ASSERT_FALSE(report.frontier.empty()) << weight << " at " << b;
      EXPECT_EQ(report.frontier.front().alpha.at.front(), alpha) << weight << " at " << b;
      EXPECT_TRUE(report.refusals.empty()) << weight << " at " << b;
      if (b == "3") {
        small = (*c)->work();
      } else {
        work_ = (*c)->work();
        expectWorkAsSmall(small);
      }
    }
  }
}

TEST_F(ReportOnlyTest, TheWorkIsTheSameAt2To8AndAtTheBitsOf2To100) {
  std::unique_ptr<Compiled> compiled = built("8");
  ASSERT_NE(compiled, nullptr);
  const Compiled::Work small = compiled->work();
  compiled.reset(); // one compilation lives in a context at a time
  compiled = built(kBits100);
  ASSERT_NE(compiled, nullptr);
  work_ = compiled->work();
  expectWorkAsSmall(small);
  EXPECT_LE(work_.bits, small.bits + 4 * kWidthOfBits100) << "the largest number grows with the bits of b";
}

TEST_F(ReportOnlyTest, TheReportHoldsTheWork) {
  const std::unique_ptr<Compiled> compiled = built("8");
  ASSERT_NE(compiled, nullptr);
  const Compiled::Work now = compiled->work();
  const compiler::Work &reported = compiled->report().work;
  EXPECT_EQ(reported.classes, now.classes);
  EXPECT_EQ(reported.nodes, now.nodes);
  EXPECT_EQ(reported.steps, now.steps);
  EXPECT_GT(reported.bits, 0U);
}

} // namespace
} // namespace marble::compile::testing
