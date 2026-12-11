// The fallback with no symbolic bound: a piece whose
// values have no bound by their form (a quotient by a value that is not fixed, the log of a value that may be near 0,
// a negative power of such a value) is built by the per-value loader (or the entry loader over it) at α found by
// lowering, the largest modulus of the values it writes, exactly. Each program at several sizes, every column
// simulated against its matrix at that α; the report's α "unknown" where no circuit is written; and its α the exact
// maximum, inside a sum too (whose prepare angle reads it).

#include <cmath>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class FoundBoundTest : public CompileFixture {
protected:
  // The headline's α at each size, as the report gives it, lowered or not.
  std::vector<std::string> alphaAt(const std::string &text, const std::vector<std::int64_t> &sizes, bool lower,
                                   bool *found = nullptr) {
    Request request = at(sizes);
    request.lower = lower;
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    const compiler::ResultReport &h = (*c)->report().frontier.front();
    if (found != nullptr) {
      *found = h.alphaFound;
    }
    return h.alpha.at;
  }
};

std::string diagonal(const std::string &weight) {
  return R"mb(marble.program "N >= 2" {
  %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * )mb" +
         weight + R"mb(">) : !marble.matrix<["N"], ["N"]>
  marble.return %0 : !marble.matrix<["N"], ["N"]>
})mb";
}

// The three kinds of value with no bound by their form, every column simulated at the α found.
TEST_F(FoundBoundTest, ValuesWithNoBoundByTheirForm) {
  struct Case {
    std::string weight;
    std::function<double(std::int64_t)> value;
  };
  const std::vector<Case> cases{
      {.weight = "1 / ($i - 2.5)", .value = [](std::int64_t i) { return 1 / (static_cast<double>(i) - 2.5); }},
      {.weight = "log($i * 0.25 + 0.125)",
       .value = [](std::int64_t i) { return std::log(static_cast<double>(i) * 0.25 + 0.125); }},
      {.weight = "($i - 1.5)^(0 - 2)",
       .value = [](std::int64_t i) { return std::pow(static_cast<double>(i) - 1.5, -2); }},
  };
  for (const Case &c : cases) {
    expectEncodes(diagonal(c.weight), {2, 3, 5}, {"N"}, {"N"},
                  [&](const Value &i, const Value &j) { return i == j ? std::complex<double>(c.value(i[0])) : 0.0; });
    bool found = false;
    const std::vector<std::string> lowered = alphaAt(diagonal(c.weight), {2, 3, 5}, true, &found);
    EXPECT_TRUE(found) << c.weight;
    for (std::size_t k = 0; k < lowered.size(); ++k) {
      EXPECT_NE(lowered[k], "unknown") << c.weight << " at " << k;
    }
    EXPECT_EQ(alphaAt(diagonal(c.weight), {2, 3}, false), (std::vector<std::string>{"unknown", "unknown"})) << c.weight;
  }
}

// α is the largest modulus exactly: 1/(i − 2.5) at N = 5 is 2 (i = 2 and 3), at N = 2 it is 2/3.
TEST_F(FoundBoundTest, TheLargestModulusExactly) {
  EXPECT_EQ(alphaAt(diagonal("1 / ($i - 2.5)"), {2, 5}, true), (std::vector<std::string>{"2/3", "2"}));
}

// A member of a sum: the prepare's angle reads the found α, which lowering has before it writes it.
TEST_F(FoundBoundTest, InASum) {
  const std::string text = R"mb(marble.program "N >= 2" {
  %0 = marble.comp "i", "j" (#marble.scalar<"1 / ($i - $j + 0.5)">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
  %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %2 : !marble.matrix<["N"], ["N"]>
})mb";
  expectEncodes(text, {2, 3, 4}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
    return std::complex<double>(1 / (static_cast<double>(i[0] - j[0]) + 0.5) + (i == j ? 1.0 : 0.0));
  });
}

} // namespace
} // namespace marble::compile::testing
