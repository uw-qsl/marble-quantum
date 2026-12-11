// A rank-one table of long entries is charged for the exact arithmetic its state preparation does (math's
// ExactExprs::charge): the meter's steps follow the numbers. The work is asserted, never the time.

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class RankOneWorkTest : public CompileFixture {};

std::string table(const std::string &name, const std::vector<math::Integer> &values) {
  std::string entries;
  for (const math::Integer &v : values) {
    entries += (entries.empty() ? "\"" : ", \"") + v.text() + "\"";
  }
  return "    marble.table @" + name + " : scalar [\"" + std::to_string(values.size()) + "\"] = [" + entries + "]\n";
}

// A linear congruential generator's next value.
std::uint64_t next(std::uint64_t &state) {
  state = state * 6364136223846793005ULL + 1442695040888963407ULL;
  return state;
}

math::Integer long_odd(std::uint64_t &state, std::uint64_t bits) {
  math::Integer v(1);
  for (std::uint64_t i = 0; i < bits / 62; ++i) {
    v = v * math::Integer(static_cast<std::int64_t>(next(state) >> 2U)) + math::Integer(1);
  }
  return v;
}

TEST_F(RankOneWorkTest, TheStepsFollowTheNumbers) {
  constexpr std::uint64_t kN = 16;
  constexpr std::uint64_t kBits = 100'000;
  std::uint64_t rng = 7;
  std::vector<math::Integer> u;
  std::vector<math::Integer> v;
  for (std::uint64_t i = 0; i < kN; ++i) {
    u.push_back(long_odd(rng, kBits));
    v.push_back(long_odd(rng, kBits));
  }
  const std::string type = R"(!marble.matrix<["16"], ["16"]>)";
  const std::string text = "marble.program \"\" {\n" + table("u", u) + table("v", v) +
                           R"mb(    %0 = marble.comp "i", "j" (#marble.scalar<"@u{$i} * @v{$j}">) : )mb" + type +
                           "\n    marble.return %0 : " + type + "\n  }";
  const std::optional<compiler::ResultReport> h = report(text, {});
  ASSERT_TRUE(h.has_value()) << diagnostics_;
  EXPECT_TRUE(h->realization.starts_with("rank one")) << h->realization;
  // Cost.h in steps: the 2·16 squares of 100,000-bit numbers alone (n = 2·1563 limbs, 6·n·12 operations each)
  const std::uint64_t squares = 2 * kN * (6 * (2 * (1 + kBits / 64)) * 12) / 1'024;
  EXPECT_GE(work_.steps, squares);
}

} // namespace
} // namespace marble::compile::testing
