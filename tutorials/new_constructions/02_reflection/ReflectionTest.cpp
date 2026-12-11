// The reflection about the uniform vector, c·(I − 2·J/N), in several spellings and scales (a complex one too),
// simulated against the matrix written by hand at N = 2 to 16; the same entry with another constant is not a
// reflection; and at 2^40 rows the reflection is the headline at α = |c|.
#include <format>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class ReflectionTest : public CompileFixture {};

std::string program(std::string_view entry) {
  return std::format(R"mb(marble.program "n >= 1" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
  }})mb",
                     entry);
}

TEST_F(ReflectionTest, EachSpellingEncodesItsMatrix) {
  using namespace std::complex_literals;
  for (const auto &[entry, scale] : std::initializer_list<std::pair<std::string_view, std::complex<double>>>{
           {"[$i == $j] - 2 / 2 ^ n", 1.0},
           {"2 / 2 ^ n - [$i == $j]", -1.0},
           {"3 * [$i == $j] - 6 / 2 ^ n", 3.0},
           {"im * ([$i == $j] - 2 / 2 ^ n)", 1i}}) {
    for (const std::uint32_t n : {1U, 2U, 3U, 4U}) {
      SCOPED_TRACE(std::format("{} at n = {}", entry, n));
      const auto size = static_cast<std::int64_t>(std::uint64_t{1} << n);
      expectEncodesAt(program(entry), {{"n", n}}, {size}, {size}, [&](const Value &row, const Value &column) {
        return scale * ((row[0] == column[0] ? 1.0 : 0.0) - 2.0 / static_cast<double>(size));
      });
    }
  }
}

TEST_F(ReflectionTest, IdentityComparisonInBooleanPositions) {
  for (const auto entry : {"[$i == $j or $i == 0]", "[not ($j == $i)]", "if $i == $j then 3 else 2",
                           "[$i == $j] + [$i == $j and $j == 0]"}) {
    SCOPED_TRACE(entry);
    ASSERT_TRUE(report(program(entry), {{"n", "2"}})) << diagnostics_;
  }
}

TEST_F(ReflectionTest, TheHeadlineAtALargeSize) {
  const std::optional<compiler::ResultReport> found = report(program("2 / 2 ^ n - [$i == $j]"), {{"n", "40"}});
  ASSERT_TRUE(found);
  EXPECT_TRUE(found->realization.starts_with("reflection")) << found->realization;
  EXPECT_EQ(found->alpha.at, std::vector<std::string>{"1"});
  EXPECT_EQ(found->r.at, std::vector<std::string>{"0"});
  const std::optional<compiler::ResultReport> other = report(program("[$i == $j] - 1 / 2 ^ n"), {{"n", "40"}});
  ASSERT_TRUE(other);
  EXPECT_EQ(other->realization.find("reflection"), std::string::npos) << other->realization;
}

} // namespace
} // namespace marble::compile::testing
