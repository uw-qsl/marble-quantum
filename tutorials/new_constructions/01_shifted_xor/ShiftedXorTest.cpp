// The shifted xor in its two orientations, at several widths and shifts, simulated against the permutation written by
// hand; and at 2^40 rows its circuit is the headline, α = 1 with no T gate and no rotation.
#include <format>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class ShiftedXorTest : public CompileFixture {};

std::string program(std::string_view entry) {
  return std::format(R"mb(marble.program "n >= 1" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"{}">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
  }})mb",
                     entry);
}

TEST_F(ShiftedXorTest, BothOrientationsEncodeTheirPermutation) {
  for (const unsigned shift : {1U, 2U}) {
    for (const bool mirror : {false, true}) {
      const std::string entry =
          mirror ? std::format("[$j == $i xor $i >> {}]", shift) : std::format("[$i == $j xor $j >> {}]", shift);
      for (const unsigned n : {1U, 2U, 3U, 4U}) {
        SCOPED_TRACE(std::format("{} at n = {}", entry, n));
        const auto size = static_cast<std::int64_t>(std::uint64_t{1} << n);
        expectEncodesAt(program(entry), {{"n", n}}, {size}, {size}, [&](const Value &row, const Value &column) {
          const auto from = static_cast<std::uint64_t>(mirror ? row[0] : column[0]);
          const auto to = static_cast<std::uint64_t>(mirror ? column[0] : row[0]);
          return std::complex<double>(to == (from ^ (from >> shift)) ? 1.0 : 0.0);
        });
      }
    }
  }
}

TEST_F(ShiftedXorTest, TheHeadlineIsItsCircuitInEitherXorOrder) {
  for (const auto entry : {"[$i == $j xor ($j >> 1)]", "[$i == ($j >> 1) xor $j]", "[$j == $i xor ($i >> 1)]",
                           "[$j == ($i >> 1) xor $i]"}) {
    SCOPED_TRACE(entry);
    const std::optional<compiler::ResultReport> found = report(program(entry), {{"n", "40"}});
    ASSERT_TRUE(found);
    EXPECT_TRUE(found->realization.starts_with("shifted xor")) << found->realization;
    EXPECT_TRUE(found->efficient);
    EXPECT_EQ(found->alpha.at, std::vector<std::string>{"1"});
    EXPECT_EQ(found->t.at, std::vector<std::string>{"0"});
    EXPECT_EQ(found->r.at, std::vector<std::string>{"0"});
  }
}

TEST_F(ShiftedXorTest, DifferentRealizationsDescribeTheirShiftAndDirection) {
  std::array<std::string, 4> descriptions;
  std::size_t next = 0;
  for (const unsigned shift : {1U, 2U}) {
    for (const bool transpose : {false, true}) {
      const auto entry =
          transpose ? std::format("[$j == $i xor ($i >> {})]", shift) : std::format("[$i == $j xor ($j >> {})]", shift);
      const auto candidate = report(program(entry), {{"n", "6"}});
      ASSERT_TRUE(candidate);
      ASSERT_TRUE(candidate->realization.starts_with("shifted xor"));
      for (std::size_t before = 0; before < next; ++before)
        EXPECT_NE(candidate->realization, descriptions[before]);
      descriptions[next++] = candidate->realization;
    }
  }
}

TEST_F(ShiftedXorTest, PositiveShiftIsReadByValueAcrossSpellings) {
  for (const auto amount : {"1", "(3 - 2)", "(6 div 6)"}) {
    for (const bool transpose : {false, true}) {
      const auto expression = transpose ? std::format("[$j == $i xor ($i >> {})]", amount)
                                        : std::format("[$i == $j xor ($j >> {})]", amount);
      const auto candidate = report(program(expression), {{"n", "6"}});
      SCOPED_TRACE(expression);
      ASSERT_TRUE(candidate);
      ASSERT_TRUE(candidate->realization.starts_with("shifted xor"));
      EXPECT_EQ(candidate->alpha.at, std::vector<std::string>{"1"});
      EXPECT_EQ(candidate->t.at, std::vector<std::string>{"0"});
      EXPECT_EQ(candidate->r.at, std::vector<std::string>{"0"});
    }
  }
}

} // namespace
} // namespace marble::compile::testing
