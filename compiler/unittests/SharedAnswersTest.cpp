// Shared certificate answers across size scopes, including cuts and recursive reads.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include <gtest/gtest.h>

#include "Certify/SharedAnswers.h"
#include "marble/math/Budget.h"
#include "marble/math/Context.h"

namespace marble::certify {
namespace {

// Spends `steps` of work on the meter in force, the cost of making an answer; whether the meter allowed it.
bool spend(const math::Context &ctx, std::uint64_t steps) {
  return ctx.spend_ops(math::SaturatingCount(steps) * math::kStepOps, "a test's answer").has_value();
}

TEST(SharedAnswersTest, AnAnswerABudgetCutShortIsMadeAgainWithRoom) {
  math::Context ctx;
  SharedAnswers<int, std::optional<int>> table(ctx);
  int made = 0;
  const auto make = [&]() -> std::optional<int> {
    ++made;
    spend(ctx, 10);
    return ctx.meter_refused() ? std::nullopt : std::optional(7);
  };
  {
    const math::MeterScope cut(ctx, math::ScopeKind::pricing, 5); // too little room: the answer is none, and not kept
    EXPECT_EQ(table.get(1, make), std::nullopt);
  }
  EXPECT_EQ(table.get(1, make), std::optional(7)); // room: made again
  EXPECT_EQ(table.get(1, make), std::optional(7)); // and kept
  EXPECT_EQ(made, 2);
}

TEST(SharedAnswersTest, AnAnswerReadAgainWhileItIsMadeIsNone) {
  const math::Context ctx;
  SharedAnswers<int, std::optional<int>> table(ctx);
  // a cycle: the answer to 1 reads the answer to 1, which is none while it is made, and the whole is kept
  std::function<std::optional<int>()> make = [&]() -> std::optional<int> {
    const std::optional<int> inner = table.get(1, make);
    return inner ? std::optional(*inner + 1) : std::optional(0);
  };
  EXPECT_EQ(table.get(1, make), std::optional(0));
  EXPECT_EQ(table.get(1, [] { return std::optional(9); }), std::optional(0));
}

TEST(SharedAnswersTest, ASecondSizeReadsNestedAnswersWithoutSpendingWork) {
  math::Context ctx;
  SharedAnswers<std::string, std::optional<int>> table(ctx);
  const auto inner = [&] {
    EXPECT_TRUE(spend(ctx, 3));
    return std::optional(1);
  };
  const auto outer = [&] {
    EXPECT_TRUE(spend(ctx, 4));
    return table.get("inner", inner).transform([](int value) { return value + 1; });
  };
  {
    const math::MeterScope first(ctx, math::ScopeKind::pricing, 7);
    EXPECT_EQ(table.get("outer", outer), std::optional(2));
    EXPECT_EQ(ctx.work_left(), 0U);
  }
  const math::MeterScope second(ctx, math::ScopeKind::pricing, 7);
  EXPECT_EQ(table.get("outer", outer), std::optional(2));
  EXPECT_EQ(table.get("inner", inner), std::optional(1));
  EXPECT_EQ(ctx.work_left(), 7U);
}

TEST(SharedAnswersTest, AnAnswerThatReadNoOpenOneIsKept) {
  const math::Context ctx;
  SharedAnswers<int, std::optional<int>> table(ctx);
  int made = 0;
  const auto none = [&]() -> std::optional<int> {
    ++made;
    return std::nullopt;
  };
  const auto success = [](const std::optional<int> &v) { return v.has_value(); };
  EXPECT_EQ(table.get(1, none, success), std::nullopt);
  EXPECT_EQ(table.get(1, none, success), std::nullopt);
  EXPECT_EQ(made, 1); // a failure that read nothing still being made is kept
}

TEST(SharedAnswersTest, AnAnswerThatReadAnOpenOneIsKeptOnlyWhereItHoldsWhateverItRead) {
  const math::Context ctx;
  SharedAnswers<int, std::optional<int>> table(ctx);
  const auto success = [](const std::optional<int> &v) { return v.has_value(); };
  int innerMade = 0;
  std::optional<int> innerGives;
  // 1 reads 2; asked inside 2's making, it reads 2's empty answer: 1 began after 2 and read it open
  const auto inner = [&]() -> std::optional<int> {
    ++innerMade;
    const std::optional<int> two = table.get(2, [] { return std::optional<int>(); }, success);
    return two ? two : innerGives;
  };
  const auto outer = [&]() -> std::optional<int> { return table.get(1, inner, success); };
  // 2, the cycle's entry, read only its own making: kept; 1, made inside it, read 2 open: not kept
  EXPECT_EQ(table.get(2, outer, success), std::nullopt);
  EXPECT_EQ(table.get(1, inner, success), std::nullopt); // 1 made again, from 2's kept answer: kept now
  EXPECT_EQ(table.get(1, inner, success), std::nullopt); // 1 read from the table, not made a third time
  EXPECT_EQ(innerMade, 2);

  SharedAnswers<int, std::optional<int>> successes(ctx);
  int made = 0;
  const auto reads = [&]() -> std::optional<int> {
    ++made;
    (void)successes.get(2, [] { return std::optional<int>(); }, success);
    return 7;
  };
  EXPECT_EQ(successes.get(2, [&] { return successes.get(1, reads, success); }, success), std::optional(7));
  EXPECT_EQ(successes.get(1, reads, success), std::optional(7)); // a success holds whatever it read: kept, not made
  EXPECT_EQ(made, 1);
}

} // namespace
} // namespace marble::certify
