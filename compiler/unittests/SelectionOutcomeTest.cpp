#include <gtest/gtest.h>

#include <array>
#include <type_traits>
#include <vector>

#include "Select/SearchOutcome.h"

namespace marble::select {
namespace {

using Candidates = AttemptResult<std::vector<int>>;
static_assert(!std::is_default_constructible_v<Candidates>);
static_assert(!std::is_constructible_v<Candidates, std::nullopt_t>);

TEST(SearchOutcome, AttemptsCannotBeGivenAReasonBeforeWork) {
  EXPECT_FALSE((std::is_constructible_v<SearchOutcome::Attempt, SearchOutcome &, std::string_view, UnfinishedReason>));
  EXPECT_FALSE((std::is_constructible_v<SearchOutcome::Attempt, SearchOutcome *, const math::Context &,
                                        std::string_view, UnfinishedReason>));
}

TEST(SearchOutcome, TakingAnAbsentResultRetainsItsReason) {
  SearchOutcome outcome;
  const Candidates cached = Candidates::notFinished("table", UnfinishedReason::sizeLimit);
  EXPECT_FALSE(Candidates(cached).take(&outcome));
  EXPECT_FALSE(outcome.unfinished().empty());
  EXPECT_FALSE(Candidates(cached).take(&outcome));
  EXPECT_EQ(outcome.unfinished().size(), 1U);
  EXPECT_TRUE(Candidates::finished({1}).take(&outcome));
  EXPECT_FALSE(outcome.unfinished().empty());
}

TEST(SearchOutcome, NonmatchesAndCompletedEmptyEnumerationsAreComplete) {
  SearchOutcome outcome;
  EXPECT_FALSE(Candidates::notApplicable().take(&outcome));
  EXPECT_TRUE(Candidates::finished({}).take(&outcome));
  EXPECT_TRUE(outcome.unfinished().empty());
}

TEST(SearchOutcome, AnUnexplainedEarlyReturnIsAnInternalError) {
  SearchOutcome outcome;
  {
    const SearchOutcome::Attempt attempt(outcome, "frame");
  }
  ASSERT_TRUE(outcome.fault());
  EXPECT_EQ(outcome.fault()->code, math::ErrorCode::internal);
  EXPECT_NE(outcome.fault()->message.find("frame"), std::string::npos);
  EXPECT_TRUE(outcome.unfinished().empty());
}

TEST(SearchOutcome, CompletingAnAttemptCannotHideAMeterRefusal) {
  SearchOutcome outcome;
  math::Context context;
  {
    const math::MeterScope scope(context, math::ScopeKind::attempt, 0);
    SearchOutcome::Attempt attempt(&outcome, context, "frame");
    ASSERT_FALSE(context.spend_ops(math::SaturatingCount(math::kStepOps), "the test's refused work step"));
    attempt.finished();
  }
  ASSERT_FALSE(outcome.unfinished().empty());
  EXPECT_EQ(outcome.unfinished().begin()->reason, "attempt_steps");
}

TEST(SearchOutcome, ARecipeNamesTheParentWorkLimitWhenTheParentHasLessLeft) {
  SearchOutcome outcome;
  math::Context context(math::Domain{}, math::Budget{.compilation_steps = 0, .attempt_steps = 1});
  {
    const math::MeterScope scope(context, math::ScopeKind::attempt, context.budget().attempt_steps);
    SearchOutcome::Attempt attempt(&outcome, context, "frame");
    ASSERT_FALSE(context.spend_ops(math::SaturatingCount(math::kStepOps), "one step"));
    attempt.finished();
  }
  ASSERT_EQ(outcome.unfinished().size(), 1U);
  EXPECT_EQ(outcome.unfinished().begin()->advice,
            "The frame used 0 steps, with compilation_steps = 0; raise it with --budget compilation_steps=1.");
}

TEST(SearchOutcome, ADiagnosticCannotHideAMeterRefusal) {
  SearchOutcome outcome;
  math::Context context;
  {
    const math::MeterScope scope(context, math::ScopeKind::attempt, 0);
    SearchOutcome::Attempt attempt(&outcome, context, "frame");
    ASSERT_FALSE(context.spend_ops(math::SaturatingCount(math::kStepOps), "the test's refused work step"));
    attempt.failed(); // an optional candidate's diagnostic need not abort the whole compilation
  }
  ASSERT_EQ(outcome.unfinished().size(), 1U);
  EXPECT_EQ(outcome.unfinished().begin()->attempt, "frame");
  EXPECT_EQ(outcome.unfinished().begin()->reason, "attempt_steps");
}

TEST(SearchOutcome, ADiagnosticWithoutAMeterRefusalDoesNotInventAReason) {
  SearchOutcome outcome;
  const math::Context context;
  {
    SearchOutcome::Attempt attempt(&outcome, context, "frame");
    attempt.failed();
  }
  EXPECT_TRUE(outcome.unfinished().empty());
}

constexpr std::string_view noSetting = "There is no setting for this restriction.";
constexpr std::string_view ownLimit = "This is the construction's own limit.";
struct ExpectedStop {
  std::string_view reason;
  std::string_view advice;
};
constexpr std::array expectedStops = {
    ExpectedStop{.reason = "unresolved decision", .advice = "The operation stopped before finishing."},
    ExpectedStop{.reason = "fixed limit: construction size", .advice = ownLimit},
    ExpectedStop{.reason = "fixed limit: machine word", .advice = ownLimit},
    ExpectedStop{.reason = "unresolved norm", .advice = noSetting},
    ExpectedStop{.reason = "unwritable angle", .advice = noSetting},
    ExpectedStop{.reason = "unproved cut", .advice = noSetting},
    ExpectedStop{.reason = "member restriction", .advice = noSetting},
    ExpectedStop{.reason = "scope restriction", .advice = noSetting},
    ExpectedStop{.reason = "cycle", .advice = noSetting},
    ExpectedStop{.reason = "candidates_per_class", .advice = "The operation stopped before finishing."},
    ExpectedStop{.reason = "unresolved decision", .advice = noSetting}};
constexpr unsigned reasonCount = static_cast<unsigned>(UnfinishedReason::last) + 1;
static_assert(expectedStops.size() == reasonCount);

class UnfinishedAttemptReason : public testing::TestWithParam<unsigned> {};

TEST_P(UnfinishedAttemptReason, OnlyTheStageThatDeclinedSuppliesAReason) {
  SearchOutcome outcome;
  {
    SearchOutcome::Attempt parent(outcome, "parent");
    {
      SearchOutcome::Attempt child(outcome, "child");
      child.notFinished(static_cast<UnfinishedReason>(GetParam()));
    }
    parent.finished();
  }
  ASSERT_EQ(outcome.unfinished().size(), 1U);
  const auto &stop = *outcome.unfinished().begin();
  EXPECT_EQ(stop.attempt, "child");
  EXPECT_EQ(stop.reason, expectedStops[GetParam()].reason);
  EXPECT_EQ(stop.advice, expectedStops[GetParam()].advice);
}

INSTANTIATE_TEST_SUITE_P(EveryReason, UnfinishedAttemptReason, testing::Range(0U, reasonCount));

TEST(SearchOutcome, ACompletedLaterStageCannotEraseAnEarlierDecline) {
  SearchOutcome outcome;
  {
    SearchOutcome::Attempt attempt(outcome, "frame");
    attempt.notFinished(UnfinishedReason::sizeLimit);
    attempt.finished();
  }
  ASSERT_EQ(outcome.unfinished().size(), 1U);
  EXPECT_EQ(outcome.unfinished().begin()->attempt, "frame");
  EXPECT_EQ(outcome.unfinished().begin()->reason, "fixed limit: construction size");
}

TEST(SearchOutcome, ACapacityGuardRecordsItsDecisionWithoutWork) {
  SearchOutcome outcome;
  EXPECT_TRUE(outcome.permits(true, "table", UnfinishedReason::sizeLimit));
  EXPECT_TRUE(outcome.unfinished().empty());
  EXPECT_FALSE(outcome.permits(false, "table", UnfinishedReason::sizeLimit));
  EXPECT_FALSE(outcome.unfinished().empty());
  SearchOutcome parent;
  parent.include(outcome);
  EXPECT_EQ(parent.unfinished(), outcome.unfinished());
}

} // namespace
} // namespace marble::select
