#include "RulePriceFixture.h"

#include <gtest/gtest.h>

namespace marble::normalize::testing {
namespace {

INSTANTIATE_TEST_SUITE_P(Registered, ApplicableSpellings,
                         ::testing::ValuesIn(registeredRules(static_cast<RuleList<> *>(nullptr))),
                         [](const auto &info) { return ruleTestName(info.param); });

class PositionedRightSides : public ::testing::TestWithParam<RegisteredRule> {};
TEST_P(PositionedRightSides, ExactSoundness) { checkPositionedRightSides(GetParam()); }

INSTANTIATE_TEST_SUITE_P(Registered, PositionedRightSides,
                         ::testing::ValuesIn(registeredRules(static_cast<RuleList<> *>(nullptr))),
                         [](const auto &info) { return ruleTestName(info.param); });

} // namespace
} // namespace marble::normalize::testing
