#include "Normalize/Applications.h"
#include "Normalize/Transfer.h"
#include "PlantedRuleFaults.h"
#include "RuleClosure.h"
#include "RuleExamples.h"
#include "RulePriceChecks.h"
#include "RulePriceFixture.h"
#include "RuleValues.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Explore.h"
#include "Saturate/Stencil.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Sorting.h"
#include "mlir/IR/BuiltinOps.h"

#include <cmath>
#include <format>

namespace marble::normalize::testing {
namespace {
using saturate::exploration::withTestRules;

class RuleProperties : public RulePriceFixture {
protected:
  enum class Property : std::uint8_t {
    exactSoundness,
    spellingInvariance,
    orientation,
    position,
    order,
    closure,
    work,
    context
  };
  void check(Property property);
  void orientation(Build &build, Driver &driver, TermId subject, ProgramOp program, math::ExactExprs &exact);
};

// Compare in the same coordinates: transpose every right side from M and compare it
// with the right sides actually obtained on M^T. An unmatched input keeps its own value.
void RuleProperties::orientation(Build &build, Driver &driver, TermId subject, ProgramOp program,
                                 math::ExactExprs &exact) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto &rule = GetParam();
  auto &terms = build.terms();
  const auto mirror = terms.transpose(subject);
  ASSERT_TRUE(mlir::succeeded(mirror));
  const auto singleApplication = [&](TermId term, bool transposeOutput, Subjects &sides) {
    const auto reduce = [&](TermId t, const Env &env) { return driver.normal(t, env, ReductionOf::alternative); };
    declaration::Scope scope{
        .queries = build.queries(), .term = term, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
    const auto matches = rule.find(scope);
    ASSERT_TRUE(mlir::succeeded(matches));
    for (const auto &redex : *matches) {
      if (redex.patternRefusal)
        continue;
      const auto right = declaration::writeRightSide(build, redex, {});
      ASSERT_TRUE(mlir::succeeded(right) && right->term);
      const auto form = transposeOutput ? terms.transpose(*right->term) : mlir::FailureOr<TermId>(*right->term);
      ASSERT_TRUE(mlir::succeeded(form));
      for (const auto size : {1, 2}) {
        ASSERT_TRUE(sameRuleValue(terms, *mirror, *form, exact, {.params = {{"n", math::Integer(size)}}}))
            << "Orientation failed. Transpose the whole right side, including its bounds and binders.";
      }
      sides.insert(*form);
    }
  };
  Subjects expected;
  Subjects actual;
  singleApplication(subject, true, expected);
  singleApplication(*mirror, false, actual);
  if (rule.alsoApply && !expected.empty() && expected.size() == actual.size() &&
      llvm::all_of(expected, [&](TermId term) { return actual.contains(term); })) {
    const auto advisory = std::format("{}: AlsoApply duplicates the as-written alternatives on {}. "
                                      "Remove the transpose line if the two orientations already agree for every case.",
                                      rule.name, text(terms, subject));
    RecordProperty("transpose_advisory", advisory);
    llvm::outs() << advisory << "\n";
  }
  if (rule.onlyAsWritten)
    return;
  if (rule.alsoApply) {
    // A mirrored publication is subject to the scheduler's case priorities and retained
    // alternatives. Read both sets from the real driver, in the same coordinates.
    const auto published = [&](TermId input, bool transposeOutput, Subjects &forms) {
      mlir::OwningOpRef<ProgramOp> example = mlir::cast<ProgramOp>(program->clone());
      const auto value = exportTerm(terms, input, *example, KroneckerGroups::asWritten);
      example->getBody().front().getTerminator()->setOperand(0, value);
      auto seeded = saturate::seed(*example, {});
      ASSERT_TRUE(mlir::succeeded(seeded));
      std::set<std::string> excluded;
      for (const auto &name : saturate::explorationRuleNames())
        if (name != rule.name)
          excluded.insert(name);
      compiler::Report report;
      ASSERT_TRUE(mlir::succeeded(saturate::explore(**seeded, excluded, report)));
      ASSERT_FALSE(report.explorationStopped);
      forms.clear();
      for (const auto id : (*seeded)->graph->nodes((*seeded)->root)) {
        const auto member = (*seeded)->graph->node(id).term;
        const auto exported = exportTerm(*(*seeded)->terms, member, *example, KroneckerGroups::asWritten);
        const auto imported = importTerm(terms, exported);
        ASSERT_TRUE(mlir::succeeded(imported));
        const auto oriented = transposeOutput ? terms.transpose(*imported) : imported;
        ASSERT_TRUE(mlir::succeeded(oriented));
        forms.insert(*oriented);
      }
    };
    published(subject, true, expected);
    published(*mirror, false, actual);
  }
  if (expected.empty())
    expected.insert(*mirror);
  if (actual.empty())
    actual.insert(*mirror);
  RulePriceChecks findings(rule.name, "orientation");
  if (expected.size() == actual.size() && llvm::all_of(expected, [&](TermId t) { return actual.contains(t); })) {
    findings.finish();
    return;
  }
  for (const auto &name : saturate::explorationRuleNames())
    withoutRules_.insert(name);
  Prices left;
  Prices right;
  for (const auto term : expected)
    prices(terms, term, program, left);
  for (const auto term : actual)
    prices(terms, term, program, right);
  EXPECT_TRUE(findings.compare(text(terms, subject), text(terms, *mirror), left, right))
      << (rule.alsoApply ? "Orientation failed. Check which mirrored alternatives the driver publishes."
                         : "Orientation failed. Set using transpose = AlsoApply, or declare OnlyAsWritten if the rule "
                           "is deliberately one-sided.")
      << "\n"
      << text(terms, subject) << "\n"
      << text(terms, *mirror);
  findings.finish();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

void RuleProperties::check(Property property) {
  const auto &rule = GetParam();
  SCOPED_TRACE(rule.name);
  withRuleExamples(rule, [&](Build &build, Driver &driver, ProgramOp program, math::ExactExprs &exact,
                             const Subjects &subjects) {
    auto &terms = build.terms();
    bool matched = false;
    std::optional<TermId> smallest;
    size_t smallestLength = 0;
    llvm::SmallVector<std::pair<std::size_t, TermId>> matchedBySize;
    // Sample positions before checking waits so that compilation exercises positions where a wait applies too.
    const auto find = property == Property::position && rule.family == "Reduction" && rule.findBeforeWaits
                          ? rule.findBeforeWaits
                          : rule.find;
    for (const auto subject : subjects) {
      SCOPED_TRACE(text(terms, subject));
      const auto reduce = [&](TermId term, const Env &env) {
        return driver.normal(term, env, ReductionOf::alternative);
      };
      declaration::Scope scope{
          .queries = build.queries(), .term = subject, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
      const auto found = find(scope);
      ASSERT_TRUE(mlir::succeeded(found));
      for (const auto &redex : *found) {
        if (redex.patternRefusal) {
          continue;
        }
        if (property == Property::exactSoundness) {
          ASSERT_NO_FATAL_FAILURE(checkRightSide(build, subject, redex, exact));
        }
        matched = true;
        const auto length = text(terms, subject).size();
        if (matchedBySize.empty() || matchedBySize.back().second != subject)
          matchedBySize.emplace_back(length, subject);
        if (!smallest || length < smallestLength) {
          smallest = subject;
          smallestLength = length;
        }
      }
    }
    EXPECT_TRUE(matched) << "No generated instance matched. Check the left side and when() against the rule's proof.";
    if (!smallest || property == Property::exactSoundness) {
      return;
    }
    const auto original = *smallest;
    if (property == Property::context) {
      marble::sort(matchedBySize, {}, &std::pair<std::size_t, TermId>::first);
      checkContextCost(build, driver, program, rule, llvm::to_vector(llvm::make_second_range(matchedBySize)));
      return;
    }
    if (property == Property::work) {
      SCOPED_TRACE(text(terms, original));
      const auto copy = programReturning(terms, program, original);
      ASSERT_TRUE(mlir::succeeded(copy));
      ASSERT_NO_FATAL_FAILURE(checkRuleWork(**copy, rule, Repetition::entry));
      const auto &term = terms.at(original);
      if (term.kind == Kind::comp) {
        ASSERT_NO_FATAL_FAILURE(checkRuleWork(**copy, rule, Repetition::matrixSum));
        const auto op = math::node(build.queries().formulas(), term.formula).op;
        if (op == math::FormulaOp::logical_or || op == math::FormulaOp::logical_and)
          checkRuleWork(**copy, rule, Repetition::nestedCondition);
      }
      return;
    }
    if (property == Property::order || property == Property::closure) {
      SCOPED_TRACE(text(terms, original));
      if (rule.family != "Reduction") {
        const auto copy = programReturning(terms, program, original);
        ASSERT_TRUE(mlir::succeeded(copy));
        if (property == Property::order)
          compile::testing::checkGeneratedPriorities(**copy, rule.name,
                                                     saturate::exploration::plantedFault() == "one pass");
        else
          compile::testing::checkGeneratedClosure(**copy, rule.name);
        return;
      }
      const auto written = driver.written(original, {});
      ASSERT_TRUE(mlir::succeeded(written));
      const auto normal = driver.normal(*written, {}, ReductionOf::alternative);
      ASSERT_TRUE(mlir::succeeded(normal));
      if (property == Property::closure) {
        // A fresh driver must see the same fixpoint without the first driver's memo.
        Driver again(build, {});
        const auto closed = again.normal(*normal, {}, ReductionOf::alternative);
        ASSERT_TRUE(mlir::succeeded(closed));
        EXPECT_EQ(*normal, *closed) << "Self-application failed. Ensure that the right side reaches a normal form.";
        return;
      }
      Equivalence equivalence(build.queries());
      Prices expected;
      prices(terms, *normal, program, expected);
      const auto compare = [&](TermId input, std::uint64_t seed) {
        const Options options{.seed = seed};
        Driver permuted(build, options);
        const auto other = permuted.normal(input, {}, ReductionOf::alternative);
        ASSERT_TRUE(mlir::succeeded(other));
        const auto same = equivalence.equivalent(*normal, *other, {});
        ASSERT_TRUE(mlir::succeeded(same));
        EXPECT_TRUE(*same)
            << "Order independence failed. Make the overlapping reductions reach equivalent normal forms.";
        Prices actual;
        prices(terms, *other, program, actual);
        EXPECT_EQ(actual, expected)
            << "Order independence failed. Preserve the frontier after either reduction runs first.";
      };
      // Take every legal first choice, including each competitor that can run ahead of this rule.
      Writer writer(build);
      const auto choices = applications(build.queries(), *written, {});
      ASSERT_TRUE(mlir::succeeded(choices));
      for (const auto &choice : *choices) {
        const auto right = applied(build, writer, choice, *written, {});
        ASSERT_TRUE(mlir::succeeded(right));
        if (*right)
          compare(**right, 0);
      }
      for (const unsigned seed : {1U, 2U, 3U})
        compare(*written, seed);
      return;
    }
    if (property == Property::orientation) {
      orientation(build, driver, original, program, exact);
      return;
    }
    Prices expected;
    prices(terms, original, program, expected);
    if (property == Property::position) {
      RulePriceChecks findings(rule.name, "position");
      const auto positions = atPositions(build, original);
      ASSERT_TRUE(mlir::succeeded(positions));
      for (const auto alternative : *positions) {
        for (const int size : {1, 2})
          ASSERT_TRUE(sameRuleValue(terms, original, alternative, exact, {.params = {{"n", math::Integer(size)}}}));
        Prices actual;
        prices(terms, alternative, program, actual);
        EXPECT_TRUE(findings.compare(text(terms, original), text(terms, alternative), expected, actual))
            << "Position invariance failed. Read the matched value under its binder and after a pinned sum collapses. "
               "Preserve the same frontier at each position.\n"
            << text(terms, original) << "\n"
            << text(terms, alternative);
      }
      findings.finish();
      return;
    }
    RulePriceChecks findings(rule.name, "spelling");
    Subjects equivalents;
    for (const auto spelling : spellings) {
      const auto variant = spell(build, original, spelling);
      ASSERT_TRUE(mlir::succeeded(variant));
      if (*variant == original || !equivalents.insert(*variant))
        continue;
      ASSERT_TRUE(sameRuleValue(terms, original, *variant, exact, {.params = {{"n", math::Integer(1)}}}));
      if (spelling == Spelling::deMorgan) {
        // The writer also normalizes Boolean conditions. Check the declaration on the actual
        // input first, so normalization cannot hide a matcher that inspects written nodes.
        const auto reduce = [&](TermId term, const Env &env) {
          return driver.normal(term, env, ReductionOf::alternative);
        };
        declaration::Scope scope{.queries = build.queries(),
                                 .term = *variant,
                                 .reduce = reduce,
                                 .projectFormula = saturate::matchPeriodicSum};
        const auto matches = rule.find(scope);
        ASSERT_TRUE(mlir::succeeded(matches));
        EXPECT_TRUE(llvm::any_of(*matches, [](const auto &match) { return !match.patternRefusal; }))
            << "Spelling invariance failed before normalization. Read both conditions through the Boolean view in "
               "when().\n"
            << text(terms, original) << "\n"
            << text(terms, *variant);
      }
      Prices actual;
      prices(terms, *variant, program, actual);
      EXPECT_TRUE(findings.compare(text(terms, original), text(terms, *variant), expected, actual))
          << "Spelling invariance failed. Apply the rule once to each entry and compare the prices of the right sides. "
             "Preserve each missing frontier point for both spellings.\n"
          << text(terms, original) << "\n"
          << text(terms, *variant);
    }
    findings.finish();
  });
}

TEST_P(RuleProperties, MatchesItsOwnLeftSide) { checkGeneratedMatch(GetParam()); }
TEST_P(RuleProperties, ExactSoundness) { check(Property::exactSoundness); }
TEST_P(RuleProperties, PositionInvariance) { check(Property::position); }
TEST_P(RuleProperties, LinearWork) { check(Property::work); }
TEST_P(RuleProperties, ContextCost) { check(Property::context); }
TEST_P(RuleProperties, SelfApplication) { check(Property::closure); }
TEST_P(RuleProperties, OrderIndependence) { check(Property::order); }
TEST_P(RuleProperties, Orientation) { check(Property::orientation); }
TEST_P(RuleProperties, SpellingInvariance) { check(Property::spellingInvariance); }
// Two matches of a reduction rule in one entry reach one normal form, whatever order they are written in. An
// exploration rule offers each match as an alternative of its own, so the property asks this of reduction rules.
TEST_P(RuleProperties, TwoMatchesJoin) {
  if (GetParam().family == "Reduction") {
    EXPECT_EQ(matchesThatFork(GetParam()), std::nullopt);
  }
}

// Matching a term twice finds the same matches: a remembered answer that found matches is found afresh each time.
TEST_P(RuleProperties, RepeatableMatches) { EXPECT_EQ(matchesThatDoNotRepeat(GetParam()), std::nullopt); }

// A rule whose condition answers from how often it was asked: matching one term twice finds a match once and none the
// next time, and the generated check names the rule and what it must not read.
TEST(RuleMatches, APlantedRuleWhoseMatchesDoNotRepeatIsNamed) {
  llvm::SmallVector<RegisteredRule> planted;
  collect(planted, static_cast<saturate::exploration::AlternatingCondition *>(nullptr));
  ASSERT_EQ(planted.size(), 1U);
  const std::optional<std::string> fault = matchesThatDoNotRepeat(planted.front());
  ASSERT_TRUE(fault.has_value());
  EXPECT_NE(fault->find("alternating condition"), std::string::npos) << *fault;
  EXPECT_NE(fault->find("never anything kept from an earlier matching"), std::string::npos) << *fault;
}

// A copy of sum lifting that takes its sum wherever it stands: lifting either of two sums whose summands read their
// index first nests them in two orders, and the generated check names the rule and what to write.
TEST(RuleMatches, APlantedRuleWhoseTwoMatchesForkIsNamed) {
  llvm::SmallVector<RegisteredRule> planted;
  collect(planted, static_cast<planted_headers::SumLiftingByPosition *>(nullptr));
  ASSERT_EQ(planted.size(), 1U);
  planted.front().family = "Reduction";
  const std::optional<std::string> fork =
      matchesThatFork(planted.front(), {"sum $a : Range (2 ^ n). [$a < $row + $column]",
                                        "sum $b : Range (2 ^ n). [$b < $row + 2 * $column]"});
  ASSERT_TRUE(fork.has_value());
  EXPECT_NE(fork->find("sum lifting by position"), std::string::npos) << *fork;
  EXPECT_NE(fork->find("first_in_fixed_order(sum_over(x, body))"), std::string::npos) << *fork;
}

// Index-map extraction lists the images of a side in value order, so entries that read the row through several images
// reach one normal form in whichever order their factors are written: bit and residue images, two at a time, beside
// the rule's generated examples.
TEST(RuleMatches, IndexMapExtractionJoinsInEveryWrittenOrder) {
  const auto registered = withTestRules([](auto list) { return registeredRules(&list); });
  const auto *rule = llvm::find_if(registered, [](const RegisteredRule &candidate) {
    return candidate.family == "Reduction" && candidate.name == "index-map extraction";
  });
  ASSERT_NE(rule, registered.end());
  EXPECT_EQ(matchesThatFork(*rule, {"[$row & 2 == $column & 2]", "[$row & 3 == $column & 3]",
                                    "[$row mod 2 == $column mod 2]", "[$row mod 4 == $column mod 4]"}),
            std::nullopt);
}

INSTANTIATE_TEST_SUITE_P(Registered, RuleProperties,
                         ::testing::ValuesIn(withTestRules([](auto list) { return registeredRules(&list); })),
                         [](const auto &info) { return ruleTestName(info.param); });

// Enlarging the list repeats the same mix of declarations, so a different mix of
// costly and cheap guards cannot change the measured slope. Count the actual
// generator's terms and metered work, including finding and checking a positive.
TEST(RuleSuiteGrowth, GenerationIsLinearInRegistrations) {
  const auto registered = withTestRules([](auto list) { return registeredRules(&list); });
  std::array<std::uint64_t, 4> costs{};
  for (const auto [rung, copies] : llvm::enumerate(std::array{1, 2, 4, 8})) {
    llvm::SmallVector<RegisteredRule> registrations;
    for (int i = 0; i < copies; ++i)
      llvm::append_range(registrations, registered);
    for (const auto &rule : registrations)
      ASSERT_NO_FATAL_FAILURE(checkGeneratedMatch(rule, &costs[rung]));
    RecordProperty(std::format("registrations_{}", registrations.size()), std::to_string(costs[rung]));
  }
  ASSERT_GT(costs[1], 0U);
  EXPECT_LE(std::log2(static_cast<double>(costs[3]) / static_cast<double>(costs[1])) / 2, 1.1)
      << "Suite growth failed. Generate each rule's cases once from its own header.";
}

TEST(RuleContextCosts, EachKnownCostNamesARegisteredRule) {
  checkContextLedgerNamesRegisteredRules(withTestRules([](auto list) { return registeredRules(&list); }));
}

INSTANTIATE_TEST_SUITE_P(Tutorial, ApplicableSpellings, ::testing::ValuesIn([] {
                           llvm::SmallVector<RegisteredRule> rules;
                           withTestRules([&](auto list) { collect(rules, &list); });
                           return rules;
                         }()),
                         [](const auto &info) { return ruleTestName(info.param); });

class TutorialPositionedRightSides : public ::testing::TestWithParam<RegisteredRule> {};
TEST_P(TutorialPositionedRightSides, ExactSoundness) { checkPositionedRightSides(GetParam()); }
INSTANTIATE_TEST_SUITE_P(Registered, TutorialPositionedRightSides, ::testing::ValuesIn([] {
                           llvm::SmallVector<RegisteredRule> rules;
                           withTestRules([&](auto list) { collect(rules, &list); });
                           return rules;
                         }()),
                         [](const auto &info) { return ruleTestName(info.param); });

} // namespace
} // namespace marble::normalize::testing
