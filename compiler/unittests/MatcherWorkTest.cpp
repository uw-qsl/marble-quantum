// The matcher's own work on one piece: what it reads of a comprehension's factors to match a rule header, and of the
// header's terms to ask its condition. Each read is charged to the meter in force (Matching.h's charge), so that a
// budget stops a match as it stops a question; and one rule's match of one comprehension of k factors costs work
// linear in k, whichever rule: the piece's own size is k, so a rule that tries one factor after another may not read
// the piece, nor the lists its condition makes of it, once for each factor it tries.

#include "HeaderRuleFixture.h"
#include "Normalize/Declarations/HeaderReadingSupport.h"
#include "Normalize/Rule.h"
#include "Normalize/Rules/Distribution.h"
#include "Normalize/Rules/ScaleSplit.h"
#include "Saturate/ExplorationRules.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace marble::normalize {
namespace {

namespace headers = header_rules_test;

// One find of a rule header at a scope's term, as the matcher runs it each time (no saved match: HeaderRule::find).
struct Find {
  std::string_view name;
  bool (*succeeds)(declaration::Scope &);
};

template <class Header> Find findOf() {
  return {.name = Header::name, .succeeds = [](declaration::Scope &scope) {
            return mlir::succeeded(declaration::HeaderRule<Header>::find(scope));
          }};
}

// Each rule header registered for reduction or exploration, through the exploration schedule's wrappers (Explore.cpp).
template <class Declaration> void collect(std::vector<Find> &found, Declaration *) {
  if constexpr (declaration::RuleHeader<Declaration>) {
    if (std::ranges::find(found, std::string_view(Declaration::name), &Find::name) == found.end()) {
      found.push_back(findOf<Declaration>());
    }
  }
}
template <class Declaration, class Retained>
void collect(std::vector<Find> &found, saturate::WithGuardedQuotients<Declaration, Retained> *) {
  collect(found, static_cast<Declaration *>(nullptr));
}
template <class Declaration, void (Queries::*Prepare)()>
void collect(std::vector<Find> &found, saturate::WithReading<Declaration, Prepare> *) {
  collect(found, static_cast<Declaration *>(nullptr));
}
template <class... Declarations> void collect(std::vector<Find> &found, RuleList<Declarations...> *) {
  (collect(found, static_cast<Declarations *>(nullptr)), ...);
}

std::vector<Find> everyRule() {
  std::vector<Find> found;
  collect(found, static_cast<ReductionRules *>(nullptr));
  collect(found, static_cast<saturate::ExplorationRules *>(nullptr));
  return found;
}

// k sums that read one side, (2·i + 1)·(3·i + 1)·…: each is 1 at i = 0, so the low end of their product is a number
// of one digit however many they are, and the piece's size is k. (The low end of (i + 17)·(i + 18)·… is a number of
// about k·log k bits, which a rule that writes that end, as image extraction's index map does, pays to multiply out:
// a cost of that number, not of the matcher, and OneSidedFactorsWorkTest's slack.)
std::string factors(std::string_view side, unsigned count) {
  std::string out;
  for (unsigned m = 0; m < count; ++m) {
    out += std::format("{}({} * {} + 1)", m == 0 ? "" : " * ", m + 2, side);
  }
  return out;
}

// The pieces: k sums that read the row, or the column; the same on the diagonal and beside a comparison; and k
// comparisons of the row, each a factor that a rule which takes one bracket can take.
struct Shape {
  std::string_view name;
  std::string (*entry)(unsigned);
};
const std::array<Shape, 5> kShapes = {
    Shape{.name = "row", .entry = [](unsigned k) { return factors("$row", k); }},
    Shape{.name = "column", .entry = [](unsigned k) { return factors("$column", k); }},
    Shape{.name = "diagonal", .entry = [](unsigned k) { return "[$row == $column] * " + factors("$row", k); }},
    Shape{.name = "bracket", .entry = [](unsigned k) { return "[$row < $column] * " + factors("$row", k); }},
    Shape{.name = "comparisons", .entry = [](unsigned k) {
            std::string out;
            for (unsigned m = 0; m < k; ++m) {
              out += std::format("{}[$row < {}]", m == 0 ? "" : " * ", 3 * m + 17);
            }
            return out;
          }}};

// The steps `rule` spends to find its matches at one comprehension, `times` over, after a first find that is not
// counted: that one asks the questions the piece's factors need, whose answers the queries keep, so that the finds
// counted measure the matcher's own work, in whole steps. Nothing where the rule fails there.
std::optional<std::uint64_t> stepsOfMatching(const Find &rule, std::string_view entry, unsigned times) {
  auto program = header_test::program("N", "N >= 1048576");
  if (!program || !program->build) {
    ADD_FAILURE() << "no program";
    return std::nullopt;
  }
  auto &build = *program->build;
  build.queries().enableComparisonSigns();
  const auto term = header_test::comprehension(build, program->type, entry);
  if (!term) {
    ADD_FAILURE() << entry;
    return std::nullopt;
  }
  const math::Context &meter = build.queries().context();
  std::uint64_t before = 0;
  for (unsigned time = 0; time <= times; ++time) {
    if (time == 1) {
      meter.settle_work();
      before = meter.work_spent();
    }
    declaration::Scope scope{.queries = build.queries(), .term = *term, .workReason = rule.name};
    if (!rule.succeeds(scope)) {
      ADD_FAILURE() << rule.name << " fails at " << entry;
      return std::nullopt;
    }
  }
  meter.settle_work();
  return meter.work_spent() - before;
}

// A step is 1,024 operations (marble_math's unit).
constexpr std::uint64_t kOperationsInAStep = 1024;

// A rule that gives each factor of the entry to one of two placeholders reads each factor: matching it at k factors
// spends k operations at least, and so does matching a rule that tries an Any at each factor.
TEST(MatcherWork, AMatchChargesEachPartItReads) {
  constexpr unsigned kParts = 512;
  constexpr unsigned kTimes = 16;
  for (const Find &rule : {findOf<headers::OverlappingParts>(), findOf<headers::OneBracketAlone>()}) {
    const auto steps = stepsOfMatching(rule, factors("$row", kParts), kTimes);
    ASSERT_TRUE(steps.has_value());
    EXPECT_GE(*steps, std::uint64_t{kParts} * kTimes / kOperationsInAStep) << rule.name;
  }
}

// What a header's terms read of a match is worked out from the terms (HeaderTerms.h, findSources). Scale split's
// condition reads the Any and lists made of the whole entry: the Any decides it, and the lists read nothing a match
// binds. So do the conditions of bracket complement and of bracket signs' half sums. Distribution's reads the rest, and
// a rule without an Any has none to decide it.
TEST(MatcherWork, AHeaderSaysWhatItsConditionReads) {
  const auto decidingAny = [](const declaration::HeaderTerms &terms, std::size_t position) {
    return terms.cases()[position].decidingAny.has_value();
  };
  const auto &scaleSplit = declaration::headerTerms<ScaleSplit>();
  EXPECT_TRUE(decidingAny(scaleSplit, 0));
  // The lists factors, oneSidedSums and scaledBracketSums, the formula firstSum, and what they are made of.
  EXPECT_GE(scaleSplit.cases()[0].constants.size(), 4U);
  EXPECT_TRUE(decidingAny(declaration::headerTerms<saturate::exploration::BracketComplement>(), 0));
  const auto &signs = declaration::headerTerms<saturate::exploration::BracketSigns>();
  ASSERT_EQ(signs.cases().size(), 3U);
  EXPECT_FALSE(decidingAny(signs, 0));
  EXPECT_FALSE(decidingAny(signs, 1));
  EXPECT_TRUE(decidingAny(signs, 2));
  EXPECT_FALSE(decidingAny(declaration::headerTerms<Distribution>(), 0));
  EXPECT_TRUE(decidingAny(declaration::headerTerms<headers::OneRowFactor>(), 0));
  EXPECT_FALSE(decidingAny(declaration::headerTerms<headers::OverlappingParts>(), 0));
  // A placeholder's own slot reads the match: no case holds one among its constants.
  for (const auto &terms : scaleSplit.cases()) {
    for (const std::size_t position : terms.constants) {
      const auto *node = scaleSplit.arena().find({.arena = terms.left.arena, .position = position});
      ASSERT_NE(node, nullptr);
      EXPECT_FALSE(declaration::header_reading::isSlot(node->operation));
    }
  }
}

// The rungs: each comprehension holds twice the factors of the one before. The upper half starts at the middle rung.
constexpr std::array<unsigned, 5> kFactors = {16, 32, 64, 128, 256};
constexpr unsigned kTimes = 64;

// Linear work in the factors, with slack for a factor of the bits of the products' literals and for the whole steps
// the meter counts; work that reads the piece once for each factor grows with exponent 2.
constexpr double kLinearWithSlack = 1.25;

struct Ladder {
  std::array<std::uint64_t, kFactors.size()> steps{};
  [[nodiscard]] std::string table() const {
    std::string out;
    for (std::size_t rung = 0; rung < kFactors.size(); ++rung) {
      out += std::format("{}:{} ", kFactors[rung], steps[rung]);
    }
    return out;
  }
  // The exponent of the growth over the upper half of the rungs; none where the work stays within a few steps.
  [[nodiscard]] std::optional<double> exponent() const {
    const std::uint64_t middle = steps[kFactors.size() / 2];
    const std::uint64_t top = steps.back();
    if (top < 8) {
      return std::nullopt;
    }
    return std::log(static_cast<double>(top) / static_cast<double>(std::max<std::uint64_t>(middle, 1))) /
           std::log(static_cast<double>(kFactors.back()) / static_cast<double>(kFactors[kFactors.size() / 2]));
  }
};

// One rule's match of one comprehension of k factors, each registered rule alone and all of them together, on each
// shape: linear work in k.
TEST(MatcherWork, EachRuleMatchesOnePieceInLinearWork) {
  const std::vector<Find> registered = everyRule();
  ASSERT_GE(registered.size(), 30U);
  for (const Shape &shape : kShapes) {
    Ladder together;
    std::string tables;
    for (const Find &rule : registered) {
      Ladder ladder;
      for (std::size_t rung = 0; rung < kFactors.size(); ++rung) {
        const auto steps = stepsOfMatching(rule, shape.entry(kFactors[rung]), kTimes);
        ASSERT_TRUE(steps.has_value()) << rule.name << " at " << shape.name;
        ladder.steps[rung] = *steps;
        together.steps[rung] += *steps;
      }
      if (ladder.steps.back() != 0) {
        tables += std::format("{}: {}; ", rule.name, ladder.table());
      }
      if (const auto exponent = ladder.exponent()) {
        EXPECT_LE(*exponent, kLinearWithSlack) << rule.name << " at " << shape.name << ": " << ladder.table();
      }
    }
    tables += std::format("together: {}", together.table());
    ::testing::Test::RecordProperty(std::string(shape.name), tables);
    const auto exponent = together.exponent();
    ASSERT_TRUE(exponent.has_value()) << shape.name << ": " << together.table();
    EXPECT_LE(*exponent, kLinearWithSlack) << "every rule at " << shape.name << ": " << together.table();
  }
}

} // namespace
} // namespace marble::normalize
