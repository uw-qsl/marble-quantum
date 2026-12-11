// Rules written as headers (Normalize/Declarations/Rule.h), read by the matcher and the schedulers: what each finds
// against its old form where one is left, the term assignment of a sum or product, the overlap check, waits and the
// exploration schedule.
#include "HeaderRuleFixture.h"
#include "Normalize/Driver.h"
#include "Normalize/Equivalence.h"
#include "Normalize/Rules/ImageExtraction.h"
#include "RuleExamples.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Rules/BracketSigns.h"
#include "Saturate/Rules/EarlySplit.h"
#include "Saturate/Stencil.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/StringExtras.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace marble::normalize {
namespace {

namespace headers = marble::header_rules_test;
using namespace header_test;

// Where `Target` is listed in `rules`.
template <class Target, class... RuleClasses> constexpr std::size_t listedAt(RuleList<RuleClasses...>) {
  std::size_t position = 0;
  std::size_t found = sizeof...(RuleClasses);
  ((std::same_as<Target, RuleClasses> ? found = position++ : position++), ...);
  return found;
}

// A rule of the old form that waits for a header rule, and the order both forms sit in.
struct WaitsForAHeader : declaration::Rule<"an old form waiting"> {
  using waits_for = declaration::Or<headers::WaitingHeader>;
};
static_assert(declaration::reductionPositions(RuleList<headers::WaitingHeader, headers::FirstHeader>{}) ==
              std::array<std::size_t, 2>{1, 0});
static_assert(
    declaration::reductionPositions(RuleList<WaitsForAHeader, headers::WaitingHeader, headers::FirstHeader>{}) ==
    std::array<std::size_t, 3>{2, 1, 0});

TEST(HeaderRules, ExampleHeadersApplyAsTheirOldForms) {
  for (const std::string_view size : {"2", "4"}) {
    auto program = header_test::program(size);
    ASSERT_TRUE(program);
    ASSERT_TRUE(program->build.has_value());
    auto &build = *program->build;
    {
      SCOPED_TRACE("bracket complement");
      // The requirements decide which factor is complemented, in any written order: one complement for each entry
      // with one bracket that is no equality, none for the others.
      const auto count = [&](std::string_view entry) -> std::optional<std::size_t> {
        const auto terms = entries(build, program->type, {entry});
        if (terms.size() != 1) {
          return std::nullopt;
        }
        const auto found = applications(ruleFor<saturate::exploration::BracketComplement>, build, terms.front());
        return found ? std::optional(found->size()) : std::nullopt;
      };
      for (const std::string_view entry :
           {"[$row < 1] * $column", "[$row == $column] * [$row < 1] * ($column + 1)",
            "[$row < 1] * [$row == $column] * ($column + 1)", "($column + 1) * [$row == $column] * [$row < 1]"}) {
        SCOPED_TRACE(entry);
        EXPECT_EQ(count(entry), std::optional<std::size_t>(1));
      }
      for (const std::string_view entry : {"[$row < 1] * [$column < 1]", "[$row == $column]", "$row + 1"}) {
        SCOPED_TRACE(entry);
        EXPECT_EQ(count(entry), std::optional<std::size_t>(0));
      }
    }
  }
}

// WaitsFor<...> holds a match back while a rule it names could apply: constant extraction waits for exponential split
// at exp(row + column) and for distribution at 3 * (row + 1)... and for no rule at 3 * row.
TEST(HeaderRules, WaitsForHoldsAMatchBack) {
  for (const std::string_view size : {"2", "4"}) {
    auto program = header_test::program(size);
    ASSERT_TRUE(program);
    ASSERT_TRUE(program->build.has_value());
    auto &build = *program->build;
    auto terms = subjects<ConstantExtraction>(build, program->type);
    llvm::append_range(terms, entries(build, program->type, {"3 * ($row + 1)", "2 * exp($row + $column)"}));
    std::size_t held = 0;
    for (const TermId term : terms) {
      held += heldBack(ruleFor<ConstantExtraction>, build, term);
    }
    EXPECT_GT(held, 0U);
    const auto alone = entries(build, program->type, {"3 * $row", "2 * $row * $column"});
    for (const TermId term : alone) {
      SCOPED_TRACE(text(build.terms(), term));
      EXPECT_EQ(heldBack(ruleFor<ConstantExtraction>, build, term), 0U);
      const auto applied = applications(ruleFor<ConstantExtraction>, build, term);
      ASSERT_TRUE(applied.has_value());
      EXPECT_EQ(applied->size(), 1U);
    }
  }
}

// Sum sinking's WaitsFor<ScaleExtraction> only orders: scale extraction never matches a sum of matrices over an index,
// the term sum sinking rewrites, so the wait never holds a match of it back; the match it must not take while scale
// extraction could still rewrite the summand is excluded by its when(). Sum sinking comes after scale extraction in
// the reduction order.
TEST(HeaderRules, SumSinkingWaitsOnlyToOrder) {
  for (const std::string_view size : {"2", "4"}) {
    auto program = header_test::program(size);
    ASSERT_TRUE(program);
    ASSERT_TRUE(program->build.has_value());
    auto &build = *program->build;
    std::size_t families = 0;
    for (const TermId term : subjects<SumSinking>(build, program->type)) {
      SCOPED_TRACE(text(build.terms(), term));
      if (!isFamily(build.terms().at(term).kind)) {
        continue;
      }
      ++families;
      const std::optional<Matched> scaled =
          ruleFor<ScaleExtraction>.match(build.queries(), term, {}, Operands::readAsTheyStand);
      ASSERT_TRUE(scaled.has_value());
      EXPECT_TRUE(llvm::all_of(scaled->redexes, [](const Redex &redex) { return redex.patternRefusal.has_value(); }));
      EXPECT_EQ(heldBack(ruleFor<SumSinking>, build, term), 0U);
    }
    EXPECT_GT(families, 0U);
  }
  constexpr auto rules = declaration::flattenRuleLists(ReductionRules{});
  constexpr auto order = declaration::reductionPositions(rules);
  const auto rank = [&](std::size_t listed) { return std::ranges::find(order, listed) - order.begin(); };
  EXPECT_LT(rank(listedAt<ScaleExtraction>(rules)), rank(listedAt<SumSinking>(rules)));
}

// Every match of a rule applies: exponential split with each case that matches a factor, where the old form took the
// first case. Distribution multiplies out one sum of the entry that reads the row and the column in an application,
// and sum lifting lifts one of the entry's sums: the first by value, whichever is written first.
TEST(HeaderRules, EveryMatchOfAnEntryRuleApplies) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto count = [&](const Rule &rule, std::string_view entry) -> std::optional<std::size_t> {
    const auto term = comprehension(build, program->type, entry);
    if (!term) {
      return std::nullopt;
    }
    const auto found = applications(rule, build, *term);
    return found ? std::optional(found->size()) : std::nullopt;
  };
  EXPECT_EQ(count(ruleFor<Distribution>, "($row + $column) * ($row + 2 * $column)"), std::optional<std::size_t>(1));
  EXPECT_EQ(count(ruleFor<Distribution>, "($row + $column) * ($row + 2 * $column) * ($column + 3 * $row)"),
            std::optional<std::size_t>(1));
  EXPECT_EQ(count(ruleFor<Distribution>, "($row + $column) * 3"), std::optional<std::size_t>(1));
  EXPECT_EQ(count(ruleFor<SumLifting>,
                  "(sum $k : Range 4. $k * $row * $column) * (sum $j : Range 3. $j * $row * $column + 1)"),
            std::optional<std::size_t>(1));
  EXPECT_EQ(count(ruleFor<SumLifting>,
                  "(sum $j : Range 3. $j * $row * $column + 1) * (sum $k : Range 4. $k * $row * $column)"),
            std::optional<std::size_t>(1));
  EXPECT_EQ(count(ruleFor<ExponentialSplit>, "(-1)^($row + $column)"), std::optional<std::size_t>(2));
  EXPECT_EQ(count(ruleFor<ExponentialSplit>, "exp($row + $column)"), std::optional<std::size_t>(1));
}

// The normal form of each written order of `factors` (an entry that multiplies them, a program of `size`), every one
// ≈ to the first, the fork check on: distribution multiplies out the entry's sums that read the row and the column,
// and sum lifting lifts the entry's sums, first by value, so no written order decides how entry sum groups the terms
// or how the lifted sums nest.
void expectOneNormalForm(std::string_view size, std::vector<std::string> factors) {
  auto program = header_test::program(size);
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  Equivalence equivalence(build.queries());
  std::optional<TermId> first;
  marble::sort(factors);
  do {
    std::string entry;
    for (const std::string &factor : factors) {
      entry += (entry.empty() ? "(" : " * (") + factor + ")";
    }
    SCOPED_TRACE(entry);
    const std::optional<TermId> term = comprehension(build, program->type, entry);
    ASSERT_TRUE(term.has_value());
    Driver driver(build, Options{.forkCheck = true});
    const std::optional<TermId> normal = driver.normal(*term, {}, ReductionOf::program);
    ASSERT_TRUE(normal.has_value());
    if (!first) {
      first = *normal;
      continue;
    }
    const std::optional<bool> same = equivalence.equivalent(*first, *normal, {});
    ASSERT_TRUE(same.has_value());
    EXPECT_TRUE(*same) << text(build.terms(), *first) << "\nand\n" << text(build.terms(), *normal);
  } while (std::ranges::next_permutation(factors).found);
}

// Every order of the factors of a product of sums that read the row and the column has one normal form: interleaved
// axes, closed summands, a factor that reads one side, and every product of two, and some of three, of six sums of two
// to four terms (the row, the column, their product and numbers, with small coefficients).
TEST(HeaderRules, EveryOrderOfAProductOfMixedSumsHasOneNormalForm) {
  expectOneNormalForm(R"(2", "3)", {"$row.1 + 2 * $column.2 + 1", "$row.2 + $column.1 + 1"});
  expectOneNormalForm("4", {"$row + 2 * $column + 1", "$row + $column + 3"});
  expectOneNormalForm("4", {"$column - $row", "2 + $row + $column", "$column * $column + 1"});
  const std::array<std::string, 6> sums{"$row + $column",
                                        "$row + 2 * $column + 1",
                                        "2 * $row * $column + 3",
                                        "$row * $column + $row + 2",
                                        "3 * $column + $row * $column",
                                        "$row + $column + $row * $column + 1"};
  for (std::size_t first = 0; first < sums.size(); ++first) {
    for (std::size_t second = first + 1; second < sums.size(); ++second) {
      expectOneNormalForm("4", {sums.at(first), sums.at(second)});
    }
  }
  for (const auto &[first, second, third] :
       std::array<std::array<std::size_t, 3>, 4>{{{0, 1, 2}, {1, 3, 5}, {2, 4, 5}, {0, 3, 4}}}) {
    expectOneNormalForm("4", {sums.at(first), sums.at(second), sums.at(third)});
  }
}

// Every order of the factors of a product of sums over an index whose summands read the row and the column has one
// normal form: two sums over one range, over two ranges, three sums, and a factor beside them.
TEST(HeaderRules, EveryOrderOfAProductOfLiftedSumsHasOneNormalForm) {
  const std::string first = "sum $a : Range 4. [$a < $row + $column]";
  const std::string second = "sum $b : Range 4. [$b < $row + 2 * $column]";
  const std::string third = "sum $c : Range 5. [$c < 2 * $row + $column] * ($c + 3)";
  expectOneNormalForm("4", {first, second});
  expectOneNormalForm("4", {first, third});
  expectOneNormalForm("4", {first, second, third});
  expectOneNormalForm("4", {first, "$row + 1", second});
}

// An Any takes one term at a time: a product or sum of k terms that all meet its requirements gives k matches, and one
// of k terms of which m meet them gives m.
TEST(HeaderRules, AnyGivesOneMatchPerTermItAccepts) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto count = [&](const Rule &rule, std::string_view entry) -> std::optional<std::size_t> {
    const auto term = comprehension(build, program->type, entry);
    if (!term) {
      return std::nullopt;
    }
    const auto found = rule.match(build.queries(), *term, {}, Operands::readAsTheyStand);
    if (mlir::failed(found)) {
      return std::nullopt;
    }
    return found->redexes.size();
  };
  std::string product = "exp($row)";
  std::string sum = "exp($row)";
  for (std::size_t terms = 2; terms <= 8; ++terms) {
    product += " * ($row + " + std::to_string(terms) + ")";
    sum += " + exp(" + std::to_string(terms) + " * $row)";
    SCOPED_TRACE(terms);
    EXPECT_EQ(count(ruleFor<headers::OneRowFactor>, product), std::optional(terms));
    EXPECT_EQ(count(ruleFor<headers::OneRowFactor>, product + " * ($column + 1)"), std::optional(terms));
    EXPECT_EQ(count(ruleFor<headers::OneRowSummand>, sum), std::optional(terms));
    EXPECT_EQ(count(ruleFor<headers::OneRowSummand>, sum + " + $column"), std::optional(terms));
  }
  EXPECT_EQ(count(ruleFor<headers::OneRowFactor>, "$column * ($column + 1)"), std::optional(std::size_t{0}));
}

// A requirement's matches(pattern) is a question asked of each factor on its own: Formula{} in it stands for any
// formula each time it is asked, whatever an earlier factor, attempt or entry matched it with. The matches of an entry
// are then the same in every written order of its factors.
TEST(HeaderRules, ARequirementAsksEachFactorOnItsOwn) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  const auto count = [&](const Rule &rule, const std::string &entry) -> std::optional<std::size_t> {
    const auto term = comprehension(build, program->type, entry);
    if (!term) {
      return std::nullopt;
    }
    const auto found = rule.match(build.queries(), *term, {}, Operands::readAsTheyStand);
    if (mlir::failed(found)) {
      return std::nullopt;
    }
    return found->redexes.size();
  };
  struct Example {
    std::vector<std::string> factors;
    std::size_t alone;
    std::size_t besideEqualities;
  };
  const std::vector<Example> examples{
      // two brackets, neither an equality's: each is another bracket beside the one picked
      {.factors = {"[$row < 2]", "[$column < 3]", "($row + 1)"}, .alone = 0, .besideEqualities = 0},
      {.factors = {"[$row < 2]", "[not $column == 3]", "[$row == $column + 1]"}, .alone = 0, .besideEqualities = 0},
      {.factors = {"[$row == $column + 1]", "[$row < 2]", "[$column < 3]", "[$row == 2]"},
       .alone = 0,
       .besideEqualities = 0},
      // one bracket that is no equality's
      {.factors = {"[$row < 2]", "($column + 3)", "($row + 1)"}, .alone = 1, .besideEqualities = 1},
      {.factors = {"[$row < 2]", "[$row == $column + 1]", "($row + 1)"}, .alone = 0, .besideEqualities = 1},
      {.factors = {"[$row == 2]", "[$row == $column + 1]", "[not $column == 3]"}, .alone = 0, .besideEqualities = 1}};
  for (const auto &[factors, alone, besideEqualities] : examples) {
    auto order = factors;
    marble::sort(order);
    do {
      const std::string entry = llvm::join(order, " * ");
      SCOPED_TRACE(entry);
      EXPECT_EQ(count(ruleFor<headers::OneBracketAlone>, entry), std::optional(alone));
      EXPECT_EQ(count(ruleFor<headers::OneBracketBesideEqualities>, entry), std::optional(besideEqualities));
    } while (std::ranges::next_permutation(order).found);
  }
  // Bracket complement's own header: one complement per entry, wherever an equality's bracket is written.
  const std::string equality = "[($row >> 0 & 1) == ($column >> 0 & 1)]";
  const std::string unequal = "[($row >> 1 & 1) != ($column >> 1 & 1)]";
  const std::string less = "[$row < $column]";
  const auto complements = [&](std::vector<std::string> factors, std::size_t expected) {
    marble::sort(factors);
    do {
      SCOPED_TRACE(llvm::join(factors, " * "));
      EXPECT_EQ(count(ruleFor<saturate::exploration::BracketComplement>, llvm::join(factors, " * ")),
                std::optional(expected));
    } while (std::ranges::next_permutation(factors).found);
  };
  complements({equality, unequal, less}, 0);
  complements({unequal, less}, 0);
  complements({equality, unequal}, 1);
  complements({equality, less, "($row + 1)"}, 1);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A product over a list that took no term is the identity: as a factor of a product it adds nothing, so bracket signs
// writes two comparisons of the column as the rest and their two diagonals (no comparison reads the row).
TEST(HeaderRules, AProductOverNoTermsAddsNoFactor) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("N", "N >= 8");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  for (const std::string_view entry :
       {"[($column >> 0 & 1) == 1] * [($column >> 1 & 1) == 1] * [$row == $column xor 4]",
        "[($row >> 0 & 1) == 1] * [$row == $column xor 4] * [($row >> 1 & 1) == 1]"}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, program->type, entry);
    ASSERT_TRUE(term.has_value());
    const auto written = applications(ruleFor<saturate::exploration::BracketSigns>, build, *term);
    ASSERT_TRUE(written.has_value());
    ASSERT_EQ(written->size(), 1U);
    EXPECT_EQ(std::ranges::count(written->front(), '@'), 2) << written->front();
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// The overlap check reads what the matcher accepts: a factor that reads the row and the column is accepted by both
// several-term placeholders of OverlappingParts.
TEST(HeaderRules, OverlapCheckReadsTheMatcherAnswers) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto overlap = [&](auto header, std::string_view entry) -> std::optional<std::string_view> {
    const auto term = comprehension(build, program->type, entry);
    EXPECT_TRUE(term.has_value());
    using Header = decltype(header);
    return term ? declaration::requirementOverlapAt<Header>(build.queries(), *term) : std::nullopt;
  };
  EXPECT_EQ(overlap(headers::OverlappingParts{}, "$row * $column * ($row + $column)"),
            std::optional<std::string_view>("make the requirements disjoint"));
  EXPECT_EQ(overlap(headers::OverlappingParts{}, "$row * ($column + 1) * 3"), std::nullopt);
  for (const TermId term : subjects<ConstantExtraction>(build, program->type)) {
    SCOPED_TRACE(text(build.terms(), term));
    EXPECT_EQ(declaration::requirementOverlapAt<ConstantExtraction>(build.queries(), term), std::nullopt);
  }
}

// In one step over the factors every case that matches a factor applies: one redex with the first matching case of
// each factor, and one more for each other case that matches a factor.
TEST(HeaderRules, EveryMatchingCaseApplies) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto found = [&](std::string_view entry) -> std::optional<std::vector<std::string>> {
    const auto term = comprehension(build, program->type, entry);
    return term ? applications(ruleFor<headers::PhaseTurns>, build, *term) : std::nullopt;
  };
  const auto one = found("phase($row, 4) * $column");
  ASSERT_TRUE(one.has_value());
  EXPECT_EQ(one->size(), 2U);
  const auto two = found("phase($row, 4) * phase($column, 8)");
  ASSERT_TRUE(two.has_value());
  EXPECT_EQ(two->size(), 3U);
  const auto none = found("$row * $column");
  ASSERT_TRUE(none.has_value());
  EXPECT_TRUE(none->empty());
}

// applies<R> and rewritten_by<R> ask the rule R about the matrix they are given, in the matched entry's scope.
TEST(HeaderRules, ScopedQueriesAskTheNamedRule) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto terms = entries(build, program->type, {"exp($row + $column)", "$row * $column"});
  ASSERT_EQ(terms.size(), 2U);
  const auto split = applications(ruleFor<ExponentialSplit>, build, terms[0]);
  ASSERT_TRUE(split.has_value());
  EXPECT_EQ(split->size(), 1U);
  EXPECT_EQ(applications(ruleFor<headers::AsTheSplitWrites>, build, terms[0]), split);
  EXPECT_EQ(applications(ruleFor<headers::AsTheSplitWrites>, build, terms[1]),
            std::optional(std::vector<std::string>{}));
}

TEST(HeaderRules, TheSchedulerSharesMatchesOnlyForOperationsThatPreserveTranspose) {
  using saturate::exploration::canReuseUnderTranspose;
  EXPECT_TRUE(canReuseUnderTranspose(ruleFor<KroneckerSplitByAxes>));
  EXPECT_TRUE(canReuseUnderTranspose(ruleFor<saturate::exploration::EarlySplit>));
  EXPECT_FALSE(canReuseUnderTranspose(ruleFor<headers::OneRowFactor>));
  EXPECT_FALSE(canReuseUnderTranspose(ruleFor<ConstantExtraction>));
}

TEST(HeaderRules, AxisSplitsKeepFactorOrderInBothViews) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto check = [&](const Rule &rule, MatrixType type, std::string_view entry) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, type, entry);
    ASSERT_TRUE(term);
    const auto subject = build.terms().transpose(*term);
    ASSERT_TRUE(mlir::succeeded(subject));
    const auto asWritten = rightSide(build, rule, *term, {});
    ASSERT_TRUE(mlir::succeeded(asWritten));
    ASSERT_TRUE(asWritten->has_value());
    const auto reversedAxes = rightSide(build, rule, *subject, {}, false, SubjectOrientation::transposed);
    ASSERT_TRUE(mlir::succeeded(reversedAxes));
    ASSERT_TRUE(reversedAxes->has_value());
    const auto restored = build.terms().transpose(**reversedAxes);
    ASSERT_TRUE(mlir::succeeded(restored));
    EXPECT_EQ(text(build.terms(), **asWritten), text(build.terms(), *restored));
  };
  for (const auto entry : {"$row * ($column + 1)", "($row + 2) * $column", "3 * [$row < 2] * [$column >= 1]"}) {
    check(ruleFor<KroneckerSplitByAxes>, program->type, entry);
  }
  for (const auto entry :
       {"$row * ($column + 1) + ($row + 2) * $column", "$row * ($column + 1) + $row * ($column + 2)"}) {
    check(ruleFor<saturate::exploration::EarlySplit>, program->type, entry);
  }
  const auto size = program->type.getRows().getSizes().front();
  const auto tuple = build.shape({size, size, size});
  const auto plane = build.shape({size, size});
  check(ruleFor<KroneckerSplitByAxes>, build.type(tuple, plane),
        "[$row.1 == $column.2] * $row.2 * ($row.3 + $column.1)");
}

// A case that uses a construct the matcher does not read never silently fails to apply: the message names the rule, the
// case and the construct, and where the construct is written.
TEST(HeaderRules, AnUnreadConstructIsNamed) {
  const auto expectUnread = [](const std::optional<std::string> &message, std::string_view rule,
                               llvm::StringRef caseName, std::string_view construct) {
    ASSERT_TRUE(message.has_value()) << rule;
    const std::string expected = "rule \"" + std::string(rule) + "\", case " + caseName.str() +
                                 ": the matcher does not read " + std::string(construct) + " yet (HeaderRuleFixture.h:";
    EXPECT_EQ(message->substr(0, expected.size()), expected);
    EXPECT_EQ(message->back(), ')');
  };
  expectUnread(declaration::unreadConstruct<headers::UsesAbs>(), "uses abs", llvm::getTypeName<headers::UsesAbs>(),
               "abs");
  expectUnread(declaration::unreadConstruct<headers::PowerOfTwoInWhen>(), "power of two in when",
               llvm::getTypeName<headers::PowerOfTwoInWhen>(), "is_power_of_two");
  expectUnread(declaration::unreadConstruct<headers::SignOnTheRight>(), "sign on the right",
               llvm::getTypeName<headers::SignOnTheRight>(), "sign");
  // a placement the matcher does not read is named, with what to write instead
  const auto expectPlacement = [](const std::optional<std::string> &message, std::string_view rule,
                                  std::string_view construct, std::string_view instead) {
    ASSERT_TRUE(message.has_value()) << rule;
    EXPECT_NE(message->find("rule \"" + std::string(rule) + "\""), std::string::npos) << *message;
    EXPECT_NE(message->find(construct), std::string::npos) << *message;
    EXPECT_NE(message->find(instead), std::string::npos) << *message;
    EXPECT_EQ(message->back(), ')') << *message;
  };
  expectPlacement(declaration::unreadConstruct<headers::AnyInsideAFactor>(), "any inside a factor",
                  "an Any<Formula> outside the entry's own sum or product",
                  "write the entry as entry_comprehension(factor * rest)");
  expectPlacement(declaration::unreadConstruct<headers::TwoAnys>(), "two anys",
                  "a second Any<Formula> in one sum or product", "keep one Any<Formula>");
  expectUnread(declaration::unreadConstruct<headers::MatrixRun>(), "matrix run",
               llvm::getTypeName<headers::MatrixRun>(), "Each<Matrix>");
  const auto &window = declaration::unreadConstruct<headers::WindowWithoutRuns>();
  ASSERT_TRUE(window.has_value());
  EXPECT_NE(window->find("window without runs"), std::string::npos);
  EXPECT_NE(window->find("write a matrix window between two Each<Matrix> runs"), std::string::npos);
  // Where the rule lists its cases, the case is the one that uses the construct.
  expectUnread(declaration::unreadConstruct<headers::CasesWithAbs>(), "cases with abs",
               llvm::getTypeName<headers::AbsCase>(), "abs");
  // The example headers are read.
  EXPECT_EQ(declaration::unreadConstruct<headers::PhaseTurns>(), std::nullopt);
  EXPECT_EQ(declaration::unreadConstruct<saturate::exploration::BracketComplement>(), std::nullopt);
  EXPECT_EQ(declaration::unreadConstruct<headers::OneRowFactor>(), std::nullopt);
  EXPECT_EQ(declaration::unreadConstruct<headers::OneRowSummand>(), std::nullopt);
  EXPECT_EQ(declaration::unreadConstruct<headers::OverlappingParts>(), std::nullopt);
  EXPECT_EQ(declaration::unreadConstruct<headers::AsTheSplitWrites>(), std::nullopt);
}

TEST(HeaderRules, AnEnclosingMatrixBelongsToAFormulaCase) {
  const auto &fault = declaration::unreadConstruct<headers::EnclosingMatrixInAMatrixRule>();
  ASSERT_TRUE(fault);
  EXPECT_NE(fault->find("use enclosing_matrix() in a formula case"), std::string::npos);
}

TEST(HeaderRules, GroupedTermsMustAppearOnBothSides) {
  const auto &fault = declaration::unreadConstruct<headers::GroupOnOneSide>();
  ASSERT_TRUE(fault);
  EXPECT_NE(fault->find("group on one side"), std::string::npos);
  EXPECT_NE(fault->find("write each_group(...) + others on both sides of the same case"), std::string::npos);
}

TEST(HeaderRules, GroupedKroneckerProductsRequireAnUnrestrictedEndFactor) {
  const auto &fault = declaration::unreadConstruct<headers::GroupWithRestrictedEnd>();
  ASSERT_TRUE(fault);
  EXPECT_NE(fault->find("use an unrestricted Any<Matrix> for the end factor of a grouped Kronecker product"),
            std::string::npos);
}

TEST(HeaderRules, RepeatedPatternsMustBindTheOperandsTheyRepeat) {
  const auto &group = declaration::unreadConstruct<headers::GroupWithoutScales>();
  ASSERT_TRUE(group);
  EXPECT_NE(group->find("write each_group around a sum_over of scaled matrix terms in lhs()"), std::string::npos);

  const auto &product = declaration::unreadConstruct<headers::UnusedProductIterator>();
  ASSERT_TRUE(product);
  EXPECT_NE(product->find("name an Each<Formula> in the pattern that product_over repeats"), std::string::npos);
}

TEST(HeaderRules, AConditionalRightSideRequiresAProvedBranch) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  for (const auto &[entry, expected] : std::initializer_list<std::pair<std::string_view, std::size_t>>{
           {"[$row < 2]", 1}, {"[$row < -2]", 1}, {"[$row < $column - 1]", 0}}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, program->type, entry);
    ASSERT_TRUE(term);
    const auto matches = applications(ruleFor<headers::ConditionalRightSide>, build, *term);
    ASSERT_TRUE(matches);
    EXPECT_EQ(matches->size(), expected);
  }
}

// Matching such a header fails with that message, at the term it was asked of.
TEST(HeaderRules, AnUnreadConstructFailsTheMatch) {
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  const auto term = comprehension(build, program->type, "$row + 1");
  ASSERT_TRUE(term.has_value());
  std::vector<std::string> emitted;
  const mlir::ScopedDiagnosticHandler handler(&program->context, [&](mlir::Diagnostic &diagnostic) {
    emitted.push_back(diagnostic.str());
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(ruleFor<headers::UsesAbs>.match(build.queries(), *term, {}, Operands::readAsTheyStand)));
  const auto &fault = declaration::unreadConstruct<headers::UsesAbs>();
  ASSERT_TRUE(fault.has_value());
  EXPECT_EQ(emitted, std::vector{*fault});
}

// A condition that proves two formulas equal authorizes a rewrite only where they are: the planted rule rewrites an
// equality bracket to 1 where its condition proves the sides equal. Sums of products of one comparison B and weights
// are equal exactly where their expanded forms are, in both orders, whichever summand's weight the equality kept as
// factors; B is each of three comparisons, two of which are 0 at any point.
TEST(HeaderRules, AnEqualityConditionAuthorizesARewriteOnlyWhereTheSidesAreEqual) {
  auto program = header_test::program("3");
  ASSERT_TRUE(program);
  ASSERT_TRUE(program->build.has_value());
  auto &build = *program->build;
  struct Example {
    std::string_view left;
    std::string_view right;
    bool equal;
  };
  for (const std::string_view bracket : {"[$row < $column]", "[$column < $row]", "[$row == $column]"}) {
    const auto spelled = [&](std::string_view text) {
      std::string out;
      for (const char c : text) {
        out += c == 'B' ? std::string(bracket) : std::string(1, c);
      }
      return out;
    };
    for (const auto &[left, right, equal] : std::initializer_list<Example>{
             {.left = "B * $row + B * $column", .right = "B * $row + B * ($column + 1)", .equal = false},
             {.left = "B * $row + B * $column", .right = "B * $column + B * $row", .equal = true},
             {.left = "B * $row + B * $column", .right = "B * ($row + $column)", .equal = true},
             {.left = "B * ($row + 3) - B * ($row + 2)", .right = "B", .equal = true}}) {
      for (const bool swapped : {false, true}) {
        const std::string entry =
            std::format("[{} == {}]", spelled(swapped ? right : left), spelled(swapped ? left : right));
        SCOPED_TRACE(entry);
        const auto term = comprehension(build, program->type, entry);
        ASSERT_TRUE(term.has_value());
        const auto found = applications(ruleFor<headers::ProvedEqualityIsOne>, build, *term);
        ASSERT_TRUE(found.has_value());
        EXPECT_EQ(found->size(), equal ? 1U : 0U);
      }
    }
  }
}

// The image rules take a part by its width's value: spellings of one part take it alike, whatever exponents cancel
// between the ends of a product's range (2 · (2^N + i^2) and 2^(N + 1) + 2 i^2 both have the width 2 (N - 1)^2 + 1).
TEST(HeaderRules, TheImageRulesReadAPartsWidthByValue) {
  auto program = header_test::program("N", "N >= 4");
  ASSERT_TRUE(program);
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): program() engages build whenever it returns a program
  auto &build = *program->build;
  const auto count = [&](const Rule &rule, std::string_view entry) -> std::optional<std::size_t> {
    const auto terms = entries(build, program->type, {entry});
    if (terms.size() != 1) {
      return std::nullopt;
    }
    const auto found = applications(rule, build, terms.front());
    return found ? std::optional(found->size()) : std::nullopt;
  };
  for (const Rule *rule : {&ruleFor<IndexMapExtraction>, &ruleFor<ImageExtraction>}) {
    SCOPED_TRACE(rule->name);
    const auto expanded = count(*rule, "[(2 ^ (N + 1) + 2 * $row ^ 2) xor $column < 2 ^ (N + 1) + 3]");
    ASSERT_TRUE(expanded.has_value());
    for (const std::string_view factored : {"[((2 ^ N + $row ^ 2) * 2) xor $column < 2 ^ (N + 1) + 3]",
                                            "[(2 * (2 ^ N + $row ^ 2)) xor $column < 2 ^ (N + 1) + 3]"}) {
      SCOPED_TRACE(factored);
      EXPECT_EQ(count(*rule, factored), expanded);
    }
  }
  EXPECT_GT(count(ruleFor<IndexMapExtraction>, "[(2 ^ (N + 1) + 2 * $row ^ 2) xor $column < 2 ^ (N + 1) + 3]"),
            std::optional<std::size_t>(0));
}

// The axes of the row and the column are counted in each match: a guard on them holds for a row of one axis, and on a
// row of two it is refuted before the substitution after it is read, so matching does not fail.
TEST(HeaderRules, AxesAreCountedInEachMatch) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  const auto plain = comprehension(build, program->type, "$row - $column");
  ASSERT_TRUE(plain.has_value());
  const auto one = applications(ruleFor<headers::OneAxisEach>, build, *plain);
  ASSERT_TRUE(one.has_value());
  EXPECT_EQ(one->size(), 1U);
  const auto four = build.integer(4);
  ASSERT_TRUE(mlir::succeeded(four));
  const auto pair = build.shape({*four, *four});
  const auto entry = build.queries().answered(
      math::parse_formula(build.queries().formulas(), "($row.1 + $column.1) * ($row.2 + $column.2)"));
  ASSERT_TRUE(mlir::succeeded(entry));
  const auto tuple = build.comp(build.type(pair, pair), "row", "column", *entry);
  ASSERT_TRUE(mlir::succeeded(tuple));
  const auto none = applications(ruleFor<headers::OneAxisEach>, build, *tuple);
  ASSERT_TRUE(none.has_value());
  EXPECT_TRUE(none->empty());
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// if_ in a right side has three outcomes: the first branch where its condition is proved, the second where it is
// refuted, and no application at all where it is neither.
TEST(HeaderRules, AnUndecidedChoiceDeclines) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  struct Example {
    std::string_view entry;
    std::size_t applications;
    bool written = false; // the first branch writes the entry as it was
  };
  for (const auto &[entry, count, asItWas] :
       std::initializer_list<Example>{{.entry = "$row + 1", .applications = 1, .written = true},
                                      {.entry = "-1 - $row", .applications = 1},
                                      {.entry = "$row - $column", .applications = 0}}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, program->type, entry);
    ASSERT_TRUE(term.has_value());
    const auto found = applications(ruleFor<headers::SignedEntry>, build, *term);
    ASSERT_TRUE(found.has_value());
    ASSERT_EQ(found->size(), count);
    if (count == 1) {
      EXPECT_EQ(found->front() == text(build.terms(), *term), asItWas) << found->front();
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Under each_group, when() is asked of each group: one application merges every group it holds for and leaves the
// others as they are, and where it holds for none the rule does not apply.
TEST(HeaderRules, EachGroupAsksWhenOfEachGroup) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  const auto first = comprehension(build, program->type, "$row + $column");
  const auto second = comprehension(build, program->type, "$row * $column");
  ASSERT_TRUE(first.has_value() && second.has_value());
  const auto sum = [&](std::initializer_list<std::pair<std::int64_t, TermId>> terms) -> mlir::FailureOr<TermId> {
    llvm::SmallVector<TermId> summands;
    for (const auto &[factor, matrix] : terms) {
      MARBLE_CHECK(number, build.integer(factor));
      MARBLE_CHECK(term, build.scale(*number, matrix));
      summands.push_back(*term);
    }
    return build.join(Kind::add, program->type, summands);
  };
  const auto positive = sum({{2, *first}, {3, *first}});
  const auto negative = sum({{-1, *second}, {-2, *second}});
  const auto both = sum({{2, *first}, {-1, *second}, {3, *first}, {-2, *second}});
  ASSERT_TRUE(mlir::succeeded(positive) && mlir::succeeded(negative) && mlir::succeeded(both));
  const auto &rule = ruleFor<headers::PositiveLikeTerms>;
  const auto merged = applications(rule, build, *positive);
  ASSERT_TRUE(merged.has_value());
  EXPECT_EQ(merged->size(), 1U);
  const auto none = applications(rule, build, *negative);
  ASSERT_TRUE(none.has_value());
  EXPECT_TRUE(none->empty());
  const auto one = applications(rule, build, *both);
  ASSERT_TRUE(one.has_value());
  ASSERT_EQ(one->size(), 1U);
  // The first group's coefficients are added up; the second group's two terms are written as they were.
  EXPECT_NE(one->front().find('5'), std::string::npos) << one->front();
  EXPECT_EQ(one->front().find("-3"), std::string::npos) << one->front();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A periodic stencil is read by its value at exploration: the header's pattern, whatever order it lists its factors
// in, matches the stencil once, its brackets written either way round; the shift maps written, one shift in each term,
// add up to the stencil.
TEST(HeaderRules, APeriodicStencilIsReadByItsValue) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  Driver driver(build, {});
  const auto reduce = [&](TermId term, const Env &env) { return driver.normal(term, env, ReductionOf::alternative); };
  for (const auto *entry : {"[$row == ($column + 1) mod 4] + 2 * [$column == $row]", "[$column == ($row + 1) mod 4]"}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, program->type, entry);
    ASSERT_TRUE(term.has_value());
    declaration::Scope scope{
        .queries = build.queries(), .term = *term, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
    const auto found = declaration::findScheduled<headers::PeriodicStencil>(scope);
    ASSERT_TRUE(mlir::succeeded(found));
    ASSERT_EQ(llvm::count_if(*found, [](const Redex &redex) { return !redex.patternRefusal; }), 1);
    math::ExactExprs exact(build.queries().context(), build.queries().formulas());
    for (const Redex &redex : *found) {
      if (!redex.patternRefusal) {
        testing::checkRightSide(build, *term, redex, exact);
      }
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A right side may use one pair of indices in two comprehensions in a row: each reads the pair's indices as the axes
// of its own coordinate, and the right side has the value of the matched matrix.
TEST(HeaderRules, APairIsReadInEachComprehension) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  const auto term = comprehension(build, program->type, "$row + 2 * $column");
  ASSERT_TRUE(term.has_value());
  declaration::Scope scope{.queries = build.queries(), .term = *term};
  const auto found = declaration::findScheduled<headers::GatherAndScatter>(scope);
  ASSERT_TRUE(mlir::succeeded(found));
  ASSERT_EQ(found->size(), 1U);
  math::ExactExprs exact(build.queries().context(), build.queries().formulas());
  testing::checkRightSide(build, *term, found->front(), exact);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A one_of(...) placeholder that only when() and the right side read is tried with each of its values: the case
// applies once, with the value when() accepts, and the right side has the value of the matched matrix.
TEST(HeaderRules, AChoiceOutsideTheLeftSideTakesEachValue) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  const auto term = comprehension(build, program->type, "$row + 2 * $column");
  ASSERT_TRUE(term.has_value());
  declaration::Scope scope{.queries = build.queries(), .term = *term};
  const auto found = declaration::findScheduled<headers::ScaledByAChoice>(scope);
  ASSERT_TRUE(mlir::succeeded(found));
  ASSERT_EQ(found->size(), 1U);
  math::ExactExprs exact(build.queries().context(), build.queries().formulas());
  testing::checkRightSide(build, *term, found->front(), exact);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A comparison is read as its half sum whichever half the pattern writes first: the two orders find the same.
TEST(HeaderRules, AHalfSumIsReadInEitherOrder) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = *program->build;
  build.queries().enableComparisonSigns();
  std::size_t applied = 0;
  for (const auto *entry :
       {"[parity($row) == 1] * ($row + $column)", "[parity($row) == 0] * [parity($column) == 1] * 3"}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, program->type, entry);
    ASSERT_TRUE(term.has_value());
    const auto halfFirst = applications(ruleFor<headers::HalfFirst>, build, *term);
    const auto signFirst = applications(ruleFor<headers::SignFirst>, build, *term);
    ASSERT_TRUE(halfFirst.has_value() && signFirst.has_value());
    EXPECT_EQ(*halfFirst, *signFirst);
    applied += halfFirst->size();
  }
  EXPECT_GT(applied, 0U);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A group is judged by its own values, whatever order the alternatives of a summand's class are read in: two summands
// that are each, among their alternatives, twice a matrix are taken together once, also where an alternative that is
// no multiple of 2 is read after the multiple (exploration reads a class's members in the order they arrived).
TEST(HeaderRules, AGroupIsJudgedByItsOwnValues) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto program = header_test::program("4");
  ASSERT_TRUE(program);
  auto &build = program->build.value();
  const auto first = comprehension(build, program->type, "2 * ($row + $column)");
  const auto second = comprehension(build, program->type, "2 * ($row * $column)");
  const auto firstBody = comprehension(build, program->type, "$row + $column");
  const auto secondBody = comprehension(build, program->type, "$row * $column");
  ASSERT_TRUE(first && second && firstBody && secondBody);
  const auto two = build.integer(2);
  ASSERT_TRUE(mlir::succeeded(two));
  const auto firstScaled = build.scale(two.value(), firstBody.value());
  const auto secondScaled = build.scale(two.value(), secondBody.value());
  const auto sum = build.join(Kind::add, program->type, {first.value(), second.value()});
  ASSERT_TRUE(mlir::succeeded(firstScaled) && mlir::succeeded(secondScaled) && mlir::succeeded(sum));
  const std::array multipleLast{second.value(), secondScaled.value()};
  const std::array multipleFirst{secondScaled.value(), second.value()};
  for (const auto *order : {&multipleLast, &multipleFirst}) {
    SCOPED_TRACE(order == &multipleLast ? "the multiple of 2 read last" : "the multiple of 2 read first");
    const auto firstChoices = std::make_shared<declaration::AvailableMatrices>();
    firstChoices->add(first.value());
    firstChoices->add(firstScaled.value());
    const auto secondChoices = std::make_shared<declaration::AvailableMatrices>();
    for (const auto alternative : *order)
      secondChoices->add(alternative);
    const auto choices = [&](TermId term, const Env &) -> std::shared_ptr<const declaration::AvailableMatrices> {
      return term == first.value() ? firstChoices : term == second.value() ? secondChoices : nullptr;
    };
    declaration::Scope scope{.queries = build.queries(), .term = sum.value(), .matrixChoices = choices};
    const auto found = declaration::findScheduled<headers::GroupsOfOneFactor>(scope);
    ASSERT_TRUE(mlir::succeeded(found));
    EXPECT_EQ(llvm::count_if(found.value(), [](const Redex &redex) { return !redex.patternRefusal; }), 1);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Every rule header registered for reduction or exploration is read: no case of one uses a construct the matcher does
// not read. The build runs this test (unittests/CMakeLists.txt).
TEST(HeaderRules, EveryRegisteredHeaderIsRead) { EXPECT_EQ(unreadHeaderConstructs(), std::vector<std::string>{}); }

// Exploration offers every header rule for the transposed matrix too, with each case's matches added.
TEST(HeaderRules, ExplorationOffersTheTranspose) {
  const auto scheduled = saturate::exploration::scheduleDeclaration<saturate::exploration::BracketComplement>();
  EXPECT_EQ(scheduled.name, "bracket complement");
  EXPECT_TRUE(scheduled.alsoApplyUnderTranspose);
  EXPECT_FALSE(scheduled.cases.stopAfterFirst);
  EXPECT_EQ(scheduled.pattern.kind, std::optional(Kind::comp));
  const auto split = saturate::exploration::scheduleDeclaration<ExponentialSplit>();
  EXPECT_TRUE(split.alsoApplyUnderTranspose);
  EXPECT_EQ(split.cases.count, 0U);
}

} // namespace
} // namespace marble::normalize
