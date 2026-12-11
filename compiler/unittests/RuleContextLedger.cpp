#include "RuleContextLedger.h"

#include "RuleExamples.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MemoryBuffer.h"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <tuple>

namespace marble::normalize::testing {

namespace {
// What the repository's growth tests call flat: an order of at most 0.25 over the upper half (tools/growth.py,
// ORDER_SLACK; tests/ledger/growth_orders.tsv).
constexpr double kFlatOrder = 0.25;
// A cost that does not grow can still add a few steps more at the top rung than at the middle one: each run counts
// whole steps of 1,024 operations, the last begun step counted whole (Context::settle_work), which moves the growth
// between two rungs by less than two steps; and a build with checks charges operations of its own, a few steps on the
// same compilation. Five steps covers both, and is far below what a copy of the factors adds (half a step a factor is
// twelve steps between the rungs), whatever the number of factors between them.
constexpr std::int64_t kFlatStepAllowance = 5;

constexpr std::size_t kMiddle = 0;
constexpr std::size_t kBetween = 1;
constexpr std::size_t kTop = kPaddedCounts.size() - 1;
// The rungs double: a part of the work that grows as k^p factors adds 2^p times as much from the rung between to the
// top as from the middle to the rung between.
static_assert(kPaddedCounts[kBetween] == 2 * kPaddedCounts[kMiddle] &&
              kPaddedCounts[kTop] == 2 * kPaddedCounts[kBetween]);

// Classes and nodes are exact counts: one more at the top than at the middle may grow.
constexpr std::array kCounts{std::tuple{&ExploredCounts::classes, "classes", std::int64_t{0}},
                             std::tuple{&ExploredCounts::nodes, "nodes", std::int64_t{0}},
                             std::tuple{&ExploredCounts::steps, "steps", kFlatStepAllowance}};

bool anyStopped(const Ladder &withRule, const Ladder &withoutRule, std::initializer_list<std::size_t> rungs) {
  return llvm::any_of(rungs, [&](std::size_t rung) { return withRule[rung].stopped || withoutRule[rung].stopped; });
}
} // namespace

bool mayGrow(const Ladder &withRule, const Ladder &withoutRule) {
  return anyStopped(withRule, withoutRule, {kMiddle, kTop}) || llvm::any_of(kCounts, [&](const auto &count) {
           const auto field = std::get<0>(count);
           const auto added = [&](std::size_t rung) { return withRule[rung].*field - withoutRule[rung].*field; };
           return added(kTop) - added(kMiddle) > std::get<2>(count);
         });
}

ContextGrowth contextGrowth(const Ladder &withRule, const Ladder &withoutRule) {
  ContextGrowth growth;
  growth.stopped = anyStopped(withRule, withoutRule, {kMiddle, kBetween, kTop});
  for (const auto &[field, what, rounding] : kCounts) {
    const auto added = [&](std::size_t rung) { return withRule[rung].*field - withoutRule[rung].*field; };
    if (added(kTop) - added(kMiddle) > rounding) {
      // The order of the work the rule adds, and the order of what each doubling of the factors adds to it: a part
      // that does not grow with the factors, however large, hides the first (2,291 steps and three steps a factor read
      // as order 0.02), never the second; a part that grows as log k adds the same at each doubling (order 0).
      const double ofWork = std::log2(static_cast<double>(std::max<std::int64_t>(1, added(kTop))) /
                                      static_cast<double>(std::max<std::int64_t>(1, added(kMiddle)))) /
                            std::log2(static_cast<double>(kPaddedCounts[kTop]) / kPaddedCounts[kMiddle]);
      const double ofDoublings = std::log2(std::max(0.5, static_cast<double>(added(kTop) - added(kBetween))) /
                                           std::max(0.5, static_cast<double>(added(kBetween) - added(kMiddle))));
      growth.order = std::max({growth.order, ofWork, ofDoublings});
    }
    growth.table += std::format("{}{} {}, {}, {}", growth.table.empty() ? "" : "; ", what, added(kMiddle),
                                added(kBetween), added(kTop));
  }
  growth.grows = growth.order > kFlatOrder;
  return growth;
}

std::vector<ContextCostRow> contextCostRows(llvm::StringRef contents) {
  std::vector<ContextCostRow> rows;
  llvm::SmallVector<llvm::StringRef> lines;
  contents.split(lines, '\n', -1, false);
  for (const auto line : lines) {
    if (line.starts_with("#") || line.starts_with("family\t"))
      continue;
    llvm::SmallVector<llvm::StringRef> fields;
    line.split(fields, '\t');
    if (fields.size() != 6) {
      ADD_FAILURE() << "Give each known context cost its family, rule, context, owner, today's numbers and cause.";
      continue;
    }
    rows.emplace_back(llvm::map_range(fields, [](llvm::StringRef field) { return field.str(); }));
  }
  return rows;
}

std::vector<ContextCostRow> contextCostRows() {
  const auto ledger = llvm::MemoryBuffer::getFile(MARBLE_SOURCE_DIR "/tests/ledger/rule_context_costs.tsv");
  if (!ledger) {
    ADD_FAILURE() << "Open tests/ledger/rule_context_costs.tsv to check known context costs.";
    return {};
  }
  return contextCostRows((*ledger)->getBuffer());
}

KnownContextCosts::KnownContextCosts(std::string_view family, std::string_view rule,
                                     const std::vector<ContextCostRow> &rows) {
  for (const auto &row : rows)
    if (row[0] == family && row[1] == rule)
      rows_.emplace_back(row[2], std::format("{} (owner: {})", row[5], row[3]));
}

void KnownContextCosts::observe(std::string_view context, const ContextVerdict &verdict) {
  const auto row = llvm::find_if(rows_, [&](const auto &known) { return known.first == context; });
  // A known cost waives growth only: a stop leaves the cost unknown, and is a failure of its own.
  if (verdict.stop) {
    ADD_FAILURE() << *verdict.stop;
    if (row != rows_.end())
      rows_.erase(row);
    return;
  }
  if (row == rows_.end()) {
    if (verdict.growth)
      ADD_FAILURE() << *verdict.growth;
    return;
  }
  const auto cause = row->second;
  rows_.erase(row);
  if (!verdict.growth)
    ADD_FAILURE() << "The context cost of " << context
                  << " is now flat. Remove its row from tests/ledger/rule_context_costs.tsv: " << cause;
}

void KnownContextCosts::finish() const {
  for (const auto &[context, cause] : rows_)
    ADD_FAILURE() << "Exercise the recorded context cost of " << context
                  << " or remove its row from tests/ledger/rule_context_costs.tsv: " << cause;
}

void checkContextLedgerNamesRegisteredRules(llvm::ArrayRef<RegisteredRule> rules) {
  for (const auto &row : contextCostRows())
    EXPECT_TRUE(
        llvm::any_of(rules, [&](const RegisteredRule &rule) { return rule.family == row[0] && rule.name == row[1]; }))
        << "Remove the row of tests/ledger/rule_context_costs.tsv that names no registered rule: " << row[0] << " "
        << row[1];
}

namespace {

// The strict mark itself, on rows of its own: a known cost that is still measured growing passes; one now flat, one
// not measured, and an unknown growing one fail with what to do.
const std::vector<ContextCostRow> &plantedRows() {
  static const auto rows =
      contextCostRows("family\trule\tcontext\towner\ttoday\tcause\n"
                      "Exploration\tplanted\tfactors that read only the row\tthe rule's owner\t-\tplanted\n"
                      "Exploration\tplanted\tfactors that read no index\tthe rule's owner\t-\tplanted\n");
  return rows;
}

const ContextVerdict growing{.growth = "still growing"};

TEST(RuleContextCosts, AKnownCostThatStillGrowsPasses) {
  KnownContextCosts known("Exploration", "planted", plantedRows());
  known.observe("factors that read only the row", growing);
  known.observe("factors that read no index", growing);
  known.finish();
}

TEST(RuleContextCosts, AKnownCostNowFlatFails) {
  KnownContextCosts known("Exploration", "planted", plantedRows());
  known.observe("factors that read no index", growing);
  EXPECT_NONFATAL_FAILURE(known.observe("factors that read only the row", {}), "is now flat. Remove its row");
}

TEST(RuleContextCosts, AKnownCostNotMeasuredFails) {
  KnownContextCosts known("Exploration", "planted", plantedRows());
  known.observe("factors that read only the row", growing);
  EXPECT_NONFATAL_FAILURE(known.finish(), "Exercise the recorded context cost of factors that read no index");
}

TEST(RuleContextCosts, AnUnknownGrowingCostFails) {
  KnownContextCosts known("Exploration", "another", plantedRows());
  EXPECT_NONFATAL_FAILURE(known.observe("factors that read only the row", {.growth = "Context cost failed."}),
                          "Context cost failed.");
  known.observe("factors that read no index", {});
  known.finish();
}

// A known cost waives growth only: an exploration that stopped before its fixpoint fails, row or not.
TEST(RuleContextCosts, AStopIsNeverAKnownCost) {
  KnownContextCosts known("Exploration", "planted", plantedRows());
  EXPECT_NONFATAL_FAILURE(
      known.observe("factors that read only the row", {.growth = "still growing", .stop = "exploration stopped"}),
      "exploration stopped");
  EXPECT_NONFATAL_FAILURE(known.observe("factors that read no index", {.stop = "exploration stopped"}),
                          "exploration stopped");
  known.finish();
}

// A ladder whose runs without the rule cost `base` steps, and with it `base` plus `added` at each rung.
Ladder withAdded(std::array<std::int64_t, kPaddedCounts.size()> added, std::int64_t base = 1000) {
  Ladder ladder;
  for (std::size_t rung = 0; rung < ladder.size(); ++rung)
    ladder[rung] = {.classes = 40, .nodes = 90, .steps = base + added[rung]};
  return ladder;
}
Ladder withoutRule(std::int64_t base = 1000) { return withAdded({0, 0, 0}, base); }

// A copy whose work grows like the factors, even by half a step a factor, grows: 4, 8 and 16 steps. So do six steps
// more at the top than at the middle, where they multiply the count.
TEST(RuleContextCosts, LinearlyGrowingStepsGrow) {
  const auto growth = contextGrowth(withAdded({4, 8, 16}), withoutRule());
  EXPECT_TRUE(growth.grows) << growth.table;
  EXPECT_NEAR(growth.order, 1.0, 1e-9);
  EXPECT_TRUE(contextGrowth(withAdded({1, 3, 7}), withoutRule()).grows);
}

// Rounding and a check build's own charges move a few steps, so five steps more at the top is flat however small the
// counts; and a large constant with a few steps more at the top is flat by its order.
TEST(RuleContextCosts, RoundingAndChecksAreFlat) {
  EXPECT_FALSE(contextGrowth(withAdded({1, 2, 3}), withoutRule()).grows);
  EXPECT_FALSE(contextGrowth(withAdded({2, 3, 7}), withoutRule()).grows);
  EXPECT_FALSE(contextGrowth(withAdded({900, 902, 905}), withoutRule()).grows);
}

// A part that does not grow with the factors hides none that does: half a step a factor beside 2,000 steps grows, and
// so does what a copy of the factors added beside the planted rule's constant (2,291, 2,315, 2,362). A part that grows
// as log k, adding the same at each doubling, is flat.
TEST(RuleContextCosts, AConstantHidesNoGrowth) {
  for (const auto added :
       {std::array<std::int64_t, 3>{2004, 2008, 2016}, std::array<std::int64_t, 3>{2291, 2315, 2362}}) {
    const auto growth = contextGrowth(withAdded(added), withoutRule());
    EXPECT_TRUE(growth.grows) << growth.table << " order " << growth.order;
  }
  EXPECT_FALSE(contextGrowth(withAdded({2000, 2010, 2020}), withoutRule()).grows);
}

// The middle and top rungs say alone where the work may grow: no more than rounding between them is flat whatever the
// rung between them holds; more, or a stop, is read on all three.
TEST(RuleContextCosts, TheMiddleAndTopRungsSayWhereItMayGrow) {
  EXPECT_FALSE(mayGrow(withAdded({900, 902, 905}), withoutRule()));
  EXPECT_FALSE(mayGrow(withAdded({900, 0, 905}), withoutRule()));
  EXPECT_TRUE(mayGrow(withAdded({2291, 0, 2362}), withoutRule()));
  auto stopped = withoutRule();
  stopped.back().stopped = true;
  EXPECT_TRUE(mayGrow(stopped, withoutRule()));
}

// Classes and nodes are exact: one more at the top than at the middle grows where its order passes the flat one.
TEST(RuleContextCosts, ExactCountsGrowByOne) {
  auto with = withoutRule();
  for (auto &rung : with)
    rung.classes += 2;
  with.back().classes += 1;
  EXPECT_TRUE(contextGrowth(with, withoutRule()).grows);
}

// A stopped run is reported as such, whatever the counts.
TEST(RuleContextCosts, AStoppedRunIsReported) {
  auto with = withoutRule();
  with[1].stopped = true;
  const auto growth = contextGrowth(with, withoutRule());
  EXPECT_TRUE(growth.stopped);
  EXPECT_FALSE(growth.grows);
}

} // namespace

} // namespace marble::normalize::testing
