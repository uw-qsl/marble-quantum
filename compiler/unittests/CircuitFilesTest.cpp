// detail::circuitFiles (Entry/CircuitFiles.h): every circuit of a report gets files of its own, whatever the circuits'
// marks, including two frontier results published as one (marked alike) and targets whose names fill the file
// system's room; the headlines keep their names.

#include <array>
#include <climits>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "Entry/CircuitFiles.h"
#include "marble/compiler/Report.h"

namespace marble::compiler::detail {
namespace {

#ifdef NAME_MAX
constexpr std::size_t kNameMax = NAME_MAX;
#else
constexpr std::size_t kNameMax = 255;
#endif

Report reportOf(std::vector<std::map<std::string, std::string>> targets,
                const std::vector<std::pair<std::size_t, std::string>> &circuits) {
  Report report;
  report.targets = std::move(targets);
  for (const auto &[target, mark] : circuits) {
    report.circuits.push_back(CircuitReport{.target = target, .headline = mark});
  }
  return report;
}

// Every name given, each once (a counted file's and a unitary file's alike), and each within the file system's room.
void expectOwnNames(const Report &report) {
  const std::vector<std::optional<CircuitFiles>> files = circuitFiles(report);
  ASSERT_EQ(files.size(), report.circuits.size());
  std::set<std::string> seen;
  for (const auto &named : files) {
    ASSERT_TRUE(named.has_value());
    for (const std::string *name : {&named->circuit, &named->unitary}) {
      EXPECT_TRUE(seen.insert(*name).second) << *name;
      EXPECT_LE(name->size(), kNameMax) << *name;
    }
  }
}

TEST(CircuitFilesTest, TheHeadlinesKeepTheirNamesAndEachFrontierCircuitHasItsOwn) {
  const std::string least(kLeastAlpha);
  const std::string cost(kLeastCost);
  const Report report = reportOf({{{"n", "3"}}, {{"n", "5"}}}, {{0, least},
                                                                {0, cost},
                                                                {0, "frontier 2"},
                                                                {0, "frontier 2"},
                                                                {0, "frontier 3"},
                                                                {0, "frontier 2"},
                                                                {1, std::string(kBothHeadlines)},
                                                                {1, "frontier 2"}});
  const std::vector<std::optional<CircuitFiles>> files = circuitFiles(report);
  std::vector<std::pair<std::string, std::string>> names;
  for (const auto &named : files) {
    ASSERT_TRUE(named.has_value());
    names.emplace_back(named->circuit, named->unitary);
  }
  const std::vector<std::pair<std::string, std::string>> expected{
      {"n=3.qasm", "n=3.unitary.qasm"},
      {"n=3.cost.qasm", "n=3.cost.unitary.qasm"},
      {"n=3.frontier-2.qasm", "n=3.frontier-2.unitary.qasm"},
      {"n=3.frontier-2-2.qasm", "n=3.frontier-2-2.unitary.qasm"},
      {"n=3.frontier-3.qasm", "n=3.frontier-3.unitary.qasm"},
      {"n=3.frontier-2-3.qasm", "n=3.frontier-2-3.unitary.qasm"},
      {"n=5.qasm", "n=5.unitary.qasm"},
      {"n=5.frontier-2.qasm", "n=5.frontier-2.unitary.qasm"}};
  EXPECT_EQ(names, expected);
  expectOwnNames(report);
}

// Every sequence of up to four circuits over two targets, each mark a headline's or one of three frontier places
// (1, 2 and 12, whose namesakes' counts could read alike were they written without a separator): own names.
TEST(CircuitFilesTest, EverySequenceOfMarksGivesOwnNames) {
  const std::array<std::string, 6> marks{std::string(kLeastAlpha),
                                         std::string(kLeastCost),
                                         std::string(kBothHeadlines),
                                         "frontier 1",
                                         "frontier 2",
                                         "frontier 12"};
  constexpr std::size_t kChoices = std::size_t{2} * 6; // a target, then a mark
  std::size_t sequences = 0;
  for (std::size_t length = 1; length <= 4; ++length) {
    std::size_t count = 1;
    for (std::size_t k = 0; k < length; ++k) {
      count *= kChoices;
    }
    for (std::size_t code = 0; code < count; ++code) {
      std::vector<std::pair<std::size_t, std::string>> circuits;
      for (std::size_t k = 0, rest = code; k < length; ++k, rest /= kChoices) {
        circuits.emplace_back(rest % kChoices / marks.size(), marks[rest % marks.size()]);
      }
      expectOwnNames(reportOf({{{"n", "3"}}, {{"n", "31"}}}, circuits));
      ++sequences;
    }
  }
  EXPECT_EQ(sequences, 12U + 144U + 1728U + 20736U);
}

// A target whose name fills the room the headlines' files leave (a value of 232 digits, a 302-digit value written
// short with its digest, many parameters past even that) still gives its frontier circuits names of their own within
// the file system's limit; the headline keeps the target's name.
TEST(CircuitFilesTest, TargetsThatFillTheRoomGiveEveryCircuitANameWithinIt) {
  const std::string least(kLeastAlpha);
  std::map<std::string, std::string> many;
  for (char name = 'a'; name <= 'h'; ++name) {
    many.emplace(std::string(1, name), std::string(302, '7'));
  }
  for (const auto &target : {std::map<std::string, std::string>{{"N", std::string(232, '9')}},
                             std::map<std::string, std::string>{{"N", "1" + std::string(301, '0')}}, many}) {
    const Report report = reportOf({target}, {{0, least}, {0, "frontier 4"}, {0, "frontier 4"}, {0, "frontier 17"}});
    expectOwnNames(report);
    const auto files = circuitFiles(report);
    ASSERT_TRUE(files.front().has_value());
    const auto headlineOnly = circuitFiles(reportOf({target}, {{0, least}}));
    ASSERT_TRUE(headlineOnly.front().has_value());
    EXPECT_EQ(files.front()->circuit, headlineOnly.front()->circuit);
  }
}

} // namespace
} // namespace marble::compiler::detail
