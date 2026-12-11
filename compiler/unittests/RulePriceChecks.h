#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MemoryBuffer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace marble::normalize::testing {

// Like the other fault ledgers, each row names one observed difference. A new difference
// fails the property; a resolved or missing witness fails until its row is removed.
class RulePriceChecks {
public:
  using Prices = std::set<std::string>;
  RulePriceChecks(std::string_view rule, std::string_view property) {
    static const auto observations = readLedger();
    const auto found = observations.find(std::format("{}:{}", rule, property));
    if (found != observations.end())
      known_ = found->second;
  }

  ::testing::AssertionResult compare(const std::string &subject, const std::string &other, const Prices &left,
                                     const Prices &right) {
    const auto found = known_.find({subject, other});
    if (found == known_.end()) {
      if (left == right)
        return ::testing::AssertionSuccess();
      return ::testing::AssertionFailure()
             << "Missing points: " << onlyIn(left, right) << "\nAdded points: " << onlyIn(right, left);
    }
    const auto expected = std::move(found->second);
    known_.erase(found);
    if (left == right)
      return ::testing::AssertionFailure()
             << "The two frontiers now agree. Remove the resolved ledger row for " << expected.reason;
    if (expected.missing != onlyIn(left, right) || expected.added != onlyIn(right, left))
      return ::testing::AssertionFailure()
             << "The price difference changed. Investigate the witness for " << expected.reason
             << "\nMissing points: " << onlyIn(left, right) << "\nAdded points: " << onlyIn(right, left);
    return ::testing::AssertionSuccess();
  }

  void finish() const {
    for (const auto &[inputs, difference] : known_)
      ADD_FAILURE() << "Exercise the recorded witness or remove its resolved row: " << difference.reason << "\n"
                    << inputs.first << "\n"
                    << inputs.second;
  }

private:
  struct Difference {
    std::string missing;
    std::string added;
    std::string reason;
  };
  using Observations = std::map<std::pair<std::string, std::string>, Difference>;
  static llvm::StringMap<Observations> readLedger() {
    llvm::StringMap<Observations> observations;
    const auto ledger = llvm::MemoryBuffer::getFile(MARBLE_SOURCE_DIR "/tests/ledger/rule_price_differences.tsv");
    if (!ledger) {
      ADD_FAILURE() << "Open tests/ledger/rule_price_differences.tsv to check known price differences.";
      return observations;
    }
    llvm::SmallVector<llvm::StringRef> lines;
    (*ledger)->getBuffer().split(lines, '\n', -1, false);
    for (const auto line : lines) {
      if (line.starts_with("#") || line.starts_with("rule\t"))
        continue;
      llvm::SmallVector<llvm::StringRef> fields;
      line.split(fields, '\t');
      if (fields.size() != 7) {
        ADD_FAILURE() << "Give each rule price observation its two inputs, missing and added points, and cause.";
        continue;
      }
      observations[std::format("{}:{}", fields[0].str(), fields[1].str())].emplace(
          std::pair(fields[2].str(), fields[3].str()),
          Difference{.missing = fields[4].str(), .added = fields[5].str(), .reason = fields[6].str()});
    }
    return observations;
  }
  static std::string onlyIn(const Prices &left, const Prices &right) {
    std::vector<std::string> points;
    std::ranges::set_difference(left, right, std::back_inserter(points));
    return llvm::join(points, " | ");
  }
  Observations known_;
};

} // namespace marble::normalize::testing
