#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace marble::normalize::testing {

// One compilation's exploration: the e-graph's classes and nodes at its end, the steps of work it took, and whether
// it stopped before its fixpoint.
struct ExploredCounts {
  std::int64_t classes = 0;
  std::int64_t nodes = 0;
  std::int64_t steps = 0;
  bool stopped = false;
};

// The upper half of a ladder of padded factors (2, 4, 8, 16, 32), over which an order is read.
inline constexpr std::array kPaddedCounts{8U, 16U, 32U};
using Ladder = std::array<ExploredCounts, kPaddedCounts.size()>;

// What a rule adds to the explorations of a ladder: whether its added classes, nodes or steps grow with the padded
// factors, the largest upper-half order among them, the counts as a table, and whether an exploration stopped. The
// order is read on the work it adds and on what each doubling of the factors adds to it: a part that does not grow with
// the factors (the rule's work on the rest of the match), however large, hides the first, never the second.
struct ContextGrowth {
  bool grows = false;
  bool stopped = false;
  double order = 0;
  std::string table;
};
ContextGrowth contextGrowth(const Ladder &withRule, const Ladder &withoutRule);
// Whether what a rule adds may grow, read on the middle and top rungs alone: an exploration stopped, or a count adds
// more at the top than at the middle beyond its rounding. Where it may not, contextGrowth finds it flat whatever the
// rung between them holds.
bool mayGrow(const Ladder &withRule, const Ladder &withoutRule);

// The rows of tests/ledger/rule_context_costs.tsv: family, rule, context, owner, today's numbers and cause; from
// `contents`, or from the file.
using ContextCostRow = llvm::SmallVector<std::string, 6>;
std::vector<ContextCostRow> contextCostRows(llvm::StringRef contents);
std::vector<ContextCostRow> contextCostRows();

// One context's verdict: the failure's text where the cost grows, and where an exploration stopped.
struct ContextVerdict {
  std::optional<std::string> growth;
  std::optional<std::string> stop;
};

// The rows for one registration: a known context cost must still be measured and must still grow, so that the row
// goes with the change that makes the cost flat.
class KnownContextCosts {
public:
  KnownContextCosts(std::string_view family, std::string_view rule, const std::vector<ContextCostRow> &rows);
  void observe(std::string_view context, const ContextVerdict &verdict);
  // Every row of the registration was measured.
  void finish() const;

private:
  std::vector<std::pair<std::string, std::string>> rows_;
};

} // namespace marble::normalize::testing
