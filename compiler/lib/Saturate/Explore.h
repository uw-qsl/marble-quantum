#pragma once

#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"

namespace marble::compiler {
struct Report;
}

namespace marble::saturate {

struct Seeded;

std::vector<std::string> explorationRuleNames();
bool hasExplorationRule(std::string_view name);
mlir::LogicalResult explore(Seeded &seeded, const std::set<std::string> &excludedRules, compiler::Report &report);

// Exercise the same scheduler with a permutation of the rule priorities in tests.
mlir::LogicalResult exploreInOrder(Seeded &seeded, const std::set<std::string> &excludedRules, compiler::Report &report,
                                   llvm::ArrayRef<std::size_t> priority);

} // namespace marble::saturate
