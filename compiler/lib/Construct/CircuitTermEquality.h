#pragma once

#include "Construct/CircuitTerms.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::construct::declaration {

inline constexpr std::string_view kRepeatableCircuitMessage =
    "Return the same circuit on every call to circuit() for one match";

// Fresh local binders may have different node IDs. Compare their ordered edges and keep the correspondence in both
// directions so distinct binders cannot be confused. Payload terms refer to the same immutable prepared values.
inline bool sameCircuitOnSecondCall(const marble::declaration::detail::Arena &terms,
                                    marble::declaration::detail::NodeId first,
                                    llvm::function_ref<marble::declaration::Circuit()> circuit) {
  using namespace marble::declaration::detail;
  const NodeId second = Access::id(circuit());
  if (terms.issue() || !terms.find(first) || !terms.find(second))
    return false;
  if (first == second)
    return true;

  llvm::SmallVector<std::pair<NodeId, NodeId>> pending{{first, second}};
  llvm::DenseMap<std::size_t, std::size_t> checked;
  llvm::DenseMap<std::size_t, std::size_t> checkedInReverse;
  while (!pending.empty()) {
    const auto [left, right] = pending.pop_back_val();
    const auto [seen, fresh] = checked.try_emplace(left.position, right.position);
    if (!fresh) {
      if (seen->second != right.position)
        return false;
      continue;
    }
    if (!checkedInReverse.try_emplace(right.position, left.position).second)
      return false;

    const auto *a = terms.find(left);
    const auto *b = terms.find(right);
    if (!a || !b || a->operation != b->operation || a->sort != b->sort || a->literal != b->literal ||
        a->rule != b->rule || a->operandCount != b->operandCount)
      return false;
    if (left != right && (a->operation == Operation::exactNumber || a->operation == Operation::placedRegisters))
      return false;
    for (const auto [firstOperand, secondOperand] : llvm::zip_equal(terms.operands(*a), terms.operands(*b)))
      pending.emplace_back(firstOperand, secondOperand);
  }
  return true;
}

} // namespace marble::construct::declaration
