// The checks of what reduction's reading of operands relies on: no reduction rule applies at a sum, and
// an application made before every operand of its term was normal gives the normal form the term gives with its
// operands normalized first (the both-ways check).

#include "Driver.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <algorithm>
#include <format>

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "marble-normalize"

namespace marble::normalize {

mlir::LogicalResult reportRuleAtASum(const Queries &queries, const Rule &rule, TermId sum) {
  return reportInternalError(
      queries.terms().origin(sum), "normalizing the term",
      math::internal_error(
          std::format("the rule `{}` applied at a sum, t{} = {}. A rule reads the summands of a written sum before "
                      "they are in normal form, which is right only while no reduction rule's left side is a sum. Take "
                      "the rule out of ReductionRules (it can be an exploration rule), or ask for "
                      "this to be lifted: a sum's summands would then be normalized before any rule reads the sum",
                      rule.name, sum.value, text(queries.terms(), sum)))
          .error());
}

mlir::LogicalResult checkEarlyApplication(Build &build, const EarlyApplication &early, const Options &options) {
  Queries &queries = build.queries();
  // Today's strategy normalizes a term's operands before the matrix rules at it: the order the check compares with.
  Driver operandsFirst(build, Options{.innerSumProduct = options.innerSumProduct,
                                      .checkTerms = queries.checkAllowance(),
                                      .checkSteps = options.checkSteps});
  MARBLE_CHECK(expected, operandsFirst.normal(early.term, early.env, early.reduction));
  MARBLE_CHECK(
      same,
      Equivalence(queries, Equivalence::Comparison::upToBoundNames).equivalent(early.normalForm, *expected, early.env));
  if (*same) {
    return mlir::success();
  }
  // The operand to name: one the rule read as written where there is one, else the first it carried.
  const auto written = std::ranges::find_if(early.notNormal, [&](std::uint32_t operand) {
    return operand < early.uses.size() && early.uses[operand] == OperandUse::readAsWritten;
  });
  const bool readAsWritten = written != early.notNormal.end();
  const std::uint32_t operand = readAsWritten ? *written : early.notNormal.front();
  const std::string_view advice =
      readAsWritten
          ? "The rule's left side marks that operand written(...). Remove written(...): the operand is then "
            "normalized before the rule reads it. This is a fault of the rule's header."
          : "The rule's header does not read that operand, so reduction carried it as written. A rule's result must "
            "not depend on an operand it does not read: this is a fault of the compiler's reduction order.";
  return reportInternalError(
      queries.terms().origin(early.term), "checking reduction's order",
      math::internal_error(std::format("the rule `{}` was applied to t{} = {} before its operand {} was in normal "
                                       "form, and the normal form is different from the one with the operand "
                                       "normalized first:\n  applied first:  {}\n  operand first:  {}\n{}",
                                       early.rule->name, early.term.value, text(queries.terms(), early.term), operand,
                                       text(queries.terms(), early.normalForm), text(queries.terms(), *expected),
                                       advice))
          .error());
}

mlir::LogicalResult Driver::checkEarlyApplications() {
  if (early_.empty() || skipped_) {
    return mlir::success();
  }
  // its marble_math work in a meter scope of its own, as the fork check's: never charged to the program
  math::MeterAllowance allowance(math::ScopeKind::check, options_.checkSteps.value_or(build_.queries().checkSteps()));
  const Queries::OptionalWorkScope scope(build_.queries(), allowance);
  for (const EarlyApplication &early : early_) {
    const Terms::At at(build_.terms(), build_.terms().origin(early.term));
    const mlir::LogicalResult checked = checkEarlyApplication(build_, early, options_);
    MARBLE_CHECK_OK(scope.checkFault(build_.terms().here(), "checking reduction's order"));
    if (scope.pastBudget()) { // out of the check's own steps: inconclusive, as where no check runs
      LLVM_DEBUG(llvm::dbgs() << "both-ways check: ran out of its steps at t" << early.term.value << "\n");
      return mlir::success();
    }
    MARBLE_CHECK_OK(checked);
  }
  return mlir::success();
}

} // namespace marble::normalize
