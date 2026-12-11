// Normalizes a program's result (Driver.h's normalizeResult): it is imported as terms written as they read, rewritten
// to normal form, and exported back as operations. With a seed, the rules run in a random order and that normal form
// must be equivalent (≈) to the strategy's, a check that the result does not depend on the order of rewriting; the
// both-ways check and the fork check run last where they are on.

#include "Driver.h"
#include "Transfer.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <format>

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "marble-normalize"

namespace marble::normalize {

mlir::LogicalResult normalizeResult(ProgramOp program, const Options &options, Work &work) {
  auto result = mlir::cast<ReturnOp>(program.getBody().front().getTerminator());
  const math::MeterSite workSite(MarbleDialect::of(program.getContext()).math(), {.stage = "normalization"});
  Terms terms(program.getLoc());
  const mlir::FailureOr<TermId> root =
      mlir::failed(renameApart(program)) ? mlir::FailureOr<TermId>() : importTerm(terms, result.getValue());
  MARBLE_CHECK_OK(root);
  MARBLE_CHECK(queries, Queries::of(program, terms, options.innerSumProduct));
  Build build(*queries);
  Driver driver(build, options);
  const mlir::FailureOr<TermId> imported = driver.written(*root, {}); // the program as it reads
  MARBLE_CHECK(normal, mlir::failed(imported) ? imported : driver.normal(*imported, {}, ReductionOf::program));
  if (options.seed != 0) { // a random order: the strategy's normal form must be ≈ to it
    Driver strategy(build, Options{.innerSumProduct = options.innerSumProduct,
                                   .enforceTerminationOrder = options.enforceTerminationOrder,
                                   .checkTerms = queries->checkAllowance(),
                                   .checkSteps = options.checkSteps});
    const mlir::FailureOr<TermId> expected = strategy.normal(*imported, {}, ReductionOf::program);
    mlir::FailureOr<bool> same =
        mlir::failed(expected) ? mlir::FailureOr<bool>() : Equivalence(*queries).equivalent(*expected, *normal, {});
    MARBLE_CHECK_OK(same);
    if (!*same) {
      return reportInternalError(
          program.getLoc(), "checking normalization order",
          math::internal_error(std::format("With seed {}, the normal form t{} = {} differs from t{} = {}", options.seed,
                                           normal->value, text(terms, *normal), expected->value,
                                           text(terms, *expected)))
              .error());
    }
  }
  result.getValueMutable().assign(exportTerm(terms, *normal, program, KroneckerGroups::byTheirFactors));
  work = Work{.terms = terms.size(),
              .operands = terms.operandsBuilt(),
              .mathSteps = queries->context().work_spent(),
              .orderSteps = driver.orderSteps()};
  const mlir::LogicalResult forks =
      mlir::failed(driver.checkEarlyApplications()) ? mlir::failure() : driver.checkForks();
  // The termination order's misses, the forks' applications among them: a development advisory, counted, by rule in
  // the trace.
  for (const auto &[rule, count] : driver.terminationOrderMisses()) {
    LLVM_DEBUG(llvm::dbgs() << "order: misses at the rule `" << rule << "`: " << count << "\n");
    work.orderMisses += count;
  }
  return forks;
}

} // namespace marble::normalize
