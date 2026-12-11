// --marble-normalize: rewrites the program's result term to its normal form. The result's terms are imported into an
// immutable graph (Normalize/Terms.h), normalized there by the driver (Normalize/Driver.h), the only place that knows
// the rules' order, and exported back as operations; the result then reads the export, the old terms are dead, and
// add, matmul and kron are flattened.

#include "marble/Support/Check.h"
#include "marble/Transforms/Passes.h"
#include "marble/Transforms/Programs.h"

#include "Normalize/Driver.h"
#include "Normalize/OneRule.h"
#include "Transforms/Flatten.h"

namespace marble {

#define GEN_PASS_DEF_MARBLENORMALIZE
#define GEN_PASS_DEF_MARBLEAPPLYRULE
#define GEN_PASS_DEF_MARBLEVERIFYNORMAL
#define GEN_PASS_DEF_MARBLEPIECES
#include "marble/Transforms/Passes.h.inc"

namespace {

struct NormalizePass : impl::MarbleNormalizeBase<NormalizePass> {
  using MarbleNormalizeBase::MarbleNormalizeBase;

  void runOnOperation() final {
    const ProgramOp program = getOperation();
    normalize::Work work;
    const normalize::Options options{.innerSumProduct = innerSumProduct,
                                     .forkCheck = forkCheck,
                                     .enforceTerminationOrder = enforceTerminationOrder,
                                     .seed = randomSeed,
                                     .checkTerms = std::nullopt,
                                     .checkSteps =
                                         checkSteps == 0 ? std::nullopt : std::optional<std::uint64_t>(checkSteps),
                                     .earlyApplicationCheck = kDevChecks};
    if (mlir::failed(normalize::normalizeResult(program, options, work))) {
      return signalPassFailure();
    }
    terms += work.terms;
    operands += work.operands;
    mathSteps += work.mathSteps;
    orderSteps += work.orderSteps;
    orderMisses += work.orderMisses;
    if (mlir::failed(detail::flattenMatrixOperands(program))) {
      signalPassFailure();
    }
  }
};

struct ApplyRulePass : impl::MarbleApplyRuleBase<ApplyRulePass> {
  using MarbleApplyRuleBase::MarbleApplyRuleBase;

  void runOnOperation() final {
    const mlir::FailureOr<std::uint64_t> count = applyRule(getOperation(), rule);
    if (mlir::failed(count)) {
      return signalPassFailure();
    }
    applied += *count; // NOLINT(bugprone-unchecked-optional-access): asked mlir::failed() above
  }
};

struct VerifyNormalPass : impl::MarbleVerifyNormalBase<VerifyNormalPass> {
  using MarbleVerifyNormalBase::MarbleVerifyNormalBase;

  void runOnOperation() final {
    if (mlir::failed(normalize::verifyNormal(getOperation(), innerSumProduct))) {
      signalPassFailure();
    }
    markAllAnalysesPreserved();
  }
};

struct PiecesPass : impl::MarblePiecesBase<PiecesPass> {
  void runOnOperation() final {
    if (mlir::failed(normalize::checkPieces(getOperation()))) {
      signalPassFailure();
    }
    markAllAnalysesPreserved();
  }
};

} // namespace

std::vector<std::string> normalizationRules() {
  std::vector<std::string> out;
  for (const normalize::Rule *rule : normalize::rules()) {
    out.emplace_back(rule->name);
  }
  return out;
}

mlir::FailureOr<std::uint64_t> applyRule(ProgramOp program, llvm::StringRef rule, std::size_t occurrence) {
  MARBLE_CHECK(count, normalize::applyRule(program, rule, occurrence));
  MARBLE_CHECK_OK(detail::flattenMatrixOperands(program));
  return count;
}

} // namespace marble
