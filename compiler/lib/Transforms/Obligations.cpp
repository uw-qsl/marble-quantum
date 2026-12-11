// --marble-obligations (Obligations.h): finds the program's sites and decides their obligations on the program as
// written, before unfold. The program is left unchanged; the report goes to the file the option names.

#include "marble/Transforms/Obligations.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Transforms/Passes.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

namespace marble {

#define GEN_PASS_DEF_MARBLEOBLIGATIONS
#include "marble/Transforms/Passes.h.inc"

namespace {

struct ObligationsPass : impl::MarbleObligationsBase<ObligationsPass> {
  using MarbleObligationsBase::MarbleObligationsBase;

  void runOnOperation() final {
    obligations::Options options{.data = data};
    const auto consts = obligations::parseConsts(*getOperation()->getContext(), this->consts);
    if (!consts.has_value()) {
      getOperation().emitOpError() << "cannot read the consts: " << consts.error();
      return signalPassFailure();
    }
    options.consts = *consts;
    const mlir::FailureOr<obligations::Checked> checked = obligations::check(
        getOperation(), options, obligations::Policy{.strict = strict, .exploratory = exploratory, .compile = compile});
    if (mlir::failed(checked)) {
      return signalPassFailure();
    }
    const obligations::Checked &result = *checked; // NOLINT(bugprone-unchecked-optional-access): checked above
    sites += result.sites;
    pathGuards += result.pathGuards;
    pathSteps += result.pathSteps;
    guardTableSteps += result.guardTableSteps;
    pathReads += result.pathReads;
    mathSteps += result.mathSteps;
    if (!report.empty()) {
      std::error_code error;
      llvm::raw_fd_ostream out(report, error);
      if (error) {
        getOperation().emitOpError() << "cannot write the report " << report << ": " << error.message();
        return signalPassFailure();
      }
      out << result.report;
    }
    if (result.failed) {
      return signalPassFailure();
    }
    markAllAnalysesPreserved();
  }
};

} // namespace
} // namespace marble
