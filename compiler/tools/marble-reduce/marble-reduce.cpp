// marble-reduce: MLIR's reducer with the builtin, func and marble dialects and MARBLE's passes registered. It shrinks
// a failing input while an interestingness test, a program run on each candidate, still calls it interesting:
//   marble-reduce input.mlir --reduction-tree="test=tools/reduce_interesting.sh \
//       test-arg='<message>',marble-opt,--marble-unfold,--marble-normalize"
// tools/reduce_interesting.sh is that test for a marble-opt command failing with a message. MLIR's reduction tree
// erases the operations a candidate does not need, at every region, and keeps a candidate only if it verifies and the
// test calls it interesting: a term the result reads cannot go, and an input that fails to verify cannot be reduced,
// so the failure must be a pass's. The dialect has no reduction patterns of its own: a term replaced by one of its
// operands would have to know which one the failure needs.
// MLIR's multithreading is off, as in marble-opt. --marble-domain="n >= 1, N >= 2" is read here,
// ahead of the reducer's own options (tools/common/DomainFlag.h).

#include <string>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Tools/mlir-reduce/MlirReduceMain.h"
#include "llvm/Support/raw_ostream.h"

#include "common/DomainFlag.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Transforms/Passes.h"
#include "marble/Transforms/TestPasses.h"

int main(int argc, char **argv) {
  std::vector<char *> args(argv, argv + argc);
  std::expected<marble::math::Domain, std::string> domain = marble::tools::takeDomainFlag(args);
  if (!domain.has_value()) {
    llvm::errs() << "marble-reduce: " << domain.error() << "\n";
    return 1;
  }
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  marble::registerMarbleDialect(registry);
  marble::registerMarbleDomain(registry, *std::move(domain));
  marble::registerMarblePasses();
  marble::registerTestPasses();

  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  return mlir::failed(mlir::mlirReduceMain(static_cast<int>(args.size()), args.data(), context)) ? 1 : 0;
}
