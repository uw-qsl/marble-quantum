// marble-lsp-server: MLIR's language server with the builtin, func and marble dialects, giving editors diagnostics,
// hover and go to definition on the IR (for a const or table named in a symbol position; the names inside a formula's
// text are not symbol references). A program's own domain comes with its marble.program; --marble-domain="n >= 1"
// gives the dialect one for module attributes outside a program (tools/common/DomainFlag.h). Every document gets its
// own context from the registry, so the domain is registered with the registry, which hands it to each context.

#include <string>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-lsp-server/MlirLspServerMain.h"
#include "llvm/Support/raw_ostream.h"

#include "common/DomainFlag.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

int main(int argc, char **argv) {
  std::vector<char *> args(argv, argv + argc);
  std::expected<marble::math::Domain, std::string> domain = marble::tools::takeDomainFlag(args);
  if (!domain.has_value()) {
    llvm::errs() << "marble-lsp-server: " << domain.error() << "\n";
    return 1;
  }
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  marble::registerMarbleDialect(registry);
  marble::registerMarbleDomain(registry, *std::move(domain));
  return mlir::failed(mlir::MlirLspServerMain(static_cast<int>(args.size()), args.data(), registry)) ? 1 : 0;
}
