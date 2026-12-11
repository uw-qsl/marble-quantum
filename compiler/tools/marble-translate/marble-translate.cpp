// marble-translate: MLIR's translation driver with the marble and circuit dialects and one translation,
// --circuit-to-qasm: each circuit.circuit of the module as an OpenQASM 3 program (Circuit/Qasm.h), several separated by
// a comment line, so that lit tests text in, text out. MLIR 23's driver dereferences its translation parser when none
// is registered and none is asked for, so a run with no option but a file would crash without one; with one, the driver
// says "must be specified at least once".

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"
#include "mlir/Tools/mlir-translate/Translation.h"

#include "marble/Circuit/Qasm.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace {

mlir::LogicalResult circuitToQasm(mlir::Operation *op, llvm::raw_ostream &os) {
  bool first = true;
  mlir::LogicalResult result = mlir::success();
  op->walk([&](marble::circuit::CircuitOp circuit) {
    const std::expected<marble::circuit::Qasm, std::string> qasm = marble::circuit::emitQasm(circuit);
    if (!qasm.has_value()) {
      result = circuit.emitError() << qasm.error();
      return;
    }
    os << (first ? "" : "// -----\n") << qasm->text;
    first = false;
  });
  return result;
}

} // namespace

int main(int argc, char **argv) {
  const mlir::TranslateFromMLIRRegistration registration("circuit-to-qasm", "each circuit as an OpenQASM 3 program",
                                                         circuitToQasm, [](mlir::DialectRegistry &registry) {
                                                           marble::registerMarbleDialect(registry);
                                                           marble::registerCircuitDialect(registry);
                                                         });
  return mlir::failed(mlir::mlirTranslateMain(argc, argv, "MARBLE translation driver\n")) ? 1 : 0;
}
