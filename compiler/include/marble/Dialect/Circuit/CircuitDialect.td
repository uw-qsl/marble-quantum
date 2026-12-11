#ifndef MARBLE_DIALECT_CIRCUIT_CIRCUITDIALECT_TD
#define MARBLE_DIALECT_CIRCUIT_CIRCUITDIALECT_TD

include "mlir/IR/OpBase.td"

def Circuit_Dialect : Dialect {
  let name = "circuit";
  let summary = "MARBLE's circuits: qubits in registers of concrete width, gates with controls, allocation and "
                "postselection";
  let description = [{
    A circuit is concrete, one per target size: registers of known width, each gate on qubits
    named by a register and a position, with controls on any gate, angles as exact expressions, the
    temporary AND as its own operation, and postselection on |0⟩. Its meaning is (⟨0^{a_out}| ⊗ I)·U·(|0^{a_in}⟩ ⊗ I),
    a map of norm at most 1. Kept lowerable to a quantum MLIR dialect later, not in v1. Registered only through a
    DialectRegistry (marble::registerCircuitDialect), with the marble dialect, whose exact expressions the angles are.
  }];
  let cppNamespace = "::marble::circuit";
  let dependentDialects = ["::marble::MarbleDialect"];
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  let extraClassDeclaration = [{
    static CircuitDialect &of(::mlir::MLIRContext *context) {
      return *context->getLoadedDialect<CircuitDialect>();
    }

   private:
    void registerAttributes();
    void registerTypes();

   public:
  }];
}

class Circuit_Op<string mnemonic, list<Trait> traits = []> : Op<Circuit_Dialect, mnemonic, traits>;

#endif  // MARBLE_DIALECT_CIRCUIT_CIRCUITDIALECT_TD
