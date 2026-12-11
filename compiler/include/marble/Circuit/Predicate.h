#pragma once

#include "marble/Circuit/Builder.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::circuit {

// Use [x ≥ k] while the ladder's scratch qubits are live, then uncompute it. Preparations and
// uncomputation skip the controls in force. The body takes those controls and must leave the predicate intact.
void withAtLeast(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k,
                 llvm::function_ref<void(Control)> body);

} // namespace marble::circuit
