#pragma once

// The assembly's header (AssemblyConstruction.h) as selection reads it for a product whose middle it rebuilt: the
// order the header's circuit multiplies the product's factors in, and the header's subnormalization for the circuits
// chosen.

#include <vector>

#include "Construct/Construction.h"
#include "llvm/ADT/ArrayRef.h"

namespace marble::construct {

// The factors of the product (numbered from the left, `middle` the rebuilt one) in the order the header's circuit
// multiplies them, each once: circuit_of(a product of the parts, the whole input register).
mlir::FailureOr<std::vector<unsigned>> assemblyOrder(MatchContext &cx, MatrixType type, unsigned factors,
                                                     unsigned middle);
// The header's subnormalization where factor k's chosen circuit has subnormalization alphas[k].
mlir::FailureOr<math::XId> assemblySubnormalization(MatchContext &cx, MatrixType type, unsigned middle,
                                                    llvm::ArrayRef<math::XId> alphas);

} // namespace marble::construct
