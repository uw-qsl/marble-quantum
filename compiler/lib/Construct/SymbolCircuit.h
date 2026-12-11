#pragma once

#include "Construct/RegisterCircuit.h"
#include "Construct/TransformTerms.h"
#include "marble/math/Circulant.h"

namespace marble::construct {

// The signal-processing route of a periodic stencil's symbol (the angles of the ancilla's rotations, the symbol's
// supremum and lowest power), or none where it does not resolve; failure() after a diagnostic.
mlir::FailureOr<std::optional<math::SymbolRoute>> readSymbolRoute(MatchContext &match, const math::Stencil &stencil);

} // namespace marble::construct
