#include "Construct/SymbolCircuit.h"

#include "marble/Support/InternalDiagnostic.h"

namespace marble::construct {

mlir::FailureOr<std::optional<math::SymbolRoute>> readSymbolRoute(MatchContext &cx, const math::Stencil &stencil) {
  std::expected<std::optional<math::SymbolRoute>, math::Error> route = math::symbol_route(cx.exact, stencil);
  if (!route.has_value()) {
    if (math::implementation_fault(route.error().code)) {
      (void)reportInternalError(cx.queries.terms().here(), "pricing a circulant symbol", route.error());
      return mlir::failure();
    }
    if (cx.queries.checkCut()) {
      // A budget refusal inside an optional candidate's scope declines that candidate.
      return std::optional<math::SymbolRoute>{};
    }
    mlir::emitError(cx.queries.terms().here()) << route.error().message; // outside such a scope it is an error
    return mlir::failure();
  }
  return *std::move(route);
}

} // namespace marble::construct
