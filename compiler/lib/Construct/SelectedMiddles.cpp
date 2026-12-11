#include "Construct/BoundaryConstruction.h"
#include "Construct/ConstructionAdapter.h"
#include "Construct/PhasesConstruction.h"
#include "marble/Support/Check.h"

namespace marble::construct {

mlir::FailureOr<Leaf> boundaryLeaf(MatchContext &match, MatrixType type, std::size_t elements,
                                   std::vector<std::size_t> free, BoundaryRegime regime,
                                   std::vector<BoundaryClass> classes, const math::Rational &bound) {
  MARBLE_CHECK(leaf, declaration::selectedLeaf<marble::declaration::Boundary>(match, normalize::Term{.type = type}, {},
                                                                              {.elementComponents = elements,
                                                                               .free = std::move(free),
                                                                               .regime = std::move(regime),
                                                                               .classes = std::move(classes),
                                                                               .bound = bound}));
  if (!*leaf)
    return match.reportInternalError("building a boundary's middle", "The selected classes must supply a circuit");
  return **std::move(leaf);
}

mlir::FailureOr<Leaf> phasesLeaf(MatchContext &match, MatrixType type, std::size_t elements, const PhaseField &phases,
                                 std::optional<DenseCore> inside, std::optional<DenseCore> outside,
                                 const math::Rational &bound) {
  MARBLE_CHECK(leaf, declaration::selectedLeaf<marble::declaration::Phases>(match, normalize::Term{.type = type}, {},
                                                                            {.elementComponents = elements,
                                                                             .box = phases.box,
                                                                             .inside = std::move(inside),
                                                                             .outside = std::move(outside),
                                                                             .bound = bound}));
  if (!*leaf)
    return match.reportInternalError("building a two-phase middle", "The selected phases must supply a circuit");
  return **std::move(leaf);
}

} // namespace marble::construct
