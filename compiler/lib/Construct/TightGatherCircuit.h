#pragma once

#include "Construct/Gather.h"

namespace marble::construct {

// A box gather whose corner state is prepared separately at each end of each dimension.
struct TightGatherCircuit {
  ShapeType wide;
  ShapeType narrow;
  bool mirror = false;
  std::vector<math::PolyId> wideExtents;
  std::vector<math::PolyId> narrowExtents;
  std::vector<math::XId> widths;
  std::vector<std::size_t> corners;
  friend bool operator==(const TightGatherCircuit &, const TightGatherCircuit &) = default;
};

[[nodiscard]] std::optional<std::vector<std::size_t>> cornerBits(const marble::declaration::OffsetCoordinates &gather);

mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const TightGatherCircuit &plan,
                                                                        MatchContext &match);
mlir::LogicalResult writeRegisterCircuit(const TightGatherCircuit &plan, LowerContext &lower,
                                         llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output);

} // namespace marble::construct
