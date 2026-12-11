#pragma once

#include "Construct/BitMatrix.h"
#include "Construct/CircuitWords.h"
#include "Construct/RegisterPlanTerms.h"

namespace marble::declaration {

// The coordinate-wise factors of an entry, such as c·Π p(row[k], column[k]).
struct CorrespondingBitFactors {
  ShapeType shape;
  math::PolyId extent;
  construct::BitProduct factors;
};

[[nodiscard]] std::optional<CorrespondingBitFactors> corresponding_bit_factors(const EntryRegisters &registers);

struct BitRegisterWidth {
  math::XId value;
  std::optional<math::PolyId> exponent;
  bool padded;

  friend bool operator==(const BitRegisterWidth &, const BitRegisterWidth &) = default;
};

[[nodiscard]] BitRegisterWidth bit_register_width(const EntryRegisters &registers, math::PolyId extent);

// Rotation decompositions of individual two-by-two matrices, indexed by run or position.
struct RepeatedBitMatrix {
  construct::BitDecomposition matrix;
  construct::BitTable table; // the matrix's four entries
  math::XId count;

  friend bool operator==(const RepeatedBitMatrix &, const RepeatedBitMatrix &) = default;
};
struct PositionedBitMatrix {
  math::Integer position;
  construct::BitDecomposition matrix;
  construct::BitTable table; // the matrix's four entries

  friend bool operator==(const PositionedBitMatrix &, const PositionedBitMatrix &) = default;
};

struct BitMatrices {
  std::vector<RepeatedBitMatrix> runs;
  std::vector<PositionedBitMatrix> positioned;
  math::XId valuePastWidth;
  math::XId bitsPastWidth;
};

[[nodiscard]] std::optional<BitMatrices>
decompose_bit_factors(const EntryRegisters &registers, const CorrespondingBitFactors &entry, BitRegisterWidth width);
[[nodiscard]] bool all_diagonal(const BitMatrices &matrices);

struct TensorProductScalars {
  ExactNumber coefficientMagnitude;
  ExactNumber productOfNorms;
  ExactNumber angle; // the global angle: the coefficient's argument and each bit's own
};

[[nodiscard]] std::optional<TensorProductScalars> tensor_product_scalars(const EntryRegisters &registers,
                                                                         llvm::ArrayRef<math::ExprId> constants,
                                                                         const BitMatrices &matrices, bool diagonal);

// The matrices of the bits in bit order, as pieces: matrix p is on the `counts[p]` bits from bit `starts[p]` (a run
// of equal matrices, or one pinned bit). Where bits are pinned the register's width is a parameter or a number and the
// runs between the pinned bits are cut out of it.
struct BitPieces {
  std::vector<Matrix> matrices;
  std::vector<Index> starts;
  std::vector<Index> counts;
};
[[nodiscard]] std::optional<BitPieces> bit_pieces(const EntryRegisters &registers, const BitMatrices &matrices,
                                                  BitRegisterWidth width);

} // namespace marble::declaration
