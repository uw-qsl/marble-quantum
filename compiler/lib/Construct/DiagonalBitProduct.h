#pragma once

#include <numeric>

#include "Construct/BitProductTerms.h"
#include "Construct/MatrixFacts.h"

namespace marble::declaration {

// A diagonal tensor product of weights, one per bit: one diagonal 2 x 2 matrix for each bit, a run of bits having one
// matrix, a pinned bit its own. The register may have padding.
struct DiagonalBitProduct : Construction<{.family = "diagonal", .name = "bit product"}> {
  struct Prepared {
    Formula magnitude; // the coefficient's magnitude
    Formula norms;     // the product of the matrices' norms
    Formula angle;     // the global angle: the coefficient's argument and each bit's own
    Formula sigma1;    // 1 where the register has no padding: the product of the norms is the largest singular value
    std::vector<Matrix> matrices; // one per run of bits or pinned bit, in bit order
    std::vector<Index> starts;    // the first bit of each
    std::vector<Index> counts;    // the bits each covers
  };

  [[nodiscard]] EntryPattern lhs() const { return product_of_bit_entries(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto entry = corresponding_bit_factors(registers);
    if (!entry || !entry->factors.readsBits)
      return {};
    const auto width = bit_register_width(registers, entry->extent);
    auto matrices = decompose_bit_factors(registers, *entry, width);
    if (!matrices || !all_diagonal(*matrices))
      return {};
    const auto scalars = tensor_product_scalars(registers, entry->factors.constants, *matrices, true);
    auto pieces = bit_pieces(registers, *matrices, width);
    if (!scalars || !pieces)
      return {};
    return Prepared{.magnitude = scalars->coefficientMagnitude,
                    .norms = scalars->productOfNorms,
                    .angle = scalars->angle,
                    .sigma1 = width.padded ? 0 : 1,
                    .matrices = std::move(pieces->matrices),
                    .starts = std::move(pieces->starts),
                    .counts = std::move(pieces->counts)};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.magnitude * prepared.norms; }

  // Without padding, the product of the matrices' norms is the largest singular value.
  [[nodiscard]] MatrixFacts facts(const Prepared &prepared) const {
    return {.largest_singular_value_is_subnormalization = prepared.sigma1, .isometry = 0, .coisometry = 0};
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return sequence({
        postselect(column.qubits().in(row.range())),
        pieces(prepared),
        phase(prepared.angle),
    });
  }

private:
  // Each piece's matrix on its bits, in bit order.
  [[nodiscard]] static Circuit pieces(const Prepared &prepared) {
    const Qubits bits = column.qubits();
    std::vector<std::size_t> each(prepared.matrices.size());
    std::ranges::iota(each, std::size_t{0});
    return repeat(each, [&](std::size_t piece) {
      return repeat(Range(prepared.counts[piece]), [&](Index bit) {
        return circuit_of(prepared.matrices[piece], bits.slice(prepared.starts[piece] + bit, 1));
      });
    });
  }
};

} // namespace marble::declaration
