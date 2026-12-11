#pragma once

#include "Construct/Declaration.h"
#include "Construct/PartsWords.h"

namespace marble::declaration {

// left · (elements ⊗ block) · right, where the factors of left and right gather each element's corners onto the
// nodes of a periodic grid. A matrix Z whose entries add up to zero over every set of corner pairs that meet at one
// entry of the product adds nothing to it (left · (I ⊗ Z) · right = 0), so the middle may be
// elements ⊗ block + I ⊗ Z instead, with the Z that makes its norm least. Selection finds Z and builds that middle;
// the circuit is the product's, with the new middle in place.
struct Assembly : Construction<{.family = "assembly", .name = "k + Z"}>, OfferedBySelection {
  struct FromSelection {
    // The product's factors as selection numbers its parts: those left of the middle (leftmost first), the middle
    // with Z added, those right of it.
    std::vector<unsigned> left;
    unsigned middle;
    std::vector<unsigned> right;
  };
  struct Prepared {
    std::vector<Matrix> left;
    Matrix middle;
    std::vector<Matrix> right;
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    const auto chosen = [&](const std::vector<unsigned> &factors) {
      std::vector<Matrix> parts;
      parts.reserve(factors.size());
      for (const unsigned factor : factors)
        parts.push_back(part_chosen_by_selection(registers, factor));
      return parts;
    };
    return Prepared{.left = chosen(piece.left),
                    .middle = part_chosen_by_selection(registers, piece.middle),
                    .right = chosen(piece.right)};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return subnormalization_of(product(prepared));
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return circuit_of(product(prepared), column.qubits());
  }

private:
  [[nodiscard]] static Matrix product(const Prepared &prepared) {
    return product_of(prepared.left) * prepared.middle * product_of(prepared.right);
  }
};

} // namespace marble::declaration
