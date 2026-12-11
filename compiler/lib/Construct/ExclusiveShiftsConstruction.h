#pragma once

#include <numeric>

#include "Construct/MatrixFacts.h"
#include "Construct/OffsetTerms.h"

namespace marble::declaration {

// Guarded translations whose images permute the residues of one register: where the low b bits of the register read
// the residue r, the register is translated by t_r, and the residue of the result is the image of r.
struct ExclusiveShifts : Construction<{.family = "exclusive shifts", .name = "residue permutation"}>,
                         OfferedBySelection {
  struct FromSelection {
    ResidueTranslations translations;
  };
  struct Prepared {
    Range extent;              // the register's extent
    Index bits;                // b: the pieces number 2^b, one for each residue
    std::vector<Index> shifts; // t_r, r < 2^b
    std::vector<Index> images; // (r + t_r) mod 2^b: the residue the translation leaves, a permutation of the residues
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &input) const {
    auto permutation = residue_permutation(registers, input.translations, family);
    if (!permutation)
      return {};
    return Prepared{.extent = permutation->extent,
                    .bits = permutation->bits,
                    .shifts = std::move(permutation->shifts),
                    .images = std::move(permutation->images)};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &) const { return 1; }

  // A permutation of the basis states, scale 1: sigma_1 exact, an isometry and a co-isometry, every row and column sums
  // to 1 (the facts the leaf declared before).
  [[nodiscard]] MatrixFacts facts(const Prepared &) const {
    return {.largest_singular_value_is_subnormalization = 1,
            .isometry = 1,
            .coisometry = 1,
            .row_sum = {Formula(1)},
            .column_sum = {Formula(1)}};
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits register_qubits = column.qubits().lowest(width_of(prepared.extent));
    const Qubits low = register_qubits.lowest(prepared.bits); // the residue
    const auto residues = positions(prepared.shifts.size());
    return with_fresh_qubits(prepared.bits, [&](Qubits saved) {
      return sequence({
          copy(low, saved),                                                     // saved = the residue of the input
          add(register_qubits, saved, prepared.shifts, TableSteps::each_value), // t_r added where saved = r
          repeat(residues,            // saved = r back to 0: it is r where the
                 [&](std::size_t r) { // low bits now hold the image of r
                   return controlled_by(low == prepared.images[r], copy(Index(r), saved));
                 }),
          postselect_zero(saved),
      });
    });
  }

private:
  [[nodiscard]] static std::vector<std::size_t> positions(std::size_t count) {
    std::vector<std::size_t> out(count);
    std::ranges::iota(out, std::size_t{0});
    return out;
  }
};

} // namespace marble::declaration
