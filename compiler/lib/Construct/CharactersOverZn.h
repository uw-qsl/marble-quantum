#pragma once

#include "Construct/TransformTerms.h"

namespace marble::declaration {

// The twisted bilinear phase on a power-of-two cyclic range.
struct CharactersOverZn : Construction<{.family = "characters", .name = "QFT"}> {
  struct Prepared {
    Formula coefficient;
    // N, the wider side's extent, and the twist a: the transform's entry is e^(2 pi i a x y / N).
    Index modulus;
    Index twist;
    // The factors of two a and N share: the transform's subnormalization is |c| sqrt(2^that N).
    Index commonTwos;
    // The qubits the transform acts on, and the two lists exchanged afterwards.
    Qubits wide;
    Qubits moveFrom;
    Qubits moveOnto;
    // The one range of the side that is narrower than the modulus, or none.
    std::vector<Range> narrowedColumns;
    std::vector<Range> narrowedRows;
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_bilinear_phase(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto entry = bilinear_phase(registers);
    if (!entry)
      return {};
    const auto exponent = power_of_two_exponent(registers, entry->modulus);
    if (!exponent)
      return {};
    const auto twist = factor_out_twos(entry->twist);
    if (entry->restriction && twist.halvings != 0)
      return {};
    const auto coefficient = closed_product(registers, entry->coefficientFactors);
    if (!coefficient)
      return {};
    const auto pieces = cyclic_pieces(registers, *entry, twist, *coefficient, exponent);
    return Prepared{.coefficient = pieces.coefficient,
                    .modulus = pieces.modulus,
                    .twist = pieces.twist,
                    .commonTwos = pieces.commonTwos,
                    .wide = pieces.wide,
                    .moveFrom = pieces.moveFrom,
                    .moveOnto = pieces.moveOnto,
                    .narrowedColumns = pieces.narrowedColumns,
                    .narrowedRows = pieces.narrowedRows};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(power(2, prepared.commonTwos) * prepared.modulus, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return sequence({
        repeat(prepared.narrowedColumns, [&](const Range &columns) { return postselect(column.qubits().in(columns)); }),
        fourier_transform(prepared.wide, prepared.modulus, prepared.twist),
        repeat(prepared.narrowedRows, [&](const Range &rows) { return postselect(prepared.wide.in(rows)); }),
        move(prepared.moveFrom, prepared.moveOnto),
        phase(arg(prepared.coefficient)),
    });
  }
};

} // namespace marble::declaration
