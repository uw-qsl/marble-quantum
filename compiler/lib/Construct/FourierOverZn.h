#pragma once

#include "Construct/TransformTerms.h"

namespace marble::declaration {

// The twisted bilinear phase on a non-power-of-two cyclic range.
struct FourierOverZn : Construction<{.family = "fourier", .name = "Z_N"}> {
  struct Prepared {
    Formula coefficient;
    Index modulus;
    Index twist;
    Index commonTwos;
    Qubits wide;
    Qubits moveFrom;
    Qubits moveOnto;
    std::vector<Range> narrowedColumns;
    std::vector<Range> narrowedRows;
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_bilinear_phase(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    const auto entry = bilinear_phase(registers);
    if (!entry)
      return {};
    const auto exponent = power_of_two_exponent(registers, entry->modulus);
    if (exponent)
      return {};
    const auto twist = factor_out_twos(entry->twist);
    if (!is_unit_modulo(registers, twist.odd, entry->modulus) || (entry->restriction && twist.halvings != 0))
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
