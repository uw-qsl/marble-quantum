#pragma once

#include "Construct/Declaration.h"
#include "Construct/EntryReaders.h"
#include "Normalize/Declarations/MatrixLanguage.h"

namespace marble::declaration {

// At each stored code encode t(row)/max |t| on a signal qubit; padding has amplitude zero.
struct TableDiagonal : Construction<{.family = "diagonal", .name = "table"}> {
  Matched<Formula> weight;

  struct Prepared {
    Formula table;       // t, the product of the varying factors, a formula of row (column = row)
    Formula maximum;     // max |t| over the stored values
    Formula coefficient; // the closed product of the constant factors
  };

  [[nodiscard]] Pattern lhs() const { return diagonal_with_entry(weight, row.range()); }

  [[nodiscard]] Accepted<Prepared> when() const {
    const auto factors = closed_and_varying_factors(weight);
    return accept_if(has_fixed_size(diagonal_with_entry(weight, row.range())) && factors.varying_count() >= 1,
                     Prepared{.table = varying_product(factors),
                              .maximum = maximum_over(row.range(), abs(varying_product(factors))),
                              .coefficient = factors.closed_product()});
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * prepared.maximum;
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return sequence({
        with_fresh_qubits(1,
                          [&](Qubits signal) {
                            return sequence({
                                for_each_value_of(
                                    {row},
                                    [&](const std::vector<Index> &at) {
                                      const Formula value = substituting(prepared.table, {row}, at);
                                      const Condition real = is_real(prepared.table);
                                      return sequence({
                                          rotate_y(signal.bit(0),
                                                   2 * acos(if_then_else(real, value, abs(value)) / prepared.maximum)),
                                          rotate_z(signal.bit(0), if_then_else(real, Formula(0), -2 * arg(value))),
                                      });
                                    },
                                    rotate_y(signal.bit(0), pi())), // a padding code: amplitude 0
                                postselect_zero(signal),
                            });
                          }),
        phase(arg(prepared.coefficient)),
    });
  }
};

} // namespace marble::declaration
