#pragma once

#include "Construct/Declaration.h"
#include "Construct/EntryReaders.h"

namespace marble::declaration {

// A diagonal with any weight w(x): one qubit rotated to w(x) / A for each value x, with A a bound on |w|.
struct PerValueDiagonal : Construction<{.family = "per-value loader", .name = "diagonal", .fallback = true}> {
  Matched<Formula> weight;

  struct Prepared {
    Formula weight; // a formula of row (column = row) and of the indices of the families around it
    Formula bound;  // A, a bound on |weight|
    Range unread;   // one value where the weight reads neither row nor column: the row's padding is then kept out
                    // (uncontrolled: tolerant of the branch controls, as the padding lemma is)
  };

  [[nodiscard]] Pattern lhs() const { return diagonal_with_entry(weight, row.range()); }

  [[nodiscard]] Accepted<Prepared> when() const {
    return accept_if(
        coordinates_read_by(weight).has_value(),
        Prepared{.weight = weight, .bound = magnitude_bound(weight), .unread = Range(unread_count(weight, row))});
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.bound; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Coordinates addressed = coordinates(prepared);
    return sequence({
        repeat(prepared.unread, [&](Index) { return uncontrolled(postselect(row.in(row.range()))); }),
        with_fresh_qubits(
            1,
            [&](Qubits signal) {
              return sequence({
                  for_each_value_of(
                      addressed,
                      [&](const Coordinates &at) {
                        const Formula value = substituting(prepared.weight, addressed, at);
                        const Condition real = is_real(prepared.weight);
                        return sequence({
                            rotate_y(signal.bit(0), 2 * acos(if_then_else(real, value, abs(value)) / prepared.bound)),
                            rotate_z(signal.bit(0), if_then_else(real, Formula(0), -2 * arg(value))),
                        });
                      },
                      rotate_y(signal.bit(0), pi())), // a code that is no value of the coordinates: amplitude 0
                  postselect_zero(signal),
              });
            }),
    });
  }

private:
  // The coordinates the weight reads, the row last.
  [[nodiscard]] static Coordinates coordinates(const Prepared &prepared) {
    return coordinates_read_by(prepared.weight);
  }
};

} // namespace marble::declaration
