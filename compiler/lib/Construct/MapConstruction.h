#pragma once

#include <string>

#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// A scalar times a partial injection given by coordinate equations. Each row component is built by its tracks: a track
// widens the column component it starts at with fresh qubits (a constant: fresh qubits alone) to the row's width and
// assigns it, in place, the value the equation gives. The tracks of one component build the same value, so each is
// equated with the host's, whose register becomes the row. A column component pinned to a constant is checked against
// the constant.
//
// A check that cuts a register's padding is a postselect on a range. Where the match drops it the range is all the
// values of the register and the postselect writes nothing.
struct Map : Construction<{.family = "map", .name = "reversible tracks"}> {
  struct Prepared {
    std::vector<RowComponent> rows;
    std::vector<PinnedColumn> pins;
    Formula coefficient;
    MatrixFacts facts;
    // the values of the tables the images read, where each may also be added under the equality of its index: none
    // where no image reads one, or one is added under a modulus that is not a power of 2
    std::vector<Index> table_values;
    std::string steps; // each row component's tracks as the record names them: "y = k; + k mod M"
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto tracks = reversible_tracks(registers);
    if (!tracks)
      return {};
    return Prepared{.rows = std::move(tracks->rows),
                    .pins = std::move(tracks->pins),
                    .coefficient = tracks->coefficient,
                    .facts = std::move(tracks->facts),
                    .table_values = std::move(tracks->table_values),
                    .steps = std::move(tracks->steps)};
  }

  // The tracks' steps; the circuit that adds each value of a table by itself says so.
  [[nodiscard]] std::vector<std::string> description(const Prepared &prepared) const {
    if (prepared.table_values.empty())
      return {prepared.steps};
    return {prepared.steps, prepared.steps + " (per value)"};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.coefficient); }

  [[nodiscard]] MatrixFacts facts(const Prepared &prepared) const { return prepared.facts; }

  // The column checks, then each row component's tracks on their registers and the pinned columns' checks, the rows
  // moved onto the output, the phase. A table the images read is added by a lookup, or by each of its values under the
  // equality of its index: the two are alternatives.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    std::vector<Circuit> checks;
    std::vector<Index> sizes; // every track's extension, then every pin's, then every row component's padding
    for (const RowComponent &component : prepared.rows)
      for (const CoordinateTrack &track : component.tracks) {
        if (!track.column.empty())
          checks.push_back(postselect(input.component(track.column.front()).in(track.column_check)));
        sizes.push_back(track.extension);
      }
    for (const PinnedColumn &pin : prepared.pins) {
      checks.push_back(postselect(input.component(pin.column).in(pin.check)));
      sizes.push_back(pin.extension);
    }
    for (const RowComponent &component : prepared.rows)
      sizes.push_back(component.padding);
    const auto built = [&](TableSteps table_steps) {
      std::vector<Circuit> whole = checks;
      whole.push_back(with_fresh_qubits(sizes, [&](const std::vector<Qubits> &fresh) {
        std::vector<Circuit> steps;
        std::vector<Qubits> hosts;
        std::size_t next = 0;
        for (const RowComponent &component : prepared.rows) {
          std::vector<Qubits> registers;
          for (const CoordinateTrack &track : component.tracks) {
            const Qubits extension = fresh[next++];
            registers.push_back(track.column.empty() ? extension
                                                     : joined({input.component(track.column.front()), extension}));
          }
          for (std::size_t i = 0; i < registers.size(); ++i)
            steps.push_back(assign(registers[i], component.tracks[i].image, component.tracks[i].padded, table_steps));
          const Qubits host = registers[component.host_position];
          for (std::size_t i = 0; i < registers.size(); ++i)
            if (i != component.host_position)
              steps.push_back(copy(host, registers[i])); // the same value: the difference is 0 in a kept branch
          steps.push_back(postselect(host.in(component.check)));
          hosts.push_back(host);
        }
        for (const PinnedColumn &pin : prepared.pins)
          steps.push_back(copy(pin.value, joined({input.component(pin.column), fresh[next++]})));
        // the row's register: each component's value on its own qubits (zeros above a working width that does not
        // reach them), the last component lowest
        std::vector<Qubits> padded;
        padded.reserve(hosts.size());
        for (const Qubits &host : hosts)
          padded.push_back(joined({host, fresh[next++]}));
        std::vector<Qubits> values;
        for (std::size_t r = hosts.size(); r-- > 0;)
          values.push_back(padded[r].lowest(width_of(prepared.rows[r].extent)));
        steps.push_back(move(joined(values), row.qubits()));
        return sequence(steps);
      }));
      whole.push_back(phase(arg(prepared.coefficient)));
      return sequence(whole);
    };
    if (prepared.table_values.empty())
      return built(TableSteps::lookup);
    return alternatives({built(TableSteps::lookup), built(TableSteps::each_value_chained)});
  }
};

} // namespace marble::declaration
