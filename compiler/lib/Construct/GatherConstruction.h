#pragma once

#include <algorithm>
#include <numeric>
#include <string>

#include "Construct/OffsetTerms.h"

namespace marble::declaration {

// x_d = e_d + t_d (mod M_d where modular) for each dimension d, t_d the value of an offset register z over a constant
// range c: z itself, or T_d[z] for a table. From (e_1 .. e_D, z) to x, or its mirror from x to (e, z).
//
// A list of at most one entry is an optional. `offset_width` has an entry where the gather is the mirror (z is then
// made fresh, that wide), `modulus` has one for each dimension where the gather is modular, `row_extent` has one for
// each dimension where the mirror is plain (its sums may leave [0, m_d), which the row flags catch), `by_value[d]` is
// empty where t_d is z itself.
struct Gather : Construction<{.family = "gather", .name = "uniform offsets"}> {
  struct Prepared {
    std::vector<Range> input_extent;          // each component of the input's shape, for its padding
    Range count;                              // c, the values of z
    std::vector<Index> offset_width;          // the mirror: the width of z, which is fresh, the forward: none
    std::vector<Index> extension;             // per dimension: the qubits e_d has above its own while it is added to
    std::vector<std::vector<Index>> by_value; // per dimension where t = T[z]: T[u], u < c (subtracted by the mirror)
    std::vector<Index> modulus;               // M_d, none where the gather is plain
    std::vector<Range> row_extent;            // the plain mirror: m_d, the extent e_d is cut to
    std::vector<Range>
        kept_extent; // e_d's kept low qubits in the result: the narrow side forward, the wide side mirror
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto gather = gather_by_offsets(registers);
    if (!gather)
      return {};
    return Prepared{.input_extent = std::move(gather->input_extent),
                    .count = gather->count,
                    .offset_width = std::move(gather->offset_width),
                    .extension = std::move(gather->extension),
                    .by_value = std::move(gather->by_value),
                    .modulus = std::move(gather->modulus),
                    .row_extent = std::move(gather->row_extent),
                    .kept_extent = std::move(gather->kept_extent)};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return power(prepared.count.size(), Formula(1) / 2);
  }

  // What is added to each e_d: z itself or a table read at it, modulo M_d where modular, and in how many dimensions.
  [[nodiscard]] std::vector<std::string> description(const Prepared &prepared) const {
    const bool tabled = std::ranges::any_of(prepared.by_value, [](const auto &values) { return !values.empty(); });
    const std::size_t dimensions = prepared.extension.size();
    return {std::string(tabled ? "+ T[z]" : "+ z") + (prepared.modulus.empty() ? "" : " mod M") +
            (dimensions > 1 ? " x" + std::to_string(dimensions) : "")};
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const bool mirror = !prepared.offset_width.empty();
    const bool modular = !prepared.modulus.empty();
    const std::size_t dimensions = prepared.extension.size();
    // Fresh qubits, a list entry each, taken where first used: z (the mirror), then each e_d's qubits above its own.
    std::vector<Index> sizes;
    for (const Index width : prepared.offset_width)
      // NOLINTNEXTLINE(performance-inefficient-vector-operation): a header writes no native arithmetic, a few entries
      sizes.push_back(width);
    for (const Index width : prepared.extension)
      sizes.push_back(width);
    return with_fresh_qubits(sizes, [&](const std::vector<Qubits> &fresh) {
      const Qubits input = column.qubits();
      std::size_t next = mirror ? 1 : 0; // the first extension: after the mirror's offset register
      const Qubits z = mirror ? fresh[0] : input.component(Index(dimensions));
      std::vector<Qubits> e; // e_d on its working width
      e.reserve(dimensions);
      for (std::size_t d = 0; d < dimensions; ++d)
        e.push_back(joined({input.component(Index(d)), fresh[next++]}));

      // t = z adds +-1 times z's value bit by bit, t = T[z] adds the table's values grouped where they agree
      const auto add_offset = [&](std::size_t d) {
        const bool tabled = !prepared.by_value[d].empty();
        const TableSteps steps = tabled ? TableSteps::equal_values_grouped : TableSteps::each_bit;
        const std::vector<Index> table = tabled ? prepared.by_value[d] : std::vector<Index>{Index(mirror ? -1 : 1)};
        return modular ? add(e[d], z, table, prepared.modulus[d], Formula(1), steps) : add(e[d], z, table, steps);
      };
      // the result: the kept low qubits of each e_d, the last dimension lowest; the mirror puts z lowest of all
      std::vector<Qubits> kept;
      if (mirror)
        kept.push_back(z);
      for (std::size_t d = dimensions; d-- > 0;)
        kept.push_back(e[d].lowest(width_of(prepared.kept_extent[d])));

      const auto components = positions(prepared.input_extent.size());
      const auto axes = positions(dimensions);
      return sequence({
          repeat(components,
                 [&](std::size_t k) { return postselect(input.component(Index(k)).in(prepared.input_extent[k])); }),
          mirror ? prepare_state(uniform(prepared.count.size()), z) : sequence(),
          repeat(axes, add_offset),
          mirror ? sequence() : inverse(prepare_state(uniform(prepared.count.size()), z)),
          repeat(prepared.row_extent.empty() ? positions(0) : axes,
                 [&](std::size_t d) { return postselect(e[d].in(prepared.row_extent[d])); }),
          move(joined(kept), row.qubits()),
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
