#pragma once

#include <numeric>

#include "Construct/FibreTerms.h"

namespace marble::declaration {

// A scalar times a uniform-fibre relation: three constructions, each in two orientations, one construction for each
// (the narrow side to the wide side, whose fibre is prepared on fresh qubits, and its adjoint, whose fibre is
// un-prepared). Each is a register assembled from the input's own qubits, zero qubits and uniformly prepared fresh
// qubits, moved onto the output. The readers of the entry are in FibreTerms.h; each construction here writes its one
// circuit.
//
// A check that cuts a register's padding is a postselect on a range. Where the match drops it (another check implies
// it) the range is all the values of the register and the postselect writes nothing.

// x >> k, narrow to wide: the wide register is k fresh low qubits under H, then the narrow register.
struct FibresShift : Construction<{.family = "map with fibres", .name = "x >> k"}> {
  struct Prepared {
    Range narrow_cut; // the narrow side's check: its extent, or all of its register where the match drops it
    Range wide_cut;   // the wide register's check, likewise
    Index shift;      // k, the low qubits of the wide register
    Formula coefficient;
    Formula multiplicity; // 2^k
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = shift_fibre_terms(registers);
    if (!terms)
      return {};
    return Prepared{.narrow_cut = terms->narrow_cut,
                    .wide_cut = terms->wide_cut,
                    .shift = terms->shift,
                    .coefficient = terms->coefficient,
                    .multiplicity = terms->multiplicity};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(prepared.multiplicity, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    return with_fresh_qubits(prepared.shift, [&](Qubits low) {
      const Qubits wide_register = joined({low, input});
      return sequence({postselect(input.in(prepared.narrow_cut)), h(low),
                       postselect(wide_register.in(prepared.wide_cut)), move(wide_register, row.qubits()),
                       phase(arg(prepared.coefficient))});
    });
  }
};

// x >> k, wide to narrow: the k low qubits of the wide register are un-prepared.
struct FibresShiftAdjoint : Construction<{.family = "map with fibres", .name = "x >> k, adjoint"}> {
  struct Prepared {
    Range wide;       // the wide side's extent
    Range narrow_cut; // the narrow side's check: its extent, or all of its register where the match drops it
    Index low_width;  // min(k, the wide register's width), the qubits un-prepared
    Formula coefficient;
    Formula multiplicity; // 2^k
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = shift_fibre_adjoint_terms(registers);
    if (!terms)
      return {};
    return Prepared{.wide = terms->wide,
                    .narrow_cut = terms->narrow_cut,
                    .low_width = terms->low_width,
                    .coefficient = terms->coefficient,
                    .multiplicity = terms->multiplicity};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(prepared.multiplicity, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    return sequence({postselect(input.in(prepared.wide)), h(input.lowest(prepared.low_width)),
                     postselect(input.from(prepared.low_width).in(prepared.narrow_cut)),
                     move(input.from(prepared.low_width), row.qubits()), phase(arg(prepared.coefficient))});
  }
};

// x mod 2^k, narrow to wide: the wide register is the narrow register, zeros up to bit k, then a fresh register in the
// uniform state over the Z values of the fibre.
struct FibresModulo : Construction<{.family = "map with fibres", .name = "x mod 2^k"}> {
  struct Prepared {
    Range narrow;   // the narrow side's extent
    Range wide_cut; // the wide register's check, or all of it where the match drops it
    Index zeros;    // the qubits between the narrow register and bit k
    Index fibre;    // Z, the values of the high register
    Formula coefficient;
    Formula multiplicity; // Z
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = modulo_fibre_terms(registers);
    if (!terms)
      return {};
    return Prepared{.narrow = terms->narrow,
                    .wide_cut = terms->wide_cut,
                    .zeros = terms->zeros,
                    .fibre = terms->fibre,
                    .coefficient = terms->coefficient,
                    .multiplicity = terms->multiplicity};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(prepared.multiplicity, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    return with_fresh_qubits(
        std::vector<Index>{prepared.zeros, width_of(Range(prepared.fibre))}, [&](const std::vector<Qubits> &fresh) {
          const Qubits wide_register = joined({input, fresh[0], fresh[1]});
          return sequence({postselect(input.in(prepared.narrow)), prepare_state(uniform(prepared.fibre), fresh[1]),
                           postselect(wide_register.in(prepared.wide_cut)), move(wide_register, row.qubits()),
                           phase(arg(prepared.coefficient))});
        });
  }
};

// x mod 2^k, wide to narrow: the fresh register of the forward orientation is un-prepared.
struct FibresModuloAdjoint : Construction<{.family = "map with fibres", .name = "x mod 2^k, adjoint"}> {
  struct Prepared {
    Range wide;       // the wide side's extent
    Range narrow_cut; // the narrow register's check, or all of it where the match drops it
    Index low_width;  // min(k, the wide register's width)
    Index fibre;      // Z, the values of the high register
    Formula coefficient;
    Formula multiplicity; // Z
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = modulo_fibre_adjoint_terms(registers);
    if (!terms)
      return {};
    return Prepared{.wide = terms->wide,
                    .narrow_cut = terms->narrow_cut,
                    .low_width = terms->low_width,
                    .fibre = terms->fibre,
                    .coefficient = terms->coefficient,
                    .multiplicity = terms->multiplicity};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(prepared.multiplicity, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    return sequence({postselect(input.in(prepared.wide)),
                     inverse(prepare_state(uniform(prepared.fibre),
                                           input.from(prepared.low_width).lowest(width_of(Range(prepared.fibre))))),
                     postselect(input.lowest(prepared.low_width).in(prepared.narrow_cut)),
                     move(input.lowest(prepared.low_width), row.qubits()), phase(arg(prepared.coefficient))});
  }
};

// A tuple projection, narrow to wide: the output keeps some components of the input; the others are fresh and uniform.
struct FibresProjection : Construction<{.family = "map with fibres", .name = "projection"}> {
  struct Prepared {
    std::vector<Range> wide;              // the wide side's extents, a component each
    std::vector<Range> narrow;            // the narrow side's extents
    std::vector<std::vector<Index>> held; // per wide component: the narrow component it keeps, or none
    Formula coefficient;
    Formula multiplicity; // the product of the free components' sizes
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = projection_fibre_terms(registers);
    if (!terms)
      return {};
    return Prepared{.wide = std::move(terms->wide),
                    .narrow = std::move(terms->narrow),
                    .held = std::move(terms->held),
                    .coefficient = terms->coefficient,
                    .multiplicity = terms->multiplicity};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(prepared.multiplicity, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    const auto components = positions(prepared.wide.size());
    std::vector<Index> sizes;
    for (std::size_t r = 0; r < prepared.wide.size(); ++r) {
      if (prepared.held[r].empty())
        sizes.push_back(width_of(prepared.wide[r]));
    }
    const auto narrow_components = positions(prepared.narrow.size());
    return with_fresh_qubits(sizes, [&](const std::vector<Qubits> &fresh) {
      std::vector<Qubits> parts; // each wide component: the input's own, or a fresh uniform one
      parts.reserve(prepared.wide.size());
      std::size_t next = 0;
      for (std::size_t r = 0; r < prepared.wide.size(); ++r)
        parts.push_back(prepared.held[r].empty() ? fresh[next++] : input.component(prepared.held[r][0]));
      std::vector<Qubits> lowest_last;
      for (std::size_t r = parts.size(); r-- > 0;)
        lowest_last.push_back(parts[r]);
      return sequence(
          {repeat(narrow_components,
                  [&](std::size_t n) { return postselect(input.component(Index(n)).in(prepared.narrow[n])); }),
           repeat(components,
                  [&](std::size_t r) {
                    return prepared.held[r].empty() ? Circuit(prepare_state(uniform(prepared.wide[r].size()), parts[r]))
                                                    : Circuit(sequence());
                  }),
           move(joined(lowest_last), row.qubits()), phase(arg(prepared.coefficient))});
    });
  }

private:
  [[nodiscard]] static std::vector<std::size_t> positions(std::size_t count) {
    std::vector<std::size_t> out(count);
    std::ranges::iota(out, std::size_t{0});
    return out;
  }
};

// A tuple projection, wide to narrow: the components it drops are un-prepared.
struct FibresProjectionAdjoint : Construction<{.family = "map with fibres", .name = "projection, adjoint"}> {
  struct Prepared {
    std::vector<Range> wide;              // the wide side's extents, a component each
    std::vector<std::vector<Index>> held; // per wide component: the narrow component it keeps, or none
    std::vector<Index> source;            // per narrow component: the wide component that keeps it
    Formula coefficient;
    Formula multiplicity; // the product of the free components' sizes
  };

  [[nodiscard]] EntryPattern lhs() const { return scaled_coordinate_equalities(); }

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = projection_fibre_adjoint_terms(registers);
    if (!terms)
      return {};
    return Prepared{.wide = std::move(terms->wide),
                    .held = std::move(terms->held),
                    .source = std::move(terms->source),
                    .coefficient = terms->coefficient,
                    .multiplicity = terms->multiplicity};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.coefficient) * power(prepared.multiplicity, Formula(1) / 2);
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits input = column.qubits();
    const auto components = positions(prepared.wide.size());
    std::vector<Qubits> values;
    values.reserve(prepared.source.size());
    for (const Index wide : prepared.source)
      values.push_back(input.component(wide));
    return sequence({repeat(components,
                            [&](std::size_t r) {
                              const Qubits part = input.component(Index(r));
                              return prepared.held[r].empty()
                                         ? Circuit(inverse(prepare_state(uniform(prepared.wide[r].size()), part)))
                                         : postselect(part.in(prepared.wide[r]));
                            }),
                     move(joined(values), row.qubits()), phase(arg(prepared.coefficient))});
  }

private:
  [[nodiscard]] static std::vector<std::size_t> positions(std::size_t count) {
    std::vector<std::size_t> out(count);
    std::ranges::iota(out, std::size_t{0});
    return out;
  }
};

} // namespace marble::declaration
