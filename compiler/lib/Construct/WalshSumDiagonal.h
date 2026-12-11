#pragma once

#include <bit>
#include <numeric>

#include "Construct/CircuitWords.h"
#include "Construct/WalshSum.h"
#include "Construct/WalshSumPlan.h"
#include "Construct/WalshSumTerms.h"

namespace marble::declaration {

// A closed coefficient times a sum of products of up to two affine forms in the signs of a register's bits. The weight
// is read as groups, a group being coef · (sum over a family index k of F1(k) · F2(k)) with each form F a window
// c0 + u · (sum over b < n of r^b · z(position(k) + b)), r = 2 where doubling, else 1. A linear combination of the
// groups' Walsh terms: prepare a group index and each group's family and window registers, apply a Z on the bit of
// the selected term, unprepare, keep the part where every added register is 0.
struct WalshSumDiagonal : Construction<{.family = "diagonal", .name = "Walsh sum"}> {
  // The weight as written, then expanded with like terms added: each a list of groups (WalshSumTerms.h).

  struct Prepared {
    Formula scale;
    std::vector<WalshReading> readings;
    MatrixFacts facts;
  };

  [[nodiscard]] EntryPattern lhs() const { return diagonal_entries(); }
  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers) const {
    auto terms = walsh_sum_terms(registers);
    if (!terms)
      return {};
    return Prepared{.scale = terms->scale, .readings = std::move(terms->readings), .facts = std::move(terms->facts)};
  }
  [[nodiscard]] MatrixFacts facts(const Prepared &prepared) const { return prepared.facts; }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const {
    return abs(prepared.scale) * prepared.readings.front().weight;
  }

  // One circuit for each reading, each at its own subnormalization: selection prices them.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    std::vector<Circuit> choices;
    std::vector<Formula> subnormalizations;
    for (const WalshReading &reading : prepared.readings) {
      choices.push_back(selection(prepared.scale, reading.groups));
      subnormalizations.push_back(abs(prepared.scale) * reading.weight);
    }
    return alternatives(choices, subnormalizations);
  }

private:
  static std::vector<std::size_t> indices(std::size_t count) {
    std::vector<std::size_t> out(count);
    std::ranges::iota(out, std::size_t{0});
    return out;
  }

  // Prepare a group index, each group's family and windows; apply a Z for each selected bit; unprepare, project.
  [[nodiscard]] static Circuit selection(Formula scale, const std::vector<WalshGroup> &groups) {
    const bool several = groups.size() > 1;
    const Qubits bits = column.qubits();
    // The registers, allocated together: the group's, then for each group its family and for each window its head (if
    // any) and its index.
    // Each register's width as the size it was allocated with (an exact value the codes below can read).
    std::vector<Index> sizes{width_of(Range(Index(groups.size())))};
    std::vector<Index> familyWidths;
    std::vector<std::vector<Index>> indexWidths(groups.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
      familyWidths.push_back(width_of(Range(as_index(groups[g].extent))));
      sizes.push_back(familyWidths.back());
      for (const WalshWindow &window : groups[g].windows) {
        if (window.headed)
          sizes.push_back(Index(1));
        indexWidths[g].push_back(width_of(Range(as_index(window.n))));
        sizes.push_back(indexWidths[g].back());
      }
    }
    return sequence({
        postselect(column.qubits().in(row.range())),
        with_fresh_qubits(
            sizes,
            [&](const std::vector<Qubits> &registers) {
              const Qubits which = registers[0];
              // where each group's family, and each window's head and index, are in `registers`
              std::vector<std::size_t> family(groups.size());
              std::vector<std::vector<std::size_t>> index(groups.size());
              std::vector<std::vector<std::size_t>> head(groups.size());
              std::size_t next = 1;
              for (std::size_t g = 0; g < groups.size(); ++g) {
                family[g] = next++;
                for (const WalshWindow &window : groups[g].windows) {
                  head[g].push_back(window.headed ? next++ : 0);
                  index[g].push_back(next++);
                }
              }
              const auto under = [&](std::size_t g, ReversibleCircuit body) {
                return several ? controlled_by(which == Index(g), body) : body;
              };
              const auto prepare = [&](std::size_t g) {
                return under(g, sequence({
                                    prepare_state(uniform(as_index(groups[g].extent)), registers[family[g]]),
                                    repeat(indices(groups[g].windows.size()),
                                           [&](std::size_t s) {
                                             const WalshWindow &window = groups[g].windows[s];
                                             const Qubits indexRegister = registers[index[g][s]];
                                             const ReversibleCircuit state =
                                                 window.doubling
                                                     ? prepare_state(geometric(as_index(window.n), Formula(2)),
                                                                     indexRegister)
                                                     : prepare_state(uniform(as_index(window.n)), indexRegister);
                                             if (!window.headed)
                                               return state;
                                             const Qubit headQubit = registers[head[g][s]].bit(0);
                                             return sequence(
                                                 {rotate_y(headQubit, window.theta), controlled_by(headQubit, state)});
                                           }),
                                }));
              };
              const auto select = [&](std::size_t g) {
                return sequence({
                    repeat(indices(groups[g].windows.size()),
                           [&](std::size_t s) {
                             const WalshWindow &window = groups[g].windows[s];
                             const Qubits indexRegister = registers[index[g][s]];
                             const Qubits familyRegister = registers[family[g]];
                             // as one register: index, head, family, group, lowest first
                             const Qubits term =
                                 window.headed ? joined({indexRegister, registers[head[g][s]], familyRegister, which})
                                               : joined({indexRegister, familyRegister, which});
                             const Formula indexWidth = Formula(indexWidths[g][s]);
                             const Formula low = indexWidth + (window.headed ? 1 : 0);
                             const Formula familyWidth = Formula(familyWidths[g]);
                             const ReversibleCircuit signs = repeat(Range(as_index(groups[g].extent)), [&](Index k) {
                               const Formula start = window.start + window.step * Formula(k);
                               const Formula position = window.modulus ? mod(start, *window.modulus) : start;
                               return repeat(Range(as_index(window.n)), [&](Index b) {
                                 const Formula code = Formula(b) +
                                                      (window.headed ? power(Formula(2), indexWidth) : Formula(0)) +
                                                      power(Formula(2), low) *
                                                          (Formula(k) + power(Formula(2), familyWidth) * Formula(g));
                                 return controlled_by(term == as_index(code), z(bits.bit(as_index(position) + b)));
                               });
                             });
                             if (!window.headed || !window.turn)
                               return signs;
                             return sequence({signs, controlled_by(registers[head[g][s]].bit(0), phase(*window.turn))});
                           }),
                    groups[g].phase ? under(g, phase(*groups[g].phase)) : sequence(),
                });
              };
              std::vector<Formula> amplitudes;
              amplitudes.reserve(groups.size());
              for (const WalshGroup &group : groups)
                amplitudes.push_back(group.amplitude);
              // A table state fills its register: the groups past the last have amplitude 0.
              while (std::popcount(amplitudes.size()) > 1)
                amplitudes.push_back(Formula(0));
              std::vector<std::size_t> backwards = indices(groups.size());
              std::ranges::reverse(backwards);
              return sequence({
                  several ? prepare_state(amplitudes, which) : sequence(),
                  repeat(indices(groups.size()), prepare),
                  repeat(indices(groups.size()), select),
                  repeat(backwards, [&](std::size_t g) { return inverse(prepare(g)); }),
                  several ? inverse(prepare_state(amplitudes, which)) : sequence(),
              });
            }),
        phase(arg(scale)),
    });
  }
};

} // namespace marble::declaration
