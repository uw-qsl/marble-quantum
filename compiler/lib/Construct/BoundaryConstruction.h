#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

#include "Construct/Boundary.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// Each class of elements of a grid with free boundaries selects its block at the common normalization A: two flags per
// free component say whether an element is past the first value and at the last one, and each class's block runs
// where its flags hold.
struct Boundary : Construction<{.family = "classes", .name = ""}>, OfferedBySelection {
  struct FromSelection {
    std::size_t elementComponents;
    std::vector<std::size_t> free;
    BoundaryRegime regime;
    std::vector<BoundaryClass> classes;
    math::Rational bound;
  };

  struct Prepared {
    std::vector<Index> elementSizes;      // the element's components (the highest qubits), each postselected in range
    std::vector<Index> blockSizes;        // the local block's components (the lowest qubits)
    std::vector<Index> flaggedComponents; // the free components with flags, by place among the components
    std::vector<Index> flaggedSizes;      // their sizes m
    std::vector<Index> flagValues;        // per class, per flagged component: its values of [e >= 1] and [e >= m - 1]
    std::vector<Matrix> blocks; // per class: its block at the common bound (the zero matrix where it has none)
    Index completionWidth;      // the qubits the blocks' completions act on besides the added one
    Formula bound;              // the common bound A
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    const std::vector<Index> sizes = component_sizes(registers, EntrySide::row);
    if (sizes.size() < piece.elementComponents)
      return {};
    ClassBlocks read = class_blocks(registers, piece.classes, piece.regime, piece.free);
    // NOLINTBEGIN(bugprone-narrowing-conversions): a header writes no casts; a count of components is far below 2^63
    Prepared prepared{.elementSizes = std::vector(sizes.begin(), sizes.begin() + piece.elementComponents),
                      .blockSizes = std::vector(sizes.begin() + piece.elementComponents, sizes.end()),
                      .flaggedComponents = std::move(read.flagged_components),
                      .flaggedSizes = std::move(read.flagged_sizes),
                      .flagValues = std::move(read.flag_values),
                      .blocks = read.blocks,
                      .completionWidth = completion_width(registers, read.blocks),
                      .bound = exact_number(registers, piece.bound)};
    // NOLINTEND(bugprone-narrowing-conversions)
    if (read.regime.empty())
      return prepared;
    return accept_at_sizes_where(all_hold(read.regime), std::move(prepared));
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.bound; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = column.qubits();
    const Index blockWidth = total_width(prepared.blockSizes);
    const bool flagged = !prepared.flaggedSizes.empty();
    // the flags' register is declared even when there are none; the completion's extra qubits only where there are
    const Index flags = Index(prepared.flaggedSizes.size()) * 2;
    const std::vector<Index> widths{prepared.completionWidth - blockWidth, Index(1)};
    return with_fresh_qubits(flags, [&](const Qubits &flag) {
      return with_fresh_qubits(widths, [&](const std::vector<Qubits> &fresh) {
        const Qubits work = joined({data.lowest(blockWidth), fresh[0], fresh[1]});
        // written without the outer controls: each component's padding is priced tolerant, as the register's padding is
        const Circuit elements = uncontrolled(repeat(places(prepared.elementSizes.size()), [&](const std::size_t &k) {
          return postselect(data.component(Index(k)).in(Range(prepared.elementSizes[k])));
        }));
        const ReversibleCircuit sides =
            uncontrolled(repeat(places(prepared.flaggedSizes.size()), [&](const std::size_t &d) {
              const Qubits component = data.component(prepared.flaggedComponents[d]);
              return sequence(compute(component >= 1, flag.bit(Index(d) * 2)),
                              compute(component >= prepared.flaggedSizes[d] - 1, flag.bit(Index(d) * 2 + 1)));
            }));
        // each class's flags hold at its values, class after class in the list
        std::vector<std::vector<Condition>> held;
        std::size_t at = 0;
        for (std::size_t c = 0; c < prepared.blocks.size(); ++c) {
          held.emplace_back();
          for (std::size_t d = 0; d < prepared.flaggedSizes.size(); ++d) {
            held.back().push_back(flag.bit(Index(d) * 2) == prepared.flagValues[at++]);
            held.back().push_back(flag.bit(Index(d) * 2 + 1) == prepared.flagValues[at++]);
          }
        }
        const ReversibleCircuit classes = repeat(places(prepared.blocks.size()), [&](const std::size_t &c) {
          const ReversibleCircuit block = unitary_completion(prepared.blocks[c], prepared.bound, work);
          return flagged ? controlled_by(all_hold(held[c]), block) : block;
        });
        return sequence({elements, compute_use_uncompute(sides, classes), postselect_zero(fresh[1]),
                         postselect_zero(fresh[0]), postselect_zero(flag)});
      });
    });
  }

private:
  // All of the conditions, the first outermost.
  [[nodiscard]] static Condition all_hold(std::span<const Condition> conditions) {
    std::optional<Condition> held; // a Condition is not assignable
    for (const Condition &condition : conditions | std::views::reverse) {
      if (held.has_value())
        held.emplace(condition && *held);
      else
        held.emplace(condition);
    }
    return *held;
  }
  // How many qubits hold the values of components of these sizes.
  [[nodiscard]] static Index total_width(std::span<const Index> sizes) {
    std::vector<Index> widths;
    for (const Index &size : sizes)
      widths.push_back(width_of(Range(size)));
    std::optional<Index> total(Index(0)); // an Index is not assignable
    for (const Index &width : widths | std::views::reverse)
      total.emplace(width + *total);
    return *total;
  }
  // 0, 1, ..., count - 1: the places of a list the circuit runs over.
  [[nodiscard]] static std::vector<std::size_t> places(std::size_t count) {
    std::vector<std::size_t> all(count);
    for (std::size_t place = 0; place < count; ++place)
      all[place] = place;
    return all;
  }
};

} // namespace marble::declaration
