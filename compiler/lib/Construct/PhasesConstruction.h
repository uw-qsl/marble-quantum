#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

#include "Construct/Phases.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration {

// The inside and outside blocks are selected by a box of coordinate comparisons: one flag per comparison, their AND,
// and each block at the common normalization A where the AND says.
struct Phases : Construction<{.family = "phases", .name = ""}>, OfferedBySelection {
  struct FromSelection {
    std::size_t elementComponents;
    std::vector<PhaseLiteral> box;
    std::optional<DenseCore> inside;
    std::optional<DenseCore> outside;
    math::Rational bound;
  };

  struct Prepared {
    std::vector<Index> elementSizes;  // the element's components (the highest qubits), each postselected in range
    std::vector<Index> blockSizes;    // the local block's components (the lowest qubits)
    std::vector<Index> compared;      // per comparison of the box: the component it reads, by place
    std::vector<Index> thresholds;    // its threshold t: the flag is [component >= t]
    std::vector<Index> holdingValues; // the flag's value where the comparison holds (1 above t, 0 below)
    std::vector<Index> failingValues; // the flag's value where it fails
    Matrix inside;                    // the block inside the box, at the common bound (the zero matrix: none)
    Matrix outside;                   // the block outside it
    Index completionWidth;            // the qubits the blocks' completions act on besides the added one
    Formula bound;                    // the common bound A
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    const std::vector<Index> sizes = component_sizes(registers, EntrySide::row);
    if (sizes.size() < piece.elementComponents || piece.box.empty())
      return {};
    const BoxBlocks blocks = box_blocks(registers, piece.box, piece.inside, piece.outside);
    // NOLINTBEGIN(bugprone-narrowing-conversions): a header writes no casts; a count of components is far below 2^63
    return Prepared{.elementSizes = std::vector(sizes.begin(), sizes.begin() + piece.elementComponents),
                    .blockSizes = std::vector(sizes.begin() + piece.elementComponents, sizes.end()),
                    .compared = blocks.compared,
                    .thresholds = blocks.thresholds,
                    .holdingValues = blocks.holding_values,
                    .failingValues = blocks.failing_values,
                    .inside = blocks.inside,
                    .outside = blocks.outside,
                    .completionWidth = completion_width(registers, {blocks.inside, blocks.outside}),
                    .bound = exact_number(registers, piece.bound)};
    // NOLINTEND(bugprone-narrowing-conversions)
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.bound; }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = column.qubits();
    const Index blockWidth = total_width(prepared.blockSizes);
    const std::size_t literals = prepared.thresholds.size();
    const bool single = literals == 1; // else the AND chain: the box holds on its last qubit
    const std::vector<Index> widths{Index(literals) * 2 - 1, prepared.completionWidth - blockWidth, Index(1)};
    return with_fresh_qubits(widths, [&](const std::vector<Qubits> &fresh) {
      const Qubits flag = fresh[0].lowest(Index(literals));
      const Qubits ands = fresh[0].from(Index(literals));
      const Qubits work = joined({data.lowest(blockWidth), fresh[1], fresh[2]});
      // written without the outer controls: each component's padding is priced tolerant, as the register's padding is
      const Circuit elements = uncontrolled(repeat(places(prepared.elementSizes.size()), [&](const std::size_t &k) {
        return postselect(data.component(Index(k)).in(Range(prepared.elementSizes[k])));
      }));
      const ReversibleCircuit flags = repeat(places(literals), [&](const std::size_t &k) {
        return compute(data.component(prepared.compared[k]) >= prepared.thresholds[k], flag.bit(Index(k)));
      });
      std::vector<Condition> holds;
      holds.reserve(literals);
      for (std::size_t k = 0; k < literals; ++k)
        holds.push_back(flag.bit(Index(k)) == prepared.holdingValues[k]);
      const ReversibleCircuit box = single ? flags : sequence(flags, compute(all_hold(holds), ands));
      const Condition inside = single ? holds.front() : ands.bit(Index(literals) - 2) == 1;
      const Condition outside =
          single ? flag.bit(Index(0)) == prepared.failingValues.front() : ands.bit(Index(literals) - 2) == 0;
      const ReversibleCircuit blocks =
          sequence(controlled_by(inside, unitary_completion(prepared.inside, prepared.bound, work)),
                   controlled_by(outside, unitary_completion(prepared.outside, prepared.bound, work)));
      return sequence({elements, compute_use_uncompute(uncontrolled(box), blocks), postselect_zero(fresh[2]),
                       postselect_zero(fresh[1]), postselect_zero(fresh[0])});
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
