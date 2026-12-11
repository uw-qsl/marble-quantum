#pragma once

#include <algorithm>
#include <numeric>
#include <string>

#include "Construct/OffsetTerms.h"

namespace marble::declaration {

// A box gather normalized at each node by the square root of the number of incident elements: one offset bit b_k a
// dimension, 0 at the first node, 1 at the last, and in the middle (|0> + |1>)/sqrt 2, read off two flags of the node
// (x_k >= 1 and x_k >= m_k). An optional is a list of at most one entry. `offset_width` has one entry where the gather
// is the mirror (the offset bits are then made fresh).
struct TightGather : Construction<{.family = "tight gather", .name = "normalized corners"}>, OfferedBySelection {
  struct FromSelection {};
  struct Prepared {
    std::vector<Range> input_extent; // each component of the input's shape, for its padding
    std::vector<Index> offset_width; // the mirror: how many offset bits, made fresh, the forward: none
    std::vector<Index> extension;    // per dimension: the qubits x_k has above its own while it is added to
    std::vector<Index> node_extent;  // m_k: where x_k reaches the last node
    std::vector<Range>
        kept_extent; // x_k's kept low qubits in the result: the narrow side forward, the wide side mirror
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &) const {
    auto gather = normalized_corner_gather(registers, family);
    if (!gather)
      return {};
    return Prepared{.input_extent = std::move(gather->input_extent),
                    .offset_width = std::move(gather->offset_width),
                    .extension = std::move(gather->extension),
                    .node_extent = std::move(gather->node_extent),
                    .kept_extent = std::move(gather->kept_extent)};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &) const { return 1; }

  // The normalization of each node, and in how many dimensions.
  [[nodiscard]] std::vector<std::string> description(const Prepared &prepared) const {
    return {"1/√μ x" + std::to_string(prepared.extension.size())};
  }

  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const bool mirror = !prepared.offset_width.empty();
    const std::size_t dimensions = prepared.extension.size();
    // Fresh qubits, a list entry each, taken where first used: the offset bits (the mirror), x_k's qubits above its
    // own, and the two flags of each dimension.
    std::vector<Index> sizes;
    for (const Index width : prepared.offset_width)
      // NOLINTNEXTLINE(performance-inefficient-vector-operation): a header writes no native arithmetic, a few entries
      sizes.push_back(width);
    for (const Index width : prepared.extension)
      sizes.push_back(width);
    sizes.push_back(Index(2) * Index(dimensions));
    return with_fresh_qubits(sizes, [&](const std::vector<Qubits> &fresh) {
      const Qubits input = column.qubits();
      std::size_t next = mirror ? 1 : 0; // the first extension: after the mirror's offset bits
      const Qubits offset = mirror ? fresh[0] : input.component(Index(dimensions));
      const Qubits flags = fresh.back();
      std::vector<Qubits> sum; // x_k on its working width
      sum.reserve(dimensions);
      for (std::size_t k = 0; k < dimensions; ++k)
        sum.push_back(joined({input.component(Index(k)), fresh[next++]}));
      const auto first_node = [&](std::size_t k) { return flags.bit(Index(2) * Index(k)); };
      const auto last_node = [&](std::size_t k) { return flags.bit(Index(2) * Index(k) + 1); };

      const auto axes = positions(dimensions);
      const auto components = positions(prepared.input_extent.size());

      // e_k + b_k forward, x_k - b_k mirror
      const auto step = [&](std::size_t k) {
        return controlled_by(offset.bit(Index(k)), add(sum[k], Index(mirror ? -1 : 1)));
      };
      // lo_k = [x_k >= 1] and hi_k = [x_k >= m_k]
      std::vector<Qubits> flagged; // flag j: x_k compared with 1 (j = 2k), then with m_k (j = 2k + 1)
      std::vector<Index> threshold;
      for (std::size_t k = 0; k < dimensions; ++k) {
        flagged.push_back(sum[k]);
        threshold.push_back(Index(1));
        flagged.push_back(sum[k]);
        threshold.push_back(prepared.node_extent[k]);
      }
      const ReversibleCircuit node_flags = repeat(positions(threshold.size()), [&](std::size_t j) {
        return compute(flagged[j] >= threshold[j], flags.bit(Index(j)));
      });
      // b_k to its state at the node: |1> at the last, (|0> + |1>)/sqrt 2 inside
      const Circuit corners = repeat(axes, [&](std::size_t k) {
        return sequence({controlled_by(last_node(k), x(offset.bit(Index(k)))),
                         controlled_by(first_node(k) == 1 && !last_node(k), h(offset.bit(Index(k))))});
      });

      std::vector<Qubits> kept; // the result: the last dimension lowest; the mirror puts the offset bits lowest of all
      if (mirror)
        kept.push_back(offset);
      for (std::size_t k = dimensions; k-- > 0;)
        kept.push_back(sum[k].lowest(width_of(prepared.kept_extent[k])));

      return sequence({
          repeat(components,
                 [&](std::size_t k) { return postselect(input.component(Index(k)).in(prepared.input_extent[k])); }),
          mirror ? sequence() : repeat(axes, step),
          compute_use_uncompute(node_flags, corners),
          postselect_zero(flags),
          mirror ? repeat(axes, step) : sequence(),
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
