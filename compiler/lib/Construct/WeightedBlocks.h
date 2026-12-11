#pragma once

#include <iterator>
#include <optional>
#include <vector>

#include "Construct/Declaration.h"
#include "Construct/PartsWords.h"

namespace marble::declaration {

// A sum of blocks, each a scale times a Kronecker product of factors at a position of the block register:
// Σ_k s_k · E(r_k, c_k) ⊗ (F_k1 ⊗ … ⊗ F_kn). A fresh register holds a block's code: it is prepared by the block
// register's column and unprepared by its row. Under its code a block's circuit runs on the data and the block
// register moves from the block's column to its row. The blocks are weighed by the Schur test of their
// subnormalizations, whose bound is the sum's.
struct WeightedBlocks : Construction<{.family = "blocks", .name = "Schur weights"}> {
  Matched<Formula> scale{does_not_read(any_index)};
  Matched<Index> blockRow{does_not_read(any_index)};
  Matched<Index> blockColumn{does_not_read(any_index)};
  Each<Matrix> factor;

  struct Block {
    Index code;
    Index blockRow;
    Index blockColumn;
    Matrix matrix;        // its scale times the Kronecker product of its factors
    Formula rowSquare;    // its amplitude squared where the block register holds its row
    Formula columnSquare; // and where it holds its column
  };
  struct Prepared {
    Qubits block;
    Qubits data;
    std::vector<Block> blocks;
    Formula bound; // the Schur test's bound on the blocks' weights
  };

  [[nodiscard]] Pattern lhs() const {
    return sum_whose_every_summand_is(scale *
                                      kronecker(unit_entry(blockRow, blockColumn), kronecker_over(factor, factor)));
  }

  [[nodiscard]] Accepted<Prepared> when() const {
    std::vector<Index> rows;
    std::vector<Index> columns;
    std::vector<Matrix> matrices;
    std::vector<Formula> weights;
    for (const MatchedSummand &summand : matched_summands()) {
      const std::vector<Matrix> factors = summand.values_of(factor);
      if (factors.empty())
        return {};
      matrices.push_back(summand.value_of(scale) * kronecker_of(factors));
      weights.push_back(subnormalization_of(matrices.back()));
      rows.push_back(summand.value_of(blockRow));
      columns.push_back(summand.value_of(blockColumn));
    }
    const auto test = schur_test(block_positions(), rows, columns, weights);
    if (!test)
      return {};
    std::vector<Block> blocks;
    blocks.reserve(matrices.size());
    for (std::size_t k = 0; k < matrices.size(); ++k)
      blocks.push_back({.code = Index(k),
                        .blockRow = rows[k],
                        .blockColumn = columns[k],
                        .matrix = matrices[k],
                        .rowSquare = weights[k] * test->columnFactors[k] / (test->bound * test->rowFactors[k]),
                        .columnSquare = weights[k] * test->rowFactors[k] / (test->bound * test->columnFactors[k])});
    return Prepared{
        .block = block_register(), .data = data_register(), .blocks = std::move(blocks), .bound = test->bound};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &found) const { return found.bound; }

  [[nodiscard]] Circuit circuit(const Prepared &found) const {
    const Index codes = Index(found.blocks.size());
    return with_fresh_qubits(width_of(Range(codes + 2)), [&](Qubits code) {
      return sequence({
          for_each_value_of(found.block,
                            [&](Index value) { return prepare_state(amplitudes(found, value, false), code); }),
          repeat(found.blocks,
                 [&](const Block &block) {
                   return controlled_by(code == block.code,
                                        sequence({circuit_of(block.matrix, found.data),
                                                  add(found.block, block.blockRow - block.blockColumn)}));
                 }),
          inverse(for_each_value_of(found.block,
                                    [&](Index value) { return prepare_state(amplitudes(found, value, true), code); })),
          postselect_zero(code),
      });
    });
  }

private:
  [[nodiscard]] static Formula sum(const std::vector<Formula> &terms) {
    std::optional<Formula> total; // a Formula is not assignable
    for (const Formula &term : terms) {
      if (total.has_value())
        total.emplace(*total + term);
      else
        total.emplace(term);
    }
    return *total;
  }

  // The code register's amplitudes where the block register holds `value`: each block's, where its row or its
  // column is that value; what is left of the norm on a spare code, one for the columns and the next for the rows.
  [[nodiscard]] static std::vector<Formula> amplitudes(const Prepared &found, Index value, bool byRow) {
    std::vector<Formula> out;
    std::vector<Formula> squares;
    for (const Block &block : found.blocks) {
      squares.push_back(bracket((byRow ? block.blockRow : block.blockColumn) == value) *
                        (byRow ? block.rowSquare : block.columnSquare));
      out.push_back(power(squares.back(), Formula(1) / 2));
    }
    const Formula left = power(1 - sum(squares), Formula(1) / 2);
    out.push_back(byRow ? Formula(0) : left);
    out.push_back(byRow ? left : Formula(0));
    return out;
  }
};

// The same with the block register lowest: Σ_k s_k · (F_k1 ⊗ … ⊗ F_kn) ⊗ E(r_k, c_k).
struct WeightedBlocksBelow : WeightedBlocks {
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): this form states its own pattern
  [[nodiscard]] Pattern lhs() const {
    return sum_whose_every_summand_is(scale *
                                      kronecker(kronecker_over(factor, factor), unit_entry(blockRow, blockColumn)));
  }
};

} // namespace marble::declaration
