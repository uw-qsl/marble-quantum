#pragma once

#include <algorithm>
#include <iterator>
#include <optional>
#include <vector>

#include "Construct/Declaration.h"
#include "Construct/PartsWords.h"

namespace marble::declaration {

// A sum of blocks, each a Kronecker product of factors placed at a position of the block register (the highest
// qubits): Σ_j s_j · E(r_j, c_j) ⊗ (F_j1 ⊗ … ⊗ F_jn). In each product the factor that costs most to build is its piece:
// a piece is built once, on the lowest qubits, for every product that has it, after each product's exchanges have
// brought it there. A product's other factors, times its scale, are built once above the piece for every product that
// has them beside a piece of that size. The blocks are weighed by the Schur test of their subnormalizations.
struct SharedBlocks : Construction<{.family = "blocks", .name = "shared pieces"}> {
  Matched<Formula> scale{does_not_read(any_index)};
  Matched<Index> blockRow{does_not_read(any_index)};
  Matched<Index> blockColumn{does_not_read(any_index)};
  Each<Matrix> factor;

  // One product of the sum, selected by its code on a fresh register.
  struct Product {
    Index code;
    Index blockRow;
    Index blockColumn;
    std::vector<Qubits> columns;            // each factor's column qubits in the product
    std::vector<Qubits> columnsPieceLowest; // the same factors' qubits once the piece is brought lowest
    std::vector<Qubits> rows;               // each factor's row qubits in the product
    std::vector<Qubits> rowsPieceLowest;
    Formula rowSquare;    // its amplitude squared where the block register holds its row
    Formula columnSquare; // and where it holds its column
  };
  // A piece: built on the lowest qubits for the products of `codes`.
  struct Piece {
    Matrix matrix;
    std::vector<Index> codes;
    Qubits columns; // the lowest qubits, as many as it reads
    Qubits rows;    // the lowest qubits, as many as it writes
  };
  // The other factors of some products, times their scale: built above a piece for the products of `codes`.
  struct Others {
    Matrix matrix;
    std::vector<Index> codes;
    Qubits above; // the data qubits above the piece's columns
    Qubits left;  // the qubits the piece read and did not write
  };
  struct Prepared {
    Qubits block;
    std::vector<Product> products;
    std::vector<Piece> pieces;
    std::vector<Others> others;
    Formula bound; // the Schur test's bound on the blocks' weights
  };

  [[nodiscard]] Pattern lhs() const {
    return sum_whose_every_summand_is(scale *
                                      kronecker(unit_entry(blockRow, blockColumn), kronecker_over(factor, factor)));
  }

  [[nodiscard]] Accepted<Prepared> when() const {
    const Qubits whole = column.qubits(); // the block register above the data
    std::vector<Qubits> block;
    std::vector<Product> products;
    std::vector<Piece> pieces;
    std::vector<Others> others;
    std::vector<Formula> weights;
    for (const MatchedSummand &summand : matched_summands()) {
      const Index code(products.size());
      const std::vector<Matrix> factors = summand.values_of(factor);
      if (factors.empty())
        return {};
      // the piece: the factor that costs most to build (the last of equal ones), unless it costs nothing
      const Matrix costliest = in_order_of_cost_to_build(factors).back();
      const std::vector<Matrix> piece =
          costs_nothing_to_build(costliest) ? std::vector<Matrix>{} : std::vector<Matrix>{costliest};
      // where the factors sit below the block: as written, and with the piece brought lowest
      std::vector<Matrix> placed{unit_entry(summand.value_of(blockRow), summand.value_of(blockColumn))};
      for (const Matrix &each : factors)
        placed.push_back(each);
      // the piece's place among them (the last of equal ones), and the others in order
      std::vector<std::size_t> pieceAt;
      for (std::size_t k = 1; k < placed.size() && !piece.empty(); ++k)
        if (same(placed[k], piece.front()))
          pieceAt.assign(1, k);
      std::vector<Matrix> rest;
      for (std::size_t k = 1; k < placed.size(); ++k)
        if (pieceAt.empty() || k != pieceAt.front())
          rest.push_back(placed[k]);
      const Formula written = summand.value_of(scale);
      if (rest.empty() && !is_one(written))
        return {}; // a scale with nothing to scale but a shared piece
      const auto columns = places_in_kronecker_product(whole, placed, {}, Side::columns);
      const auto rows = places_in_kronecker_product(row.qubits(), placed, {}, Side::rows);
      const auto columnsLowest = places_in_kronecker_product(whole, placed, piece, Side::columns);
      const auto rowsLowest = places_in_kronecker_product(row.qubits(), placed, piece, Side::rows);
      if (columns.empty() || rows.empty() || columnsLowest.empty() || rowsLowest.empty())
        return {};
      if (block.empty())
        block.push_back(columns.front());
      // the piece's own qubits once it is lowest
      const Qubits pieceColumns = pieceAt.empty() ? whole.lowest(0) : columnsLowest[pieceAt.front()];
      const Qubits pieceRows = pieceAt.empty() ? whole.lowest(0) : whole.lowest(rowsLowest[pieceAt.front()].width());
      if (!piece.empty()) {
        const auto known =
            std::ranges::find_if(pieces, [&](const Piece &other) { return same(other.matrix, piece.front()); });
        if (known == pieces.end())
          pieces.push_back({.matrix = piece.front(), .codes = {code}, .columns = pieceColumns, .rows = pieceRows});
        else
          known->codes.push_back(code);
      }
      const std::vector<Matrix> product =
          rest.empty() ? std::vector<Matrix>{} : std::vector<Matrix>{written * kronecker_of(rest)};
      if (!product.empty()) {
        const Qubits data = whole.lowest(whole.width() - block.front().width());
        const Qubits above = data.from(pieceColumns.width());
        const Qubits left = pieceColumns.from(pieceRows.width());
        const auto known = std::ranges::find_if(others, [&](const Others &other) {
          return same(other.matrix, product.front()) && same(other.above, above) && same(other.left, left);
        });
        if (known == others.end())
          others.push_back({.matrix = product.front(), .codes = {code}, .above = above, .left = left});
        else
          known->codes.push_back(code);
      }
      // its parts' subnormalizations multiplied
      const Formula weight = piece.empty() ? subnormalization_of(product.front())
                             : product.empty()
                                 ? subnormalization_of(piece.front())
                                 : subnormalization_of(piece.front()) * subnormalization_of(product.front());
      weights.push_back(weight);
      products.push_back({.code = code,
                          .blockRow = summand.value_of(blockRow),
                          .blockColumn = summand.value_of(blockColumn),
                          .columns = {std::next(columns.begin()), columns.end()},
                          .columnsPieceLowest = {std::next(columnsLowest.begin()), columnsLowest.end()},
                          .rows = {std::next(rows.begin()), rows.end()},
                          .rowsPieceLowest = {std::next(rowsLowest.begin()), rowsLowest.end()},
                          .rowSquare = 0,
                          .columnSquare = 0});
    }
    // nothing shared: the weighted blocks already give this circuit
    if (std::ranges::none_of(pieces, [](const Piece &piece) { return piece.codes.size() >= 2; }))
      return {};
    // the Schur test of the blocks' weights: a block's weight is its products' weights added
    std::vector<Index> blockRows;
    std::vector<Index> blockColumns;
    std::vector<std::vector<Formula>> blockTerms;
    std::vector<std::size_t> blockOf; // each product's block, by position in the lists above
    for (std::size_t j = 0; j < products.size(); ++j) {
      std::size_t at = blockRows.size();
      for (std::size_t k = 0; k < blockRows.size(); ++k)
        if (same_position(products[j], blockRows[k], blockColumns[k]))
          at = k;
      if (at == blockRows.size()) {
        blockRows.push_back(products[j].blockRow);
        blockColumns.push_back(products[j].blockColumn);
        blockTerms.emplace_back();
      }
      blockTerms[at].push_back(weights[j]);
      blockOf.push_back(at);
    }
    std::vector<Formula> blockWeights;
    blockWeights.reserve(blockTerms.size());
    for (const std::vector<Formula> &terms : blockTerms)
      blockWeights.push_back(sum(terms));
    const auto test = schur_test(block_positions(), blockRows, blockColumns, blockWeights);
    if (!test)
      return {};
    // a product's squares: its block's, in proportion to its weight
    std::vector<Product> weighed;
    for (std::size_t j = 0; j < products.size(); ++j) {
      const std::size_t k = blockOf[j];
      const Product &product = products[j];
      weighed.push_back({.code = product.code,
                         .blockRow = product.blockRow,
                         .blockColumn = product.blockColumn,
                         .columns = product.columns,
                         .columnsPieceLowest = product.columnsPieceLowest,
                         .rows = product.rows,
                         .rowsPieceLowest = product.rowsPieceLowest,
                         .rowSquare = weights[j] * test->columnFactors[k] / (test->bound * test->rowFactors[k]),
                         .columnSquare = weights[j] * test->rowFactors[k] / (test->bound * test->columnFactors[k])});
    }
    return Prepared{.block = block.front(),
                    .products = std::move(weighed),
                    .pieces = std::move(pieces),
                    .others = std::move(others),
                    .bound = test->bound};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &found) const { return found.bound; }

  // A fresh register holds the code of a product: prepared by the block's column, unprepared by its row. Under its
  // code a product brings its piece lowest and moves the block from its column to its row; each piece and each
  // product of other factors is built once, under the codes that have it; each product puts its factors' rows back.
  [[nodiscard]] Circuit circuit(const Prepared &found) const {
    const Index codes = Index(found.products.size());
    return with_fresh_qubits(width_of(Range(codes + 2)), [&](Qubits code) {
      return sequence({
          for_each_value_of(found.block,
                            [&](Index value) { return prepare_state(amplitudes(found, value, false), code); }),
          repeat(found.products,
                 [&](const Product &product) {
                   return controlled_by(code == product.code,
                                        sequence({permute(product.columns, product.columnsPieceLowest),
                                                  add(found.block, product.blockRow - product.blockColumn)}));
                 }),
          repeat(found.pieces,
                 [&](const Piece &piece) {
                   // the qubits it read and did not write are moved onto fresh ones and kept at 0
                   const Qubits left = piece.columns.from(piece.rows.width());
                   return controlled_by(code.is_one_of(piece.codes),
                                        sequence({circuit_of(piece.matrix, piece.columns),
                                                  with_fresh_qubits(left.width(), [&](Qubits fresh) {
                                                    return sequence({swap(left, fresh), postselect_zero(fresh)});
                                                  })}));
                 }),
          repeat(found.others,
                 [&](const Others &rest) {
                   return controlled_by(code.is_one_of(rest.codes),
                                        circuit_of(rest.matrix, joined({rest.above, rest.left})));
                 }),
          repeat(found.products,
                 [&](const Product &product) {
                   return controlled_by(code == product.code, permute(product.rowsPieceLowest, product.rows));
                 }),
          inverse(for_each_value_of(found.block,
                                    [&](Index value) { return prepare_state(amplitudes(found, value, true), code); })),
          postselect_zero(code),
      });
    });
  }

private:
  [[nodiscard]] static bool same_position(const Product &product, Index blockRow, Index blockColumn) {
    return same(product.blockRow, blockRow) && same(product.blockColumn, blockColumn);
  }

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

  // The code register's amplitudes where the block register holds `value`: each product's, where its row or its
  // column is that value; what is left of the norm on a spare code, one for the columns and the next for the rows.
  [[nodiscard]] static std::vector<Formula> amplitudes(const Prepared &found, Index value, bool byRow) {
    std::vector<Formula> out;
    std::vector<Formula> squares;
    for (const Product &product : found.products) {
      squares.push_back(bracket((byRow ? product.blockRow : product.blockColumn) == value) *
                        (byRow ? product.rowSquare : product.columnSquare));
      out.push_back(power(squares.back(), Formula(1) / 2));
    }
    const Formula left = power(1 - sum(squares), Formula(1) / 2);
    out.push_back(byRow ? Formula(0) : left);
    out.push_back(byRow ? left : Formula(0));
    return out;
  }
};

} // namespace marble::declaration
