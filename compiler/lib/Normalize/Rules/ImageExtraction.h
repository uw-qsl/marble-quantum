#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// A matrix whose entry reads the row only through formulas of it that together are one-to-one (its index images) is
// also tried as the map sending each row to its images times the matrix of the entry over the images: entries
// 1 + [column = (row + 1) mod N] are also tried as (J + I)·S. A matrix of a function is tried as well (the bare pin
// [column = (row + 1) mod N] on N by N + 1 is a map only through its cyclic shift of N and the embedding of N into
// N + 1), except where its images fill the other side: there the rest is the identity and the extraction would write
// the matrix as itself times an identity.
[[nodiscard]] inline Condition reads_through_index_images(Formula entry, Coordinate side) {
  const Matrix matrix = entry_comprehension(entry);
  return !is_diagonal(matrix) && index_images(entry, side).size() >= 1 && is_one_to_one(index_images(entry, side)) &&
         !(is_matrix_of_a_function(matrix) && images_fill_the_other_side(index_images(entry, side)));
}

struct ImageExtractionOnRows : Case {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return index_map(entry, row); }
  [[nodiscard]] Condition when() const { return reads_through_index_images(entry, row); }
};

// The same through the column, where the row case does not apply.
struct ImageExtractionOnColumns : Case {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return index_map(entry, column); }
  [[nodiscard]] Condition when() const {
    return reads_through_index_images(entry, column) && !reads_through_index_images(entry, row);
  }
};

// A diagonal entry [row = column]·c·r(row)·s(column) is the diagonal of its weight c·r(row)·s(row), tried as the map
// through that weight's images.
struct ImageExtractionOnDiagonal : Case {
  Each<Formula> constant{does_not_read(row), does_not_read(column)};
  Each<Formula> rowWeight{reads(row), does_not_read(column)};
  Each<Formula> columnWeight{reads(column), does_not_read(row)};
  const Formula weight = constant * rowWeight * substitute(columnWeight, column, row);
  const Matrix diagonal = entry_comprehension(bracket(row == column) * constant * rowWeight * columnWeight);

  [[nodiscard]] Pattern lhs() const { return diagonal; }
  [[nodiscard]] Matrix rhs() const { return index_map(weight, row); }
  [[nodiscard]] Condition when() const { return is_diagonal(diagonal) && index_images(weight, row).size() >= 1; }
};

struct ImageExtraction
    : Rule<"image extraction", Cases<ImageExtractionOnRows, ImageExtractionOnColumns, ImageExtractionOnDiagonal>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::ImageExtraction;
} // namespace marble::normalize
