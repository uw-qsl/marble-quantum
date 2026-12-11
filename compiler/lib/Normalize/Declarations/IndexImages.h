#pragma once

#include "Normalize/Declarations/LegacyLanguage.h"
#include "Normalize/Rule.h"

namespace marble::normalize::declaration {

// A bounded index expression with its already-read extent.
class IndexImage {
public:
  [[nodiscard]] const Formula &value() const { return value_; }
  [[nodiscard]] llvm::SmallVector<std::uint32_t> inverse_axes(Axis side) const;

private:
  Formula value_;
  Found found_;
  std::optional<Formula> source_;
  IndexImage(Formula value, Found found) : value_(std::move(value)), found_(std::move(found)) {}

  friend class IndexImages;
  friend std::optional<IndexImage> index_image(const Formula &value);
  friend Matrix index_map(const Formula &entry, Axis side, llvm::ArrayRef<IndexImage> images);
};

std::optional<IndexImage> index_image(const Formula &value);
class IndexImages {
public:
  IndexImages(FormulaOperand entry, Axis side) : entry_(std::move(entry)), side_(side) {}
  [[nodiscard]] std::vector<IndexImage> read() const;
  [[nodiscard]] bool empty() const { return read().empty(); }
  // Whether the images, in order, are the axes of the other side whole (images_fill_the_other_side); unknown where an
  // extent, a start or a direction cannot be read.
  [[nodiscard]] ConditionAnswer fillTheOtherSide() const;
  [[nodiscard]] std::optional<llvm::SmallVector<std::uint32_t>> inverse_axes(Axis side) const;
  // The two lists hold the same values: each image read by its canonical form, whatever its spelling and wherever it
  // stands.
  friend FormulaCondition operator==(IndexImages left, IndexImages right);

private:
  [[nodiscard]] std::vector<IndexImage> factorImages() const;

  FormulaOperand entry_;
  Axis side_;
};

inline IndexImages index_images(FormulaOperand entry, Axis side) { return IndexImages(std::move(entry), side); }
bool distinct(const std::optional<llvm::SmallVector<std::uint32_t>> &values);
Matrix index_map(const Formula &entry, Axis side, const IndexImages &images);

std::optional<std::pair<Formula, llvm::SmallVector<IndexImage>>> readDiagonalImages(const Formula &entry,
                                                                                    const Formula &weight);
bool is_linear(const Formula &value, Axis side);
Formula parts_as_read(const Formula &formula);
// The largest index subformulas of `formula` that read `side` alone, each once, in value order (by the axes each
// reads, then by the order of canonical forms that first_in_fixed_order takes a factor by): the factors of a product
// and the summands of a sum commute, so the order they are written in is no order of the parts.
llvm::SmallVector<Formula> largest_subformulas_of(const Formula &formula, Axis side);
// The same of the operands of `formula` together: the parts inside a part.
llvm::SmallVector<Formula> largest_subformulas_of_operands(const Formula &formula, Axis side);
Formula read_as(const Formula &formula);
Formula substitute(const Formula &formula, Coordinate from, Coordinate to);
bool matches(const Formula &factor, Axis side, std::size_t component, const Formula &image);
bool reads_only(const Formula &entry, Axis side, llvm::ArrayRef<IndexImage> images);
Matrix index_map(const Formula &entry, Axis side, llvm::ArrayRef<IndexImage> images);

bool largest_subformulas_of(Formula body, Axis side,
                            llvm::function_ref<bool(const Formula &, const IndexImage &)> select);

} // namespace marble::normalize::declaration
