#include "Normalize/Declarations/IndexImages.h"
#include "Normalize/Declarations/Matching.h"

namespace marble::normalize::declaration {
namespace {

Formula difference(const Formula &anchor, llvm::ArrayRef<Formula> positive, llvm::ArrayRef<Formula> negative);
std::pair<llvm::SmallVector<Formula>, llvm::SmallVector<Formula>> partition_summands(const Formula &part);
bool right_reads_first(const Formula &left, const Formula &right);
Formula as_difference(const Formula &factor);
Formula differences_from(const Formula &entry);
Formula pinned_by_image(const Formula &candidateWeight, llvm::ArrayRef<Formula> pins, const Formula &image,
                        std::uint32_t inverted);
bool select_diagonal(llvm::ArrayRef<Formula> pins, Formula &body, llvm::SmallVector<IndexImage> &matched,
                     const Formula &candidateWeight, const IndexImage &image);

Formula differences_from(const Formula &entry) {
  llvm::SmallVector<Formula> factors;
  for (const Formula &factor : factors_of(entry, false))
    factors.push_back(as_difference(factor));
  return as_value(product(factors));
}

bool readDiagonalCoordinates(const Formula &input, const Formula &weights, Formula &body,
                             llvm::SmallVector<IndexImage> &matched) {
  llvm::SmallVector<Formula> pins;
  for (const Formula &part : factors_of(input, false))
    if (reads(part, row) && reads(part, column))
      pins.push_back(part);
  return largest_subformulas_of(parts_as_read(weights), row, [&](const Formula &candidate, const IndexImage &image) {
    return select_diagonal(pins, body, matched, candidate, image);
  });
}

bool select_diagonal(llvm::ArrayRef<Formula> pins, Formula &body, llvm::SmallVector<IndexImage> &matched,
                     const Formula &candidateWeight, const IndexImage &image) {
  for (const auto inverted : image.inverse_axes(row)) {
    const auto candidate = pinned_by_image(candidateWeight, pins, image.value(), inverted);
    llvm::SmallVector<IndexImage> pieces;
    for (std::size_t axis = 0; axis < row.axes().size(); ++axis) {
      const auto coordinate = as_value(row.axis(axis));
      const auto part = axis == inverted ? std::optional(image) : index_image(coordinate);
      if (!part) {
        break;
      }
      pieces.push_back(*part);
    }
    if (pieces.size() == row.axes().size() && reads_only(candidate, row, pieces)) {
      body = candidate;
      matched = std::move(pieces);
      return true;
    }
  }
  return false;
}

Formula pinned_by_image(const Formula &candidateWeight, llvm::ArrayRef<Formula> pins, const Formula &image,
                        std::uint32_t inverted) {
  const auto pin = as_value(bracket(image == substitute(image, row, column)));
  const auto y = as_value(column.axis(inverted));
  llvm::SmallVector<Formula> factors{candidateWeight, pin};
  for (const auto &candidate : pins) {
    if (!matches(candidate, row, inverted, y)) {
      factors.push_back(candidate);
    }
  }
  return as_value(product(factors));
}

Formula as_difference(const Formula &factor) {
  const Comparison compare;
  const Formula left{of_type(Type::Index), reads(row)};
  const Formula right{of_type(Type::Index), reads(row)};
  if (!matches(factor, bracket(compare(left, right))) || reads(left, column) || reads(right, column))
    return factor;
  const bool reversed = right_reads_first(left, right);
  const auto [leftOpen, leftClosed] = partition_summands(reversed ? right : left);
  const auto [rightOpen, rightClosed] = partition_summands(reversed ? left : right);
  return as_value(bracket((reversed ? compare.reversed() : compare)(difference(factor, leftOpen, rightOpen),
                                                                    difference(factor, rightClosed, leftClosed))));
}

bool right_reads_first(const Formula &left, const Formula &right) {
  for (const Formula &axis : row.axes()) {
    if (reads(left, axis))
      return false;
    if (reads(right, axis))
      return true;
  }
  return false;
}

std::pair<llvm::SmallVector<Formula>, llvm::SmallVector<Formula>> partition_summands(const Formula &part) {
  std::pair<llvm::SmallVector<Formula>, llvm::SmallVector<Formula>> groups;
  for (const auto &summand : summands_of(part)) {
    (reads(summand, row) || reads(summand, column) ? groups.first : groups.second).push_back(summand);
  }
  return groups;
}

Formula difference(const Formula &anchor, llvm::ArrayRef<Formula> positive, llvm::ArrayRef<Formula> negative) {
  const auto pos = positive.empty() ? literal_in(anchor, 0) : as_value(sum(positive));
  const auto neg = negative.empty() ? literal_in(anchor, 0) : as_value(sum(negative));
  return negative.empty() ? pos : as_value(pos - neg);
}

} // namespace

std::optional<std::pair<Formula, llvm::SmallVector<IndexImage>>> readDiagonalImages(const Formula &entry,
                                                                                    const Formula &weight) {
  Formula body;
  llvm::SmallVector<IndexImage> images;
  if (!readDiagonalCoordinates(entry, as_value(weight, differences_from), body, images)) {
    return std::nullopt;
  }
  return std::pair{std::move(body), std::move(images)};
}

} // namespace marble::normalize::declaration
