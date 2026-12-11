#pragma once

#include "Normalize/Declarations/FixedString.h"
#include "Normalize/Declarations/Language.h"

namespace marble::declaration {

[[nodiscard]] inline Matrix direct_sum_over(Index index, Matrix body,
                                            source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::directSum, {detail::Access::id(index), detail::Access::id(body)},
                              source);
}

[[nodiscard]] inline Matrix sum_over(const Each<Matrix> &terms, Matrix body,
                                     source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::sum, {detail::Access::id(Matrix(terms)), detail::Access::id(body)},
                              source);
}

[[nodiscard]] inline Formula sum_over(const Each<Matrix> &terms, Formula body,
                                      source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::sum, {detail::Access::id(Matrix(terms)), detail::Access::id(body)},
                               source);
}

[[nodiscard]] inline Matrix product_over(const Each<Matrix> &factors, Matrix body,
                                         source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::product,
                              {detail::Access::id(Matrix(factors)), detail::Access::id(body)}, source);
}

[[nodiscard]] inline Matrix kronecker_over(const Each<Matrix> &factors, Matrix body,
                                           source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::kroneckerOver,
                              {detail::Access::id(Matrix(factors)), detail::Access::id(body)}, source);
}

[[nodiscard]] inline Matrix kronecker_factors(const Each<Matrix> &factors,
                                              source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::matrixFactors, {detail::Access::id(Matrix(factors))}, source);
}

[[nodiscard]] inline Each<Matrix> product_factors(Matrix matrix, source_location source = source_location::current()) {
  return detail::Access::value<Each<Matrix>>(detail::DeclarationBuild::append(
      detail::Operation::productFactors, detail::Sort::matrix, {detail::Access::id(matrix)}, source));
}

[[nodiscard]] inline Condition matches(Matrix subject, Matrix pattern,
                                       source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::matches, {detail::Access::id(subject), detail::Access::id(pattern)},
                                 source);
}

namespace detail {
template <::marble::detail::FixedString Note> inline constexpr std::string_view declineNote = Note.view();
} // namespace detail

// A match with an inspection note when this pattern prevents a rule from applying.
template <::marble::detail::FixedString Note>
[[nodiscard]] Condition matches_and_notes(Matrix subject, Matrix pattern,
                                          source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::matchesAndNotes,
                                 {detail::Access::id(subject), detail::Access::id(pattern)}, source, {},
                                 &detail::declineNote<Note>);
}

[[nodiscard]] inline Condition is_identity(Matrix matrix, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isIdentity, {detail::Access::id(matrix)}, source);
}

[[nodiscard]] inline Condition is_matrix_of_a_function(Matrix matrix,
                                                       source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isMatrixOfAFunction, {detail::Access::id(matrix)}, source);
}

// Require each image of a matrix of a function to read the coordinate it is a function of.
struct ImagesReadInput {};
inline constexpr ImagesReadInput images_read_input;

[[nodiscard]] inline Condition is_matrix_of_a_function(Matrix matrix, ImagesReadInput,
                                                       source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isMatrixOfAFunction, {detail::Access::id(matrix)}, source,
                                 detail::Literal::from(true));
}

[[nodiscard]] inline Matrix identity(Range range, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::identity, {detail::Access::id(range)}, source);
}

[[nodiscard]] inline Condition has_fixed_size(Matrix matrix, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::fixedSize, {detail::Access::id(matrix)}, source);
}

class [[nodiscard]] IndexImages final : public detail::Value<detail::Sort::indexImages> {
public:
  static constexpr detail::Sort sort = detail::Sort::indexImages;

  [[nodiscard]] Index size(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::size, {detail::Access::id(*this)}, source);
  }

  [[nodiscard]] friend Condition operator==(IndexImages first, IndexImages second) {
    return detail::make<Condition>(detail::Operation::equal, {detail::Access::id(first), detail::Access::id(second)},
                                   source_location::current());
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

[[nodiscard]] inline IndexImages index_images(Formula entry, Index side,
                                              source_location source = source_location::current()) {
  return detail::make<IndexImages>(detail::Operation::indexImages,
                                   {detail::Access::id(entry), detail::Access::id(side)}, source);
}

// The condition that `images`, together, are a one-to-one function of the coordinate they are images of.
[[nodiscard]] inline Condition is_one_to_one(const IndexImages &images,
                                             source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::oneToOne, {detail::Access::id(images)}, source);
}

// The condition that `images`, taken as the axes of the other side in order, are that side whole: as many images as
// the other side has axes, each starting at 0 and rising, as long as the axis it is paired with. Extracting a matrix
// through such images writes it as itself times an identity.
[[nodiscard]] inline Condition images_fill_the_other_side(const IndexImages &images,
                                                          source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::imagesFillTheOtherSide, {detail::Access::id(images)}, source);
}

[[nodiscard]] inline Matrix index_map(Formula entry, Index side, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::indexMap, {detail::Access::id(entry), detail::Access::id(side)},
                              source);
}

[[nodiscard]] inline Condition is_sum_through_scales(Matrix value,
                                                     source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isSumThroughScales, {detail::Access::id(value)}, source);
}

[[nodiscard]] inline Each<Matrix> those_where(const Each<Matrix> &factors, Condition condition,
                                              source_location source = source_location::current()) {
  return detail::Access::value<Each<Matrix>>(
      detail::DeclarationBuild::append(detail::Operation::filterMatrices, detail::Sort::matrix,
                                       {detail::Access::id(Matrix(factors)), detail::Access::id(condition)}, source));
}

[[nodiscard]] inline Matrix first_of(const Each<Matrix> &factors, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::firstMatrix, {detail::Access::id(Matrix(factors))}, source);
}

// In a product or Kronecker pattern, take the leftmost window for which the case holds.
[[nodiscard]] inline Matrix leftmost(Matrix window, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::orderedWindow, {detail::Access::id(window)}, source);
}

[[nodiscard]] inline Matrix product_ending_in(Matrix before, Matrix last,
                                              source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::productBoundary,
                              {detail::Access::id(before), detail::Access::id(last)}, source, {.magnitude = 1});
}

[[nodiscard]] inline Matrix product_starting_with(Matrix first, Matrix after,
                                                  source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::productBoundary,
                              {detail::Access::id(first), detail::Access::id(after)}, source);
}

[[nodiscard]] inline Condition has_scales_and_no_sum_factors(const Each<Matrix> &factors,
                                                             source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::hasScalesAndNoSumFactors, {detail::Access::id(Matrix(factors))},
                                 source);
}

[[nodiscard]] inline Each<Formula> scale_factors(const Each<Matrix> &factors,
                                                 source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::matrixScales, {detail::Access::id(Matrix(factors))}, source);
}

[[nodiscard]] inline Each<Matrix> without_scales(const Each<Matrix> &factors,
                                                 source_location source = source_location::current()) {
  return detail::Access::value<Each<Matrix>>(detail::DeclarationBuild::append(
      detail::Operation::withoutScales, detail::Sort::matrix, {detail::Access::id(Matrix(factors))}, source));
}

[[nodiscard]] inline Matrix as_one_entry_comprehension(Index index, const Each<Matrix> &factors,
                                                       source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::asOneEntry,
                              {detail::Access::id(index), detail::Access::id(Matrix(factors))}, source);
}

// Identities on the two sides of each selected factor, with the axes needed for its product in order.
class [[nodiscard]] KroneckerPadding final : public detail::Value<detail::Sort::kroneckerPadding> {
public:
  static constexpr detail::Sort sort = detail::Sort::kroneckerPadding;

  [[nodiscard]] Condition exists(source_location source = source_location::current()) const {
    return detail::make<Condition>(detail::Operation::paddingExists, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Matrix before(source_location source = source_location::current()) const {
    return detail::make<Matrix>(detail::Operation::paddingSide, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Matrix after(source_location source = source_location::current()) const {
    return detail::make<Matrix>(detail::Operation::paddingSide, {detail::Access::id(*this)}, source, {.magnitude = 1});
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

[[nodiscard]] inline KroneckerPadding identity_padding(const Each<Matrix> &factors, Matrix selected,
                                                       source_location source = source_location::current()) {
  return detail::make<KroneckerPadding>(detail::Operation::identityPadding,
                                        {detail::Access::id(Matrix(factors)), detail::Access::id(selected)}, source);
}

// The shortest consecutive groups of left and right Kronecker factors with matching inner axes.
class [[nodiscard]] AlignedKroneckerGroups final : public detail::Value<detail::Sort::alignedGroups> {
public:
  static constexpr detail::Sort sort = detail::Sort::alignedGroups;

  [[nodiscard]] Each<Matrix> left(source_location source = source_location::current()) const {
    return side(false, source);
  }
  [[nodiscard]] Each<Matrix> right(source_location source = source_location::current()) const {
    return side(true, source);
  }

private:
  friend struct detail::Access;
  using Value::Value;

  [[nodiscard]] Each<Matrix> side(bool right, source_location source) const {
    return detail::Access::value<Each<Matrix>>(
        detail::DeclarationBuild::append(detail::Operation::alignedSide, detail::Sort::matrix,
                                         {detail::Access::id(*this)}, source, {.magnitude = right}));
  }
};

[[nodiscard]] inline AlignedKroneckerGroups
aligned_kronecker_groups(const Each<Matrix> &left, const Each<Matrix> &right,
                         source_location source = source_location::current()) {
  return detail::make<AlignedKroneckerGroups>(
      detail::Operation::alignedGroups, {detail::Access::id(Matrix(left)), detail::Access::id(Matrix(right))}, source);
}

// The product of the factors, using the given matrix when the list is empty.
[[nodiscard]] inline Matrix product_of(const Each<Matrix> &factors, Matrix ifEmpty,
                                       source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::productOrFallback,
                              {detail::Access::id(Matrix(factors)), detail::Access::id(ifEmpty)}, source);
}

} // namespace marble::declaration
