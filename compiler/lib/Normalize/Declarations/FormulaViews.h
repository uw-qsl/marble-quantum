#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// Use the named rule's match and condition independently of the reduction schedule.
struct WithoutWaiting {};
inline constexpr WithoutWaiting without_waiting;

template <detail::NamedRule RuleType>
[[nodiscard]] Condition applies(Matrix value, WithoutWaiting, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::applies, {detail::Access::id(value)}, source,
                                 detail::Literal::from(true), &detail::ruleIdentity<RuleType>);
}

template <detail::CompositionTarget RuleType>
[[nodiscard]] Matrix rewritten_by(Matrix value, WithoutWaiting, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::rewrittenBy, {detail::Access::id(value)}, source,
                              detail::Literal::from(true), &detail::ruleIdentity<RuleType>);
}

// The nonzero parts of a sum that read neither side, the row, the column, or both sides.
[[nodiscard]] inline Each<Formula> parts_by_sides_read(Formula exponent,
                                                       source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::partsBySidesRead, {detail::Access::id(exponent)}, source);
}

// The highest degree of this coordinate in any term of the formula, where known.
[[nodiscard]] inline Index degree_in(Formula value, Coordinate coordinate,
                                     source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::degreeIn,
                             {detail::Access::id(value), detail::Access::id(coordinate.value(source))}, source);
}

// The matrix containing the matched formula factor.
[[nodiscard]] inline Matrix enclosing_matrix(source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::enclosingMatrix, {}, source);
}

// The formula has two or more summands.
[[nodiscard]] inline Condition is_a_sum(Formula value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isSum, {detail::Access::id(value)}, source);
}

// A sum whose summands are products of brackets and factors that read no index.
[[nodiscard]] inline Condition is_a_sum_of_scaled_brackets(Formula sum,
                                                           source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::scaledBracketSum, {detail::Access::id(sum)}, source);
}

// At each step, multiplying by the next sum yields fewer terms than the two summand counts added together.
[[nodiscard]] inline Condition multiplies_out_into_few_terms(const Each<Formula> &sums,
                                                             source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::fewProductTerms, {detail::Access::id(sums)}, source);
}

// The exact value is a rational number with denominator 1.
[[nodiscard]] inline Condition is_a_whole_number(Formula value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::wholeNumber, {detail::Access::id(value)}, source);
}

// The factors of every term in the list, in order.
[[nodiscard]] inline Each<Formula> factors_of(const Each<Formula> &terms,
                                              source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::factorsOfTerms, {detail::Access::id(terms)}, source);
}

} // namespace marble::declaration
