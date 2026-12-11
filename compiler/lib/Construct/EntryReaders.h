#pragma once

// The general readers a construction's when() uses on the entry it matched, beyond the factors, brackets, pins and
// sums the rule headers read: the largest value of a formula over a range, a proved bound on its magnitude, the
// coordinates it reads, the steps of a function that is constant between cuts, and a weight's varying factors one by
// one with the Boolean test of each. None is for one construction: each answers a question about a Formula, a Range
// or the factors of a weight.
//
// The Formula words circuit() needs (if_then_else, is_real, substituting) are in DeclarationFormula.h; the two
// overloads that take the coordinates a formula reads (substituting, for_each_value_of) are here.

#include <concepts>
#include <type_traits>
#include <vector>

#include "Construct/CircuitWords.h"
#include "Construct/DiagonalWeightTerms.h"

namespace marble::declaration {

// The largest value of a formula with real values over the values of a range (0 where it has none).
[[nodiscard]] inline Formula maximum_over(Range values, Formula value,
                                          source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::maximumOver, {detail::Access::id(values), detail::Access::id(value)},
                               source);
}

// A bound on the magnitude of a formula over every value of the indices it reads: proved symbolically where a bound
// is known, else the largest magnitude over its values.
[[nodiscard]] inline Formula magnitude_bound(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::magnitudeBound, {detail::Access::id(value)}, source);
}

// The coordinates a formula reads: the indices of the families around the entry, innermost first, then the row (the
// last, whose register is the lowest). A list the match found (its length is not known where the header is written).
class [[nodiscard]] Coordinates final : public detail::Value<detail::Sort::coordinateList> {
public:
  static constexpr detail::Sort sort = detail::Sort::coordinateList;

  [[nodiscard]] Condition has_value(source_location source = source_location::current()) const {
    return detail::make<Condition>(detail::Operation::hasCoordinates, {detail::Access::id(*this)}, source);
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

[[nodiscard]] inline Coordinates coordinates_read_by(Formula value,
                                                     source_location source = source_location::current()) {
  return detail::make<Coordinates>(detail::Operation::coordinatesReadBy, {detail::Access::id(value)}, source);
}

// 1 where the formula reads neither the coordinate nor its column (every stored value of the coordinate is kept by
// it), else 0.
[[nodiscard]] inline Index unread_count(Formula value, Index coordinate,
                                        source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::coordinatesNotRead,
                             {detail::Access::id(value), detail::Access::id(coordinate)}, source);
}

// The formula at the values of the coordinates it reads: each coordinate replaced by the same place of `values`.
[[nodiscard]] inline Formula substituting(Formula value, const Coordinates &coordinates, const Coordinates &values,
                                          source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::substituteValues,
                               {detail::Access::id(value), detail::Access::id(coordinates), detail::Access::id(values)},
                               source);
}

// On each value of the coordinates a formula reads, the circuit for it, as one multiplexer over their registers (the
// last coordinate lowest); `otherwise` on a code that is no value of them (padding). The body is given the values.
template <class Body>
  requires std::invocable<Body, const Coordinates &> &&
           detail::CircuitTerm<std::remove_cvref_t<std::invoke_result_t<Body, const Coordinates &>>>
[[nodiscard]] Circuit for_each_value_of(const Coordinates &coordinates, Body &&body, Circuit otherwise,
                                        source_location source = source_location::current()) {
  const auto values = detail::make<Coordinates>(detail::Operation::binder, {}, source);
  const Circuit term = std::invoke(std::forward<Body>(body), values);
  return detail::make<Circuit>(detail::Operation::eachValue,
                               {detail::Access::id(coordinates), detail::Access::id(values), detail::Access::id(term),
                                detail::Access::id(otherwise)},
                               source, detail::Literal::from(static_cast<int>(detail::EachValue::ofCoordinates)));
}

// A function of one index that takes one value up to its first cut and another from each cut on: its value at 0, and
// its changes in increasing position, over distinct cuts inside the index's range.
class [[nodiscard]] StepFunction final : public detail::Value<detail::Sort::stepFunction> {
public:
  static constexpr detail::Sort sort = detail::Sort::stepFunction;

  [[nodiscard]] Condition has_value(source_location source = source_location::current()) const {
    return detail::make<Condition>(detail::Operation::hasSteps, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Formula first(source_location source = source_location::current()) const {
    return detail::make<Formula>(detail::Operation::stepsFirst, {detail::Access::id(*this)}, source);
  }
  // The positions of the changes.
  [[nodiscard]] Range changes(source_location source = source_location::current()) const {
    return detail::make<Range>(detail::Operation::stepsChanges, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Index cut(Index change, source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::stepsCut, {detail::Access::id(*this), detail::Access::id(change)},
                               source);
  }
  // The value from the cut on, and the value just before it.
  [[nodiscard]] Formula value(Index change, source_location source = source_location::current()) const {
    return at(detail::Operation::stepsValue, change, source);
  }
  [[nodiscard]] Formula value_before(Index change, source_location source = source_location::current()) const {
    return at(detail::Operation::stepsValueBefore, change, source);
  }

private:
  friend struct detail::Access;
  using Value::Value;
  [[nodiscard]] Formula at(detail::Operation operation, Index change, source_location source) const {
    return detail::make<Formula>(operation, {detail::Access::id(*this), detail::Access::id(change)}, source);
  }
};

// It has a value where the formula is piecewise constant in the index with closed cuts.
[[nodiscard]] inline StepFunction steps_of(Formula value, Index index,
                                           source_location source = source_location::current()) {
  return detail::make<StepFunction>(detail::Operation::stepsOf, {detail::Access::id(value), detail::Access::id(index)},
                                    source);
}

// The product of the varying factors of a diagonal's weight (the ones that read the coordinate).
[[nodiscard]] inline Formula varying_product(WeightFactors factors,
                                             source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::varyingProduct, {detail::Access::id(factors)}, source);
}

// The varying factors of a diagonal's weight one by one (the ones that read the coordinate, in order), and the Boolean
// test a factor holds (the condition inside its bracket, for a factor that is one).
[[nodiscard]] inline Range varying_range(WeightFactors factors, source_location source = source_location::current()) {
  return Range(factors.varying_count(source), source);
}
[[nodiscard]] inline Formula varying_factor(WeightFactors factors, Index position,
                                            source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::varyingFactor,
                               {detail::Access::id(factors), detail::Access::id(position)}, source);
}
[[nodiscard]] inline Condition test_of(Formula factor, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::testOf, {detail::Access::id(factor)}, source);
}
// Every varying factor is a Boolean test of comparisons of the coordinate's components with closed thresholds (a
// parity of such comparisons, or these joined by and, or and not).
[[nodiscard]] inline Condition all_tests_are_comparisons(WeightFactors factors,
                                                         source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::allTestsAreComparisons, {detail::Access::id(factors)}, source);
}
// Every varying factor is one comparison or comparisons joined by and.
[[nodiscard]] inline Condition all_tests_are_conjunctions(WeightFactors factors,
                                                          source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::allTestsAreConjunctions, {detail::Access::id(factors)}, source);
}

} // namespace marble::declaration
