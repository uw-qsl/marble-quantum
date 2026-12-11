// The spelling of each construct a header can write, for the message of one the matcher does not read.

#include "Normalize/Declarations/HeaderReadingSupport.h"

#include <array>
#include <utility>

namespace marble::normalize::declaration::header_reading {

std::string_view constructName(const Node &node) {
  struct Placeholder {
    Operation operation;
    Sort sort;
    std::string_view name;
  };
  static constexpr std::array placeholders{
      Placeholder{.operation = Operation::slot, .sort = Sort::formula, .name = "Matched<Formula>"},
      Placeholder{.operation = Operation::slot, .sort = Sort::index, .name = "Matched<Index>"},
      Placeholder{.operation = Operation::slot, .sort = Sort::condition, .name = "Matched<Condition>"},
      Placeholder{.operation = Operation::slot, .sort = Sort::matrix, .name = "Matched<Matrix>"},
      Placeholder{.operation = Operation::slot, .sort = Sort::range, .name = "Matched<Range>"},
      Placeholder{.operation = Operation::eachSlot, .sort = Sort::formula, .name = "Each<Formula>"},
      Placeholder{.operation = Operation::eachSlot, .sort = Sort::matrix, .name = "Each<Matrix>"},
      Placeholder{.operation = Operation::anySlot, .sort = Sort::formula, .name = "Any<Formula>"},
      Placeholder{.operation = Operation::anySlot, .sort = Sort::matrix, .name = "Any<Matrix>"},
  };
  for (const Placeholder &placeholder : placeholders) {
    if (placeholder.operation == node.operation && placeholder.sort == node.sort) {
      return placeholder.name;
    }
  }
  static constexpr std::array names{
      std::pair{Operation::integer, std::string_view("a number")},
      std::pair{Operation::wildcard, std::string_view("Formula{}")},
      std::pair{Operation::truth, std::string_view("true")},
      std::pair{Operation::row, std::string_view("row")},
      std::pair{Operation::column, std::string_view("column")},
      std::pair{Operation::noIndex, std::string_view("does_not_read(any_index)")},
      std::pair{Operation::anyIndex, std::string_view("reads(any_index)")},
      std::pair{Operation::reads, std::string_view("reads")},
      std::pair{Operation::applies, std::string_view("applies")},
      std::pair{Operation::rewrittenBy, std::string_view("rewritten_by")},
      std::pair{Operation::add, std::string_view("+")},
      std::pair{Operation::subtract, std::string_view("-")},
      std::pair{Operation::multiply, std::string_view("*")},
      std::pair{Operation::kronecker, std::string_view("kronecker")},
      std::pair{Operation::scaleMatrix, std::string_view("a formula times a matrix")},
      std::pair{Operation::divide, std::string_view("/")},
      std::pair{Operation::modulo, std::string_view("mod")},
      std::pair{Operation::shiftRight, std::string_view(">>")},
      std::pair{Operation::bitXor, std::string_view("^")},
      std::pair{Operation::bitAnd, std::string_view("&")},
      std::pair{Operation::equal, std::string_view("==")},
      std::pair{Operation::unequal, std::string_view("!=")},
      std::pair{Operation::less, std::string_view("<")},
      std::pair{Operation::atMost, std::string_view("<=")},
      std::pair{Operation::greater, std::string_view(">")},
      std::pair{Operation::atLeast, std::string_view(">=")},
      std::pair{Operation::conjunction, std::string_view("&&")},
      std::pair{Operation::disjunction, std::string_view("||")},
      std::pair{Operation::negation, std::string_view("!")},
      std::pair{Operation::power, std::string_view("power")},
      std::pair{Operation::parity, std::string_view("parity")},
      std::pair{Operation::phase, std::string_view("phase")},
      std::pair{Operation::exponential, std::string_view("exp")},
      std::pair{Operation::piConstant, std::string_view("pi()")},
      std::pair{Operation::imaginaryUnit, std::string_view("im()")},
      std::pair{Operation::magnitude, std::string_view("abs")},
      std::pair{Operation::sign, std::string_view("sign")},
      std::pair{Operation::matches, std::string_view("matches")},
      std::pair{Operation::bracket, std::string_view("bracket")},
      std::pair{Operation::containsExactlyOne, std::string_view("contains_exactly_one")},
      std::pair{Operation::substitute, std::string_view("substitute")},
      std::pair{Operation::factors, std::string_view("factors_of")},
      std::pair{Operation::summands, std::string_view("summands_of")},
      std::pair{Operation::axisGroups, std::string_view("groups_of_axes_sharing_a_term")},
      std::pair{Operation::size, std::string_view(".size()")},
      std::pair{Operation::sum, std::string_view("sum_over")},
      std::pair{Operation::product, std::string_view("product_over")},
      std::pair{Operation::asWritten, std::string_view("as_written")},
      std::pair{Operation::interval, std::string_view("Range")},
      std::pair{Operation::ofIndex, std::string_view(".range()")},
      std::pair{Operation::indexOfRange, std::string_view("an Index over a range")},
      std::pair{Operation::in, std::string_view(".in")},
      std::pair{Operation::powerOfTwo, std::string_view("is_power_of_two")},
      std::pair{Operation::splitIntoAxisGroups, std::string_view("splits_into_groups_of_axes")},
      std::pair{Operation::axisGroupsInOrder, std::string_view("groups_of_axes_in_order")},
      std::pair{Operation::kroneckerByAxisGroups, std::string_view("kronecker_product_by_groups_of_axes")},
      std::pair{Operation::bitwiseAndXorOf, std::string_view("is_bitwise_and_xor_of")},
      std::pair{Operation::baseTwoLogarithm, std::string_view("log2")},
      std::pair{Operation::isZero, std::string_view("is_zero()")},
      std::pair{Operation::diagonalWeightFactors, std::string_view("diagonal_weight_factors")},
      std::pair{Operation::thoseWhere, std::string_view("those_where")},
      std::pair{Operation::firstOf, std::string_view("first_of")},
      std::pair{Operation::partsBySidesRead, std::string_view("parts_by_sides_read")},
      std::pair{Operation::factorsOfTerms, std::string_view("factors_of")},
      std::pair{Operation::degreeIn, std::string_view("degree_in")},
      std::pair{Operation::enclosingMatrix, std::string_view("enclosing_matrix")},
      std::pair{Operation::isSum, std::string_view("is_a_sum")},
      std::pair{Operation::scaledBracketSum, std::string_view("is_a_sum_of_scaled_brackets")},
      std::pair{Operation::fewProductTerms, std::string_view("multiplies_out_into_few_terms")},
      std::pair{Operation::wholeNumber, std::string_view("is_a_whole_number")},
      std::pair{Operation::withoutFactors, std::string_view("without_factors")},
      std::pair{Operation::powerBase, std::string_view("base_of_power")},
      std::pair{Operation::integerExponent, std::string_view("integer_exponent_of_power")},
      std::pair{Operation::axes, std::string_view(".axes()")},
      std::pair{Operation::comprehension, std::string_view("entry_comprehension")},
      std::pair{Operation::diagonal, std::string_view("diagonal_with_entry")},
      std::pair{Operation::identity, std::string_view("identity()")},
      std::pair{Operation::directSum, std::string_view("direct_sum_over")},
      std::pair{Operation::kroneckerOver, std::string_view("kronecker_over")},
      std::pair{Operation::orderedWindow, std::string_view("leftmost")},
      std::pair{Operation::productBoundary, std::string_view("product_ending_in or product_starting_with")},
      std::pair{Operation::isIdentity, std::string_view("is_identity")},
      std::pair{Operation::isMatrixOfAFunction, std::string_view("is_matrix_of_a_function")},
      std::pair{Operation::indexImages, std::string_view("index_images")},
      std::pair{Operation::indexMap, std::string_view("index_map")},
      std::pair{Operation::isSumThroughScales, std::string_view("is_sum_through_scales")},
      std::pair{Operation::filterMatrices, std::string_view("those_where")},
      std::pair{Operation::firstMatrix, std::string_view("first_of")},
      std::pair{Operation::hasScalesAndNoSumFactors, std::string_view("has_scales_and_no_sum_factors")},
      std::pair{Operation::matrixScales, std::string_view("scale_factors")},
      std::pair{Operation::withoutScales, std::string_view("without_scales")},
      std::pair{Operation::asOneEntry, std::string_view("as_one_entry_comprehension")},
      std::pair{Operation::identityPadding, std::string_view("identity_padding")},
      std::pair{Operation::paddingExists, std::string_view("identity_padding(...).exists()")},
      std::pair{Operation::paddingSide, std::string_view("identity_padding(...).before() or .after()")},
      std::pair{Operation::alignedGroups, std::string_view("aligned_kronecker_groups")},
      std::pair{Operation::alignedSide, std::string_view("aligned_kronecker_groups(...).left() or .right()")},
      std::pair{Operation::productFactors, std::string_view("product_factors")},
      std::pair{Operation::matchesAndNotes, std::string_view("matches_and_notes")},
      std::pair{Operation::productOrFallback, std::string_view("product_of")},
      std::pair{Operation::matrixFactors, std::string_view("kronecker_factors")},
      std::pair{Operation::isDiagonal, std::string_view("is_diagonal")},
      std::pair{Operation::isRational, std::string_view("is_rational")},
      std::pair{Operation::isEven, std::string_view("is_even")},
      std::pair{Operation::typedAsValue, std::string_view("typed_as_value()")},
      std::pair{Operation::groupedBySharedIndex, std::string_view("grouped_by_shared_index")},
      std::pair{Operation::eachTerm, std::string_view("each_term")},
      std::pair{Operation::multipliedOut, std::string_view("multiplied_out")},
      std::pair{Operation::firstInFixedOrder, std::string_view("first_in_fixed_order")},
      std::pair{Operation::oneOf, std::string_view("one_of")},
      std::pair{Operation::reduced, std::string_view("reduced")},
      std::pair{Operation::exactValue, std::string_view("exact_value")},
      std::pair{Operation::pairOfIndices, std::string_view("pair")},
      std::pair{Operation::anyParameter, std::string_view("reads(..., any_parameter)")},
      std::pair{Operation::eachGroup, std::string_view("each_group")},
      std::pair{Operation::exchange, std::string_view("exchange")},
      std::pair{Operation::readsOnly, std::string_view("reads_only")},
      std::pair{Operation::containsPart, std::string_view("contains")},
      std::pair{Operation::oneToOne, std::string_view("is_one_to_one")},
      std::pair{Operation::imagesFillTheOtherSide, std::string_view("images_fill_the_other_side")},
      std::pair{Operation::fixedSize, std::string_view("has_fixed_size()")},
      std::pair{Operation::signKnown, std::string_view("sign_is_known")},
      std::pair{Operation::branch, std::string_view("if_")},
      std::pair{Operation::pattern, std::string_view("a pattern")},
  };
  for (const auto &[operation, name] : names) {
    if (operation == node.operation) {
      return name;
    }
  }
  return "this construct";
}

} // namespace marble::normalize::declaration::header_reading
