#pragma once

// What the parts of the header reader share (HeaderReading.cpp, HeaderTermReader.cpp, HeaderConditions.cpp,
// HeaderConstructNames.cpp): small facts about the header's nodes, the spelling of a construct, and the queries a
// header asks of another rule.

#include "Normalize/Declarations/HeaderReading.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace marble::normalize::declaration::header_reading {

using ::marble::declaration::detail::Literal;
using ::marble::declaration::detail::Node;
using ::marble::declaration::detail::NodeId;
using ::marble::declaration::detail::Operation;
using ::marble::declaration::detail::RuleIdentity;
using ::marble::declaration::detail::Sort;

// The fault of each_term(...) written anywhere but its one place.
inline constexpr std::string_view eachTermPlace = "each_term(...) stands directly inside entry_comprehension, in both "
                                                  "lhs() and rhs(): entry_comprehension(each_term(...))";

// The fault of !matches(value, literal) in a condition.
inline constexpr std::string_view literalMatchSentence =
    "!matches(value, number) asks how the value is written, and a value equal to the number but written otherwise "
    "passes it: write value != number, a condition proved by value";

// The fault of first_in_fixed_order(...) written anywhere but its one place.
inline constexpr std::string_view firstInFixedOrderPlace =
    "first_in_fixed_order(...) stands in lhs() as a factor of the entry, around a sum_over(index, ...) or an "
    "Any<Formula>: entry_comprehension(rest * first_in_fixed_order(sum_over(x, body)))";

// A literal's value where a 64-bit signed integer holds it.
inline std::optional<std::int64_t> smallInteger(Literal literal) {
  constexpr auto most = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (literal.magnitude <= most) {
    const auto magnitude = static_cast<std::int64_t>(literal.magnitude);
    return literal.negative ? -magnitude : magnitude;
  }
  if (literal.negative && literal.magnitude == most + 1) {
    return std::numeric_limits<std::int64_t>::min();
  }
  return std::nullopt;
}

inline bool isSlot(Operation operation) {
  return operation == Operation::slot || operation == Operation::eachSlot || operation == Operation::anySlot;
}

inline bool isComparison(Operation operation) {
  return operation == Operation::equal || operation == Operation::unequal || operation == Operation::less ||
         operation == Operation::atMost || operation == Operation::greater || operation == Operation::atLeast;
}

// One of the six comparisons (isComparison), of two counts.
inline bool compare(Operation operation, std::int64_t left, std::int64_t right) {
  if (operation == Operation::equal) {
    return left == right;
  }
  if (operation == Operation::unequal) {
    return left != right;
  }
  if (operation == Operation::less) {
    return left < right;
  }
  if (operation == Operation::atMost) {
    return left <= right;
  }
  if (operation == Operation::greater) {
    return left > right;
  }
  return left >= right;
}

inline FormulaCondition constant(bool value) {
  return FormulaCondition([value] { return value; });
}

// Where a term of a sum or product goes first (HeaderReading.h): an Any, a pattern, a placeholder with requirements,
// the placeholder without.
inline int receiverRank(const Node &node) {
  if (node.operation == Operation::anySlot) {
    return 0;
  }
  if (!isSlot(node.operation)) {
    return 1;
  }
  return node.operandCount == 0 ? 3 : 2;
}

// How an author writes the construct of `node`, for the message of one the matcher does not read.
std::string_view constructName(const Node &node);

// Whether `value` is known to be even (Queries::even, by its value); false where that is not known.
bool knownEven(const Formula &value);
// Whether `value` is a rational number by its value (its exact form folds to one); false for an irrational value or
// one not decided.
bool rationalByValue(const Formula &value);
Each<Formula> partsBySidesRead(const Formula &exponent);
bool isSumOfScaledBrackets(const Formula &value);
bool multipliesOutIntoFewTerms(const Each<Formula> &values);

// Whether `value`, such as a size, reads a parameter of the program: its canonical form is not a constant. False where
// it is not read.
bool readsAParameter(const Formula &value);

Each<Formula> diagonalWeightFactors(const Formula &entry);
std::optional<Formula> powerOperand(const Formula &value, bool exponent);
std::optional<Formula> baseTwoLogarithm(const Formula &value);
bool bitwiseAndXorOf(const Formula &value, Axis first, Axis second);

// The rule or case an applies<R> or rewritten_by<R> names, where registered.
const normalize::Rule *namedRule(const Node &node);
// The rule's match or right side on `input`. A scheduled application also checks the rule's waits.
FormulaCondition appliesNow(const normalize::Rule *rule, const Matrix &input, bool scheduled);
Matrix rewrittenBy(const normalize::Rule *rule, const Matrix &input, bool scheduled);

} // namespace marble::normalize::declaration::header_reading
