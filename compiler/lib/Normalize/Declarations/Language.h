#pragma once

#include <concepts>

#include "Normalize/Declarations/DeclarationFormula.h"

namespace marble::declaration {

// A matrix expression, such as entry_comprehension(bracket(row == column)).
class [[nodiscard]] Matrix final : public detail::Value<detail::Sort::matrix> {
public:
  static constexpr detail::Sort sort = detail::Sort::matrix;

  Matrix(source_location source = source_location::current())
      : Matrix(detail::make<Matrix>(detail::Operation::wildcard, {}, source)) {}

  friend Matrix operator*(Formula factor, Matrix body) {
    return detail::make<Matrix>(detail::Operation::scaleMatrix, {detail::Access::id(factor), detail::Access::id(body)},
                                {});
  }
  friend Matrix operator*(Matrix left, Matrix right) {
    return detail::make<Matrix>(detail::Operation::multiply, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend Matrix kronecker(Matrix left, Matrix right) {
    return detail::make<Matrix>(detail::Operation::kronecker, {detail::Access::id(left), detail::Access::id(right)},
                                {});
  }
  friend Matrix operator+(Matrix left, Matrix right) {
    return detail::make<Matrix>(detail::Operation::add, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  // The condition that the two matrices are equal (read where the right one is identity(range): the left one, as it
  // was matched, is the identity).
  friend Condition operator==(Matrix left, Matrix right) {
    return detail::make<Condition>(detail::Operation::equal, {detail::Access::id(left), detail::Access::id(right)}, {});
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

Matrix operator*(Formula, Matrix);
Matrix operator*(Matrix, Matrix);
Matrix kronecker(Matrix, Matrix);
Matrix operator+(Matrix, Matrix);

// An entry's factors are multiplied inside entry_comprehension(...), as in entry_comprehension(factor * rest); a number
// that reads no index scales a matrix from the left, as in Formula(2) * m. A matrix times a formula is neither.
template <class Factor>
  requires(std::convertible_to<const Factor &, Formula> && !std::convertible_to<const Factor &, Matrix>)
Matrix operator*(Matrix /*matrix*/, const Factor & /*factor*/) {
  static_assert(false,
                "Multiply an entry's factors inside entry_comprehension(...), as in "
                "entry_comprehension(factor * rest); a number that reads no index scales a matrix from the left, "
                "as in Formula(2) * m.");
}

// A left side, such as an entry comprehension or phase(exponent, modulus).
class [[nodiscard]] Pattern final : public detail::Value<detail::Sort::pattern> {
public:
  static constexpr detail::Sort sort = detail::Sort::pattern;

  template <class T>
    requires std::convertible_to<T, Formula> || std::convertible_to<T, Matrix>
  Pattern(T &&term, source_location source = source_location::current())
      : Value(detail::Access::id(
            detail::make<Pattern>(detail::Operation::pattern, {termId(std::forward<T>(term))}, source))) {}

private:
  template <class T> static detail::NodeId termId(T &&term) {
    if constexpr (std::convertible_to<T, Matrix>) {
      return detail::Access::id(Matrix(std::forward<T>(term)));
    } else {
      return detail::Access::id(Formula(std::forward<T>(term)));
    }
  }
  friend struct detail::Access;
  using Value::Value;
};

inline Condition operator&&(Condition left, Condition right);
inline Condition operator||(Condition left, Condition right);
inline Condition operator!(Condition condition);

struct AnyIndex {};
inline constexpr AnyIndex any_index;

[[nodiscard]] inline Condition reads(AnyIndex, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::anyIndex, {}, source);
}
[[nodiscard]] inline Condition reads(Index index, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::reads, {detail::Access::id(index)}, source);
}
[[nodiscard]] inline Condition reads(Formula subject, Index index,
                                     source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::reads, {detail::Access::id(subject), detail::Access::id(index)},
                                 source);
}
[[nodiscard]] inline Condition reads(Formula subject, AnyIndex, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::anyIndex, {detail::Access::id(subject)}, source);
}
[[nodiscard]] inline Condition does_not_read(AnyIndex, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::noIndex, {}, source);
}
[[nodiscard]] inline Condition does_not_read(Index index, source_location source = source_location::current()) {
  return !reads(index, source);
}
template <detail::IndexOperand IndexQuery>
[[nodiscard]] Condition does_not_read(Formula subject, IndexQuery index,
                                      source_location source = source_location::current()) {
  return !reads(subject, index, source);
}
[[nodiscard]] inline Condition does_not_read(Formula subject, AnyIndex,
                                             source_location source = source_location::current()) {
  return !reads(subject, any_index, source);
}
[[nodiscard]] inline Condition matches(Formula pattern, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::matches, {detail::Access::id(pattern)}, source);
}
[[nodiscard]] inline Condition matches(Matrix pattern, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::matches, {detail::Access::id(pattern)}, source);
}
[[nodiscard]] inline Condition matches(Formula subject, Formula pattern,
                                       source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::matches, {detail::Access::id(subject), detail::Access::id(pattern)},
                                 source);
}

[[nodiscard]] inline Matrix entry_comprehension(Formula entry, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::comprehension, {detail::Access::id(entry)}, source);
}
// The matrix whose entry at (rows, columns) is `entry`, where each of rows and columns is `row`, `column` or a matched
// index, for example entry_comprehension(rowFactor, row, k).
[[nodiscard]] inline Matrix entry_comprehension(Formula entry, Index rows, Index columns,
                                                source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::comprehension,
                              {detail::Access::id(entry), detail::Access::id(rows), detail::Access::id(columns)},
                              source);
}
[[nodiscard]] inline Matrix diagonal_with_entry(Formula entry, Range bounds,
                                                source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::diagonal, {detail::Access::id(entry), detail::Access::id(bounds)},
                              source);
}
[[nodiscard]] inline Matrix identity(source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::identity, {}, source);
}
// The condition that `matrix` is diagonal: for entry_comprehension(entry), that its entry is 0 off the diagonal.
[[nodiscard]] inline Condition is_diagonal(Matrix matrix, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isDiagonal, {detail::Access::id(matrix)}, source);
}
// The entry's independent groups of axes, written as a Kronecker product with any axis reorderings.
[[nodiscard]] inline Matrix kronecker_product_by_groups_of_axes(Formula entry,
                                                                source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::kroneckerByAxisGroups, {detail::Access::id(entry)}, source);
}
// A split exists if there are at least two groups and splitting does not reproduce the same permutation.
[[nodiscard]] inline Condition splits_into_groups_of_axes(Formula entry,
                                                          source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::splitIntoAxisGroups, {detail::Access::id(entry)}, source);
}
// The groups can be written in the existing axis order on both sides.
[[nodiscard]] inline Condition groups_of_axes_in_order(Formula entry,
                                                       source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::axisGroupsInOrder, {detail::Access::id(entry)}, source);
}
// The condition that `value` is a rational number, whatever its spelling: decided by its value, and false for an
// irrational value or one not decided.
[[nodiscard]] inline Condition is_rational(Formula value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isRational, {detail::Access::id(value)}, source);
}
[[nodiscard]] inline Condition is_bitwise_and_xor_of(Coordinate first, Coordinate second,
                                                     source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::bitwiseAndXorOf,
                                 {detail::Access::id(first.value(source)), detail::Access::id(second.value(source))},
                                 source);
}
[[nodiscard]] inline Condition is_zero(source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isZero, {}, source);
}
[[nodiscard]] inline Index log2(Index value, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::baseTwoLogarithm, {detail::Access::id(value)}, source);
}

// The condition that `value` is known to be even, by its value; false where it is not known.
[[nodiscard]] inline Condition is_even(Formula value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isEven, {detail::Access::id(value)}, source);
}
// The requirement that a matched value is known to be even (is_even(value) of the value itself).
[[nodiscard]] inline Condition is_even(source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isEven, {}, source);
}
// The requirement that a matched value is typed as a Value, not as an Index.
[[nodiscard]] inline Condition typed_as_value(source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::typedAsValue, {}, source);
}
// The requirement that a matched index is one of `values`: the rule is tried once with each, as one_of(2, 4, 8).
template <detail::Integer... Values>
  requires(sizeof...(Values) > 0)
[[nodiscard]] Condition one_of(Values... values) {
  return detail::make<Condition>(detail::Operation::oneOf, {detail::Access::id(Index(values))...}, {});
}
// `matrix` in its reduced form: the same matrix, written with fewer terms.
[[nodiscard]] inline Matrix reduced(Matrix matrix, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::reduced, {detail::Access::id(matrix)}, source);
}
// `value` with its constant arithmetic folded: exact_value(Formula(6) / 4) is 3/2.
[[nodiscard]] inline Formula exact_value(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::exactValue, {detail::Access::id(value)}, source);
}
[[nodiscard]] inline Index exact_value(Index value, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::exactValue, {detail::Access::id(value)}, source);
}
// A comprehension coordinate of two indices: entry_comprehension(entry, node, pair(start, offset)) has a column for
// each pair of values of start and offset.
[[nodiscard]] inline Index pair(Index start, Index offset, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::pairOfIndices, {detail::Access::id(start), detail::Access::id(offset)},
                             source);
}
// In a right side, `then` where `test` is proved, `otherwise` where it is refuted; where it is neither, the rule does
// not apply.
[[nodiscard]] inline Formula if_(Condition test, Formula then, Formula otherwise,
                                 source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::branch,
                               {detail::Access::id(test), detail::Access::id(then), detail::Access::id(otherwise)},
                               source);
}
[[nodiscard]] inline Matrix if_(Condition test, Matrix then, Matrix otherwise,
                                source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::branch,
                              {detail::Access::id(test), detail::Access::id(then), detail::Access::id(otherwise)},
                              source);
}
struct AnyParameter {};
inline constexpr AnyParameter any_parameter;
// The condition that `subject`, such as a size, reads a parameter of the program (2^n reads n).
[[nodiscard]] inline Condition reads(Formula subject, AnyParameter,
                                     source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::anyParameter, {detail::Access::id(subject)}, source);
}
// The requirement that a matrix's size is fixed: its row and column sizes read no parameter of the program.
[[nodiscard]] inline Condition has_fixed_size(source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::fixedSize, {}, source);
}
// The condition that the sign of `value` is known: it is proved positive, proved negative or proved zero.
[[nodiscard]] inline Condition sign_is_known(Formula value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::signKnown, {detail::Access::id(value)}, source);
}
// The condition that the entries of `subject` read `index`.
[[nodiscard]] inline Condition reads(Matrix subject, Index index, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::reads, {detail::Access::id(subject), detail::Access::id(index)},
                                 source);
}
// `body` with the indices `first` and `second` exchanged at once: exchange(body, k, l) puts l where k was and k where
// l was. Where a family or a comprehension of `body` is itself named as one of them, the exchange has no value and
// the case does not apply.
[[nodiscard]] inline Matrix exchange(Matrix body, Index first, Index second,
                                     source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::exchange,
                              {detail::Access::id(body), detail::Access::id(first), detail::Access::id(second)},
                              source);
}
// substitute(...) on a matrix: `part`, an index or a matrix, replaced by `value`. Where a family or a comprehension of
// `body` is itself named as the index `part` or the index `value`, the substitution has no value and the case does
// not apply.
[[nodiscard]] inline Matrix substitute(Matrix body, Index part, Index value,
                                       source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::substitute,
                              {detail::Access::id(body), detail::Access::id(part), detail::Access::id(value)}, source);
}
[[nodiscard]] inline Matrix substitute(Matrix body, Matrix part, Matrix value,
                                       source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::substitute,
                              {detail::Access::id(body), detail::Access::id(part), detail::Access::id(value)}, source);
}
// The requirement that a value reads `index` and no other index (the row and the column included).
[[nodiscard]] inline Condition reads_only(Index index, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::readsOnly, {detail::Access::id(index)}, source);
}
// The condition that `value` has a part matching `pattern` (it searches every part). `Formula{}` and `Condition{}` in
// the pattern stand for anything; placeholders in it stand for the values they took.
[[nodiscard]] inline Condition contains(Formula value, Formula pattern,
                                        source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::containsPart,
                                 {detail::Access::id(value), detail::Access::id(pattern)}, source);
}
// The requirement that a matrix has a part matching `pattern` (it searches every part); the pattern's placeholders
// take that part's values.
[[nodiscard]] inline Condition contains(Matrix pattern, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::containsPart, {detail::Access::id(pattern)}, source);
}
namespace detail {
inline NodeId term_slot(Operation operation, Sort sort, std::initializer_list<Condition> requirements,
                        source_location source) {
  llvm::SmallVector<NodeId> operands;
  operands.reserve(requirements.size());
  for (Condition const requirement : requirements) {
    operands.push_back(Access::id(requirement));
  }
  return DeclarationBuild::append(operation, sort, operands, source);
}
} // namespace detail

// A capture request, such as Matched<Index>{does_not_read(any_index)}.
template <class T> class Matched {
  static_assert(std::same_as<T, Formula> || std::same_as<T, Index> || std::same_as<T, Condition> ||
                    std::same_as<T, Matrix> || std::same_as<T, Range>,
                "use Formula, Index, Condition, Matrix or Range in Matched");

public:
  Matched(std::initializer_list<Condition> requirements = {}, source_location source = source_location::current())
      : slot_(detail::term_slot(detail::Operation::slot, T::sort, requirements, source)) {}

  operator T() const { return detail::Access::value<T>(slot_); }
  operator Formula() const
    requires std::same_as<T, Index>
  {
    return Index(*this);
  }
  // The range of the matched index.
  [[nodiscard]] Range range(source_location source = source_location::current()) const
    requires std::same_as<T, Index>
  {
    return Index(*this).range(source);
  }
  // The axes of the matched index.
  [[nodiscard]] Range axes(source_location source = source_location::current()) const
    requires std::same_as<T, Index>
  {
    return Index(*this).axes(source);
  }
  // The condition that the matched value lies in `bounds`.
  [[nodiscard]] Condition in(Range bounds, source_location source = source_location::current()) const
    requires std::same_as<T, Index> || std::same_as<T, Formula>
  {
    return T(*this).in(bounds, source);
  }

private:
  const detail::NodeId slot_;
};

template <class T> class Each;
template <class T> class Any;

// A list of occurrences, such as row-only factors selected from a product.
template <> class Each<Formula> : public Formula {
public:
  Each(std::initializer_list<Condition> requirements = {}, source_location source = source_location::current())
      : Formula(detail::Access::value<Formula>(
            detail::term_slot(detail::Operation::eachSlot, detail::Sort::formula, requirements, source))) {}

  [[nodiscard]] Index size(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::size, {detail::Access::id(*this)}, source);
  }

private:
  friend struct detail::Access;
  explicit Each(detail::NodeId id) : Formula(detail::Access::value<Formula>(id)) {}
};

// One occurrence, such as the bracket factor in a product.
template <> class Any<Formula> : public Formula {
public:
  Any(std::initializer_list<Condition> requirements = {}, source_location source = source_location::current())
      : Formula(detail::Access::value<Formula>(
            detail::term_slot(detail::Operation::anySlot, detail::Sort::formula, requirements, source))) {}
};

// An ordered run of matrix factors, possibly empty.
template <> class Each<Matrix> {
public:
  Each(std::initializer_list<Condition> requirements = {}, source_location source = source_location::current())
      : slot_(detail::term_slot(detail::Operation::eachSlot, detail::Sort::matrix, requirements, source)) {}
  operator Matrix() const { return detail::Access::value<Matrix>(slot_); }
  [[nodiscard]] Index size(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::size, {slot_}, source);
  }

private:
  friend struct detail::Access;
  explicit Each(detail::NodeId id) : slot_(id) {}
  const detail::NodeId slot_;
};

// One matrix factor, for example the identity between two runs.
template <> class Any<Matrix> {
public:
  Any(std::initializer_list<Condition> requirements = {}, source_location source = source_location::current())
      : slot_(detail::term_slot(detail::Operation::anySlot, detail::Sort::matrix, requirements, source)) {}
  operator Matrix() const { return detail::Access::value<Matrix>(slot_); }

private:
  const detail::NodeId slot_;
};

[[nodiscard]] inline Condition contains_exactly_one(Formula pattern,
                                                    source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::containsExactlyOne, {detail::Access::id(pattern)}, source);
}
[[nodiscard]] inline Formula substitute(Formula entry, Formula selected, Formula replacement,
                                        source_location source = source_location::current()) {
  return detail::make<Formula>(
      detail::Operation::substitute,
      {detail::Access::id(entry), detail::Access::id(selected), detail::Access::id(replacement)}, source);
}
// Read or write the whole matrix, including its written coefficient.
[[nodiscard]] inline Matrix as_written(Matrix matrix, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::asWritten, {detail::Access::id(matrix)}, source);
}
// Replace two coordinates at once, without substituting into either replacement.
[[nodiscard]] inline Formula substitute(Formula entry, Coordinate first, Formula firstReplacement, Coordinate second,
                                        Formula secondReplacement,
                                        source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::substitute,
                               {detail::Access::id(entry), detail::Access::id(first.value(source)),
                                detail::Access::id(firstReplacement), detail::Access::id(second.value(source)),
                                detail::Access::id(secondReplacement)},
                               source);
}
[[nodiscard]] inline Formula as_written(Formula entry, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::asWritten, {detail::Access::id(entry)}, source);
}
[[nodiscard]] inline Each<Formula> factors_of(Formula entry, source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::factors, {detail::Access::id(entry)}, source);
}
struct SolveComparisons {};
inline constexpr SolveComparisons with_solved_comparisons;

[[nodiscard]] inline Each<Formula> factors_of(Formula entry, SolveComparisons,
                                              source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::factors, {detail::Access::id(entry)}, source,
                                     detail::Literal::from(true));
}

// The factors of the diagonal entry, excluding the diagonal pins.
[[nodiscard]] inline Each<Formula> diagonal_weight_factors(Formula entry,
                                                           source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::diagonalWeightFactors, {detail::Access::id(entry)}, source);
}
// Select the terms that meet the condition, preserving the list's order.
[[nodiscard]] inline Each<Formula> those_where(const Each<Formula> &terms, Condition condition,
                                               source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::thoseWhere,
                                     {detail::Access::id(terms), detail::Access::id(condition)}, source);
}
[[nodiscard]] inline Formula first_of(const Each<Formula> &terms, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::firstOf, {detail::Access::id(terms)}, source);
}
[[nodiscard]] inline Each<Formula> without_factors(const Each<Formula> &terms, const Each<Formula> &removed,
                                                   source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::withoutFactors,
                                     {detail::Access::id(terms), detail::Access::id(removed)}, source);
}
[[nodiscard]] inline Each<Formula> substitute(const Each<Formula> &terms, Formula selected, Formula replacement,
                                              source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(
      detail::Operation::substitute,
      {detail::Access::id(terms), detail::Access::id(selected), detail::Access::id(replacement)}, source);
}
[[nodiscard]] inline Formula base_of_power(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::powerBase, {detail::Access::id(value)}, source);
}
[[nodiscard]] inline Index integer_exponent_of_power(Formula value,
                                                     source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::integerExponent, {detail::Access::id(value)}, source);
}
[[nodiscard]] inline Each<Formula> summands_of(Formula entry, source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::summands, {detail::Access::id(entry)}, source);
}

// The connected groups of axes in a sum, for example {row}, {column} for row + column.
class [[nodiscard]] FormulaGroups final : public detail::Value<detail::Sort::groups> {
public:
  static constexpr detail::Sort sort = detail::Sort::groups;

private:
  friend struct detail::Access;
  using Value::Value;
};

[[nodiscard]] inline FormulaGroups groups_of_axes_sharing_a_term(const Each<Formula> &terms,
                                                                 source_location source = source_location::current()) {
  return detail::make<FormulaGroups>(detail::Operation::axisGroups, {detail::Access::id(terms)}, source);
}
[[nodiscard]] inline Each<Formula> summands_of(Formula entry, FormulaGroups groups,
                                               source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::summands,
                                     {detail::Access::id(entry), detail::Access::id(groups)}, source);
}
// The terms grouped so that no two groups share an index variable, each group their sum: for row + column + row * k,
// the groups row + row * k and column.
[[nodiscard]] inline Each<Formula> grouped_by_shared_index(const Each<Formula> &terms,
                                                           source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::groupedBySharedIndex, {detail::Access::id(terms)}, source);
}
// The terms of the product of the sums in `sums`, one for every choice of one summand from each sum, in the order the
// sums were matched: multiplied_out of [a + b, c + d] is the list a·c, a·d, b·c, b·d (a term that is no sum is a sum of
// one term).
[[nodiscard]] inline Each<Formula> multiplied_out(const Each<Formula> &sums,
                                                  source_location source = source_location::current()) {
  return detail::make<Each<Formula>>(detail::Operation::multipliedOut, {detail::Access::id(sums)}, source);
}
// each_term(p), in lhs() and rhs() directly inside entry_comprehension: the entry is read as a sum of terms (an entry
// that is no sum is one term); every term that matches p, with when() holding for it, is rewritten in the same
// application, every other term stays as it is, and the rule applies when at least one term matches.
[[nodiscard]] inline Formula each_term(Formula term, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::eachTerm, {detail::Access::id(term)}, source);
}
// first_in_fixed_order(factor), in lhs() as a factor of the entry, around a sum_over(x, body) or an Any<Formula>: where
// several factors of the entry match it, the rule applies only to the one that comes first in one fixed order of
// values (the same whatever the order the factors are written in), so two matches of the rule cannot give two results.
[[nodiscard]] inline Formula first_in_fixed_order(Formula factor, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::firstInFixedOrder, {detail::Access::id(factor)}, source);
}

namespace detail {
template <class T>
concept Summable = std::convertible_to<T, Formula> || std::convertible_to<T, Matrix>;
template <class T> using SumResult = std::conditional_t<std::convertible_to<T, Matrix>, Matrix, Formula>;
} // namespace detail

template <detail::Summable T>
[[nodiscard]] auto sum_over(Index index, T &&body, source_location source = source_location::current()) {
  return detail::make<detail::SumResult<T>>(
      detail::Operation::sum,
      {detail::Access::id(index), detail::Access::id(detail::SumResult<T>(std::forward<T>(body)))}, source);
}
template <detail::Summable T>
[[nodiscard]] auto sum_over(const Each<Formula> &terms, T &&body, source_location source = source_location::current()) {
  return detail::make<detail::SumResult<T>>(
      detail::Operation::sum,
      {detail::Access::id(terms), detail::Access::id(detail::SumResult<T>(std::forward<T>(body)))}, source);
}
template <class T>
  requires(std::convertible_to<T, Matrix>)
[[nodiscard]] Matrix sum_over(const Each<Matrix> &terms, T &&body,
                              source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::sum,
                              {detail::Access::id(Matrix(terms)), detail::Access::id(Matrix(std::forward<T>(body)))},
                              source);
}
template <detail::Summable T>
[[nodiscard]] auto product_over(Index index, T &&body, source_location source = source_location::current()) {
  return detail::make<detail::SumResult<T>>(
      detail::Operation::product,
      {detail::Access::id(index), detail::Access::id(detail::SumResult<T>(std::forward<T>(body)))}, source);
}
template <detail::Summable T>
[[nodiscard]] auto product_over(const Each<Formula> &terms, T &&body,
                                source_location source = source_location::current()) {
  return detail::make<detail::SumResult<T>>(
      detail::Operation::product,
      {detail::Access::id(terms), detail::Access::id(detail::SumResult<T>(std::forward<T>(body)))}, source);
}

// Every group of at least two terms of a sum of matrices that match `pattern`, where the terms of one group give each
// Matched placeholder of the pattern one value (and an Each one value per term); no term is in two groups, larger
// groups are taken first, and when() is asked of each group (a group where it is not proved is not taken). The rule
// applies once, to every group it takes. In a right side, one term for each group taken, written with its values. For
// example each_group(sum_over(scaled, factor * scaled)).
[[nodiscard]] inline Matrix each_group(Matrix pattern, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::eachGroup, {detail::Access::id(pattern)}, source);
}

} // namespace marble::declaration
