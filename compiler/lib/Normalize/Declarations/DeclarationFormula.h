#pragma once

#include "Normalize/Declarations/DeclarationTerms.h"

#include <vector>

namespace marble::declaration {

using std::source_location;

class Index;
class Range;
class Qubits;
class Formula;
template <class T> class Matched;

namespace detail {
template <class T> struct Associated {};
template <class T>
concept FormulaOperand = std::derived_from<T, Formula> || std::same_as<T, Matched<Formula>>;
template <class T>
concept IndexOperand = Integer<T> || std::convertible_to<T, Index>;

#if defined(__clang__)
#define MARBLE_DECLARATION_UNAVAILABLE(message) __attribute__((unavailable(message)))
#define MARBLE_DECLARATION_DELETED
#else
#define MARBLE_DECLARATION_UNAVAILABLE(message)
#define MARBLE_DECLARATION_DELETED = delete
#endif
} // namespace detail

// A symbolic question, such as `row == column`. In a pattern, `Condition{}` stands for any condition, as `Formula{}`
// stands for any formula.
class [[nodiscard]] Condition final : public detail::Value<detail::Sort::condition> {
public:
  static constexpr detail::Sort sort = detail::Sort::condition;
  Condition(source_location source = source_location::current())
      : Value(detail::Access::id(detail::make<Condition>(detail::Operation::wildcard, {}, source))) {}
  template <std::same_as<bool> Boolean>
  Condition(Boolean answer, source_location source = source_location::current())
      : Value(detail::Access::id(
            detail::make<Condition>(detail::Operation::truth, {}, source, detail::Literal::from(answer)))) {}

  MARBLE_DECLARATION_UNAVAILABLE("a condition is proved by the framework, not tested: return it")
  operator bool() const MARBLE_DECLARATION_DELETED;

  friend Condition operator&&(Condition left, Condition right) {
    return detail::make<Condition>(detail::Operation::conjunction,
                                   {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend Condition operator||(Condition left, Condition right) {
    return detail::make<Condition>(detail::Operation::disjunction,
                                   {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  // Mixed overloads select the symbolic operation for native Boolean literals.
  template <std::same_as<bool> Boolean> friend Condition operator&&(Condition left, Boolean right) {
    return left && Condition(right);
  }
  template <std::same_as<bool> Boolean> friend Condition operator&&(Boolean left, Condition right) {
    return Condition(left) && right;
  }
  template <std::same_as<bool> Boolean> friend Condition operator||(Condition left, Boolean right) {
    return left || Condition(right);
  }
  template <std::same_as<bool> Boolean> friend Condition operator||(Boolean left, Condition right) {
    return Condition(left) || right;
  }

  template <detail::IndexOperand T>
  MARBLE_DECLARATION_UNAVAILABLE("add parentheses: row == (column ^ k), (row & mask) != mask")
  friend Index operator^(Condition, T) MARBLE_DECLARATION_DELETED;
  template <detail::IndexOperand T>
  MARBLE_DECLARATION_UNAVAILABLE("add parentheses: row == (column ^ k), (row & mask) != mask")
  friend Index operator&(T, Condition) MARBLE_DECLARATION_DELETED;

  template <detail::IndexOperand T>
  MARBLE_DECLARATION_UNAVAILABLE("add parentheses: row == (column ^ k), (row & mask) != mask")
  friend Index operator^(T, Condition) MARBLE_DECLARATION_DELETED;
  template <detail::IndexOperand T>
  MARBLE_DECLARATION_UNAVAILABLE("add parentheses: row == (column ^ k), (row & mask) != mask")
  friend Index operator&(Condition, T) MARBLE_DECLARATION_DELETED;

  friend Condition operator!(Condition test) {
    return detail::make<Condition>(detail::Operation::negation, {detail::Access::id(test)}, {});
  }

private:
  friend struct detail::Access;
  using Value::Value;
};

// A scalar expression, such as `Formula(1) / 2`. Default construction is the existing pattern wildcard.
class [[nodiscard]] Formula : public detail::Value<detail::Sort::formula> {
public:
  static constexpr detail::Sort sort = detail::Sort::formula;
  Formula(source_location source = source_location::current())
      : Value(detail::Access::id(detail::make<Formula>(detail::Operation::wildcard, {}, source))) {}
  template <detail::Integer Integer>
  Formula(Integer value, source_location source = source_location::current())
      : Value(detail::Access::id(
            detail::make<Formula>(detail::Operation::integer, {}, source, detail::Literal::from(value)))) {}
  Formula(Index index);
  // The condition that this value lies in `bounds`.
  [[nodiscard]] Condition in(Range bounds, source_location source = source_location::current()) const;
  template <std::floating_point Floating>
  MARBLE_DECLARATION_UNAVAILABLE("write the value as a Formula or an Index")
  Formula(Floating) MARBLE_DECLARATION_DELETED;

  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator+(Left left, Right right) {
    return binary(detail::Operation::add, left, right);
  }
  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator-(Left left, Right right) {
    return binary(detail::Operation::subtract, left, right);
  }
  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator*(Left left, Right right) {
    return binary(detail::Operation::multiply, left, right);
  }
  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator/(Left left, Right right) {
    return binary(detail::Operation::divide, left, right);
  }
  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator>>(Left left, Right right) {
    return binary(detail::Operation::shiftRight, left, right);
  }
  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator^(Left left, Right right) {
    return binary(detail::Operation::bitXor, left, right);
  }
  template <class Left, class Right>
    requires(detail::FormulaOperand<Left> || detail::FormulaOperand<Right>) && std::convertible_to<Left, Formula> &&
            std::convertible_to<Right, Formula>
  friend Formula operator&(Left left, Right right) {
    return binary(detail::Operation::bitAnd, left, right);
  }
  friend Formula operator-(Formula value) { return Formula(-1) * value; }
  friend Condition operator==(Formula left, Formula right) {
    return detail::make<Condition>(detail::Operation::equal, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend Condition operator!=(Formula left, Formula right) {
    return detail::make<Condition>(detail::Operation::unequal, {detail::Access::id(left), detail::Access::id(right)},
                                   {});
  }
  friend Condition operator<(Formula left, Formula right) {
    return detail::make<Condition>(detail::Operation::less, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend Condition operator<=(Formula left, Formula right) {
    return detail::make<Condition>(detail::Operation::atMost, {detail::Access::id(left), detail::Access::id(right)},
                                   {});
  }
  friend Condition operator>(Formula left, Formula right) {
    return detail::make<Condition>(detail::Operation::greater, {detail::Access::id(left), detail::Access::id(right)},
                                   {});
  }
  friend Condition operator>=(Formula left, Formula right) {
    return detail::make<Condition>(detail::Operation::atLeast, {detail::Access::id(left), detail::Access::id(right)},
                                   {});
  }

private:
  static Formula binary(detail::Operation operation, Formula left, Formula right) {
    return detail::make<Formula>(operation, {detail::Access::id(left), detail::Access::id(right)}, {});
  }

  friend struct detail::Access;
  using Value::Value;
};

// An integral expression, such as `bit + 1`. Integer-valued match slots must prove this sort.
class [[nodiscard]] Index : public detail::Value<detail::Sort::index>, public detail::Associated<Formula> {
public:
  static constexpr detail::Sort sort = detail::Sort::index;
  template <detail::Integer Integer>
  Index(Integer value, source_location source = source_location::current())
      : Value(detail::Access::id(
            detail::make<Index>(detail::Operation::integer, {}, source, detail::Literal::from(value)))) {}

  explicit Index(Range bounds, source_location source = source_location::current());

  [[nodiscard]] Range range(source_location source = source_location::current()) const;
  [[nodiscard]] Condition in(Range bounds, source_location source = source_location::current()) const;
  // The axes of the index: one for a plain index, one for each part of a tuple index.
  [[nodiscard]] Range axes(source_location source = source_location::current()) const;

  friend Index operator+(Index left, Index right) { return binary(detail::Operation::add, left, right); }
  friend Index operator-(Index left, Index right) { return binary(detail::Operation::subtract, left, right); }
  friend Index operator*(Index left, Index right) { return binary(detail::Operation::multiply, left, right); }
  friend Index operator/(Index left, Index right) { return binary(detail::Operation::divide, left, right); }
  friend Index operator>>(Index left, Index right) { return binary(detail::Operation::shiftRight, left, right); }
  friend Index operator^(Index left, Index right) { return binary(detail::Operation::bitXor, left, right); }
  friend Index operator&(Index left, Index right) { return binary(detail::Operation::bitAnd, left, right); }
  friend Index operator-(Index value) { return Index(0) - value; }

  friend Condition operator==(Index left, Index right) { return Formula(left) == Formula(right); }
  friend Condition operator!=(Index left, Index right) { return Formula(left) != Formula(right); }
  friend Condition operator<(Index left, Index right) { return Formula(left) < Formula(right); }
  friend Condition operator<=(Index left, Index right) { return Formula(left) <= Formula(right); }
  friend Condition operator>(Index left, Index right) { return Formula(left) > Formula(right); }
  friend Condition operator>=(Index left, Index right) { return Formula(left) >= Formula(right); }

private:
  static Index binary(detail::Operation operation, Index left, Index right) {
    return detail::make<Index>(operation, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend struct detail::Access;
  using Value::Value;
};

inline Formula::Formula(Index index) : Value(detail::Access::id(index)) {}

// A half-open interval, such as `Range(2, 7)`, or the full domain of an index.
class [[nodiscard]] Range final : public detail::Value<detail::Sort::range> {
public:
  static constexpr detail::Sort sort = detail::Sort::range;
  explicit Range(Index end, source_location source = source_location::current())
      : Range(Index(0, source), end, source) {}
  Range(Index start, Index end, source_location source = source_location::current())
      : Value(detail::Access::id(detail::make<Range>(detail::Operation::interval,
                                                     {detail::Access::id(start), detail::Access::id(end)}, source))) {}

  template <detail::FormulaOperand Endpoint>
  MARBLE_DECLARATION_UNAVAILABLE("a Range is built from an Index: declare the matched value Matched<Index>")
  explicit Range(Endpoint) MARBLE_DECLARATION_DELETED;
  template <class Start, class End>
    requires(detail::FormulaOperand<Start> || detail::FormulaOperand<End>)
  MARBLE_DECLARATION_UNAVAILABLE("a Range is built from an Index: declare the matched value Matched<Index>")
  Range(Start, End) MARBLE_DECLARATION_DELETED;

  [[nodiscard]] Index size(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::size, {detail::Access::id(*this)}, source);
  }

  friend Condition operator==(Range left, Range right) {
    return detail::make<Condition>(detail::Operation::equal, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend Condition operator!=(Range left, Range right) { return !(left == right); }

private:
  friend struct detail::Access;
  using Value::Value;
};

inline Index::Index(Range bounds, source_location source)
    : Value(detail::Access::id(
          detail::make<Index>(detail::Operation::indexOfRange, {detail::Access::id(bounds)}, source))) {}

inline Range Index::range(source_location source) const {
  return detail::make<Range>(detail::Operation::ofIndex, {detail::Access::id(*this)}, source);
}
inline Range Index::axes(source_location source) const {
  return Range(detail::make<Index>(detail::Operation::axes, {detail::Access::id(*this)}, source), source);
}
inline Condition Index::in(Range bounds, source_location source) const {
  return detail::make<Condition>(detail::Operation::in, {detail::Access::id(*this), detail::Access::id(bounds)},
                                 source);
}
inline Condition Formula::in(Range bounds, source_location source) const {
  return detail::make<Condition>(detail::Operation::in, {detail::Access::id(*this), detail::Access::id(bounds)},
                                 source);
}

// A comprehension coordinate, such as `row`, with a subject supplied by the match.
template <class CoordinateIndex> class CoordinateOf {
public:
  explicit constexpr CoordinateOf(detail::Operation side) : side_(side) {}
  [[nodiscard]] Index value(source_location source = source_location::current()) const {
    return detail::make<Index>(side_, {}, source);
  }
  operator Index() const { return value(); }
  operator Formula() const { return value(); }
  [[nodiscard]] Range range(source_location source = source_location::current()) const {
    return value(source).range(source);
  }
  [[nodiscard]] Condition in(Range bounds, source_location source = source_location::current()) const {
    return value(source).in(bounds, source);
  }
  [[nodiscard]] Qubits qubits(source_location source = source_location::current()) const;
  [[nodiscard]] Range axes(source_location source = source_location::current()) const {
    return Range(detail::make<Index>(detail::Operation::axes, {detail::Access::id(value(source))}, source), source);
  }

private:
  detail::Operation side_;
};

using Coordinate = CoordinateOf<Index>;
inline constexpr Coordinate row(detail::Operation::row);
inline constexpr Coordinate column(detail::Operation::column);

[[nodiscard]] inline Condition is_power_of_two(Index value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::powerOfTwo, {detail::Access::id(value)}, source);
}
[[nodiscard]] inline Formula bracket(Condition test, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::bracket, {detail::Access::id(test)}, source);
}
[[nodiscard]] inline Formula bracket(Formula test, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::bracket, {detail::Access::id(test)}, source);
}
[[nodiscard]] inline Index parity(Formula value, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::parity, {detail::Access::id(value)}, source);
}
[[nodiscard]] inline Formula phase(Formula exponent, Formula modulus,
                                   source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::phase, {detail::Access::id(exponent), detail::Access::id(modulus)},
                               source);
}
// The argument of a value, an angle in radians: arg(-2) = pi.
[[nodiscard]] inline Formula arg(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::argument, {detail::Access::id(value)}, source);
}
// The angle in [0, pi] whose cosine is the value.
[[nodiscard]] inline Formula acos(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::arccosine, {detail::Access::id(value)}, source);
}
// The number π, `pi` in a program.
[[nodiscard]] inline Formula pi(source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::piConstant, {}, source);
}
// The imaginary unit, `im` in a program: im() * im() is -1.
[[nodiscard]] inline Formula im(source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::imaginaryUnit, {}, source);
}
// The angle 2 pi times the fractional part of numerator / denominator, read by residues (no large power is built).
[[nodiscard]] inline Formula fraction_of_turn(Formula numerator, Formula denominator,
                                              source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::fractionOfTurn,
                               {detail::Access::id(numerator), detail::Access::id(denominator)}, source);
}
[[nodiscard]] inline Formula power(Formula base, Formula exponent,
                                   source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::power, {detail::Access::id(base), detail::Access::id(exponent)},
                               source);
}
[[nodiscard]] inline Formula exp(Formula exponent, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::exponential, {detail::Access::id(exponent)}, source);
}
[[nodiscard]] inline Formula abs(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::magnitude, {detail::Access::id(value)}, source);
}
template <detail::IndexOperand Left, detail::IndexOperand Right>
[[nodiscard]] Index mod(Left value, Right modulus, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::modulo,
                             {detail::Access::id(Index(value)), detail::Access::id(Index(modulus))}, source);
}
[[nodiscard]] inline Formula mod(Formula value, Formula modulus, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::modulo, {detail::Access::id(value), detail::Access::id(modulus)},
                               source);
}
[[nodiscard]] inline Formula sign(Formula value, source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::sign, {detail::Access::id(value)}, source);
}
// The first value where the condition holds, else the second: decided where the condition is decided (a weight that
// no reading can make complex is real), so that the other value is never read.
[[nodiscard]] inline Formula if_then_else(Condition test, Formula then, Formula otherwise,
                                          source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::selectFormula,
                               {detail::Access::id(test), detail::Access::id(then), detail::Access::id(otherwise)},
                               source);
}
// The condition that the value is real by its form at every value of the indices it reads (no part of it may be
// complex); where it does not hold the value may still be real.
[[nodiscard]] inline Condition is_real(Formula value, source_location source = source_location::current()) {
  return detail::make<Condition>(detail::Operation::isReal, {detail::Access::id(value)}, source);
}
// The formula at the values of the indices: each index of `indices` replaced by the same place of `values`.
[[nodiscard]] inline Formula substituting(Formula value, const std::vector<Index> &indices,
                                          const std::vector<Index> &values,
                                          source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(value)};
  for (const Index index : indices)
    operands.push_back(detail::Access::id(index));
  for (const Index replacement : values)
    operands.push_back(detail::Access::id(replacement));
  return detail::Access::value<Formula>(
      detail::DeclarationBuild::append(detail::Operation::substituteValues, detail::Sort::formula, operands, source));
}
#undef MARBLE_DECLARATION_UNAVAILABLE
#undef MARBLE_DECLARATION_DELETED

} // namespace marble::declaration
