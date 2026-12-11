// Reading formulas (FormulaReader.h): primaries, names, variables, literals and the conditions in brackets.

#include "FormulaReader.h"

#include <charconv>
#include <limits>

namespace marble::math::detail {

Reader::Step<ExprId> Reader::read_primary() {
  const Token token = peek();
  if (token.kind == TokenKind::number) {
    ++pos_;
    co_return number(token);
  }
  if (token.kind == TokenKind::var) {
    ++pos_;
    co_return variable(token);
  }
  if (token.kind == TokenKind::symbol) {
    ++pos_;
    co_return (co_await visit(&Reader::symbol, this, token));
  }
  if (at("(")) {
    ++pos_;
    MARBLE_CO_TRY(items, (co_await nested([this] { return list(")"); })));
    co_return items.size() == 1 ? std::expected<ExprId, Error>(items[0]) : make(FormulaOp::tuple, items, token.offset);
  }
  if (at("[")) {
    ++pos_;
    std::expected<ExprId, Error> inside = co_await nested([this]() { return bracketed(); });
    co_return inside;
  }
  if (token.kind == TokenKind::name) {
    ++pos_;
    co_return (co_await visit(&Reader::named, this, token));
  }
  co_return error("expected a formula, found {}", describe());
}

// The condition inside [ ], and its closing bracket.
Reader::Step<ExprId> Reader::bracketed() {
  MARBLE_CO_TRY(inside, (co_await visit(&Reader::cond, this)));
  MARBLE_CO_RETURN_IF_ERROR(expect("]"));
  co_return inside;
}

// A word: a call or a constant (its row's spelling, as im and pi), or a parameter.
Reader::Step<ExprId> Reader::named(const Token &token) {
  const auto spelled = [&](OpSyntax syntax) {
    return std::ranges::find_if(operations(),
                                [&](const OpInfo &row) { return row.syntax == syntax && row.spelling == token.text; });
  };
  if (std::ranges::any_of(operations(),
                          [&](const OpInfo &row) { return row.level == kBinder && row.spelling == token.text; })) {
    co_return error_at(token.offset, "'{}' is never an operand: write ({} ...)", token.text, token.text);
  }
  if (at("(")) {
    const auto call = spelled(OpSyntax::call);
    if (call == operations().end()) {
      co_return error_at(token.offset, "unknown operation '{}'", token.text);
    }
    ++pos_;
    MARBLE_CO_TRY(args, (co_await nested([this] { return list(")"); })));
    co_return make(call->op, args, token.offset);
  }
  if (at("[")) {
    co_return error_at(token.offset, "a lookup names its table as @{}", token.text);
  }
  if (const auto word = spelled(OpSyntax::leaf); word != operations().end()) {
    co_return make(word->op, {}, token.offset);
  }
  co_return make(Formula{.op = FormulaOp::param, .name = std::string(token.text)}, token.offset);
}

// @a, a const; @t[...], an index table's entry; @u{...}, a scalar table's.
Reader::Step<ExprId> Reader::symbol(const Token &token) {
  const bool index = at("[");
  if (!index && !at("{")) {
    co_return make(Formula{.op = FormulaOp::constant, .name = std::string(token.text)}, token.offset);
  }
  ++pos_;
  MARBLE_CO_TRY(args, (co_await nested([this, index] { return list(index ? "]" : "}"); })));
  co_return make(Formula{.op = index ? FormulaOp::lookup : FormulaOp::scalar_lookup,
                         .args = args,
                         .name = std::string(token.text)},
                 token.offset);
}

// A bound variable is named by the nearest binder of its name; its index counts the binders out to it. $^k names the
// k-th binder out from the text, as the printer writes a variable bound outside the formula it prints.
std::expected<ExprId, Error> Reader::variable(const Token &token) {
  if (token.text.front() == '^') {
    std::uint32_t k = 0;
    const auto [end, error] = std::from_chars(token.text.data() + 1, token.text.data() + token.text.size(), k);
    if (error != std::errc() || k == 0 || k > UINT32_MAX - bound_.size()) {
      return error_at(token.offset, "${} names no binder: k is from 1 to {}", token.text, UINT32_MAX - bound_.size());
    }
    return make(
        Formula{.op = FormulaOp::variable, .bound = k + static_cast<std::uint32_t>(bound_.size()), .path = token.path},
        token.offset);
  }
  for (std::size_t i = bound_.size(); i-- > 0;) {
    if (bound_[i].name != token.text) {
      continue;
    }
    if (!path_names_component(token.path, bound_[i].axes)) {
      return error_at(token.offset, "${} does not name a component of a variable over {} axes", token.text,
                      bound_[i].axes);
    }
    const auto index = static_cast<std::uint32_t>(bound_.size() - i);
    return make(Formula{.op = FormulaOp::variable, .bound = index, .path = token.path}, token.offset);
  }
  if (is_digit(token.text.front())) {
    return error_at(token.offset, "${} is outside any binder", token.text);
  }
  return make(Formula{.op = FormulaOp::variable, .name = std::string(token.text), .path = token.path}, token.offset);
}

// An integer, or a decimal (a rational literal): digits, a fraction and an exponent.
std::expected<ExprId, Error> Reader::number(const Token &token) {
  const std::string_view text = token.text;
  const std::size_t e = text.find_first_of("eE");
  const std::string_view mantissa = text.substr(0, e);
  const std::size_t point = mantissa.find('.');
  if (point == std::string_view::npos && e == std::string_view::npos) {
    MARBLE_TRY(value, Integer::from_decimal(text, budget_));
    return make(Formula{.op = FormulaOp::integer, .number = Rational(value)}, token.offset);
  }
  std::string digits(mantissa.substr(0, point));
  const std::size_t places = point == std::string_view::npos ? 0 : mantissa.size() - point - 1;
  if (places != 0) {
    digits += mantissa.substr(point + 1);
  }
  const std::size_t significant = digits.find_first_not_of('0');
  if (significant == std::string::npos) {
    return make(Formula{.op = FormulaOp::rational, .number = Rational(0)}, token.offset);
  }
  const std::size_t last = digits.find_last_not_of('0');
  const auto zeros = digits.size() - last - 1;
  const std::int64_t fractional = static_cast<std::int64_t>(places) - static_cast<std::int64_t>(zeros);

  std::int64_t written = 0;
  if (e != std::string_view::npos) {
    const std::string_view tail = text.substr(e + 1);
    const auto [end, failed] =
        std::from_chars(tail.data() + (tail.front() == '+' ? 1 : 0), tail.data() + tail.size(), written);
    if (failed == std::errc::result_out_of_range) {
      return over_resource("math.value-bits", knobName(Knob::number_bits),
                           SaturatingCount(std::numeric_limits<std::uint64_t>::max()), budget_.number_bits,
                           "the exponent of a decimal literal is past the bits budget");
    }
    if (failed != std::errc() || end != tail.data() + tail.size()) {
      return error_at(token.offset, "the exponent of a decimal literal must be an integer");
    }
  }
  // A nonzero mantissa cannot cancel more powers of ten than the digits just removed. The remaining scale must
  // fit number_bits; the input's text length bounds the adjustment before subtracting the two exponents.
  const auto most = static_cast<std::int64_t>(std::min(budget_.number_bits, knob(Knob::number_bits).maximum));
  if (written > most + fractional || written < fractional - most) {
    return over_resource("math.value-bits", knobName(Knob::number_bits), std::nullopt, budget_.number_bits,
                         "the exponent of a decimal literal is past the bits budget", token.offset);
  }
  const std::int64_t exponent = written - fractional;
  const std::string_view writtenDigits = std::string_view(digits).substr(significant, last - significant + 1);
  const auto readDecimal = [&](Rational value) -> std::expected<ExprId, Error> {
    const auto bits = std::max(value.numerator_bits(), value.denominator_bits());
    if (bits > budget_.number_bits) {
      return over_resource("math.value-bits", knobName(Knob::number_bits), bits, budget_.number_bits,
                           "the exact decimal is past the bits budget", token.offset);
    }
    return make(Formula{.op = FormulaOp::rational, .number = std::move(value)}, token.offset);
  };
  if (exponent >= 0) {
    const auto zerosToAppend = static_cast<std::uint64_t>(exponent);
    MARBLE_RETURN_IF_ERROR(Integer::decimal_within_budget(writtenDigits.size() + zerosToAppend, budget_));
    MARBLE_TRY(mantissaValue, Integer::from_decimal(writtenDigits, budget_));
    MARBLE_TRY(scale, pow(Integer(10), zerosToAppend, budget_));
    return readDecimal(Rational(mantissaValue * scale));
  }
  // The coefficient is written in the input. It can have more bits than the reduced rational it denotes
  // (for example the finite decimal of 1/2^k), so cancel factors before applying the budget to the value.
  const Budget coefficientBudget{.number_bits = 4 * std::uint64_t{writtenDigits.size()}};
  MARBLE_TRY(coefficient, Integer::from_decimal(writtenDigits, coefficientBudget));
  const auto placesLeft = static_cast<std::uint64_t>(-exponent);
  const Valuation twos = remove_prime(coefficient, Integer(2));
  const Valuation fives = remove_prime(twos.rest, Integer(5));
  const auto powered = [&](const Integer &prime, std::uint64_t available, bool forNumerator) {
    const auto count =
        forNumerator ? available - std::min(available, placesLeft) : placesLeft - std::min(available, placesLeft);
    return pow(prime, count, budget_);
  };
  MARBLE_TRY(topTwo, powered(Integer(2), twos.exponent, true));
  MARBLE_TRY(topFive, powered(Integer(5), fives.exponent, true));
  MARBLE_TRY(bottomTwo, powered(Integer(2), twos.exponent, false));
  MARBLE_TRY(bottomFive, powered(Integer(5), fives.exponent, false));
  Rational value;
  MARBLE_ASSIGN_OR_RETURN(value, Rational::fraction(fives.rest * topTwo * topFive, bottomTwo * bottomFive));
  return readDecimal(std::move(value));
}

Reader::Step<ExprId> Reader::cond() {
  co_return (co_await visit(&Reader::connected, this, FormulaOp::logical_or, &Reader::conjunction));
}

Reader::Step<ExprId> Reader::conjunction() {
  co_return (co_await visit(&Reader::connected, this, FormulaOp::logical_and, &Reader::negation));
}

// Operands read by `operand`, joined left to right by the word of `op`.
Reader::Step<ExprId> Reader::connected(FormulaOp op, Step<ExprId> (Reader::*operand)()) {
  MARBLE_CO_TRY(first, (co_await visit(operand, this)));
  ExprId out = first;
  while (at_op(op)) {
    const std::uint32_t offset = peek().offset;
    ++pos_;
    MARBLE_CO_TRY(rhs, (co_await visit(operand, this)));
    MARBLE_CO_ASSIGN_OR_RETURN(out, make(op, {out, rhs}, offset));
  }
  co_return out;
}

Reader::Step<ExprId> Reader::negation() {
  if (at_op(FormulaOp::logical_not)) {
    const std::uint32_t offset = peek().offset;
    ++pos_;
    MARBLE_CO_TRY(operand, (co_await nested([this] { return negation(); })));
    co_return make(FormulaOp::logical_not, {operand}, offset);
  }
  if (at("(")) { // a parenthesized condition, or a comparison whose left operand starts with '('
    const std::size_t start = pos_;
    const std::uint64_t made = made_;
    ++pos_;
    std::expected<ExprId, Error> inside = co_await nested([this] { return cond(); });
    if (inside.has_value() && at(")") && !comparison_at(1)) {
      ++pos_;
      co_return inside;
    }
    pos_ = start; // undo the attempt and uncount its nodes, so the reread does not count them twice
    made_ = made;
  }
  const std::uint32_t offset = peek().offset;
  MARBLE_CO_TRY(lhs, (co_await visit(&Reader::infix, this)));
  const std::optional<FormulaOp> op = comparison_at(0);
  if (!op.has_value()) {
    co_return error("expected a comparison, found {}", describe());
  }
  ++pos_;
  MARBLE_CO_TRY(rhs, (co_await visit(&Reader::infix, this)));
  co_return make(*op, {lhs, rhs}, offset);
}

std::optional<FormulaOp> Reader::comparison_at(std::size_t ahead) const {
  const Token &token = peek(ahead);
  if (token.kind != TokenKind::punct) {
    return std::nullopt;
  }
  for (const OpInfo &row : operations()) {
    if (row.syntax == OpSyntax::comparison && row.spelling == token.text) {
      return row.op;
    }
  }
  return std::nullopt;
}

} // namespace marble::math::detail
