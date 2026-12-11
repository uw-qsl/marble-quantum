// The formula reader (FormulaReader.h): expressions, binders and shapes; infix operators are in FormulaInfix.cpp.

#include "FormulaReader.h"

#include <charconv>

namespace marble::math {
namespace detail {

std::expected<ExprId, Error> Reader::all() {
  MARBLE_TRY(out, Step<ExprId>::run(visit(&Reader::expr, this)));
  if (peek().kind != TokenKind::end) {
    return error("unexpected {} after a complete formula", describe());
  }
  return out;
}

std::expected<void, Error> Reader::expect(std::string_view punct) {
  if (!at(punct)) {
    return error("expected '{}', found {}", punct, describe());
  }
  ++pos_;
  return {};
}

std::expected<void, Error> Reader::expect_word(std::string_view word) {
  if (!at_word(word)) {
    return error("expected '{}', found {}", word, describe());
  }
  ++pos_;
  return {};
}

std::expected<void, Error> Reader::count(std::uint64_t nodes, std::uint32_t offset) {
  made_ += nodes;
  if (made_ > budget_.value_size) { // the tree as written, each node counted where it is read
    return over_resource("math.nodes", knobName(Knob::value_size), made_, budget_.value_size,
                         std::format("a formula of more than {} nodes (the budget)", budget_.value_size), offset);
  }
  return {};
}

std::expected<ExprId, Error> Reader::make(Formula node, std::uint32_t offset) {
  MARBLE_RETURN_IF_ERROR(count(1, offset));
  std::expected<ExprId, Error> out = formula(formulas_, std::move(node), budget_);
  if (!out.has_value()) {
    Error cause = out.error();
    cause.code = cause.code == ErrorCode::misuse ? ErrorCode::parse : cause.code;
    cause.offset = offset;
    return std::unexpected(std::move(cause));
  }
  return out;
}

std::expected<ExprId, Error> Reader::make(FormulaOp op, std::vector<ExprId> args, std::uint32_t offset) {
  return make(Formula{.op = op, .args = std::move(args)}, offset);
}

std::unexpected<Error> Reader::refuse_deeper_nesting() const {
  return over_resource("math.formula-depth", "formula-depth", levels_ + 1, kMaxFormulaDepth,
                       std::format("the formula nests deeper than {} levels", kMaxFormulaDepth), peek().offset);
}

Reader::Step<ExprId> Reader::expr() {
  if (at_op(FormulaOp::sum) || at_op(FormulaOp::prod)) {
    co_return (co_await visit(&Reader::binder, this));
  }
  if (at_op(FormulaOp::conditional)) { // its condition and branches one level deeper, as every nesting the reader reads
    const std::uint32_t offset = peek().offset;
    ++pos_;
    MARBLE_CO_TRY(condition, (co_await nested([this] { return cond(); })));
    MARBLE_CO_RETURN_IF_ERROR(expect_word(kThenWord));
    MARBLE_CO_TRY(then, (co_await nested([this] { return expr(); })));
    MARBLE_CO_RETURN_IF_ERROR(expect_word(kElseWord));
    MARBLE_CO_TRY(otherwise, (co_await nested([this] { return expr(); })));
    co_return make(FormulaOp::conditional, {condition, then, otherwise}, offset);
  }
  co_return (co_await visit(&Reader::infix, this));
}

Reader::Step<ExprId> Reader::binder() {
  const std::uint32_t offset = peek().offset;
  const FormulaOp op = at_op(FormulaOp::sum) ? FormulaOp::sum : FormulaOp::prod;
  ++pos_;
  if (peek().kind != TokenKind::var || !peek().path.empty() || peek().text.front() == '^') { // $^k names an outer one
    co_return error("expected a variable to bind, as $k, found {}", describe());
  }
  const std::string_view name = peek().text;
  ++pos_;
  MARBLE_CO_RETURN_IF_ERROR(expect(":"));
  MARBLE_CO_TRY(extents, (co_await visit(&Reader::shape, this)));
  MARBLE_CO_RETURN_IF_ERROR(expect("."));
  bound_.push_back(Bound{.name = name, .axes = extents.size()});
  // deep binders refused, never a stack overflow
  std::expected<ExprId, Error> body = co_await nested([this] { return expr(); });
  bound_.pop_back();
  if (!body.has_value()) {
    co_return body;
  }
  co_return make(Formula{.op = op, .args = {*body}, .shape = extents}, offset);
}

// Range size ('*' Range size)*, each size a formula as written: formula() checks that it reads no variable, and a
// question asked of a Context that it is a size on its domain. No postfix: in Range N. 1 the dot ends the shape.
Reader::Step<std::vector<ExprId>> Reader::shape() {
  std::vector<ExprId> out;
  for (;;) {
    MARBLE_CO_RETURN_IF_ERROR(expect_word(kRangeWord));
    if (peek().kind == TokenKind::number || peek().kind == TokenKind::name) {
      MARBLE_CO_TRY(size, (co_await primary()));
      out.push_back(size);
    } else if (at("(")) {
      ++pos_;
      MARBLE_CO_TRY(size, (co_await visit(&Reader::infix, this)));
      MARBLE_CO_RETURN_IF_ERROR(expect(")"));
      out.push_back(size);
    } else {
      co_return error("expected a size, found {}", describe());
    }
    if (!at("*") || peek(1).kind != TokenKind::name || peek(1).text != kRangeWord) {
      co_return out;
    }
    ++pos_;
  }
}

Reader::Step<ExprId> Reader::unary() {
  if (at("-")) {
    const std::uint32_t offset = peek().offset;
    ++pos_;
    MARBLE_CO_TRY(operand, (co_await nested([this] { return unary(); })));
    co_return make(FormulaOp::neg, {operand}, offset);
  }
  MARBLE_CO_TRY(base, (co_await visit(&Reader::postfix, this)));
  if (!at("^")) {
    co_return base;
  }
  const std::uint32_t offset = peek().offset;
  ++pos_;
  // a deep 2 ^ 2 ^ ... ^ 2 is refused past kMaxFormulaDepth, never a stack overflow
  MARBLE_CO_TRY(exponent, (co_await nested([this] { return unary(); })));
  co_return make(FormulaOp::pow, {base, exponent}, offset);
}

Reader::Step<ExprId> Reader::postfix() {
  MARBLE_CO_TRY(first, (co_await primary()));
  ExprId out = first;
  while (at(".") && peek(1).kind == TokenKind::number) {
    const std::uint32_t offset = peek().offset;
    std::uint32_t component = 0;
    const std::string_view digits = peek(1).text;
    const auto [end, code] = std::from_chars(digits.data(), digits.data() + digits.size(), component);
    if (code != std::errc() || end != digits.data() + digits.size()) {
      co_return error_at(peek(1).offset, "a component is numbered by a natural number, not {}", digits);
    }
    pos_ += 2;
    MARBLE_CO_ASSIGN_OR_RETURN(out,
                               make(Formula{.op = FormulaOp::project, .args = {out}, .path = {component}}, offset));
  }
  co_return out;
}

Reader::Step<std::vector<ExprId>> Reader::list(std::string_view close) {
  std::vector<ExprId> out;
  for (;;) {
    MARBLE_CO_TRY(item, (co_await visit(&Reader::expr, this)));
    out.push_back(item);
    if (!at(",")) {
      break;
    }
    ++pos_;
  }
  MARBLE_CO_RETURN_IF_ERROR(expect(close));
  co_return out;
}

} // namespace detail

std::expected<ExprId, Error> parse_formula(Formulas &formulas, std::string_view text, const Budget &budget) {
  std::expected<std::vector<detail::Token>, Error> tokens = detail::tokenize(text, detail::Syntax::formula);
  if (!tokens.has_value()) {
    return std::unexpected(std::move(tokens).error());
  }
  detail::Reader reader(&formulas, &budget, *std::move(tokens));
  return reader.all();
}

} // namespace marble::math
