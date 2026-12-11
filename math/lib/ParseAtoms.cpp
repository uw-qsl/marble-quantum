// The atoms of the text form (PolyReader.h): numbers, names, variables, and operations with their arguments.

#include "PolyReader.h"

namespace marble::math::detail {

PolyReader::Step<PolyId> PolyReader::primary() {
  const Token &token = peek();
  switch (token.kind) {
  case TokenKind::number: {
    ++pos_;
    MARBLE_CO_TRY(value, Integer::from_decimal(token.text, ctx_.budget()));
    co_return ctx_.constant(Rational(value));
  }
  case TokenKind::name:
    ++pos_;
    if (at_punct('(') || at_punct('[')) {
      co_return (co_await visit(&PolyReader::call, this, token));
    }
    co_return checked(ctx_.param(token.text).transform([&](SymbolId s) { return ctx_.symbol(s); }), token.offset);
  case TokenKind::var:
    ++pos_;
    co_return variable(token);
  case TokenKind::symbol: // only a formula's text has @a
  case TokenKind::punct:
    if (at_punct('(')) {
      ++pos_;
      MARBLE_CO_TRY(inner, (co_await visit(&PolyReader::expr, this)));
      MARBLE_CO_RETURN_IF_ERROR(expect(')'));
      co_return inner;
    }
    co_return error("expected an operand, found {}", describe());
  case TokenKind::end:
    co_return error("expected an operand, found the end of the text");
  }
  co_return error("expected an operand"); // a value outside the enumerators
}

std::expected<PolyId, Error> PolyReader::variable(const Token &token) {
  const bool bound = token.text.front() >= '0' && token.text.front() <= '9';
  if (!bound) {
    return checked(ctx_.var(token.text, token.path).transform([&](SymbolId s) { return ctx_.symbol(s); }),
                   token.offset);
  }
  std::uint32_t index = 0;
  for (const char c : token.text) {
    index = index > 100'000 ? index : index * 10 + static_cast<std::uint32_t>(c - '0');
  }
  if (index == 0 || index > binders_.size()) {
    return error_at(token.offset, ErrorCode::parse, "the bound variable ${} is outside any binder", token.text);
  }
  const std::size_t components = binders_[binders_.size() - index];
  if (!path_names_component(token.path, components)) {
    return error_at(token.offset, ErrorCode::parse, "${} does not name a component of a variable over {} range(s)",
                    token.text, components);
  }
  const SymbolId symbol =
      intern_symbol(ctx_, Symbol{.kind = SymbolKind::var, .name = std::to_string(index), .path = token.path});
  return ctx_.symbol(symbol);
}

PolyReader::Step<std::vector<PolyId>> PolyReader::list(char close, FunctionRef<Sort(std::size_t)> sort) {
  std::vector<PolyId> out;
  if (close == ')' && at_punct(')')) { // a call without arguments: im()
    ++pos_;
    co_return out;
  }
  while (true) {
    MARBLE_CO_TRY(item, (co_await read_as(sort(out.size()), &PolyReader::expr)));
    out.push_back(item);
    if (!at_punct(',')) {
      break;
    }
    ++pos_;
  }
  MARBLE_CO_RETURN_IF_ERROR(expect(close));
  co_return out;
}

PolyReader::Step<PolyId> PolyReader::call(const Token &name) {
  const std::optional<OpaqueOp> op = opaque_op(name.text);
  if (!op.has_value()) {
    co_return error_at(name.offset, ErrorCode::parse, "unknown operation '{}'", name.text);
  }
  if (is_binder(*op)) {
    MARBLE_CO_RETURN_IF_ERROR(expect('['));
    const auto index = [](std::size_t) { return Sort::index; };
    MARBLE_CO_TRY(extents, (co_await visit(&PolyReader::list, this, ']', FunctionRef<Sort(std::size_t)>(index))));
    MARBLE_CO_RETURN_IF_ERROR(expect('('));
    binders_.push_back(extents.size());
    std::expected<PolyId, Error> body = co_await read_as(expected_, &PolyReader::expr);
    binders_.pop_back();
    if (!body.has_value()) {
      co_return body;
    }
    MARBLE_CO_RETURN_IF_ERROR(expect(')'));
    std::vector<PolyId> args = extents;
    args.push_back(*body);
    if (std::expected<void, Error> within = within_depth(ctx_, args); !within.has_value()) {
      co_return error_at(name.offset, within.error());
    }
    co_return ctx_.symbol(intern_symbol(ctx_, Symbol{.kind = SymbolKind::opaque, .op = *op, .args = std::move(args)}));
  }
  std::string_view table;
  if (is_named(*op)) {
    MARBLE_CO_RETURN_IF_ERROR(expect('['));
    if (peek().kind != TokenKind::name) {
      co_return error("expected a table name, found {}", describe());
    }
    table = peek().text;
    ++pos_;
    MARBLE_CO_RETURN_IF_ERROR(expect(']'));
  }
  MARBLE_CO_RETURN_IF_ERROR(expect('('));
  const auto argumentSort = [&](std::size_t i) { return argument_sort(*op, i); };
  MARBLE_CO_TRY(args, (co_await visit(&PolyReader::list, this, ')', FunctionRef<Sort(std::size_t)>(argumentSort))));
  co_return checked(opaque_within(ctx_, *op, args, table, meter_), name.offset);
}

} // namespace marble::math::detail
