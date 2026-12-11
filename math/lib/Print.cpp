// The canonical text form, printed so that it reads back to the value it prints.
//
//   polynomial: terms in canonical order joined by " + " and " - ", a leading "-" for a negative first term; a term is
//               its coefficient and its factors joined by " * ", with a coefficient of 1 left out; "0" for zero.
//   factor:     the symbol, then "^k" for an exponent k >= 2.
//   param:      its name.             var:    $name.1.2 (a bound variable is $1, $2, ...: its de Bruijn index).
//   power:      base^exponent, the exponent in parentheses unless it is one symbol or one number: 2^n, 2^(n + 1). A
//               prime's power keeps its exponent's constant (PowerSymbols.cpp), 8 * 2^n being 2^(n + 3), and prints
//               as it is: in an index value made by the reader, a sum or a conversion its exponent is decided >= 0
//               (PowerTerms.cpp, index_form), as the index reader takes it, so the text reads back to the value
//               (n^2 * 2^n / 2 on n >= 0 is 1/2 * n^2 * 2^n, its 1/2 kept in the coefficient); a product's merged
//               power, >= 0 as a sum of such but not decided, reads back as pow(2, ...), the same value, or is
//               refused as undecided, never read as another.
//   opaque:     op(arg, ...); lookup[table](arg, ...); isum[extent, ...](body) and iprod[...](...).

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>
#include <variant>

#include "Store.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

struct PowerText {
  const Symbol *symbol;
};

struct TermText {
  Rational magnitude;
  MonomialId monomial;
};

using PrintRequest = std::variant<PolyId, SymbolId, PowerText, TermText>;
using PrintFrame = TraversalFrame<PrintRequest, std::monostate>;

// base^exponent.
PrintFrame append_power(const Context &ctx, const Symbol &data, std::string &out) {
  out += data.name.empty() ? data.prime.text() : data.name;
  out += '^';
  const PolyId exponent = data.args.front();
  const std::optional<Rational> number = ctx.constant_value(exponent);
  const bool bare =
      ctx.as_symbol(exponent).has_value() || (number.has_value() && number->sign() >= 0 && number->is_integer());
  if (!bare) {
    out += '(';
  }
  co_await exponent;
  if (!bare) {
    out += ')';
  }
  co_return std::monostate{};
}

PrintFrame append_symbol(const Context &ctx, SymbolId s, std::string &out) {
  const Symbol &data = ctx.data(s);
  switch (data.kind) {
  case SymbolKind::param:
    out += data.name;
    co_return std::monostate{};
  case SymbolKind::var:
    out += '$';
    out += data.name;
    for (const std::uint32_t index : data.path) {
      out += '.';
      out += std::to_string(index);
    }
    co_return std::monostate{};
  case SymbolKind::power:
    co_await PowerText{.symbol = &data};
    co_return std::monostate{};
  case SymbolKind::opaque: {
    out += name(data.op);
    const bool binds = is_binder(data.op);
    std::size_t first = 0;
    if (is_named(data.op)) {
      out += '[';
      out += data.name;
      out += ']';
    } else if (binds) {
      out += '[';
      for (; first + 1 < data.args.size(); ++first) {
        if (first > 0) {
          out += ", ";
        }
        co_await data.args[first];
      }
      out += ']';
    }
    out += '(';
    for (std::size_t i = first; i < data.args.size(); ++i) {
      if (i > first) {
        out += ", ";
      }
      co_await data.args[i];
    }
    out += ')';
    co_return std::monostate{};
  }
  }
  co_return std::monostate{};
}

// A term with coefficient |c|: the coefficient, unless it is 1, and the factors.
PrintFrame append_term(const Context &ctx, TermText term, std::string &out) {
  const auto &[magnitude, monomial] = term;
  const std::span<const Factor> factors = ctx.factors(monomial);
  if (factors.empty()) {
    out += magnitude.text();
    co_return std::monostate{};
  }
  bool first = true;
  if (magnitude != Rational(1)) {
    out += magnitude.text();
    first = false;
  }
  for (const Factor &factor : factors) {
    if (!first) {
      out += " * ";
    }
    first = false;
    co_await factor.symbol;
    if (factor.exponent > 1) {
      out += '^';
      out += std::to_string(factor.exponent);
    }
  }
  co_return std::monostate{};
}

PrintFrame append_terms(std::span<const Term> terms, std::string &out) {
  if (terms.empty()) {
    out += '0';
    co_return std::monostate{};
  }
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const bool negative = terms[i].coefficient.sign() < 0;
    if (i == 0) {
      out += negative ? "-" : "";
    } else {
      out += negative ? " - " : " + ";
    }
    co_await TermText{.magnitude = negative ? -terms[i].coefficient : terms[i].coefficient,
                      .monomial = terms[i].monomial};
  }
  co_return std::monostate{};
}

void append(const Context &ctx, PrintRequest root, std::string &out) {
  (void)PrintFrame::run(std::move(root), [&](PrintRequest request) {
    if (const auto *poly = std::get_if<PolyId>(&request)) {
      return append_terms(ctx.terms(*poly), out);
    }
    if (const auto *symbol = std::get_if<SymbolId>(&request)) {
      return append_symbol(ctx, *symbol, out);
    }
    if (const auto *power = std::get_if<PowerText>(&request)) {
      return append_power(ctx, *power->symbol, out);
    }
    return append_term(ctx, std::get<TermText>(std::move(request)), out);
  });
}

} // namespace

std::string Context::text(PolyId p) const {
  if (const TextSize size = text_size(p); size.tree.exceeds(budget().text_size)) {
    return unprinted(size, budget());
  }
  std::string out;
  append(*this, p, out);
  return out;
}

std::string Context::text(SymbolId s) const {
  if (const TextSize size = text_size(s); size.tree.exceeds(budget().text_size)) {
    return unprinted(size, budget());
  }
  std::string out;
  append(*this, s, out);
  return out;
}

} // namespace marble::math
