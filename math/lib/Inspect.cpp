// Inspecting a Context's values: their terms, factors and symbols, and what their form shows.

#include <algorithm>
#include <cstdint>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "Store.h"

namespace marble::math {

std::span<const Term> Context::terms(PolyId p) const { return store_->polys[p.value()].terms; }

std::span<const Factor> Context::factors(MonomialId m) const { return store_->monomials[m.value()].factors; }

const Symbol &Context::data(SymbolId s) const { return store_->symbols[s.value()].symbol; }

std::span<const std::string_view> Context::parameter_names(PolyId p) const {
  if (is_constant(p)) {
    return {};
  }
  auto &memo = store_->polynomial_parameter_names;
  if (const auto cached = memo.find(p.value()); cached != memo.end()) {
    return cached->second;
  }

  std::vector<std::string_view> names;
  // A shared argument or factor is visited once. Visit in the same order as
  // the polynomial's terms, factors and arguments.
  ankerl::unordered_dense::set<std::uint32_t> seen_polynomials;
  ankerl::unordered_dense::set<std::uint32_t> seen_monomials;
  ankerl::unordered_dense::set<std::uint32_t> seen_symbols;
  ankerl::unordered_dense::set<std::string_view> seen_names;
  std::vector<std::variant<PolyId, MonomialId, SymbolId>> pending{p};
  while (!pending.empty()) {
    const auto next = pending.back();
    pending.pop_back();
    if (const auto *polynomial = std::get_if<PolyId>(&next)) {
      if (seen_polynomials.insert(polynomial->value()).second) {
        for (const Term &term : terms(*polynomial) | std::views::reverse) {
          pending.emplace_back(term.monomial);
        }
      }
      continue;
    }
    if (const auto *monomial = std::get_if<MonomialId>(&next)) {
      if (seen_monomials.insert(monomial->value()).second) {
        for (const Factor &factor : factors(*monomial) | std::views::reverse) {
          pending.emplace_back(factor.symbol);
        }
      }
      continue;
    }
    const SymbolId id = std::get<SymbolId>(next);
    if (!seen_symbols.insert(id.value()).second) {
      continue;
    }
    const Symbol &symbol = data(id);
    if ((symbol.kind == SymbolKind::param || (symbol.kind == SymbolKind::power && !symbol.name.empty())) &&
        seen_names.insert(symbol.name).second) {
      names.emplace_back(symbol.name);
    }
    for (const PolyId argument : symbol.args | std::views::reverse) {
      pending.emplace_back(argument);
    }
  }
  return memo.try_emplace(p.value(), std::move(names)).first->second;
}

std::uint64_t Context::degree(PolyId p) const {
  std::uint64_t out = 0;
  for (const Term &term : terms(p)) {
    out = std::max(out, store_->monomials[term.monomial.value()].degree);
  }
  return out;
}

std::uint64_t Context::degree_in(PolyId p, SymbolId s) const {
  std::uint64_t out = 0;
  for (const Term &term : terms(p)) {
    for (const Factor &factor : factors(term.monomial)) {
      if (factor.symbol == s) {
        out = std::max<std::uint64_t>(out, factor.exponent);
      }
    }
  }
  return out;
}

bool Context::reads_below_a_symbol(PolyId p, SymbolId s) const {
  const Symbol &wanted = data(s);
  ankerl::unordered_dense::set<std::uint32_t> seen; // the symbols whose arguments are visited or waiting
  std::vector<PolyId> waiting;                      // those arguments
  // Whether the symbol names s as its base (N^m names the parameter N); its arguments then wait their turn.
  const auto namesAsBase = [&](SymbolId symbol) {
    const Symbol &below = data(symbol);
    if (below.kind == SymbolKind::power && !below.name.empty() && wanted.kind == SymbolKind::param &&
        wanted.name == below.name) {
      return true;
    }
    waiting.insert(waiting.end(), below.args.begin(), below.args.end());
    return false;
  };
  for (const Term &term : terms(p)) {
    for (const Factor &factor : factors(term.monomial)) {
      if (factor.symbol != s && seen.insert(factor.symbol.value()).second && namesAsBase(factor.symbol)) {
        return true;
      }
    }
  }
  while (!waiting.empty()) {
    const PolyId argument = waiting.back();
    waiting.pop_back();
    for (const Term &term : terms(argument)) {
      for (const Factor &factor : factors(term.monomial)) {
        if (factor.symbol == s || (seen.insert(factor.symbol.value()).second && namesAsBase(factor.symbol))) {
          return true;
        }
      }
    }
  }
  return false;
}

bool Context::is_constant(PolyId p) const {
  const std::span<const Term> all = terms(p);
  return all.empty() || (all.size() == 1 && factors(all.front().monomial).empty());
}

std::optional<Rational> Context::constant_value(PolyId p) const {
  if (!is_constant(p)) {
    return std::nullopt;
  }
  return detail::constant_term(*this, p);
}

Rational Context::content(PolyId p) const {
  Integer numerators;
  Integer denominators(1);
  for (const Term &term : terms(p)) {
    numerators = gcd(numerators, term.coefficient.numerator());
    const Integer den = term.coefficient.denominator();
    denominators = lcm(denominators, den);
  }
  return *Rational::fraction(numerators, denominators);
}

bool Context::is_integral(PolyId p) const { return store_->polys[p.value()].integral; }

std::optional<SymbolId> Context::as_symbol(PolyId p) const {
  const std::span<const Term> all = terms(p);
  if (all.size() != 1 || all.front().coefficient != Rational(1)) {
    return std::nullopt;
  }
  const std::span<const Factor> monomial = factors(all.front().monomial);
  if (monomial.size() != 1 || monomial.front().exponent != 1) {
    return std::nullopt;
  }
  return monomial.front().symbol;
}

} // namespace marble::math
