// The decider's local form (LocalForm.h).

#include "marble/math/TraversalFrame.h"

#include "LocalForm.h"

#include <algorithm>
#include <bit>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include "Store.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// The parameters of e and its variables, everywhere they occur (in exponents and arguments too, and as power bases),
// `depth` binders inside e: a variable is e's when it is free, or bound past those binders, by a binder around e (a
// question about a sum's body). A symbol is read again only from a shallower depth; the lists are made unique after.
void collect_params(const Context &ctx, PolyId polynomial, std::uint32_t initialDepth, std::vector<SymbolId> &out,
                    std::vector<SymbolId> &variables,
                    ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> &seen) {
  struct Request {
    PolyId p;
    std::uint32_t depth;
  };
  using Walk = TraversalFrame<Request, std::monostate>;
  (void)Walk::run(Request{.p = polynomial, .depth = initialDepth}, [&](Request request) -> Walk {
    auto &[p, depth] = request;
    for (const Term &term : ctx.terms(p)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const auto [at, added] = seen.try_emplace(factor.symbol.value(), depth);
        if (!added && at->second <= depth) {
          continue;
        }
        at->second = depth;
        const Symbol &data = ctx.data(factor.symbol);
        const std::uint32_t bound = ctx.store().symbols[factor.symbol.value()].free_bound;
        if (data.kind == SymbolKind::param) {
          out.push_back(factor.symbol);
        } else if (data.kind == SymbolKind::var && (bound == 0 || bound > depth)) {
          variables.push_back(factor.symbol);
        }
        if (data.kind == SymbolKind::power && !data.name.empty()) {
          const std::optional<SymbolId> base =
              detail::find_symbol(ctx, Symbol{.kind = SymbolKind::param, .name = data.name});
          if (base.has_value()) {
            out.push_back(*base);
          }
        }
        for (std::size_t i = 0; i < data.args.size(); ++i) { // a binder's body, its last argument, is one binder deeper
          const bool body = data.kind == SymbolKind::opaque && is_binder(data.op) && i + 1 == data.args.size();
          co_await Request{.p = data.args[i], .depth = body ? depth + 1 : depth};
        }
      }
    }
    co_return std::monostate{};
  });
}

void unique(const Context &ctx, std::vector<SymbolId> &symbols, bool by_name) {
  marble::sort(symbols, [&](SymbolId a, SymbolId b) {
    return by_name ? ctx.data(a).name < ctx.data(b).name : ctx.compare(a, b) < 0;
  });
  symbols.erase(std::ranges::unique(symbols).begin(), symbols.end());
}

} // namespace

std::expected<LocalVariables, Error> local_variables_of(const Context &ctx, PolyId e, const IndexedScope &scope) {
  LocalVariables variables;
  std::vector<SymbolId> free;
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> seen;
  collect_params(ctx, e, 0, variables.params, free, seen);
  unique(ctx, free, false);
  const std::size_t read = free.size();    // an extent reads parameters only (index_scope): it adds no variable
  for (std::size_t i = 0; i < read; ++i) { // the extents' parameters, which the witness search evaluates
    const Symbol &data = ctx.data(free[i]);
    const Scope::Variable *bound = scope.scope.find(data.name);
    if (bound == nullptr) {
      continue;
    }
    if (!path_names_component(data.path, bound->extents.size())) {
      return fail(ErrorCode::misuse, std::format("{} is not a component of ${}, which the scope gives {} axes",
                                                 ctx.text(free[i]), data.name, bound->extents.size()));
    }
    for (const PolyId extent : bound->extents) {
      collect_params(ctx, extent, 0, variables.params, free, seen);
    }
  }
  unique(ctx, variables.params, true);
  variables.parameters = variables.params.size();
  variables.params.insert(variables.params.end(), free.begin(), free.end());
  ankerl::unordered_dense::set<std::uint32_t> powers;
  for (const Term &term : ctx.terms(e)) {
    for (const Factor &factor : ctx.factors(term.monomial)) {
      const Symbol &data = ctx.data(factor.symbol);
      if (data.kind == SymbolKind::power) {
        if (powers.insert(factor.symbol.value()).second) {
          variables.powers.push_back(factor.symbol);
        }
      } else if (data.kind == SymbolKind::opaque) {
        variables.other = true;
      }
    }
  }
  marble::sort(variables.powers, [&](SymbolId a, SymbolId b) { return ctx.compare(a, b) < 0; });
  return variables;
}

std::expected<LocalPoly, Error> to_local(const Context &ctx, PolyId p, const LocalVariables &variables,
                                         const Integer &scale, Meter &meter) {
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(SaturatingCount(variables.vars()) * kIdInsertOps, "indexing the decider's local variables"));
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> index; // a symbol's variable
  for (std::size_t i = 0; i < variables.params.size(); ++i) {
    index.emplace(variables.params[i].value(), i);
  }
  for (std::size_t j = 0; j < variables.powers.size(); ++j) {
    index.emplace(variables.powers[j].value(), variables.params.size() + j);
  }
  LocalPoly out(variables.vars());
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(limbs(scale.bits())) * kBuiltLimbOps,
                                         "keeping the decider's common denominator"));
  const Rational scaleFactor(scale);
  for (const Term &term : ctx.terms(p)) {
    const auto factors = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(local_term_ops(factors.size()) +
                                               SaturatingCount(factors.size()) * std::bit_width(factors.size()),
                                           "the decider's local form"));
    LocalPoly::Exponents exponents;
    exponents.reserve(factors.size());
    for (const Factor &factor : factors) {
      if (const auto at = index.find(factor.symbol.value()); at != index.end()) {
        exponents.push_back({.variable = at->second, .power = factor.exponent});
      }
    }
    marble::sort(exponents, std::less<>(), &LocalPoly::Exponent::variable);
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(term.coefficient, scaleFactor),
                                           "scaling a coefficient of the decider's local form"));
    const Rational c = term.coefficient * scaleFactor;
    out.add(exponents, c.numerator());
  }
  return out;
}

// Step 2: p = k_p + p' for each parameter whose minimum is not 0. Refused over the term budget.
std::expected<LocalPoly, Error> shift(LocalPoly p, const LocalVariables &variables, const std::vector<Integer> &minima,
                                      Meter &meter) {
  for (std::size_t i = 0; i < variables.params.size(); ++i) {
    if (!minima[i].is_zero()) {
      MARBLE_ASSIGN_OR_RETURN(p, p.shifted(i, minima[i], meter));
    }
  }
  return p;
}

std::expected<LocalPoly, Error> shift_quadratic(LocalPoly p, const std::vector<Integer> &minima, Meter &meter) {
  if (std::ranges::all_of(minima, &Integer::is_zero)) {
    return p;
  }
  LocalPoly shifted(p.vars());
  for (const auto &[exponents, coefficient] : p.terms()) {
    const auto width = limbs(coefficient.bits());
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(local_term_ops(exponents.size()) + SaturatingCount(width) * kBuiltLimbOps,
                                           "copying a quadratic term"));
    shifted.add(exponents, coefficient);
    if (exponents.empty()) {
      continue;
    }
    const std::size_t left = exponents.front().variable;
    const std::size_t right = exponents.back().variable;
    const Integer &a = minima[left];
    const Integer &b = minima[right];
    const auto addProduct = [&](const LocalPoly::Exponents &term, const Integer &c,
                                const Integer &factor) -> std::expected<void, Error> {
      if (!factor.is_zero()) {
        const auto cWidth = limbs(c.bits());
        const auto factorWidth = limbs(factor.bits());
        MARBLE_RETURN_IF_ERROR(meter.spend_ops(local_term_ops(term.size()) + product_ops(cWidth, factorWidth) +
                                                   (SaturatingCount(cWidth) + factorWidth) * kBuiltLimbOps,
                                               "translating a quadratic coefficient"));
        shifted.add(term, c * factor);
      }
      return {};
    };
    if (left == right && exponents.front().power == 1) {
      MARBLE_RETURN_IF_ERROR(addProduct({}, coefficient, a));
    } else {
      // c(x+a)(y+b) contributes cb*x + ca*y + cab besides cxy, also when x=y.
      MARBLE_RETURN_IF_ERROR(addProduct({{.variable = left, .power = 1}}, coefficient, b));
      MARBLE_RETURN_IF_ERROR(addProduct({{.variable = right, .power = 1}}, coefficient, a));
      if (!a.is_zero() && !b.is_zero()) {
        MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(limbs(a.bits()), limbs(b.bits())) +
                                                   SaturatingCount(limbs(a.bits()) + limbs(b.bits())) * kBuiltLimbOps,
                                               "translating a quadratic constant"));
        MARBLE_RETURN_IF_ERROR(addProduct({}, coefficient, a * b));
      }
    }
    if (shifted.terms().size() > meter.budget().value_size) {
      return meter.over("math.nodes", knobName(Knob::value_size), shifted.terms().size(), meter.budget().value_size,
                        "the translated quadratic has too many terms");
    }
  }
  return shifted;
}

} // namespace marble::math::detail
