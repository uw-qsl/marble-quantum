// Canonical polynomials: canonical monomials (Monomial.cpp) with like terms combined, sorted in the canonical order
// (Order.cpp). A prime's power keeps its exponent's constant and takes its coefficient's part in that prime, and
// powers whose constants are near merge (PowerTerms.cpp), so 2^(n + 1) + 3 * 2^n is 5 * 2^n.

#include <algorithm>

#include "Monomials.h"
#include "Store.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {

std::expected<Rational, Error> balanced_sum(std::vector<Rational> values, Meter *meter) {
  if (values.empty()) {
    return Rational(0);
  }
  while (values.size() > 1) {
    std::size_t half = 0;
    for (std::size_t i = 0; i + 1 < values.size(); i += 2) {
      MARBLE_RETURN_IF_ERROR(charge(meter, sum_ops(values[i], values[i + 1]), "a sum"));
      values[half++] = std::move(values[i]) + values[i + 1];
    }
    if (values.size() % 2 == 1) {
      values[half++] = std::move(values.back());
    }
    values.resize(half);
  }
  return std::move(values.front());
}

std::expected<PolyId, Error> sum_within(Context &ctx, std::span<const PolyId> parts, Meter *meter) {
  std::vector<PolyId> embedded(parts.begin(), parts.end());
  MARBLE_TRY(sort, joined(ctx, embedded, meter));
  std::vector<Term> terms;
  for (const PolyId part : embedded) {
    terms.insert(terms.end(), ctx.terms(part).begin(), ctx.terms(part).end());
  }
  return sum_terms(ctx, std::move(terms), sort, meter);
}

std::expected<std::vector<Term>, Error> collected_terms(Context &ctx, std::vector<Term> terms, Sort sort,
                                                        Meter *meter) {
  std::uint64_t factors = 0;
  for (const Term &term : terms) {
    factors += ctx.factors(term.monomial).size();
  }
  MARBLE_RETURN_IF_ERROR(
      charge(meter, SaturatingCount(terms.size()) * kSumTermOps + sort_ops(terms.size(), factors), "a sum"));
  MARBLE_ASSIGN_OR_RETURN(terms, canonical_powers(ctx, std::move(terms), sort, meter)); // 8 * 2^n is 2^(n + 3)
  // Like terms: the integers added in place, in a pass; the fractions kept apart and summed in a balanced tree.
  std::vector<Term> collected; // a coefficient here is the sum of its monomial's integers
  ankerl::unordered_dense::map<std::size_t, std::vector<Rational>> fractions; // by collected term
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> where;
  for (Term &term : terms) {
    if (term.coefficient.is_zero()) {
      continue;
    }
    const auto [slot, inserted] = where.try_emplace(term.monomial.value(), collected.size());
    if (inserted) {
      collected.push_back(Term{.coefficient = Rational(0), .monomial = term.monomial});
    }
    Rational &integers = collected[slot->second].coefficient;
    if (term.coefficient.is_integer()) {
      MARBLE_RETURN_IF_ERROR(charge(meter, sum_ops(integers, term.coefficient), "a sum"));
      integers += term.coefficient;
    } else {
      fractions[slot->second].push_back(std::move(term.coefficient));
    }
  }
  for (auto &[slot, values] : fractions) {
    values.push_back(std::move(collected[slot].coefficient));
    MARBLE_ASSIGN_OR_RETURN(collected[slot].coefficient, balanced_sum(std::move(values), meter));
  }
  std::erase_if(collected, [](const Term &term) { return term.coefficient.is_zero(); });
  marble::sort(collected,
               [&](const Term &a, const Term &b) { return compare_monomials(ctx, a.monomial, b.monomial) < 0; });
  return collected;
}

std::expected<PolyId, Error> sum_terms(Context &ctx, std::vector<Term> terms, Sort sort, Meter *meter) {
  MARBLE_ASSIGN_OR_RETURN(terms, collected_terms(ctx, std::move(terms), sort, meter));
  return intern_poly(ctx, std::move(terms), sort);
}

std::expected<PolyId, Error> index_form(Context &ctx, std::span<const Term> terms, Meter &meter) {
  std::vector<Term> powers;
  MARBLE_ASSIGN_OR_RETURN(powers, canonical_powers(ctx, {terms.begin(), terms.end()}, Sort::index, &meter, true));
  return sum_terms(ctx, std::move(powers), Sort::index, &meter);
}

PolyId sum_terms(Context &ctx, std::vector<Term> terms, Sort sort) {
  return recorded(ctx, sum_terms(ctx, std::move(terms), sort, nullptr));
}

std::expected<PolyId, Error> build_within(Context &ctx, std::vector<RawTerm> raw, Sort sort, Meter *meter) {
  std::vector<Term> terms;
  terms.reserve(raw.size());
  for (RawTerm &term : raw) {
    if (term.coefficient.is_zero()) {
      continue;
    }
    MARBLE_TRY(monomial, canonical_monomial(ctx, std::move(term.factors), meter));
    terms.push_back(Term{.coefficient = term.coefficient * monomial.coefficient, .monomial = monomial.monomial});
  }
  return sum_terms(ctx, std::move(terms), sort, meter);
}

PolyId build(Context &ctx, std::vector<RawTerm> raw, Sort sort) {
  return recorded(ctx, build_within(ctx, std::move(raw), sort, nullptr));
}

PolyId monomial_poly(Context &ctx, std::vector<Factor> factors, Sort sort) {
  sort_canonically(ctx, factors);
  const MonomialId monomial = intern_monomial(ctx, std::move(factors));
  return intern_poly(ctx, {Term{.coefficient = Rational(1), .monomial = monomial}}, sort);
}

Sort symbol_sort(const Context &ctx, const Symbol &data) {
  switch (data.kind) {
  case SymbolKind::param:
  case SymbolKind::var:
    return Sort::index;
  case SymbolKind::power: // a Laurent power, an integer where its exponent is decided >= 0 (Predicates.h)
    return Sort::scalar;
  case SymbolKind::opaque:
    if (is_binder(data.op)) {
      return ctx.sort(data.args.back());
    }
    return is_scalar(data.op) ? Sort::scalar : Sort::index;
  }
  return Sort::scalar; // a value outside the enumerators
}

} // namespace marble::math::detail
