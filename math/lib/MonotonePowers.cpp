// The decider's step 1b (MonotonePowers.h): a polynomial's sign by the order of powers, read off its terms.

#include "MonotonePowers.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "Cost.h"
#include "Metered.h"
#include "Predicates.h"
#include "marble/math/Sorting.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::math::detail {
namespace {

// A symbol's least value on the box as this step uses it: a parameter's minimum, a variable's 0, a power's 1 where it
// is at least 1 (a base at least 1 to an exponent at least 0 by its form) and 0 otherwise; nullopt for an opaque
// symbol, whose sign this step does not read.
std::optional<Integer> least_value(const Context &ctx, SymbolId symbol) {
  const Symbol &data = ctx.data(symbol);
  switch (data.kind) {
  case SymbolKind::param:
    return ctx.domain().minimum(data.name);
  case SymbolKind::var:
    return Integer(0);
  case SymbolKind::power: {
    const bool baseAtLeastOne = data.name.empty() ? data.prime >= Integer(1) : ctx.domain().minimum(data.name) >= 1;
    return baseAtLeastOne && trivially_nonneg(ctx, data.args.front()) ? Integer(1) : Integer(0);
  }
  case SymbolKind::opaque:
    return std::nullopt;
  }
  return std::nullopt; // a value that is not an enumerator
}

// The least values of e's symbols, by symbol, each read once; nullopt where e has an opaque symbol.
using LeastValues = llvm::DenseMap<std::uint32_t, Integer>;

std::expected<std::optional<LeastValues>, Error> least_values(const Context &ctx, std::span<const Term> terms,
                                                              Meter &meter) {
  LeastValues out;
  for (const Term &term : terms) {
    const auto factors = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(factors.size()) * kLocalVariableOps + kDecideTermOps,
                                           "the decider's monotone powers"));
    for (const Factor &factor : factors) {
      if (out.contains(factor.symbol.value())) {
        continue;
      }
      const auto &symbol = ctx.data(factor.symbol);
      if (symbol.kind == SymbolKind::power) { // trivially_nonneg reads the exponent's coefficients
        MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(ctx.terms(symbol.args.front()).size()) * kDecideTermOps,
                                               "the decider's monotone powers"));
      }
      std::optional<Integer> least = least_value(ctx, factor.symbol);
      if (!least) {
        return std::optional<LeastValues>();
      }
      out.try_emplace(factor.symbol.value(), *std::move(least));
    }
  }
  return std::optional(std::move(out));
}

// One symbol x at least m >= 1, its terms (degree, coefficient) by degree, highest first: a lower bound on e, S_0 +
// (m - 1) * the sum of S_d over e's degrees d >= 1 (MonotonePowers.h), where every such S_d is at least 0; nullopt
// where one is negative. `sign` multiplies each coefficient (-1 bounds -e).
std::expected<std::optional<Rational>, Error>
abel_lower_bound(std::span<const std::pair<std::uint32_t, Rational>> byDegree, const Integer &least, int sign,
                 Meter &meter) {
  Rational suffix(0);
  Rational ofDegrees(0); // the sum of S_d over the degrees d >= 1
  for (const auto &[degree, c] : byDegree) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(sum_ops(suffix, c), "the decider's monotone powers"));
    suffix += sign < 0 ? -c : c;
    if (degree == 0) {
      break; // the constant, last
    }
    if (suffix.sign() < 0) {
      return std::optional<Rational>();
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(sum_ops(ofDegrees, suffix), "the decider's monotone powers"));
    ofDegrees += suffix;
  }
  const Rational slope = Rational(least) - Rational(1);
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(slope, ofDegrees), "the decider's monotone powers"));
  return std::optional(suffix + (slope * ofDegrees));
}

// Several symbols: whether the positive terms whose monomials are at least every negative term's have coefficients
// summing to at least the negative ones' moduli (MonotonePowers.h).
std::expected<bool, Error> dominated(const Context &ctx, std::span<const Term> terms, const LeastValues &least,
                                     Meter &meter) {
  // per symbol, the largest and the least exponent among the negative terms (0 where a term lacks the symbol)
  llvm::DenseMap<std::uint32_t, std::uint32_t> largest;
  llvm::DenseMap<std::uint32_t, std::pair<std::size_t, std::uint32_t>> inEvery; // terms holding it, their least
  std::size_t negatives = 0;
  Rational owed(0);
  for (const Term &term : terms) {
    if (term.coefficient.sign() > 0) {
      continue;
    }
    ++negatives;
    const auto factors = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(sum_ops(owed, term.coefficient) + SaturatingCount(factors.size()) * kLocalVariableOps,
                        "reading the decider's negative monomials"));
    owed -= term.coefficient;
    for (const Factor &factor : factors) {
      std::uint32_t &top = largest[factor.symbol.value()];
      top = std::max(top, factor.exponent);
      const auto at = inEvery.try_emplace(factor.symbol.value(), 0, factor.exponent).first;
      ++at->second.first;
      at->second.second = std::min(at->second.second, factor.exponent);
    }
  }
  const auto leastExponent = [&](std::uint32_t symbol) -> std::uint32_t {
    const auto found = inEvery.find(symbol);
    return found != inEvery.end() && found->second.first == negatives ? found->second.second : 0;
  };
  const auto atLeastOne = [&](std::uint32_t symbol) { return least.find(symbol)->second >= 1; };
  Rational covering(0);
  for (const Term &term : terms) {
    if (term.coefficient.sign() < 0) {
      continue;
    }
    const std::span<const Factor> factors = ctx.factors(term.monomial);
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(SaturatingCount(factors.size()) * kLocalVariableOps, "comparing the decider's monomials"));
    // Every required symbol must occur with enough power. Canonical factors are unique by symbol,
    // so count matches while reading the positive term's own factors.
    std::size_t reached = 0;
    const bool growsOnlyWhereAtLeastOne = std::ranges::all_of(factors, [&](const Factor &factor) {
      const auto symbol = factor.symbol.value();
      const auto required = largest.find(symbol);
      if (required != largest.end() && factor.exponent >= required->second) {
        ++reached;
      }
      return factor.exponent == leastExponent(symbol) || atLeastOne(symbol);
    });
    if (reached == largest.size() && growsOnlyWhereAtLeastOne) {
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(sum_ops(covering, term.coefficient), "adding dominating coefficients"));
      covering += term.coefficient;
    }
  }
  return covering >= owed;
}

} // namespace

std::expected<std::optional<SignKind>, Error> sign_by_monotone_powers(const Context &ctx, PolyId e, Meter &meter) {
  const std::span<const Term> terms = ctx.terms(e);
  MARBLE_TRY(least, least_values(ctx, terms, meter));
  if (!least.has_value()) {
    return std::nullopt;
  }
  // Every coefficient of one sign: each symbol at least 0, so each monomial is.
  const auto atLeastOne = [&](const Term &term) {
    return std::ranges::all_of(ctx.factors(term.monomial),
                               [&](const Factor &f) { return least->find(f.symbol.value())->second >= 1; });
  };
  if (std::ranges::all_of(terms, [](const Term &t) { return t.coefficient.sign() > 0; })) {
    return SignKind::nonneg;
  }
  if (std::ranges::all_of(terms, [](const Term &t) { return t.coefficient.sign() < 0; })) {
    return std::ranges::any_of(terms, atLeastOne) ? std::optional(SignKind::neg) : std::nullopt;
  }
  if (least->size() == 1 && least->begin()->second >= 1) { // one symbol x at least 1: Abel summation
    const Integer m = least->begin()->second;
    std::vector<std::pair<std::uint32_t, Rational>> byDegree;
    byDegree.reserve(terms.size());
    for (const Term &term : terms) {
      const std::span<const Factor> factors = ctx.factors(term.monomial);
      byDegree.emplace_back(factors.empty() ? 0 : factors.front().exponent, term.coefficient);
    }
    marble::sort(byDegree, std::ranges::greater(), &std::pair<std::uint32_t, Rational>::first);
    MARBLE_TRY(below, abel_lower_bound(byDegree, m, 1, meter));
    if (below.has_value() && below->sign() >= 0) {
      return SignKind::nonneg;
    }
    MARBLE_TRY(negationBelow, abel_lower_bound(byDegree, m, -1, meter));
    if (negationBelow.has_value() && negationBelow->sign() > 0) {
      return SignKind::neg;
    }
    return std::nullopt;
  }
  if (least->size() > 1) {
    MARBLE_TRY(covers, dominated(ctx, terms, *least, meter));
    if (covers) {
      return SignKind::nonneg;
    }
  }
  return std::nullopt;
}

} // namespace marble::math::detail
