// The exponent lattice of monomials (Lattice.h).

#include "Lattice.h"

#include <optional>
#include <utility>

namespace marble::math::detail {

// a + x * b.
Vector combine(const Vector &a, const Rational &x, const Vector &b) {
  Vector out;
  out.reserve(a.size() + b.size());
  auto i = a.begin();
  auto j = b.begin();
  while (i != a.end() || j != b.end()) {
    if (j == b.end() || (i != a.end() && i->first < j->first)) {
      out.push_back(*i++);
    } else if (i == a.end() || j->first < i->first) {
      out.emplace_back(j->first, x * j->second);
      ++j;
    } else {
      Rational value = i->second + x * j->second;
      if (!value.is_zero()) {
        out.emplace_back(i->first, std::move(value));
      }
      ++i;
      ++j;
    }
  }
  return out;
}

// v_j - v_0 for j >= 1.
std::vector<Vector> differences(std::span<const Vector> v) {
  std::vector<Vector> out;
  for (std::size_t j = 1; j < v.size(); ++j) {
    out.push_back(combine(v[j], Rational(-1), v.front()));
  }
  return out;
}

// The pivots of `rows`, whose number is the rank, by elimination: a row is reduced by the kept rows while its leading
// coordinate leads one of them, and kept when it no longer does.
std::expected<std::vector<std::uint32_t>, Error> pivots(std::vector<Vector> rows, Meter &meter) {
  std::map<std::uint32_t, Vector> kept; // by leading coordinate
  for (Vector &row : rows) {
    while (!row.empty()) {
      const auto pivot = kept.find(row.front().first);
      if (pivot == kept.end()) {
        break;
      }
      MARBLE_RETURN_IF_ERROR(
          meter.spend(1 + (row.size() + pivot->second.size()) / kLatticeEntriesPerStep, "a power's exponent lattice"));
      row = combine(row, -*divide(row.front().second, pivot->second.front().second), pivot->second);
    }
    if (!row.empty()) {
      const std::uint32_t lead = row.front().first;
      kept.emplace(lead, std::move(row));
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve(kept.size());
  for (const auto &[lead, row] : kept) {
    out.push_back(lead);
  }
  return out;
}

std::expected<Vector, Error> Lattice::vector_of(MonomialId m) {
  std::map<std::uint32_t, Rational> sum;
  for (const Factor &factor : ctx_.factors(m)) {
    const Symbol &symbol = ctx_.data(factor.symbol); // the arena is a deque: interning below keeps it valid
    const Rational exponent(static_cast<std::int64_t>(factor.exponent));
    if (symbol.kind != SymbolKind::power) {
      sum[index(Base(factor.symbol.value()), one_)] += exponent;
      continue;
    }
    Base base = symbol.prime;
    if (!symbol.name.empty()) {
      base = param_symbol(ctx_, symbol.name).value();
    }
    for (const Term &term : ctx_.terms(symbol.args.front())) {
      sum[index(base, term.monomial)] += term.coefficient * exponent;
    }
  }
  Vector out;
  for (auto &[coordinate, value] : sum) {
    if (!value.is_zero()) {
      out.emplace_back(coordinate, std::move(value));
    }
  }
  return out;
}

std::expected<CanonicalMonomial, Error> Lattice::monomial_of(const Vector &v, Meter &meter) {
  std::map<Base, std::vector<Term>> exponents;
  for (const auto &[coordinate, value] : v) {
    const auto &[base, monomial] = coordinates_[coordinate];
    exponents[base].push_back(Term{.coefficient = value, .monomial = monomial});
  }
  Rational coefficient(1);
  std::vector<Factor> factors;
  for (auto &[b, terms] : exponents) {
    const PolyId exponent = sum_terms(ctx_, std::move(terms), Sort::index); // in parameters, integer coefficients
    const std::uint32_t *id = std::get_if<std::uint32_t>(&b);
    if (id != nullptr && ctx_.data(SymbolId(*id)).kind != SymbolKind::param) {
      const std::optional<Rational> e = ctx_.constant_value(exponent); // a natural number, at most 2^32 - 1
      const std::optional<std::uint64_t> natural =
          e.has_value() && e->is_integer() ? e->numerator().as_natural_at_most(kMaxExponent) : std::nullopt;
      if (!natural.has_value()) {
        return internal_error("monomial_of: a symbol's exponent is a natural number");
      }
      factors.push_back(Factor{.symbol = SymbolId(*id), .exponent = static_cast<std::uint32_t>(*natural)});
      continue;
    }
    const PowerBase base = id != nullptr ? PowerBase(SymbolId(*id)) : PowerBase(std::get<Integer>(b));
    MARBLE_TRY(power, power_of(ctx_, base, exponent, &meter));
    coefficient *= power.coefficient;
    factors.insert(factors.end(), ctx_.factors(power.monomial).begin(), ctx_.factors(power.monomial).end());
  }
  CanonicalMonomial out;
  MARBLE_ASSIGN_OR_RETURN(out, canonical_monomial(ctx_, std::move(factors), &meter));
  out.coefficient *= coefficient;
  return out;
}

std::uint32_t Lattice::index(const Base &base, MonomialId exponent) {
  const auto [it, inserted] =
      indices_.try_emplace(std::pair(base, exponent.value()), static_cast<std::uint32_t>(coordinates_.size()));
  if (inserted) {
    coordinates_.emplace_back(base, exponent);
  }
  return it->second;
}

} // namespace marble::math::detail
