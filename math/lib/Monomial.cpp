// Canonical monomials, and their products. Equal symbols merge; power symbols with one base merge by adding exponents,
// which is exact: a prime's powers are Laurent powers, and a parameter's exponents are both nonnegative, their sum
// decided so; a parameter d merges into a power of base d (d^L * d = d^(L + 1)). Power symbols themselves are made in
// PowerSymbols.cpp.

#include <algorithm>
#include <format>

#include "Monomials.h"
#include "Predicates.h"
#include "Store.h"
#include "marble/math/Faults.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {

void sort_canonically(const Context &ctx, std::vector<Factor> &factors) {
  marble::sort(factors, [&](const Factor &a, const Factor &b) { return ctx.compare(a.symbol, b.symbol) < 0; });
}

namespace {

// The base of a power symbol, as a grouping key: a prime, or a parameter's name.
struct BaseKey {
  Integer prime;
  std::string param;
  friend bool operator==(const BaseKey &, const BaseKey &) = default;
};

BaseKey base_of(const Symbol &symbol) { return BaseKey{.prime = symbol.prime, .param = symbol.name}; }

PowerBase power_base(Context &ctx, const BaseKey &key) {
  if (key.param.empty()) {
    return key.prime;
  }
  return param_symbol(ctx, key.param);
}

// Whether a parameter's powers merge into d^exponent: where d is nonzero on the domain (its minimum at least 1:
// Laurent powers), or the exponent is decided >= 0 (d^a d^b = d^(a + b) for a + b >= 0, also at d = 0). Else they stay
// apart, d^a * d^b, which reads back, since the reader multiplies by this rule: exponents each decided can sum to one
// the decider cannot prove (d^L * d^((n - 2)^32)). The form kept apart depends on the order of the products,
// (d^L d^M) d^B being d^(L + M) d^B and (d^L d^B) d^M three powers: not canonical, so such values may be equal with
// different ids, a cost accepted for speed.
std::expected<bool, Error> merges(Context &ctx, std::string_view param, PolyId exponent, Meter *meter) {
  if (ctx.domain().minimum(param) >= Integer(1)) {
    return true;
  }
  if (meter == nullptr) {
    return trivially_nonneg(ctx, exponent);
  }
  return proved_nonneg(ctx, exponent, *meter);
}

// The power symbols of one base in a monomial, and the parameter of that base.
struct Group {
  BaseKey key;
  std::vector<Factor> powers;
  std::optional<std::size_t> plain; // the index in the merged factors of the parameter d, for a base d
};

// A group kept apart, each power's repeats merged: (d^a)^k is d^(k a), which exists where d^a does (a >= 0 decided),
// so each power appears once, to the first, and the text reads back ((d^L)^2 printed d^L^2, read as d^(L^2)).
// Two that become one symbol are its repeats in turn; each step lowers the factors' total.
std::expected<std::vector<Factor>, Error> kept_apart(Context &ctx, const Group &group, Rational &coefficient,
                                                     Meter *meter) {
  std::vector<Factor> powers = group.powers;
  while (true) {
    const auto repeated = std::ranges::find_if(powers, [](const Factor &f) { return f.exponent > 1; });
    if (repeated == powers.end()) {
      return powers;
    }
    MARBLE_TRY(scaled, scale(ctx, ctx.data(repeated->symbol).args.front(), Rational(repeated->exponent), meter));
    powers.erase(repeated);
    MARBLE_TRY(power, power_of(ctx, power_base(ctx, group.key), scaled, meter));
    coefficient *= power.coefficient;
    for (const Factor &factor : ctx.factors(power.monomial)) {
      if (const auto same = std::ranges::find(powers, factor.symbol, &Factor::symbol); same != powers.end()) {
        same->exponent = add_exponents(ctx, same->exponent, factor.exponent);
      } else {
        powers.push_back(factor);
      }
    }
  }
}

} // namespace

std::expected<CanonicalMonomial, Error> canonical_monomial(Context &ctx, std::vector<Factor> raw, Meter *meter) {
  // Merge equal symbols (sorting by id only groups them; the canonical sort comes last).
  marble::sort(raw, [](const Factor &a, const Factor &b) { return a.symbol.value() < b.symbol.value(); });
  std::vector<Factor> merged;
  for (const Factor &factor : raw) {
    if (!merged.empty() && merged.back().symbol == factor.symbol) {
      merged.back().exponent = add_exponents(ctx, merged.back().exponent, factor.exponent);
    } else {
      merged.push_back(factor);
    }
  }
  // Group the power symbols by base; a power with one symbol and exponent 1, and no plain parameter of its base, is
  // already canonical.
  std::vector<Group> groups;
  for (const Factor &factor : merged) {
    const Symbol &symbol = ctx.data(factor.symbol);
    if (symbol.kind != SymbolKind::power) {
      continue;
    }
    const BaseKey key = base_of(symbol);
    auto group = std::ranges::find(groups, key, &Group::key);
    if (group == groups.end()) {
      groups.push_back(Group{.key = key});
      group = std::prev(groups.end());
    }
    group->powers.push_back(factor);
  }
  for (Group &group : groups) {
    if (group.key.param.empty()) {
      continue;
    }
    for (std::size_t i = 0; i < merged.size(); ++i) {
      const Symbol &symbol = ctx.data(merged[i].symbol);
      if (symbol.kind == SymbolKind::param && symbol.name == group.key.param) {
        group.plain = i;
      }
    }
  }
  Rational coefficient(1);
  std::vector<Factor> out;
  std::vector<bool> consumed(merged.size(), false);
  for (const Group &group : groups) {
    if (group.powers.size() == 1 && group.powers.front().exponent == 1 && !group.plain.has_value()) {
      continue;
    }
    auto exponent = PolyId(0);
    for (const Factor &power : group.powers) {
      MARBLE_TRY(scaled, scale(ctx, ctx.data(power.symbol).args.front(), Rational(power.exponent), meter));
      MARBLE_ASSIGN_OR_RETURN(exponent, add_within(ctx, exponent, scaled, meter));
    }
    if (const std::optional<std::size_t> plain = group.plain; plain.has_value()) {
      MARBLE_ASSIGN_OR_RETURN(exponent,
                              add_within(ctx, exponent, ctx.constant(Rational(merged[*plain].exponent)), meter));
    }
    for (std::size_t i = 0; i < merged.size(); ++i) {
      if (std::ranges::find(group.powers, merged[i].symbol, &Factor::symbol) != group.powers.end()) {
        consumed[i] = true;
      }
    }
    if (!group.key.param.empty() && (group.powers.size() > 1 || group.plain.has_value())) {
      MARBLE_TRY(merge, merges(ctx, group.key.param, exponent, meter));
      if (!merge) { // the plain parameter stays as it is
        MARBLE_TRY(apart, kept_apart(ctx, group, coefficient, meter));
        out.insert(out.end(), apart.begin(), apart.end());
        continue;
      }
    }
    if (const std::optional<std::size_t> plain = group.plain; plain.has_value()) {
      consumed[*plain] = true;
    }
    MARBLE_TRY(power, power_of(ctx, power_base(ctx, group.key), exponent, meter));
    coefficient *= power.coefficient;
    out.insert(out.end(), ctx.factors(power.monomial).begin(), ctx.factors(power.monomial).end());
  }
  for (std::size_t i = 0; i < merged.size(); ++i) {
    if (!consumed[i]) {
      out.push_back(merged[i]);
    }
  }
  sort_canonically(ctx, out);
  return CanonicalMonomial{.coefficient = coefficient, .monomial = intern_monomial(ctx, std::move(out))};
}

std::expected<CanonicalMonomial, Error> monomial_product(Context &ctx, MonomialId a, MonomialId b, Meter &meter) {
  const std::uint64_t key = pair_key(std::min(a.value(), b.value()), std::max(a.value(), b.value()));
  if (const auto found = ctx.store().monomial_products.find(key); found != ctx.store().monomial_products.end()) {
    return CanonicalMonomial{.coefficient = found->second.coefficient, .monomial = MonomialId(found->second.monomial)};
  }
  const std::span<const Factor> x = ctx.factors(a);
  const std::span<const Factor> y = ctx.factors(b);
  // Powers merge with powers of their base and with the base parameter itself, so the plain merge holds unless a base
  // has a power on one side and a power or the parameter on the other. The bases are few; pairs are compared directly.
  struct Base { // a view of a factor's base: no copies of primes or names
    const Integer *prime = nullptr;
    std::string_view param;
    bool power = false;
    bool operator==(const Base &other) const {
      return param == other.param && (prime == nullptr) == (other.prime == nullptr) &&
             (prime == nullptr || *prime == *other.prime);
    }
  };
  const auto bases = [&](std::span<const Factor> factors) {
    std::vector<Base> out;
    for (const Factor &factor : factors) {
      const Symbol &symbol = ctx.data(factor.symbol);
      if (symbol.kind == SymbolKind::power) {
        out.push_back(
            Base{.prime = symbol.name.empty() ? &symbol.prime : nullptr, .param = symbol.name, .power = true});
      } else if (symbol.kind == SymbolKind::param) {
        out.push_back(Base{.param = symbol.name});
      }
    }
    return out;
  };
  bool shared = false;
  if (ctx.store().monomials[a.value()].has_power || ctx.store().monomials[b.value()].has_power) {
    const std::vector<Base> left = bases(x);
    const std::vector<Base> right = bases(y);
    for (const Base &l : left) {
      for (const Base &r : right) {
        shared = shared || ((l.power || r.power) && l == r);
      }
    }
  }
  CanonicalMonomial out;
  if (shared) {
    std::vector<Factor> raw(x.begin(), x.end());
    raw.insert(raw.end(), y.begin(), y.end());
    MARBLE_ASSIGN_OR_RETURN(out, canonical_monomial(ctx, std::move(raw), &meter));
  } else {
    std::vector<Factor> merged;
    merged.reserve(x.size() + y.size());
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < x.size() && j < y.size()) {
      const std::strong_ordering order = ctx.compare(x[i].symbol, y[j].symbol);
      if (order < 0) {
        merged.push_back(x[i++]);
      } else if (order > 0) {
        merged.push_back(y[j++]);
      } else {
        merged.push_back(Factor{.symbol = x[i].symbol, .exponent = add_exponents(ctx, x[i].exponent, y[j].exponent)});
        ++i;
        ++j;
      }
    }
    merged.insert(merged.end(), x.begin() + static_cast<std::ptrdiff_t>(i), x.end());
    merged.insert(merged.end(), y.begin() + static_cast<std::ptrdiff_t>(j), y.end());
    out = CanonicalMonomial{.coefficient = Rational(1), .monomial = intern_monomial(ctx, std::move(merged))};
  }
  ctx.store().monomial_products.memoize(
      key, Context::Store::MonomialProduct{.coefficient = out.coefficient, .monomial = out.monomial.value()});
  return out;
}

std::expected<std::vector<Factor>, Error> scaled_factors(const Context &ctx, MonomialId m, std::uint64_t k) {
  std::vector<Factor> out;
  if (k == 0) {
    return out;
  }
  for (const Factor &factor : ctx.factors(m)) {
    const std::uint64_t exponent = std::uint64_t{factor.exponent} * k;
    if (exponent > kMaxExponent) {
      return meter_of(ctx).over("math.exponent", "exponent", exponent, kMaxExponent,
                                std::format("an exponent of {} is too large", exponent));
    }
    out.push_back(Factor{.symbol = factor.symbol, .exponent = static_cast<std::uint32_t>(exponent)});
  }
  return out;
}

} // namespace marble::math::detail
