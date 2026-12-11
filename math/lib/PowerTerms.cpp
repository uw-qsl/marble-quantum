// The powers of primes in a sum's terms, where the constants live in the exponents. A term c · m whose monomial has a
// power of the prime p gives c's part in p to that power, so 8 * 2^n is
// 2^(n + 3) and, in a scalar value, 2^n / 2 is 2^(n - 1): one form for one term however it was built, and no
// coefficient a number p^k for a constant of an exponent, whose size would be linear in the constant's value
// (2^(n - 5000) holds the exponent's 5000, never the number 1/2^5000). In an index value a power's exponent is decided
// >= 0 (the reader's rule: index text reads 2^(n - 1) as the power only where n - 1 >= 0 is decided), so the
// coefficient gives only as much as keeps it so (index_shift): n^2 * 2^n / 2 on n >= 0 keeps its 1/2. Terms that
// differ only in their powers' constants, each step between them at most kMergeShift, are one, so 2^(n + 1) + 2^n is
// 3 * 2^n; far ones stay apart (2^(n + 100) + 2^n), whose one coefficient would be a number of 100 bits.

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "IntegerTerms.h"
#include "Monomials.h"
#include "Store.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {
namespace {

// A prime's shift in a term: its total, the power's exponent constant with the coefficient's valuation; and its
// anchor, the constant the term's power had (decided >= 0 in an index value, so a shift no lower than it is too).
struct Shift {
  Integer prime;
  Integer total;
  Integer anchor;
};

// A term as c · base · Π p^(total_p): the coefficient's part prime to its powers' primes; the monomial with each
// prime's power's exponent stripped of its constant (the base); and its shifts, by prime (a canonical monomial has one
// power of each).
struct Shifted {
  Rational coefficient;
  MonomialId base;
  std::vector<Shift> shifts;
};

// A prime's power whose exponent is not a number: one past kMostNumberBits (2^(-2^100), power_of) is a plain atom.
bool prime_power(const Context &ctx, const Symbol &symbol) {
  return symbol.kind == SymbolKind::power && symbol.name.empty() &&
         !ctx.constant_value(symbol.args.front()).has_value();
}

bool has_prime_power(const Context &ctx, MonomialId m) {
  return ctx.store().monomials[m.value()].has_power &&
         std::ranges::any_of(ctx.factors(m), [&](const Factor &f) { return prime_power(ctx, ctx.data(f.symbol)); });
}

// Whether c has a part in a prime m has a power of.
bool valued(const Context &ctx, const Term &term) {
  return std::ranges::any_of(ctx.factors(term.monomial), [&](const Factor &f) {
    const Symbol &symbol = ctx.data(f.symbol);
    return prime_power(ctx, symbol) && valuation(term.coefficient, symbol.prime) != 0;
  });
}

// `symbol`, a prime's power, with its exponent shifted by `by`.
std::expected<SymbolId, Error> shifted_power(Context &ctx, const Symbol &symbol, const Rational &by, Meter *meter) {
  MARBLE_TRY(exponent, add_within(ctx, symbol.args.front(), ctx.constant(by), meter));
  Symbol power{.kind = SymbolKind::power, .prime = symbol.prime};
  power.args = {exponent};
  return intern_symbol(ctx, std::move(power));
}

std::expected<Shifted, Error> shifted(Context &ctx, const Term &term, Meter *meter) {
  Shifted out{.coefficient = term.coefficient};
  // the coefficient's part in a prime joins the constant its power's exponent had
  const auto shift_at = [&](const Integer &prime, const Integer &constant) {
    const std::int64_t v = valuation(out.coefficient, prime);
    if (v != 0) {
      out.coefficient = times_prime_power(out.coefficient, prime, -v);
    }
    out.shifts.push_back(Shift{.prime = prime, .total = constant + Integer(v), .anchor = constant});
  };
  auto &remembered_bases = ctx.store().monomial_bases;
  if (const auto found = remembered_bases.find(term.monomial.value()); found != remembered_bases.end()) {
    out.base = MonomialId(found->second.base);
    out.shifts.reserve(found->second.constants.size());
    for (const auto &[prime, constant] : found->second.constants) {
      shift_at(prime, constant);
    }
    return out;
  }
  std::vector<Factor> factors(ctx.factors(term.monomial).begin(), ctx.factors(term.monomial).end());
  Context::Store::MonomialBase entry;
  for (Factor &factor : factors) {
    const Symbol &symbol = ctx.data(factor.symbol); // the arena is a deque: interning below keeps it valid
    if (!prime_power(ctx, symbol)) {
      continue;
    }
    if (factor.exponent != 1) {
      return internal_error("canonical_powers: a prime's power repeated in a monomial");
    }
    const Rational k = constant_term(ctx, symbol.args.front());
    entry.constants.emplace_back(symbol.prime, k.numerator());
    MARBLE_ASSIGN_OR_RETURN(factor.symbol, shifted_power(ctx, symbol, -k, meter));
  }
  marble::sort(entry.constants, [](const auto &a, const auto &b) { return a.first < b.first; });
  sort_canonically(ctx, factors);
  out.base = intern_monomial(ctx, std::move(factors));
  entry.base = out.base.value();
  for (const auto &[prime, constant] : entry.constants) {
    shift_at(prime, constant);
  }
  remembered_bases.memoize(term.monomial.value(), std::move(entry));
  return out;
}

// The term again: each power's exponent its base's with the shift; in an index value the shift index_shift finds from
// the total and the anchor (or 0), what is left of the total in the coefficient. Where none is decided, a term of index
// arithmetic keeps its own exponent (a sum of exponents each >= 0, so >= 0 itself, if not decided: its text reads back
// as the opaque power, the same value); a value becoming index (`every`) has no exponent known >= 0, so that is an
// undecided answer, error.domain, for the caller.
std::expected<Term, Error> unshifted(Context &ctx, const Shifted &term, Sort sort, bool every, Meter *meter) {
  std::vector<Factor> factors(ctx.factors(term.base).begin(), ctx.factors(term.base).end());
  Rational coefficient = term.coefficient;
  for (Factor &factor : factors) {
    const Symbol &symbol = ctx.data(factor.symbol);
    if (!prime_power(ctx, symbol)) {
      continue;
    }
    const auto shift = std::ranges::find(term.shifts, symbol.prime, &Shift::prime);
    if (shift == term.shifts.end()) {
      return internal_error("canonical_powers: a base's prime without its shift");
    }
    Integer by = shift->total;
    if (sort == Sort::index) {
      const std::array anchors = {shift->anchor, Integer(0),
                                  shift->total + Integer(static_cast<std::int64_t>(shift_room(coefficient)))};
      std::optional<Integer> s;
      MARBLE_ASSIGN_OR_RETURN(
          s, index_shift(ctx, symbol.args.front(), shift->total, anchors, meter != nullptr ? *meter : meter_of(ctx)));
      if (!s.has_value() && every) {
        return refuse_undecided("math.undecided-exponent",
                                std::format("cannot decide that {}^({}) has an exponent >= 0", symbol.prime.text(),
                                            ctx.text(symbol.args.front())));
      }
      if (!s.has_value()) {
        s = shift->anchor; // the term's own exponent, >= 0 as a sum of such: the coefficient keeps the rest
      }
      const std::optional<std::int64_t> left = (shift->total - *s).as_int64_safe_to_add(); // an anchor's distance
      if (!left.has_value() || std::cmp_greater(*left < 0 ? -*left : *left, kMostNumberBits)) {
        return internal_error("canonical_powers: an index value's coefficient past any number");
      }
      coefficient = times_prime_power(coefficient, symbol.prime, *left);
      by = *s;
    }
    MARBLE_ASSIGN_OR_RETURN(factor.symbol, shifted_power(ctx, symbol, Rational(by), meter));
  }
  sort_canonically(ctx, factors);
  return Term{.coefficient = coefficient, .monomial = intern_monomial(ctx, std::move(factors))};
}

// Whether b, after a in shift order, joins a's block: every prime's shift within kMergeShift of a's.
bool near(const Shifted &a, const Shifted &b) {
  for (std::size_t q = 0; q < a.shifts.size(); ++q) {
    if (abs(b.shifts[q].total - a.shifts[q].total) > Integer(static_cast<std::int64_t>(kMergeShift))) {
      return false;
    }
  }
  return true;
}

// One base's terms, merged in blocks of near shifts until no two are near: a block is one term, its value over its
// least shifts, whose valuations then join the shifts (a merge may make a part in p, 2^(n + 1) + 2^(n + 1) being
// 2^(n + 2)), and its anchor its members' least. Each pass that merges leaves fewer terms, so the passes end.
std::vector<Shifted> merged(std::vector<Shifted> group) {
  while (true) {
    marble::sort(group, [](const Shifted &a, const Shifted &b) {
      return std::ranges::lexicographical_compare(a.shifts, b.shifts,
                                                  [](const Shift &x, const Shift &y) { return x.total < y.total; });
    });
    std::vector<Shifted> out;
    bool changed = false;
    for (std::size_t i = 0; i < group.size();) {
      std::size_t j = i + 1;
      while (j < group.size() && near(group[j - 1], group[j])) {
        ++j;
      }
      if (j == i + 1) {
        out.push_back(std::move(group[i++]));
        continue;
      }
      changed = true;
      std::vector<Shift> least = group[i].shifts;
      for (std::size_t t = i + 1; t < j; ++t) {
        for (std::size_t q = 0; q < least.size(); ++q) {
          least[q].total = std::min(least[q].total, group[t].shifts[q].total);
          least[q].anchor = std::min(least[q].anchor, group[t].shifts[q].anchor);
        }
      }
      Rational value(0);
      for (std::size_t t = i; t < j; ++t) { // each step at most kMergeShift: the differences are small integers
        Rational c = group[t].coefficient;
        for (std::size_t q = 0; q < least.size(); ++q) {
          const std::optional<std::int64_t> up = (group[t].shifts[q].total - least[q].total).as_int64_safe_to_add();
          if (!up.has_value()) { // past the block's span, which near() keeps small: the terms stay as they are
            return group;
          }
          c = times_prime_power(c, least[q].prime, *up);
        }
        value += c;
      }
      if (!value.is_zero()) {
        Shifted block{.coefficient = value, .base = group[i].base};
        for (Shift &shift : least) {
          const std::int64_t v = valuation(block.coefficient, shift.prime);
          block.coefficient = times_prime_power(block.coefficient, shift.prime, -v);
          shift.total += Integer(v);
          block.shifts.push_back(std::move(shift));
        }
        out.push_back(std::move(block));
      }
      i = j;
    }
    group = std::move(out);
    if (!changed) {
      return group;
    }
  }
}

// A key of a term's base, built from its factors without interning anything: a prime's power by its prime and its
// exponent's terms but the constant. Terms that could merge have equal keys; equal keys of terms that cannot (a
// collision) only send the sum the long way, which is right either way.
std::uint64_t base_key(const Context &ctx, MonomialId m) {
  std::uint64_t key = 0x6B;
  for (const Factor &factor : ctx.factors(m)) {
    const Symbol &symbol = ctx.data(factor.symbol);
    if (!prime_power(ctx, symbol)) {
      key = hash_mix(hash_mix(key, factor.symbol.value()), factor.exponent);
      continue;
    }
    key = hash_mix(key, symbol.prime.hash());
    for (const Term &t : ctx.terms(symbol.args.front())) {
      if (!ctx.factors(t.monomial).empty()) {
        key = hash_mix(hash_mix(key, t.monomial.value()), t.coefficient.hash());
      }
    }
  }
  return key;
}

} // namespace

bool powers_canonical(const Context &ctx, std::span<const Term> terms) {
  // no coefficient has a part to give, and no two terms' bases are one (their keys apart)
  ankerl::unordered_dense::set<std::uint64_t> keys;
  for (const Term &term : terms) {
    if (!term.coefficient.is_zero() && has_prime_power(ctx, term.monomial) &&
        (valued(ctx, term) || !keys.insert(base_key(ctx, term.monomial)).second)) {
      return false;
    }
  }
  return true;
}

namespace {

// One side of a product by base: each term as shifted() reads it (a term without a prime's power is its own base,
// with no shift), the terms of one base together, in first-seen order.
struct SideByBase {
  struct Member {
    Shifted shifted;
    const Term *term;
  };
  std::vector<MonomialId> bases;
  std::vector<std::vector<Member>> members; // by base
};

std::expected<SideByBase, Error> group_by_base(Context &ctx, std::span<const Term> terms, Meter &meter) {
  SideByBase out;
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> where;
  for (const Term &term : terms) {
    Shifted s{.coefficient = term.coefficient, .base = term.monomial};
    if (has_prime_power(ctx, term.monomial)) {
      MARBLE_ASSIGN_OR_RETURN(s, shifted(ctx, term, &meter));
    }
    const auto [at, inserted] = where.try_emplace(s.base.value(), out.bases.size());
    if (inserted) {
      out.bases.push_back(s.base);
      out.members.emplace_back();
    }
    out.members[at->second].push_back(SideByBase::Member{.shifted = std::move(s), .term = &term});
  }
  return out;
}

// The primes a monomial has powers of, ascending (the order of a term's shifts).
std::vector<Integer> primes_of(const Context &ctx, MonomialId m) {
  std::vector<Integer> out;
  if (ctx.store().monomials[m.value()].has_power) {
    for (const Factor &factor : ctx.factors(m)) {
      const Symbol &symbol = ctx.data(factor.symbol);
      if (prime_power(ctx, symbol)) {
        out.push_back(symbol.prime);
      }
    }
  }
  marble::sort(out, [](const Integer &a, const Integer &b) { return a < b; });
  return out;
}

// The shift of `prime` among a term's shifts, or none.
const Shift *shift_of(std::span<const Shift> shifts, const Integer &prime) {
  const auto found = std::ranges::find(shifts, prime, &Shift::prime);
  return found == shifts.end() ? nullptr : &*found;
}

} // namespace

bool has_prime_power(const Context &ctx, std::span<const Term> terms) {
  return std::ranges::any_of(terms, [&](const Term &term) { return has_prime_power(ctx, term.monomial); });
}

bool has_part_in_a_power_prime(const Context &ctx, std::span<const Term> terms, const Integer &d) {
  const Rational number(d);
  return std::ranges::any_of(terms, [&](const Term &term) {
    return std::ranges::any_of(primes_of(ctx, term.monomial),
                               [&](const Integer &prime) { return valuation(number, prime) != 0; });
  });
}

std::expected<std::vector<Term>, Error> product_terms_by_base(Context &ctx, std::span<const Term> x,
                                                              std::span<const Term> y, Meter &meter) {
  MARBLE_TRY(xs, group_by_base(ctx, x, meter));
  MARBLE_TRY(ys, group_by_base(ctx, y, meter));
  std::vector<Term> out;
  std::vector<std::vector<Shifted>> groups; // by base, in first-seen order
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> group_of_base;
  const auto add_to_its_group = [&](Shifted s) {
    const auto [at, inserted] = group_of_base.try_emplace(s.base.value(), groups.size());
    if (inserted) {
      groups.emplace_back();
    }
    groups[at->second].push_back(std::move(s));
  };
  const Rational one(1);
  for (std::size_t i = 0; i < xs.bases.size(); ++i) {
    for (std::size_t j = 0; j < ys.bases.size(); ++j) {
      const std::size_t interned = ctx.store().monomials.size();
      MARBLE_TRY(base, monomial_product(ctx, xs.bases[i], ys.bases[j], meter));
      const std::vector<Integer> primes = primes_of(ctx, base.monomial);
      // Powers that cancel (2^n * 2^(-n)) leave a number where the pair's monomial is made, by the rule of a power
      // with a constant exponent: those pairs are made as multiply makes any pair.
      const auto keeps_every_power = [&](const Shifted &side) {
        return std::ranges::all_of(
            side.shifts, [&](const Shift &shift) { return std::ranges::find(primes, shift.prime) != primes.end(); });
      };
      const bool no_power_cancels =
          keeps_every_power(xs.members[i].front().shifted) && keeps_every_power(ys.members[j].front().shifted);
      for (const SideByBase::Member &s : xs.members[i]) {
        SaturatingCount row(0);
        for (const SideByBase::Member &t : ys.members[j]) {
          row = row + product_ops(s.shifted.coefficient, t.shifted.coefficient) + built_ops(s.shifted.coefficient) +
                built_ops(t.shifted.coefficient);
        }
        MARBLE_RETURN_IF_ERROR(meter.spend_ops(row, "a product"));
        for (const SideByBase::Member &t : ys.members[j]) {
          if (!no_power_cancels) {
            MARBLE_TRY(m, monomial_product(ctx, s.term->monomial, t.term->monomial, meter));
            Term pair{.coefficient = s.term->coefficient * t.term->coefficient * m.coefficient, .monomial = m.monomial};
            if (pair.coefficient.is_zero() || !has_prime_power(ctx, pair.monomial)) {
              out.push_back(std::move(pair));
            } else {
              Shifted pair_shifted{.coefficient = Rational(0), .base = pair.monomial};
              MARBLE_ASSIGN_OR_RETURN(pair_shifted, shifted(ctx, pair, &meter));
              add_to_its_group(std::move(pair_shifted));
            }
            continue;
          }
          Rational coefficient = s.shifted.coefficient * t.shifted.coefficient;
          if (base.coefficient != one) {
            coefficient *= base.coefficient;
          }
          if (primes.empty() || coefficient.is_zero()) {
            out.push_back(Term{.coefficient = std::move(coefficient), .monomial = base.monomial});
            continue;
          }
          Shifted pair{.coefficient = std::move(coefficient), .base = base.monomial};
          pair.shifts.reserve(primes.size());
          for (const Integer &prime : primes) {
            Integer anchor(0); // the constant the pair's power has: each side's, where it has that prime
            Integer total(0);  // and with it the coefficients' parts in the prime
            for (const Shifted *side : {&s.shifted, &t.shifted}) {
              if (const Shift *shift = shift_of(side->shifts, prime)) {
                anchor += shift->anchor;
                total += shift->total;
              }
            }
            const std::int64_t v = valuation(pair.coefficient, prime);
            if (v != 0) {
              pair.coefficient = times_prime_power(pair.coefficient, prime, -v);
              total += Integer(v);
            }
            pair.shifts.push_back(Shift{.prime = prime, .total = std::move(total), .anchor = anchor});
          }
          add_to_its_group(std::move(pair));
        }
      }
      MARBLE_RETURN_IF_ERROR(
          meter.spend_ops(SaturatingCount(ctx.store().monomials.size() - interned) * kStepOps, "a product"));
    }
  }
  for (std::vector<Shifted> &group : groups) {
    for (const Shifted &s : merged(std::move(group))) {
      Term term{.coefficient = Rational(0), .monomial = s.base};
      MARBLE_ASSIGN_OR_RETURN(term, unshifted(ctx, s, Sort::scalar, false, &meter));
      out.push_back(std::move(term));
    }
  }
  return out;
}

std::expected<std::vector<Term>, Error> canonical_powers(Context &ctx, std::vector<Term> terms, Sort sort, Meter *meter,
                                                         bool every) {
  if (!every && powers_canonical(ctx, terms)) {
    return terms; // the usual case: as they came, nothing built
  }
  std::vector<Term> out;
  std::vector<std::vector<Shifted>> groups;                    // by base, in first-seen order
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> by; // a base's group
  for (Term &term : terms) {
    if (term.coefficient.is_zero() || !has_prime_power(ctx, term.monomial)) {
      out.push_back(std::move(term));
      continue;
    }
    MARBLE_TRY(s, shifted(ctx, term, meter));
    const auto [at, inserted] = by.try_emplace(s.base.value(), groups.size());
    if (inserted) {
      groups.emplace_back();
    }
    groups[at->second].push_back(s);
  }
  for (std::vector<Shifted> &group : groups) {
    for (const Shifted &s : merged(std::move(group))) {
      MARBLE_TRY(term, unshifted(ctx, s, sort, every, meter));
      out.push_back(term);
    }
  }
  return out;
}

} // namespace marble::math::detail
