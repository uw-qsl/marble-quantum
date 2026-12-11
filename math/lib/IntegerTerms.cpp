// Terms over integer atoms (IntegerTerms.h): a value's terms read as integers by their form, for the index reader and
// the folds that need a value an integer (Integrality.cpp, Symbols.cpp).

#include <array>
#include <map>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include "Cost.h"
#include "IntegerTerms.h"
#include "Predicates.h"
#include "marble/math/Denotation.h"

namespace marble::math::detail {

std::expected<std::optional<Integer>, Error> index_shift(Context &ctx, PolyId m, const Integer &t,
                                                         std::span<const Integer> anchors, Meter &meter) {
  Context::Store &store = ctx.store();
  const auto decided = [&](const Integer &s) -> std::expected<bool, Error> {
    MARBLE_TRY(shifted, add_within(ctx, m, ctx.constant(Rational(s)), &meter));
    if (const auto found = store.shift_decisions.find(shifted.value()); found != store.shift_decisions.end()) {
      return found->second;
    }
    MARBLE_TRY(answer, proved_nonneg(ctx, shifted, meter));
    store.shift_decisions.memoize(shifted.value(), answer);
    return answer;
  };
  MARBLE_TRY(first, decided(t));
  if (first) {
    return t;
  }
  for (const Integer &anchor : anchors) {
    if (anchor <= t) {
      continue;
    }
    MARBLE_TRY(at, decided(anchor));
    if (!at) {
      continue;
    }
    Integer lo = t;      // undecided
    Integer hi = anchor; // decided
    while (hi - lo > Integer(1)) {
      const Integer mid = lo + denotation::div(hi - lo, Integer(2));
      MARBLE_TRY(here, decided(mid));
      (here ? hi : lo) = mid;
    }
    return hi;
  }
  return std::nullopt;
}

std::uint64_t shift_room(const Rational &c) { // a number in memory: its bits and a word more are far below 2^63
  return c.numerator_bits() + c.denominator_bits() + kMergeShift;
}

// p's terms as integers, or nullopt where p is not one by its form. A prime's power p^(M + k) to the e-th is the one
// atom p^(eM + s), s by index_shift for the coefficient's valuation and ek together, an integer as decided, and the
// coefficient keeps c p^(ek - s): 2^(n - 1) is an integer on n >= 1, and n (n + 1) / 2 * 2^n, written
// n^2 * 2^(n - 1) + n * 2^(n - 1), on n >= 0 with the atom 2^n and the coefficients 1/2. A parameter's power d^M is
// one where eM >= 0 is decided (a Laurent power otherwise). Every other atom is an index value's, an integer; a scalar
// one gives nullopt. The terms are a polynomial's (the arena never moves what it holds) or the caller's own.
std::expected<std::optional<std::vector<IntegerTerm>>, Error> integer_terms(Context &ctx, std::span<const Term> terms,
                                                                            Meter &meter) {
  std::map<std::tuple<std::uint32_t, std::uint32_t, Integer>, std::uint32_t> keys;
  const auto key = [&](std::uint32_t symbol, std::uint32_t e, const Integer &v) {
    return keys.try_emplace({symbol, e, v}, static_cast<std::uint32_t>(keys.size())).first->second;
  };
  std::vector<IntegerTerm> out;
  for (const Term &term : terms) {
    IntegerTerm integers{.coefficient = term.coefficient};
    for (const Factor &factor : ctx.factors(term.monomial)) {
      const Symbol &data = ctx.data(factor.symbol); // the arena never moves what it holds
      if (data.kind != SymbolKind::power) {
        if (symbol_sort(ctx, data) == Sort::scalar) {
          return std::nullopt;
        }
        integers.unknowns.emplace_back(key(factor.symbol.value(), 0, Integer(0)), factor.exponent);
        continue;
      }
      // A parameter's power takes no valuation: its base is a value, not a number. A prime's power p^(M + k) is the
      // atom p^M, its constant k with the coefficient's valuation (the constants live in the exponents): the shift s
      // is found for them together, and what is left, p^(k - s), joins the coefficient where it is near (a far one
      // would be a number whose size is a constant's value: no integer by its form, 2^(n - 5000) on n >= 0).
      const bool prime_base = data.name.empty();
      const Integer &prime = data.prime;
      if (const std::optional<Rational> fixed = ctx.constant_value(data.args.front());
          prime_base && fixed.has_value()) {
        // past any number (power_of): an atom
        if (fixed->sign() < 0) {
          return std::nullopt; // 2^(-k): a fraction
        }
        integers.unknowns.emplace_back(key(factor.symbol.value(), 0, Integer(0)), factor.exponent);
        continue;
      }
      MARBLE_TRY(scaled, scale(ctx, data.args.front(), Rational(static_cast<std::int64_t>(factor.exponent)), &meter));
      const Rational k = prime_base ? constant_term(ctx, scaled) : Rational(0);
      MARBLE_TRY(stripped_exponent, sub_within(ctx, scaled, ctx.constant(k), &meter));
      const Integer constant = k.numerator();
      const Integer v = prime_base ? Integer(valuation(integers.coefficient, prime)) + constant : Integer(0);
      // what is left is no larger than the coefficient's own size and a word (a far constant is no integer by its
      // form: 2^(n - 5000) on n >= 0), which still lets C(n, 70) * 2^n, whose 1/70! holds 2^-67, read as an integer
      const Integer room(static_cast<std::int64_t>(shift_room(integers.coefficient)));
      // a parameter's base has no valuation to take a shift: d^(L - 1) is 1/d at L = 0, so only eM >= 0 as it stands
      const std::array anchors = {Integer(0), v + room};
      MARBLE_TRY(s, index_shift(ctx, stripped_exponent, v,
                                prime_base ? std::span<const Integer>(anchors) : std::span<const Integer>(), meter));
      const std::optional<std::int64_t> near = s.has_value() ? (constant - *s).as_int64_safe_to_add() : std::nullopt;
      if (!near.has_value() || abs(constant - *s) > room) {
        return std::nullopt;
      }
      if (*near != 0) {
        integers.coefficient = times_prime_power(integers.coefficient, prime, *near);
      }
      SymbolId stripped = factor.symbol; // the atom p^M, one for every constant
      if (prime_base && !k.is_zero()) {
        Symbol power{.kind = SymbolKind::power, .prime = prime};
        power.args = {stripped_exponent};
        stripped = intern_symbol(ctx, std::move(power));
      }
      integers.unknowns.emplace_back(key(stripped.value(), factor.exponent, *s), 1);
    }
    out.push_back(std::move(integers));
  }
  return out;
}

} // namespace marble::math::detail
