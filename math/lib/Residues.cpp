// Residues of constants too large to write out (Residues.h): powers by modular exponentiation, quotients through a
// widened modulus, both memoized so shared subterms are reduced once.

#include "marble/math/TraversalFrame.h"

#include "Residues.h"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

#include "Cost.h"
#include "marble/math/Denotation.h"

namespace marble::math::detail {

std::expected<Integer, Error> power_residue(const Integer &base, const Integer &k, const Integer &m, Meter &meter) {
  const Integer modulus = abs(m);
  // the base reduced mod |m| once, then square-and-multiply: two products mod |m| per bit of k, each charged at least
  // one step
  const SaturatingCount product = product_ops(limbs(modulus.bits()), limbs(modulus.bits()));
  const SaturatingCount step = product.exceeds(0) ? product : SaturatingCount(1);
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(
      division_ops(limbs(base.bits()), limbs(modulus.bits())) + (step * k.bits() * 2), "a power's residue"));
  return power_modulo(base, k, modulus); // which reduces the base
}

namespace {

// A division of a number of `bits` bits by one word: what reducing it modulo a word costs.
SaturatingCount word_division_ops(std::uint64_t bits) { return division_ops(limbs(bits), 1); }
// a mod m for a word m >= 1, which the caller has charged (word_division_ops).
std::uint64_t word_remainder(const Integer &a, std::uint64_t m) {
  return denotation::mod(a, Integer::from_natural(m)).as_natural_at_most(m).value_or(0);
}

} // namespace

std::expected<std::uint64_t, Error> residue(const Integer &n, Meter &meter) {
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(word_division_ops(n.bits()), "a residue"));
  return word_remainder(n, kResiduePrime);
}

std::expected<std::optional<std::uint64_t>, Error> residue(const Rational &q, Meter &meter) {
  // both parts charged by their sizes before either is copied out of q
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(word_division_ops(q.numerator_bits()) + word_division_ops(q.denominator_bits()), "a residue"));
  const std::uint64_t denominator = q.is_integer() ? 1 : word_remainder(q.denominator(), kResiduePrime);
  if (denominator == 0) {
    return std::nullopt; // the prime divides it: no inverse
  }
  const std::uint64_t numerator = word_remainder(q.numerator(), kResiduePrime);
  return std::optional(residue_product(numerator, residue_inverse(denominator)));
}

std::expected<std::uint64_t, Error> residue_power(std::uint64_t base, const Integer &exponent, Meter &meter) {
  if (const std::optional<std::uint64_t> small = exponent.as_natural_at_most(UINT64_MAX); small.has_value()) {
    return residue_power(base, *small);
  }
  if (base == 0) {
    return 0;
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(word_division_ops(exponent.bits()), "a residue"));
  return residue_power(base, word_remainder(exponent, kResiduePrime - 1));
}

namespace {

// Whether a has the shape constant_residue handles: integer coefficients times prime powers at natural constant
// exponents, and quotients div(x, d) of such x by nonzero integers d. Each dividend is visited once (`seen`), so a
// parameter or variable anywhere is rejected in one linear pass, before any residue is computed.
bool constant_atoms(const Context &ctx, PolyId a, std::set<std::uint32_t> &seen) {
  using Walk = TraversalFrame<PolyId, bool>;
  return Walk::run(a, [&](PolyId value) -> Walk {
    if (!seen.insert(value.value()).second) {
      co_return true;
    }
    for (const Term &term : ctx.terms(value)) {
      if (!term.coefficient.is_integer()) {
        co_return false;
      }
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &data = ctx.data(factor.symbol);
        if (data.kind == SymbolKind::power && data.name.empty()) {
          const std::optional<Rational> e = ctx.constant_value(data.args.front());
          if (!e.has_value() || e->sign() < 0) {
            co_return false;
          }
          continue;
        }
        if (data.kind != SymbolKind::opaque || data.op != OpaqueOp::div || data.args.size() != 2) {
          co_return false;
        }
        const std::optional<Rational> d = ctx.constant_value(data.args[1]);
        if (!d.has_value() || !d->is_integer() || d->is_zero() || !(co_await data.args[0])) {
          co_return false;
        }
      }
    }
    co_return true;
  });
}

// The residues of one constant, memoized by dividend and modulus, so a dividend shared by several quotients is reduced
// once per modulus (x div 3 + x div 5, nested D times, takes O(D^2) residues, not 2^D).
class Residues {
public:
  Residues(const Context &ctx, Meter &meter) : ctx_(ctx), meter_(meter) {}

  // a mod modulus, for modulus > 0 and an a that constant_atoms accepted.
  std::expected<Integer, Error> of(PolyId a, const Integer &modulus) {
    struct Request {
      PolyId value;
      Integer modulus;
    };
    using Walk = TraversalFrame<Request, std::expected<Integer, Error>>;
    return Walk::run(Request{.value = a, .modulus = modulus}, [this](Request request) -> Walk {
      const auto key = std::pair(request.value.value(), request.modulus);
      if (const auto found = memo_.find(key); found != memo_.end()) {
        co_return found->second;
      }
      Integer sum;
      for (const Term &term : ctx_.terms(request.value)) {
        MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(1 + ctx_.factors(term.monomial).size(), "a constant's residue"));
        Integer residue = denotation::mod(term.coefficient.numerator(), request.modulus);
        for (const Factor &factor : ctx_.factors(term.monomial)) {
          const Symbol &data = ctx_.data(factor.symbol);
          const Integer times(static_cast<std::int64_t>(factor.exponent));
          Integer base; // the factor's symbol mod the modulus, raised to k
          Integer k = times;
          // constant_atoms guaranteed this constant: a prime's natural exponent or a quotient's nonzero integer divisor
          const std::optional<Rational> constant =
              ctx_.constant_value(data.kind == SymbolKind::power ? data.args.front() : data.args[1]);
          if (!constant.has_value()) {
            co_return internal_error(
                "constant_residue: a constant past any number has constant exponents and divisors");
          }
          if (data.kind == SymbolKind::power) {
            base = data.prime;
            k = constant->numerator() * times;
          } else { // x div d = (x - r) / d, r = x mod d: x mod |d| m decides it mod m, and r = (x mod |d| m) mod d
            const Integer &d = constant->numerator();
            MARBLE_CO_TRY(wide, (co_await Request{.value = data.args[0], .modulus = abs(d) * request.modulus}));
            base = divexact(wide - denotation::mod(wide, d), d);
          }
          MARBLE_CO_TRY(power, power_residue(base, k, request.modulus, meter_));
          residue = denotation::mod(residue * power, request.modulus);
        }
        sum = denotation::mod(sum + residue, request.modulus);
      }
      memo_.emplace(key, sum);
      co_return sum;
    });
  }

private:
  const Context &ctx_;
  Meter &meter_;
  std::map<std::pair<std::uint32_t, Integer>, Integer> memo_;
};

} // namespace

std::expected<std::optional<Integer>, Error> constant_residue(const Context &ctx, PolyId a, const Integer &m,
                                                              Meter &meter) {
  std::set<std::uint32_t> seen;
  if (!constant_atoms(ctx, a, seen)) {
    return std::nullopt;
  }
  Residues residues(ctx, meter);
  MARBLE_TRY(out, residues.of(a, abs(m)));
  return denotation::mod(out, m); // a mod |m| determines a mod m, which takes m's sign
}

} // namespace marble::math::detail
