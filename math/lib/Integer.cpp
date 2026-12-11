#include "marble/math/Integer.h"

#include <algorithm>
#include <format>
#include <limits>
#include <span>

#include <flint/flint.h>
#include <flint/fmpz_factor.h>
#include <flint/ulong_extras.h>
#include <gmp.h>
#include <mpfr.h>

#include "Flint.h"
#include "Metered.h"
#include "marble/math/Hash.h"
#include "marble/math/Sorting.h"

namespace marble::math {

Integer::Integer(std::int64_t value) { fmpz_set_si(&value_, value); }

Integer Integer::from_natural(std::uint64_t value) {
  Integer out;
  fmpz_set_ui(out.raw(), value);
  return out;
}

std::expected<void, Error> Integer::decimal_within_budget(std::size_t significant, const Budget &budget) {
  // d significant digits are more than 3 (d - 1) bits (10 > 2^3)
  if (significant > 1 && 3 * (significant - 1) >= budget.number_bits) {
    return over_resource(
        "math.value-bits", knobName(Knob::number_bits), 3 * (significant - 1), budget.number_bits,
        std::format("a literal of {} digits has more than {} bits (the budget)", significant, budget.number_bits));
  }
  return {};
}

std::expected<Integer, Error> Integer::from_decimal(std::string_view text, const Budget &budget) {
  std::string_view digits = text;
  if (!digits.empty() && digits.front() == '-') {
    digits.remove_prefix(1);
  }
  if (digits.empty() || digits.find_first_not_of("0123456789") != std::string_view::npos) {
    return fail(ErrorCode::parse, std::format("'{}' is not a decimal integer", text));
  }
  // a literal past the budget is refused before the conversion, whose cost grows with the literal's length
  MARBLE_RETURN_IF_ERROR(
      decimal_within_budget(digits.size() - std::min(digits.find_first_not_of('0'), digits.size()), budget));
  const std::string copy(text); // fmpz_set_str needs a NUL-terminated string
  Integer result;
  if (fmpz_set_str(result.raw(), copy.c_str(), 10) != 0) {
    return fail(ErrorCode::parse, std::format("'{}' is not a decimal integer", text));
  }
  if (result.bits() > budget.number_bits) {
    return over_resource(
        "math.value-bits", knobName(Knob::number_bits), result.bits(), budget.number_bits,
        std::format("a literal of {} bits, more than {} bits (the budget)", result.bits(), budget.number_bits));
  }
  return result;
}

Integer::Integer(const Integer &other) { fmpz_init_set(&value_, &other.value_); }

Integer::Integer(Integer &&other) noexcept : value_(other.value_) { other.value_ = 0; }

Integer &Integer::operator=(const Integer &other) {
  fmpz_set(&value_, &other.value_);
  return *this;
}

Integer &Integer::operator=(Integer &&other) noexcept {
  fmpz_swap(&value_, &other.value_);
  return *this;
}

Integer::~Integer() { fmpz_clear(&value_); }

int Integer::sign() const { return fmpz_sgn(&value_); }

std::optional<std::int64_t> Integer::as_int64_safe_to_add() const {
  // |a|, |b| < 2^62 give |a ± b| < 2^63: one bit fewer than int64's magnitude bits
  constexpr std::uint64_t kSafeBits = std::numeric_limits<std::int64_t>::digits - 1;
  if (bits() > kSafeBits) {
    return std::nullopt;
  }
  return static_cast<std::int64_t>(fmpz_get_si(&value_));
}

std::optional<std::int64_t> Integer::as_int64_safe_to_negate() const {
  // |value| <= 2^63 - 1: every int64 but -2^63, whose negation is none
  if (bits() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::digits)) {
    return std::nullopt;
  }
  return static_cast<std::int64_t>(fmpz_get_si(&value_));
}

std::optional<std::uint64_t> Integer::as_natural_at_most(std::uint64_t most) const {
  if (sign() < 0 || fmpz_abs_fits_ui(&value_) == 0) {
    return std::nullopt;
  }
  const std::uint64_t value = fmpz_get_ui(&value_);
  return value <= most ? std::optional(value) : std::nullopt;
}

std::uint64_t Integer::bits() const { return fmpz_bits(&value_); }

SaturatingCount count_of(const Integer &a) {
  constexpr std::uint64_t kWord = 64;
  if (a.bits() > 2 * kWord) {
    return SaturatingCount::pastAnyBudget();
  }
  const Integer magnitude = abs(a); // of 128 bits at most: two words
  Integer high;
  Integer low;
  fmpz_tdiv_q_2exp(high.raw(), magnitude.raw(), kWord);
  fmpz_fdiv_r_2exp(low.raw(), magnitude.raw(), kWord);
  constexpr std::uint64_t kHalfWord = std::uint64_t{1} << 32U;
  return (SaturatingCount(fmpz_get_ui(high.raw())) * kHalfWord * kHalfWord) + fmpz_get_ui(low.raw());
}

std::string Integer::text() const {
  char *raw = fmpz_get_str(nullptr, 10, &value_);
  std::string out = raw;
  flint_free(raw); // NOLINT(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): FLINT's allocation
  return out;
}

double Integer::to_double() const {
  // Binary64 represents every integer through this magnitude. C++ [conv.fpint]
  // requires the exact result there, so the conversion needs no MPFR rounding.
  constexpr auto lastConsecutive =
      static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(std::numeric_limits<double>::digits));
  if (!COEFF_IS_MPZ(value_) && value_ >= -lastConsecutive && value_ <= lastConsecutive) {
    return static_cast<double>(value_);
  }
  mpz_t z;
  mpz_init(z);
  fmpz_get_mpz(z, &value_);
  mpfr_t x;
  mpfr_init2(x, std::numeric_limits<double>::digits);
  mpfr_set_z(x, z, MPFR_RNDN);
  const double out = mpfr_get_d(x, MPFR_RNDN);
  mpfr_clear(x);
  mpz_clear(z);
  return out;
}

// Mixing the limbs one by one keeps values in an arithmetic relation apart (a residue would let a + k p collide with
// a). FLINT keeps one form of each value, inline below 2^62, so equal values hash alike.
std::uint64_t Integer::hash() const { return detail::hash_fmpz(value_); }

std::uint64_t detail::hash_fmpz(const fmpz &value) {
  if (!COEFF_IS_MPZ(value)) {
    return hash_mix(0x5B, static_cast<std::uint64_t>(value));
  }
  const mpz_srcptr z = COEFF_TO_PTR(value);
  const std::size_t size = mpz_size(z);
  std::uint64_t seed = hash_mix(0x6D, 2 * size + (mpz_sgn(z) < 0 ? 1 : 0)); // the length and the sign
  for (const mp_limb_t limb : std::span(mpz_limbs_read(z), size)) {
    seed = hash_mix(seed, limb);
  }
  return seed;
}

Integer &Integer::operator+=(const Integer &other) {
  fmpz_add(&value_, &value_, &other.value_);
  return *this;
}

Integer &Integer::operator-=(const Integer &other) {
  fmpz_sub(&value_, &value_, &other.value_);
  return *this;
}

Integer &Integer::operator*=(const Integer &other) {
  fmpz_mul(&value_, &value_, &other.value_);
  return *this;
}

Integer operator-(const Integer &a) {
  Integer out;
  fmpz_neg(out.raw(), a.raw());
  return out;
}

bool operator==(const Integer &a, const Integer &b) { return fmpz_equal(a.raw(), b.raw()) != 0; }

std::strong_ordering operator<=>(const Integer &a, const Integer &b) { return fmpz_cmp(a.raw(), b.raw()) <=> 0; }

Integer abs(const Integer &a) {
  Integer out;
  fmpz_abs(out.raw(), a.raw());
  return out;
}

Integer gcd(const Integer &a, const Integer &b) {
  Integer out;
  fmpz_gcd(out.raw(), a.raw(), b.raw());
  return out;
}

Integer lcm(const Integer &a, const Integer &b) {
  Integer out;
  fmpz_lcm(out.raw(), a.raw(), b.raw());
  return out;
}

Integer divexact(const Integer &a, const Integer &b) {
  Integer out;
  fmpz_divexact(out.raw(), a.raw(), b.raw());
  return out;
}

bool divides(const Integer &b, const Integer &a) { return fmpz_divisible(a.raw(), b.raw()) != 0; }

std::optional<Integer> exact_root(const Integer &n, const Integer &q) {
  if (n.sign() < 0 || q.sign() <= 0) {
    return std::nullopt;
  }
  if (n <= Integer(1)) {
    return n;
  }
  const std::optional<std::uint64_t> k = q.as_natural_at_most(n.bits());
  if (!k.has_value()) {
    return std::nullopt;
  }
  Integer root;
  fmpz_root(root.raw(), n.raw(), static_cast<slong>(*k));
  Integer back;
  fmpz_pow_ui(back.raw(), root.raw(), static_cast<ulong>(*k));
  return back == n ? std::optional<Integer>(root) : std::nullopt;
}

std::expected<Integer, Error> pow(const Integer &base, std::uint64_t exponent, const Budget &budget) {
  if (base.bits() <= 1) { // 0, 1 or -1: the power is 0, 1 or -1 for every exponent
    if (exponent == 0) {
      return Integer(1);
    }
    if (base.sign() < 0) {
      return Integer(exponent % 2 == 0 ? 1 : -1);
    }
    return base;
  }
  // Refused at once where even the fewest bits pass the budget; else built, at most bits(base) / (bits(base) - 1) <= 2
  // times the budget, and refused where it passes.
  if (const SaturatingCount fewest = fewest_power_bits(base, exponent); fewest.exceeds(budget.number_bits)) {
    return over_resource("math.value-bits", knobName(Knob::number_bits),
                         fewest.atMost(std::numeric_limits<std::uint64_t>::max()), budget.number_bits,
                         std::format("{}^{} would have more than {} bits (the budget)",
                                     base.sign() < 0 ? "(" + base.text() + ")" : base.text(), exponent,
                                     budget.number_bits),
                         std::nullopt, BudgetRemedy::forCount(knobName(Knob::number_bits), budget.number_bits, fewest));
  }
  Integer out;
  fmpz_pow_ui(out.raw(), base.raw(), static_cast<ulong>(exponent));
  if (out.bits() > budget.number_bits) {
    return over_resource(
        "math.value-bits", knobName(Knob::number_bits), out.bits(), budget.number_bits,
        std::format("{}^{} has more than {} bits (the budget)", base.text(), exponent, budget.number_bits));
  }
  return out;
}

SaturatingCount most_power_bits(const Integer &base, SaturatingCount k) { return k * base.bits(); }

SaturatingCount fewest_power_bits(const Integer &base, std::uint64_t k) {
  if (base.bits() <= 1) { // 0, 1 and −1 keep their sizes at every power; for 0 the formula below would underflow
    return SaturatingCount(base.bits());
  }
  return (SaturatingCount(k) * (base.bits() - 1)) + 1;
}

Integer fewest_power_bits(const Integer &base, const Integer &k) {
  const auto bits = static_cast<std::int64_t>(base.bits());
  return bits <= 1 ? Integer(bits) : k * Integer(bits - 1) + Integer(1);
}

Valuation remove_prime(const Integer &a, const Integer &p) {
  Valuation out;
  out.exponent = fmpz_remove(out.rest.raw(), a.raw(), p.raw());
  return out;
}

std::expected<std::vector<PrimePower>, Error> detail::prime_factors_with_limit(const Integer &a, std::uint64_t steps,
                                                                               std::string_view resource,
                                                                               std::uint64_t *spent) {
  if (a < Integer(2)) {
    return fail(ErrorCode::misuse,
                std::format("only an integer >= 2 has a factorization into primes, not {}", a.text()));
  }
  std::vector<PrimePower> out;
  Integer rest = a;
  const ulong *primes = n_primes_arr_readonly(FLINT_FACTOR_TRIAL_PRIMES); // the primes below 2^16
  std::uint64_t work = 0;
  for (ulong i = 0; i < FLINT_FACTOR_TRIAL_PRIMES && fmpz_abs_fits_ui(rest.raw()) == 0; ++i) {
    work += fmpz_size(rest.raw());
    if (work > steps) {
      break;
    }
    if (fmpz_divisible_ui(rest.raw(), primes[i]) != 0) {
      PrimePower part{.prime = Integer(static_cast<std::int64_t>(primes[i]))};
      part.exponent = fmpz_remove(rest.raw(), rest.raw(), part.prime.raw());
      out.push_back(std::move(part));
    }
  }
  if (spent != nullptr) {
    *spent += work;
  }
  if (work > steps) {
    return over_resource(
        "math.work", resource, work, steps,
        std::format("splitting a {}-bit integer into primes needs more than {} steps (the budget)", a.bits(), steps));
  }
  if (fmpz_abs_fits_ui(rest.raw()) == 0) {
    return refuse_undecided("math.unsplit-factor",
                            std::format("a {}-bit integer has a factor of {} bits without a prime below 2^16, which is "
                                        "not split into primes",
                                        a.bits(), rest.bits()));
  }
  // What remains has no prime below the last one tried, so its primes come after those found.
  fmpz_factor_t factors;
  fmpz_factor_init(factors);
  fmpz_factor(factors, rest.raw());
  const std::size_t found = out.size();
  for (slong i = 0; i < factors->num; ++i) {
    PrimePower part{.exponent = factors->exp[i]};
    fmpz_set(part.prime.raw(), factors->p + i);
    out.push_back(std::move(part));
  }
  fmpz_factor_clear(factors);
  marble::sort(out.begin() + static_cast<std::ptrdiff_t>(found), out.end(),
               [](const PrimePower &x, const PrimePower &y) { return x.prime < y.prime; });
  return out;
}

std::expected<std::vector<PrimePower>, Error> prime_factors(const Integer &a, const Budget &budget,
                                                            std::uint64_t *spent) {
  return detail::prime_factors_with_limit(a, budget.compilation_steps, knobName(Knob::compilation_steps), spent);
}

std::uint64_t register_width(const Integer &m) { return m.sign() > 0 ? (m - Integer(1)).bits() : 0; }
std::uint64_t trailing_zeros(const Integer &k) { return k.is_zero() ? 0 : fmpz_val2(k.raw()); }
std::uint64_t popcount(const Integer &k) { return fmpz_popcnt(abs(k).raw()); }
bool bit(const Integer &k, std::uint64_t i) { return fmpz_tstbit(k.raw(), i) != 0; }

Integer modulo_power2(const Integer &k, std::uint64_t w) {
  Integer out;
  fmpz_fdiv_r_2exp(out.raw(), k.raw(), w);
  return out;
}

Integer power2(std::uint64_t k) {
  Integer out(1);
  fmpz_mul_2exp(out.raw(), out.raw(), k);
  return out;
}

Integer power_modulo(const Integer &base, const Integer &exponent, const Integer &modulus) {
  const Integer m = abs(modulus);
  Integer reduced;
  fmpz_fdiv_r(reduced.raw(), base.raw(), m.raw());
  Integer out;
  fmpz_powm(out.raw(), reduced.raw(), exponent.raw(), m.raw());
  return out;
}

} // namespace marble::math
