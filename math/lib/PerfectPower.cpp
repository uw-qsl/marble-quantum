// An integer's largest perfect power (ExactNumbers.h), in time near-linear in its bits, its work counted as it goes.

#include <algorithm>
#include <bit>
#include <optional>

#include <gmp.h> // before FLINT's header, which declares its mpz functions only after it

#include <flint/fmpz.h>
#include <flint/ulong_extras.h>

#include "Cost.h"
#include "ExactNumbers.h"

namespace marble::math::detail {
namespace {

// A candidate root r of u is checked by r^p ≡ u modulo this word prime, 2^61 − 1, before r^p is built: a wrong one
// costs no power of u's size (a false match, at odds of about p in 2^61, costs only that power).
constexpr ulong kRootCheckPrime = (ulong{1} << 61U) - 1;
constexpr unsigned kWordBits = 64;

// x^e mod 2^64, by squaring in the word's own wrapping arithmetic.
std::uint64_t word_power(std::uint64_t x, ulong e) {
  std::uint64_t out = 1;
  for (; e != 0; e >>= 1U, x *= x) {
    if ((e & 1U) != 0) {
      out *= x;
    }
  }
  return out;
}

// 2^k.
Integer two_to(ulong k) {
  Integer out(1);
  fmpz_mul_2exp(out.raw(), out.raw(), k);
  return out;
}

// The search on one odd integer u ≥ 3: u, its residue mod kRootCheckPrime and its low word, and the work so far.
struct Search {
  Integer u;
  ulong residue = 0;
  std::uint64_t low = 0;
  SaturatingCount ops{0};

  void set(Integer value) {
    u = std::move(value);
    residue = fmpz_fdiv_ui(u.raw(), kRootCheckPrime);
    Integer word;
    fmpz_fdiv_r_2exp(word.raw(), u.raw(), kWordBits);
    low = fmpz_get_ui(word.raw());
    ops = ops + (SaturatingCount(limbs(u.bits())) * 2);
  }

  [[nodiscard]] SaturatingCount products(std::uint64_t times) const {
    const std::uint64_t l = limbs(u.bits());
    return product_ops(l, l) * times;
  }

  // Whether u is r^e for some e ≥ 2: GMP's test (Bernstein's method), near-linear in u's bits.
  bool is_power() {
    ops = ops + products(std::bit_width(limbs(u.bits())));
    mpz_t m;
    mpz_init(m);
    fmpz_get_mpz(m, u.raw());
    const bool out = mpz_perfect_power_p(m) != 0;
    mpz_clear(m);
    return out;
  }

  // u's p-th root for a prime p, where it has one. p = 2 by the square test. An odd p by u's 2-adic root: the odd r <
  // 2^k, k = ⌈bits(u)/p⌉ + 1, with r^p ≡ u (mod 2^k) is the only one (x ↦ x^p permutes the odd residues), so it is the
  // root where there is one, which is odd and below 2^k. Newton's iteration on u·y^p = 1, y ← y + y·(1 − u·y^p)/p,
  // doubles the bits y is right in from y = 1 (mod 2), and r = u·y^(p−1): O(M(k)·log p), in a word's arithmetic where k
  // fits one. Checked mod the word prime, then by its power.
  std::optional<Integer> root(ulong p) {
    Integer r;
    if (p == 2) {
      ops = ops + products(2);
      if (fmpz_is_square(u.raw()) == 0) {
        return std::nullopt;
      }
      fmpz_sqrt(r.raw(), u.raw());
      return r;
    }
    const auto log_p = static_cast<std::uint64_t>(std::bit_width(p));
    const ulong k = (u.bits() + p - 1) / p + 1;
    if (k <= kWordBits) {
      ops = ops + (SaturatingCount(log_p) * kWordRootOps);
      std::uint64_t inverse = p; // p⁻¹ mod 2^64: right in 3 bits (p² ≡ 1 mod 8), each step doubling them
      for (int i = 0; i < 5; ++i) {
        inverse *= 2 - p * inverse;
      }
      std::uint64_t y = 1;
      for (unsigned bits = 1; bits < kWordBits; bits *= 2) {
        y += y * (1 - low * word_power(y, p)) * inverse;
      }
      std::uint64_t word = low * word_power(y, p - 1);
      if (k < kWordBits) {
        word &= (std::uint64_t{1} << k) - 1;
      }
      fmpz_set_ui(r.raw(), word);
    } else {
      const std::uint64_t l = limbs(k);
      ops = ops + kRootFixedOps + (product_ops(l, l) * (3 * log_p));
      Integer y(1);
      Integer inverse; // p⁻¹ mod 2^k, so mod each 2^m below
      Integer s;
      Integer t;
      fmpz_set_ui(t.raw(), p);
      fmpz_invmod(inverse.raw(), t.raw(), two_to(k).raw());
      for (ulong m = 1; m < k;) {
        m = std::min(2 * m, k);
        fmpz_powm_ui(s.raw(), y.raw(), p, two_to(m).raw());
        fmpz_fdiv_r_2exp(t.raw(), u.raw(), m);
        fmpz_mul(s.raw(), s.raw(), t.raw()); // u·y^p
        fmpz_neg(s.raw(), s.raw());
        fmpz_add_ui(s.raw(), s.raw(), 1);
        fmpz_mul(s.raw(), s.raw(), y.raw());
        fmpz_fdiv_r_2exp(s.raw(), s.raw(), m);
        fmpz_addmul(y.raw(), s.raw(), inverse.raw());
        fmpz_fdiv_r_2exp(y.raw(), y.raw(), m);
      }
      fmpz_powm_ui(s.raw(), y.raw(), p - 1, two_to(k).raw());
      fmpz_fdiv_r_2exp(t.raw(), u.raw(), k);
      fmpz_mul(r.raw(), s.raw(), t.raw());
      fmpz_fdiv_r_2exp(r.raw(), r.raw(), k);
    }
    const ulong check = n_powmod2_ui_preinv(fmpz_fdiv_ui(r.raw(), kRootCheckPrime), p, kRootCheckPrime,
                                            n_preinvert_limb(kRootCheckPrime));
    if (check != residue) {
      return std::nullopt;
    }
    ops = ops + products(log_p);
    Integer back;
    fmpz_pow_ui(back.raw(), r.raw(), p);
    return back == u ? std::optional(r) : std::nullopt;
  }
};

} // namespace

// GMP's test first, which tells most numbers no power at once. An even f = 2^v·u is r^d only for d | v with u a d-th
// power: each prime of v, u's root taken as often as both allow. An odd f's exponent is its primes' product, each found
// by the primes below its bits in turn (a prime that fails for f fails for its roots: f = s^p with s = w^q is a q-th
// power), each root checked mod a word prime first: Σ_p M(n/p)·log p for n bits, near-linear. FLINT's
// fmpz_is_perfect_power grows as n², which is why it is not used here.
PerfectPower perfect_power(const Integer &f) {
  const auto v = static_cast<ulong>(fmpz_val2(f.raw()));
  Search search;
  search.set(f);
  if (!search.is_power()) {
    return PerfectPower{.root = f, .exponent = 1, .ops = search.ops};
  }
  Integer odd;
  fmpz_tdiv_q_2exp(odd.raw(), f.raw(), v);
  if (odd == Integer(1)) {
    return PerfectPower{.root = Integer(2), .exponent = v, .ops = search.ops};
  }
  search.set(std::move(odd));
  std::uint64_t exponent = 1;
  if (v > 0) {
    n_factor_t primes;
    n_factor_init(&primes);
    n_factor(&primes, v, 1);
    for (int i = 0; i < primes.num; ++i) {
      for (int j = 0; j < primes.exp[i]; ++j) {
        std::optional<Integer> r = search.root(primes.p[i]);
        if (!r) {
          break;
        }
        search.set(*std::move(r));
        exponent *= primes.p[i];
      }
    }
    PerfectPower out{.root = Integer(), .exponent = exponent, .ops = search.ops};
    fmpz_mul_2exp(out.root.raw(), search.u.raw(), v / exponent);
    return out;
  }
  n_primes_t primes;
  n_primes_init(primes);
  for (ulong p = n_primes_next(primes); p < search.u.bits();) {
    if (std::optional<Integer> r = search.root(p)) {
      search.set(*std::move(r));
      exponent *= p;
      if (!search.is_power()) {
        break;
      }
    } else {
      p = n_primes_next(primes);
    }
  }
  n_primes_clear(primes);
  return PerfectPower{.root = search.u, .exponent = exponent, .ops = search.ops};
}

} // namespace marble::math::detail
