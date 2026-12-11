#pragma once

// Canonical monomials and power symbols (Monomial.cpp, PowerSymbols.cpp), for the operations that build them. Internal
// to math/lib.

#include <compare>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "Store.h"

namespace marble::math::detail {

// A canonical monomial and the number its prime powers with constant exponents became (Monomial.cpp).
struct CanonicalMonomial {
  Rational coefficient;
  MonomialId monomial;
};
// A prime's powers merge to one power, their exponents added, constants and all (or to a number where the sum is a
// constant); a parameter's merged exponent is decided >= 0 under `meter`.
std::expected<CanonicalMonomial, Error> canonical_monomial(Context &ctx, std::vector<Factor> raw, Meter *meter);
// The product of two canonical monomials (Monomial.cpp), memoized: their factor lists merged in canonical order, and
// canonical_monomial only when a base has powers on both sides.
std::expected<CanonicalMonomial, Error> monomial_product(Context &ctx, MonomialId a, MonomialId b, Meter &meter);
// Sorts factors into the canonical symbol order (Monomial.cpp).
void sort_canonically(const Context &ctx, std::vector<Factor> &factors);
// The power prime^exponent or param^exponent (PowerSymbols.cpp). A prime's exponent keeps its constant (2^(n + 3) is
// one power), a constant exponent is a number (under `meter`, which it needs). A parameter's power keeps its exponent
// whole, a constant one a plain power of the parameter; the exponent must be nonnegative where the caller says it is.
std::expected<CanonicalMonomial, Error> power_of(Context &ctx, const PowerBase &base, PolyId exponent, Meter *meter);
// A sum's terms with the powers of primes canonical (PowerTerms.cpp): a term's coefficient gives its part in p to its
// power of p (8 * 2^n is 2^(n + 3)), in an index value only as far as the power's exponent stays decided >= 0, and
// terms that differ only in their powers' constants, by steps of at most kMergeShift, are one (2^(n + 1) + 2^n is
// 3 * 2^n). The other terms as they are; like monomials not yet combined. `every` takes every term the long way, for a
// value becoming index (index_form), whose powers' exponents need not be decided yet.
std::expected<std::vector<Term>, Error> canonical_powers(Context &ctx, std::vector<Term> terms, Sort sort, Meter *meter,
                                                         bool every = false);
// A value's terms as an index value (an integer, as the caller has decided): canonical_powers with every term, then the
// sum, so that each power's exponent is decided >= 0 as the index reader takes it.
std::expected<PolyId, Error> index_form(Context &ctx, std::span<const Term> terms, Meter &meter);
// Whether canonical_powers would leave `terms` as they are, decided without building anything: no coefficient with a
// part in a prime its term has a power of, no two terms whose powers' exponents differ only in their constants.
bool powers_canonical(const Context &ctx, std::span<const Term> terms);
// Whether any of `terms` has a power of a prime with an exponent that is not a number (the powers canonical_powers
// reads).
bool has_prime_power(const Context &ctx, std::span<const Term> terms);
// Whether a prime that one of `terms` has a power of divides d (2 divides 12, where a term has 2^n).
bool has_part_in_a_power_prime(const Context &ctx, std::span<const Term> terms, const Integer &d);
// The terms of the product of two scalar values' terms, with the powers of primes canonical as canonical_powers
// leaves the pairs' terms; like monomials not yet combined. Each side is read once by base (a term's monomial
// with its powers' constants taken out, 2^(n + 3) * m being base 2^n * m shifted by 3), the bases multiplied once
// for each pair of bases, and a pair of terms then multiplies two coefficients and adds two shifts: the pairs'
// own monomials, one for each pair of constants, are made only for the pairs whose powers cancel (2^n * 2^(-n)).
std::expected<std::vector<Term>, Error> product_terms_by_base(Context &ctx, std::span<const Term> x,
                                                              std::span<const Term> y, Meter &meter);
// The polynomial c * m of a canonical monomial (Monomial.cpp).
PolyId as_poly(Context &ctx, const CanonicalMonomial &m, Sort sort);
// The factors of m with every exponent times k, refused past 2^32 - 1 (Monomial.cpp).
std::expected<std::vector<Factor>, Error> scaled_factors(const Context &ctx, MonomialId m, std::uint64_t k);
// The factor base^exponent, for a power symbol whose base (prime or name) is set (PowerSymbols.cpp).
Factor power_factor(Context &ctx, Symbol symbol, PolyId exponent);
// The powers of literals (ConstantPowers.cpp), one rule wherever a constant's power is built. c^exponent for a literal
// c >= 1: the number where it is one; else the product of the powers p^(k * exponent) over c's prime factors p^k,
// numbers while they fit together and the largest atoms past it; refused when c cannot be split into primes
// within the meter's budget (prime_factors).
std::expected<PolyId, Error> literal_power(Context &ctx, const Integer &base, PolyId exponent, Sort sort, Meter &meter);
// base^exponent for a rational base and a constant integer exponent of any size: 0, 1 and -1 their value (0 below 0,
// 1/0 = 0); the number where it is one; else (-1)^exponent for a negative base times the powers of the numerator's
// and the denominator's primes together, as literal_power's. Of `sort` for an integer base at an exponent >= 0, else
// scalar.
std::expected<PolyId, Error> constant_power(Context &ctx, const Rational &base, PolyId exponent, Sort sort,
                                            Meter &meter);
// Π p^k over (p, k): primes at constant integer exponents, by the same joint rule (numbers while they fit together, the
// largest atoms past it), of `sort` where every k >= 0, else scalar by the caller's choice: a substitution's images,
// 6^n at n := 2^23 the number 2^(2^23) times the atom 3^(2^23).
std::expected<PolyId, Error> prime_powers(Context &ctx, std::span<const std::pair<Integer, Integer>> powers, Sort sort,
                                          Meter &meter);
// Whether base^k's number would pass kMostNumberBits, its numerator's and its denominator's most bits together; never
// for 0, 1 and -1.
bool past_any_number(const Rational &base, const Integer &k);
// Whether constant_power is base^k's rule: 0, 1 and -1 (their value), or a power past any number (its primes' powers).
bool folds_as_constant(const Rational &base, const Integer &k);

// The canonical order of monomials (Order.cpp), graded lexicographic: the higher total degree first, then the larger
// exponent at the first symbol, in ascending order, where they differ; the empty monomial last.
std::strong_ordering compare_monomials(const Context &ctx, MonomialId a, MonomialId b);

} // namespace marble::math::detail
