// The roots of the symbol route's Fejér–Riesz factor (Circulant.h): those of z^L·(1 − |P|²) that lie inside the unit
// circle, and half of those on it. They are roots of an integer polynomial, found exactly by qqbar; which of them
// belong to this peak (and not to a conjugate of it) is decided by balls.

#include <flint/acb_poly.h>

#include <algorithm>
#include <bit>

#include "CirculantInternal.h"
#include "Cost.h"

namespace marble::math::circulant {

namespace {

// B(z) = c̃(z)·z^L·c̃(1/z), the polynomial of |c̃|² on the circle times z^L.
detail::IntPoly product(const Prepared &p) {
  detail::IntPoly reverse;
  detail::IntPoly b;
  fmpz_poly_reverse(reverse.get(), p.c.get(), static_cast<slong>(p.span) + 1);
  fmpz_poly_mul(b.get(), p.c.get(), reverse.get());
  return b;
}

// N(z) = z^(L·e)·m(B(z)/z^L) with e = deg m: its roots are those of z^L·ỹ − B(z) for every root ỹ of m, the minimal
// polynomial of the peak.
detail::IntPoly norm(const Prepared &p, const detail::IntPoly &b, const detail::IntPoly &m) {
  detail::IntPoly power;
  detail::IntPoly term;
  detail::IntPoly out;
  fmpz_poly_set_si(power.get(), 1);
  const slong e = m.degree();
  for (slong i = 0; i <= e; ++i) {
    fmpz_poly_scalar_mul_fmpz(term.get(), power.get(), fmpz_poly_get_coeff_ptr(m.get(), i));
    fmpz_poly_shift_left(term.get(), term.get(), static_cast<slong>(p.span) * (e - i));
    fmpz_poly_add(out.get(), out.get(), term.get());
    fmpz_poly_mul(power.get(), power.get(), b.get());
  }
  return out;
}

// The balls that decide a root's membership: whether v(ρ) = B(ρ)/ρ^L is the peak itself and not another root of its
// minimal polynomial. v(ρ) is a root of m, so it is the peak exactly when it lies within half the least distance δ
// from the peak to the others; it is another when its ball excludes the peak's.
class Members {
public:
  // `b` is B(z) and `m` the peak's minimal polynomial, whose roots the caller has charged
  Members(const ExactExprs &x, const Prepared &p, const Qqbar &peak, const detail::IntPoly &b, const detail::IntPoly &m)
      : x_(x), p_(p), peak_(peak), b_(b) {
    others_ = qqbar_degree(peak.get()) > 1;
    if (others_) {
      for (LocatedRoot &r : locate_roots(m)) {
        if (qqbar_equal(r.value.get(), peak.get()) == 0) {
          rest_.push_back(std::move(r.value));
        }
      }
    }
  }

  // yes/no, or an error where the meter ends the refinement
  [[nodiscard]] std::expected<bool, Error> member(const Qqbar &root) const {
    if (!others_) {
      return true; // one root of m: every root of N is a root of z^L·peak − B
    }
    for (std::int64_t bits = 64;; bits *= 2) {
      MARBLE_RETURN_IF_ERROR(
          spend(x_, detail::algebraic_ball_ops(bits, p_.span + rest_.size() + 2), "a root's membership"));
      acb_t z;
      acb_t v;
      acb_t top;
      acb_t gap;
      acb_init(z);
      acb_init(v);
      acb_init(top);
      acb_init(gap);
      qqbar_get_acb(z, root.get(), bits);
      acb_poly_t b;
      acb_poly_init(b);
      acb_poly_set_fmpz_poly(b, b_.get(), bits);
      acb_poly_evaluate(v, b, z, bits);
      acb_pow_ui(top, z, p_.span, bits);
      acb_div(v, v, top, bits);
      acb_poly_clear(b);
      qqbar_get_acb(top, peak_.get(), bits);
      acb_sub(gap, v, top, bits);
      bool decided = false;
      bool is_member = false;
      if (acb_contains_zero(gap) == 0) {
        decided = true; // v(ρ) is not the peak
      } else {
        arf_t radius;
        arf_t half;
        arf_init(radius);
        arf_init(half);
        acb_get_abs_ubound_arf(radius, gap, bits);
        bool near_enough = true;
        for (const Qqbar &other : rest_) { // |gap| < half the distance to every other root of m
          acb_t far;
          acb_init(far);
          qqbar_get_acb(far, other.get(), bits);
          acb_sub(far, top, far, bits);
          acb_get_abs_lbound_arf(half, far, bits);
          arf_mul_2exp_si(half, half, -1);
          near_enough = near_enough && arf_cmp(radius, half) < 0;
          acb_clear(far);
        }
        decided = near_enough;
        is_member = near_enough;
        arf_clear(radius);
        arf_clear(half);
      }
      acb_clear(z);
      acb_clear(v);
      acb_clear(top);
      acb_clear(gap);
      if (decided) {
        return is_member;
      }
    }
  }

private:
  const ExactExprs &x_;
  const Prepared &p_;
  const Qqbar &peak_;
  const detail::IntPoly &b_; // B(z)
  bool others_ = false;
  std::vector<Qqbar> rest_; // the other roots of m
};

enum class Place : std::uint8_t { inside, circle, outside };

// |ρ| against 1: by the ball, else exactly.
std::expected<Place, Error> place_of(const ExactExprs &x, const Qqbar &root) {
  acb_t z;
  arb_t modulus;
  acb_init(z);
  arb_init(modulus);
  qqbar_get_acb(z, root.get(), 256);
  acb_abs(modulus, z, 256);
  arb_t one;
  arb_init(one);
  arb_one(one);
  Place out = Place::circle;
  bool decided = true;
  if (arb_lt(modulus, one) != 0) {
    out = Place::inside;
  } else if (arb_gt(modulus, one) != 0) {
    out = Place::outside;
  } else {
    decided = false;
  }
  arb_clear(one);
  arb_clear(modulus);
  acb_clear(z);
  if (decided) {
    return out;
  }
  MARBLE_RETURN_IF_ERROR(spend(x,
                               detail::algebraic_binary_ops(degree_of(root.get()), degree_of(root.get()),
                                                            height_of(root.get()), height_of(root.get())),
                               "the modulus of a root"));
  Qqbar square;
  Qqbar unit;
  qqbar_abs2(square.get(), root.get());
  qqbar_one(unit.get());
  const int order = qqbar_cmp_re(square.get(), unit.get());
  return order < 0 ? Place::inside : order > 0 ? Place::outside : Place::circle;
}

} // namespace

std::expected<std::optional<std::vector<Chosen>>, Error> chosen_roots(const ExactExprs &x, const Prepared &p,
                                                                      const Qqbar &peak) {
  using Out = std::optional<std::vector<Chosen>>;
  detail::IntPoly m;
  fmpz_poly_set(m.get(), QQBAR_POLY(peak.get()));
  const detail::IntPoly b = product(p);
  // Priced before N is made: it has degree 2L·e, e the peak's degree, and coefficients of at most
  // e·(bits(B) + w(2L + 1)) + bits(m) + w(e + 1) bits (a sum of e + 1 products of powers of B). The roots of m are
  // found beside it.
  const auto e = static_cast<std::uint64_t>(m.degree());
  const SaturatingCount boundN =
      (SaturatingCount(e) * (poly_bits(b) + std::bit_width(2 * p.span + 1))) + poly_bits(m) + std::bit_width(e + 1);
  MARBLE_RETURN_IF_ERROR(
      spend(x, detail::algebraic_roots_ops(SaturatingCount(2 * p.span) * e, boundN), "the roots of 1 - |P|^2"));
  MARBLE_RETURN_IF_ERROR(spend(x, detail::algebraic_roots_ops(e, poly_bits(m)), "the peak's conjugates"));
  const detail::IntPoly n = norm(p, b, m);
  const Members members(x, p, peak, b, m);
  std::vector<Chosen> chosen;
  std::uint64_t total = 0;
  for (LocatedRoot &r : locate_roots(n)) {
    MARBLE_TRY(is_member, members.member(r.value));
    if (!is_member) {
      continue;
    }
    total += r.multiplicity;
    MARBLE_TRY(place, place_of(x, r.value));
    if (place == Place::outside) {
      continue;
    }
    if (place == Place::circle && r.multiplicity % 2 != 0) {
      return Out(); // a sign change on the circle: not a value of |P| ≤ 1
    }
    chosen.push_back(Chosen{.root = std::move(r.value),
                            .place = r.place,
                            .multiplicity = place == Place::circle ? r.multiplicity / 2 : r.multiplicity});
  }
  std::uint64_t half = 0;
  for (const Chosen &c : chosen) {
    half += c.multiplicity;
  }
  if (total != 2 * p.span || half != p.span) {
    return Out(); // roots coincide with another peak's (a multiple root not accounted for): not resolved
  }
  return Out(std::move(chosen));
}

} // namespace marble::math::circulant
