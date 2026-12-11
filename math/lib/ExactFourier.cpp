// fourier_success(K), the Z_N transform's estimator's success probability p̄ (ExactExpr.h; compiler:
// Construct/Fourier.h), a value of K that no closed form gives, defined by its enclosures (ExactExprs::defined).
// p̄ = T/K, T = Σ_{r = −M/2+1}^{M/2} g(r), g(t) = Π_{j<n} cos²(π·2^j·t/(K·M)) = sin²(πt/K)/(M²·sin²(πt/(KM))),
// M = 2^n = 2^w(K), the M outcomes' residuals each once.
//
// g is entire and |g(w)| ≤ Π_j cosh²(π·2^j·Im w/(KM)) ≤ e^(2π|Im w|/K), so Euler–Maclaurin's formula holds with
// T = ∫_a^b g + (g(a) + g(b))/2 + Σ_{k≤p} B_2k/(2k)!·(g^(2k−1)(b) − g^(2k−1)(a)) + R_p, |R_p| ≤ 2ζ(2p)/(2π)^2p·(b − a)·
// max|g^(2p)|, and Cauchy's estimate on a disk of radius ρ = pK/π bounds max|g^(2p)| by (2p)!·e^(2p)/ρ^(2p): |R_p| ≤
// 2ζ(2p)·(2p)!·e^(2p)·M/(2pK)^(2p), below 2^−bits for p ≈ (bits + n)/(2·log₂ K) terms, fewer as K grows (6 at K ≈
// 2^100, 1024 bits). The integral is arb's (acb_calc_integrate, rigorous), the endpoints' derivatives its series, the
// remainder the ball's radius. A sum of no more terms than the expansion's is summed directly, which is no more work
// and has no remainder term.

#include <limits>

#include <flint/acb.h>
#include <flint/acb_calc.h>
#include <flint/arb.h>
#include <flint/arb_poly.h>
#include <flint/bernoulli.h>
#include <flint/fmpq.h>

#include "ExactFourier.h"

namespace marble::math::detail {
namespace {

// arb's types, cleared with their scope
struct Arb {
  Arb() { arb_init(v); }
  ~Arb() { arb_clear(v); }
  Arb(const Arb &) = delete;
  Arb &operator=(const Arb &) = delete;
  arb_t v;
};
struct Acb {
  Acb() { acb_init(v); }
  ~Acb() { acb_clear(v); }
  Acb(const Acb &) = delete;
  Acb &operator=(const Acb &) = delete;
  acb_t v;
};
struct Poly {
  Poly() { arb_poly_init(v); }
  ~Poly() { arb_poly_clear(v); }
  Poly(const Poly &) = delete;
  Poly &operator=(const Poly &) = delete;
  arb_poly_t v;
};

struct Estimator {
  const Integer &k;
  slong n; // M = 2^n

  // g at a real ball t
  void g(arb_t out, const arb_t t, slong prec) const {
    Arb a;
    Arb c;
    arb_one(out);
    for (slong j = 0; j < n; ++j) {
      arb_div_fmpz(a.v, t, k.raw(), prec);
      arb_mul_2exp_si(a.v, a.v, j - n); // 2^j t / (K M)
      arb_cos_pi(c.v, a.v, prec);
      arb_mul(out, out, c.v, prec);
    }
    arb_sqr(out, out, prec);
  }

  // Σ g(r) over the window, term by term
  void direct(arb_t out, slong prec) const {
    const auto half = static_cast<slong>(ulong{1} << static_cast<ulong>(n - 1));
    Arb t;
    Arb v;
    arb_zero(out);
    for (slong r = 1 - half; r <= half; ++r) {
      arb_set_si(t.v, r);
      g(v.v, t.v, prec);
      arb_add(out, out, v.v, prec);
    }
  }

  // g^(m)(t0)/m! for m < len
  void taylor(arb_poly_t out, const fmpz_t t0, slong len, slong prec) const {
    Poly x;
    Poly s;
    Poly c;
    Arb alpha;
    Arb v;
    arb_poly_one(out);
    for (slong j = 0; j < n; ++j) {
      arb_const_pi(alpha.v, prec);
      arb_div_fmpz(alpha.v, alpha.v, k.raw(), prec);
      arb_mul_2exp_si(alpha.v, alpha.v, j - n); // π 2^j / (K M)
      arb_mul_fmpz(v.v, alpha.v, t0, prec);
      arb_poly_zero(x.v);
      arb_poly_set_coeff_arb(x.v, 0, v.v);
      arb_poly_set_coeff_arb(x.v, 1, alpha.v);
      arb_poly_sin_cos_series(s.v, c.v, x.v, len, prec);
      arb_poly_mullow(out, out, c.v, len, prec);
    }
    arb_poly_mullow(out, out, out, len, prec);
  }

  // K·Π cos²(π 2^j u / M), g at t = K u: the integrand in u, entire
  static int integrand(acb_ptr res, const acb_t u, void *param, slong /*order*/, slong prec) {
    const auto &self = *static_cast<const Estimator *>(param);
    Acb a;
    Acb c;
    acb_one(res);
    for (slong j = 0; j < self.n; ++j) {
      acb_mul_2exp_si(a.v, u, j - self.n);
      acb_cos_pi(c.v, a.v, prec);
      acb_mul(res, res, c.v, prec);
    }
    acb_sqr(res, res, prec);
    acb_mul_fmpz(res, res, self.k.raw(), prec);
    return 0;
  }

  // the fewest Bernoulli terms whose remainder bound, 2ζ(2p)·(2p)!·e^(2p)·M/(2pK)^(2p), is certainly below 2^−bits, by
  // its logarithm in balls (ζ(2p) ≤ 2): ln 4 + ln (2p)! + 2p + n ln 2 − 2p (ln 2p + ln K) < −bits ln 2. The choice of p
  // only sizes the radius, which maclaurin computes exactly.
  [[nodiscard]] slong terms(slong bits) const {
    constexpr slong prec = 64;
    Arb logK;
    Arb log2;
    Arb below;
    Arb t;
    Arb lnR;
    arb_set_fmpz(logK.v, k.raw());
    arb_log(logK.v, logK.v, prec);
    arb_const_log2(log2.v, prec);
    arb_mul_si(below.v, log2.v, -bits, prec);
    for (slong p = 1;; ++p) {
      const auto twoP = static_cast<ulong>(2 * p);
      arb_set_ui(t.v, twoP + 1);
      arb_lgamma(lnR.v, t.v, prec); // ln (2p)!
      arb_add_ui(lnR.v, lnR.v, twoP, prec);
      arb_set_ui(t.v, twoP);
      arb_log(t.v, t.v, prec);
      arb_add(t.v, t.v, logK.v, prec);
      arb_mul_ui(t.v, t.v, twoP, prec);
      arb_sub(lnR.v, lnR.v, t.v, prec);
      arb_mul_ui(t.v, log2.v, static_cast<ulong>(n + 2), prec);
      arb_add(lnR.v, lnR.v, t.v, prec);
      if (arb_lt(lnR.v, below.v) != 0) {
        return p;
      }
    }
  }

  // Σ g(r) by Euler–Maclaurin with p terms, its remainder bound the radius
  void maclaurin(arb_t out, slong p, slong prec) {
    Integer a;
    Integer b;
    fmpz_one(b.raw());
    fmpz_mul_2exp(b.raw(), b.raw(), static_cast<ulong>(n - 1)); // M/2
    fmpz_neg(a.raw(), b.raw());
    fmpz_add_ui(a.raw(), a.raw(), 1); // −M/2 + 1
    // ∫_{a/K}^{b/K} K·g(K u) du
    Acb lo;
    Acb hi;
    Acb integral;
    acb_set_fmpz(lo.v, a.raw());
    acb_div_fmpz(lo.v, lo.v, k.raw(), prec);
    acb_set_fmpz(hi.v, b.raw());
    acb_div_fmpz(hi.v, hi.v, k.raw(), prec);
    mag_t tol;
    mag_init(tol);
    mag_set_ui_2exp_si(tol, 1, -prec);
    acb_calc_integrate(integral.v, integrand, this, lo.v, hi.v, prec, tol, nullptr, prec);
    mag_clear(tol);
    arb_set(out, acb_realref(integral.v));
    // (g(a) + g(b))/2 and Σ B_2k/(2k)·(c_{2k−1}(b) − c_{2k−1}(a)), c_m = g^(m)/m!
    Poly ta;
    Poly tb;
    taylor(ta.v, a.raw(), 2 * p, prec);
    taylor(tb.v, b.raw(), 2 * p, prec);
    Arb v;
    Arb w;
    Arb bk;
    arb_poly_get_coeff_arb(v.v, ta.v, 0);
    arb_poly_get_coeff_arb(w.v, tb.v, 0);
    arb_add(v.v, v.v, w.v, prec);
    arb_mul_2exp_si(v.v, v.v, -1);
    arb_add(out, out, v.v, prec);
    fmpq_t bernoulli;
    fmpq_init(bernoulli);
    for (slong i = 1; i <= p; ++i) {
      bernoulli_fmpq_ui(bernoulli, static_cast<ulong>(2 * i));
      arb_poly_get_coeff_arb(v.v, tb.v, 2 * i - 1);
      arb_poly_get_coeff_arb(w.v, ta.v, 2 * i - 1);
      arb_sub(v.v, v.v, w.v, prec);
      arb_set_fmpq(bk.v, bernoulli, prec);
      arb_div_ui(bk.v, bk.v, static_cast<ulong>(2 * i), prec);
      arb_mul(v.v, v.v, bk.v, prec);
      arb_add(out, out, v.v, prec);
    }
    fmpq_clear(bernoulli);
    // |R_p| ≤ 2ζ(2p)·(2p)!·e^(2p)·M/(2pK)^(2p)
    Arb r;
    Arb t;
    arb_zeta_ui(r.v, static_cast<ulong>(2 * p), prec);
    arb_mul_2exp_si(r.v, r.v, n + 1);
    arb_fac_ui(t.v, static_cast<ulong>(2 * p), prec);
    arb_mul(r.v, r.v, t.v, prec);
    arb_set_si(t.v, 2 * p);
    arb_exp(t.v, t.v, prec);
    arb_mul(r.v, r.v, t.v, prec);
    arb_set_fmpz(t.v, k.raw());
    arb_mul_si(t.v, t.v, 2 * p, prec);
    arb_pow_ui(t.v, t.v, static_cast<ulong>(2 * p), prec);
    arb_div(r.v, r.v, t.v, prec);
    mag_t bound;
    mag_init(bound);
    arb_get_mag(bound, r.v);
    arb_add_error_mag(out, bound);
    mag_clear(bound);
  }
};

} // namespace

std::optional<RealBall> fourier_success_ball(std::span<const Integer> args, long bits) {
  if (args.size() != 1 || args[0] < Integer(3) || trailing_zeros(args[0]) != 0) {
    return std::nullopt;
  }
  const Integer &k = args[0];
  Estimator e{.k = k, .n = static_cast<slong>(register_width(k))};
  const slong prec = bits;
  RealBall out;
  if (const slong p = e.terms(bits);
      e.n < std::numeric_limits<slong>::digits && (ulong{1} << static_cast<ulong>(e.n)) <= static_cast<ulong>(2 * p)) {
    e.direct(out.raw(), prec);
  } else {
    e.maclaurin(out.raw(), p, prec);
  }
  arb_div_fmpz(out.raw(), out.raw(), k.raw(), prec);
  return out;
}

} // namespace marble::math::detail
