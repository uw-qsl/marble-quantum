// Arithmetic on series in t (ExactSmall.h). Sums and products of terms are exact, each term is charged to the meter,
// and the rest's bound is carried along. The leading cluster merges the terms of least exponent, while each gap is
// small enough for t^gap to be a number the enclosures read, until the cluster is decided nonzero and outweighs all
// that follows. A cluster decided 0 cancels exactly and is dropped so the next one decides, as sign_of_powers_of_two
// does for powers of 2.

#include <algorithm>
#include <iterator>
#include <limits>

#include "Cost.h"
#include "ExactSmall.h"
#include "Metered.h"

namespace marble::math::small {

bool below(const Rational &a, const Integer &gap, const Integer &s, std::uint64_t halving) {
  if (a == Rational(0)) {
    return true;
  }
  if (gap.sign() < 0) {
    return false;
  }
  // a < 2^(bits(num) − bits(den) + 1) and t^gap ≤ 2^(−⌊gap/m⌋)
  const Integer log = Integer(static_cast<std::int64_t>(a.numerator_bits())) -
                      Integer(static_cast<std::int64_t>(a.denominator_bits())) + Integer(1);
  return log + s <= floor(*Rational::fraction(gap, Integer(static_cast<std::int64_t>(halving))));
}

std::optional<Rational> Small::upper(XId c) {
  if (const std::optional<Rational> q = x_.rational(c)) {
    return abs(*q);
  }
  const std::optional<RealBall> b = x_.real_ball(c); // its greatest |x|, exactly
  return b ? b->greatest_magnitude(x_.context().budget().number_bits) : std::nullopt;
}

std::optional<XId> Small::tpow(const Integer &d) {
  const XId p = x_.pow_open(x_.number(s_.t), x_.number(Rational(d)));
  return x_.rational(p).has_value() ? std::optional(p) : std::nullopt;
}

bool Small::smaller(const Rational &a, const Integer &gap, const Rational &b) {
  if (a == Rational(0)) {
    return true;
  }
  if (const std::optional<XId> p = tpow(gap)) { // exactly, where t^gap is a number the enclosures read
    const std::optional<Rational> v = x_.rational(*p);
    return v && a * *v < b;
  }
  const Integer k = floor(*Rational::fraction(gap, Integer(static_cast<std::int64_t>(s_.halving))));
  const std::expected<Rational, Error> q = divide(a, b); // a/b < 2^k: 2^(bits(num) − bits(den) + 1) is above a/b
  const auto above =
      static_cast<std::int64_t>(q->numerator().bits()) - static_cast<std::int64_t>(q->denominator().bits()) + 1;
  if (k >= Integer(above)) {
    return true;
  }
  const std::optional<std::uint64_t> small =
      k.as_natural_at_most(std::numeric_limits<std::uint64_t>::max()); // below `above`: a few bits
  return small && *q < Rational(power2(*small));
}

std::optional<Size> Small::size(const Series &s) {
  Size out{.sum = s.rho, .low = s.terms.empty() ? s.top : s.terms.begin()->first};
  for (const auto &[e, c] : s.terms) {
    const std::optional<Rational> u = upper(c);
    if (!u) {
      return std::nullopt;
    }
    out.sum = out.sum + *u;
  }
  if (!(s.rho == Rational(0))) {
    out.low = std::min(out.low, s.top);
  }
  return out;
}

bool Small::put(Series &s, const Integer &e, XId c) {
  if (!detail::meter_of(x_.context()).spend_ops(detail::kSumTermOps, "a small power's series").has_value()) {
    return false; // the meter's limit for this decision
  }
  auto [at, fresh] = s.terms.try_emplace(e, c);
  if (!fresh) {
    at->second = x_.add(at->second, c);
  }
  if (x_.rational(at->second) == std::optional(Rational(0))) {
    s.terms.erase(at);
  }
  return true;
}

bool Small::put_normal(Series &s, const Integer &e, XId c) {
  // a rational coefficient keeps no power of q where t = 1/q: q^k·c·t^e is c·t^(e − k), so that the terms of one value
  // meet at one power and cancel there (2·t^(−N) is t^(−N − 1) at t = 1/2)
  Integer power = e;
  if (const std::optional<Rational> r = x_.rational(c); r && !r->is_zero() && s_.t.numerator() == Integer(1)) {
    const Valuation top = remove_prime(r->numerator(), s_.t.denominator());
    const Valuation bottom = remove_prime(r->denominator(), s_.t.denominator());
    if (!detail::meter_of(x_.context())
             .spend_ops(detail::prime_removal_ops(detail::limbs(r->numerator_bits()), top.exponent) +
                            detail::prime_removal_ops(detail::limbs(r->denominator_bits()), bottom.exponent),
                        "a small power's series")
             .has_value()) {
      return false;
    }
    if (top.exponent != 0 || bottom.exponent != 0) {
      power = e - Integer::from_natural(top.exponent) + Integer::from_natural(bottom.exponent);
      c = x_.number(*Rational::fraction(top.rest, bottom.rest));
    }
  }
  return put(s, power, c);
}

bool Small::settle(Series &s) {
  if (s.rho == Rational(0)) {
    return true;
  }
  for (auto at = s.terms.lower_bound(s.top); at != s.terms.end();) { // |c|·t^e ≤ |c|·t^top for e ≥ top
    const std::optional<Rational> u = upper(at->second);
    if (!u) {
      return false;
    }
    s.rho = s.rho + *u;
    at = s.terms.erase(at);
  }
  return true;
}

std::optional<Series> Small::add(const Series &a, const Series &b) {
  Series out = a;
  for (const auto &[e, c] : b.terms) {
    if (!put(out, e, c)) {
      return std::nullopt;
    }
  }
  if (b.rho == Rational(0)) {
    return settle(out) ? std::optional(std::move(out)) : std::nullopt;
  }
  out.top = a.rho == Rational(0) ? b.top : std::min(a.top, b.top); // t^E ≤ t^min for E ≥ min
  out.rho = a.rho + b.rho;
  return settle(out) ? std::optional(std::move(out)) : std::nullopt;
}

std::optional<Series> Small::mul(const Series &a, const Series &b) {
  Series out{.terms = {}, .rho = Rational(0), .top = Integer(0)};
  for (const auto &[ea, ca] : a.terms) {
    for (const auto &[eb, cb] : b.terms) {
      if (!put(out, ea + eb, x_.mul(ca, cb))) {
        return std::nullopt;
      }
    }
  }
  // the rest: |Σa|·ρb·t^Eb + |Σb|·ρa·t^Ea + ρa·ρb·t^(Ea + Eb), each Σ's bound its coefficients' at its least exponent
  std::vector<std::pair<Rational, Integer>> parts;
  const auto termsOnly = [&](const Series &s) {
    return size(Series{.terms = s.terms, .rho = Rational(0), .top = s.top});
  };
  if (!(b.rho == Rational(0)) && !a.terms.empty()) {
    const std::optional<Size> sa = termsOnly(a);
    if (!sa) {
      return std::nullopt;
    }
    parts.emplace_back(sa->sum * b.rho, sa->low + b.top);
  }
  if (!(a.rho == Rational(0)) && !b.terms.empty()) {
    const std::optional<Size> sb = termsOnly(b);
    if (!sb) {
      return std::nullopt;
    }
    parts.emplace_back(sb->sum * a.rho, sb->low + a.top);
  }
  if (!(a.rho == Rational(0)) && !(b.rho == Rational(0))) {
    parts.emplace_back(a.rho * b.rho, a.top + b.top);
  }
  if (parts.empty()) {
    return out;
  }
  out.top = parts.front().second;
  for (const auto &[r, e] : parts) {
    out.top = std::min(out.top, e);
    out.rho = out.rho + r;
  }
  return settle(out) ? std::optional(std::move(out)) : std::nullopt;
}

std::optional<Series> Small::divided(const Series &given, const Series &divisor) {
  if (!(given.rho == Rational(0)) || !(divisor.rho == Rational(0))) {
    return std::nullopt;
  }
  // both with no power of q in a rational coefficient (put_normal), so that the terms of one value meet at one power
  Series a{.terms = {}, .rho = Rational(0), .top = Integer(0)};
  Series b{.terms = {}, .rho = Rational(0), .top = Integer(0)};
  for (const auto &[from, into] : {std::pair{&given, &a}, std::pair{&divisor, &b}}) {
    for (const auto &[e, c] : from->terms) {
      if (!put_normal(*into, e, c)) {
        return std::nullopt;
      }
    }
  }
  // b ≠ 0 proved first, by its leading cluster: a divisor can be 0 by value and still have terms (√2·2^N and
  // −2·√2·2^(N − 1), unmerged), and dividing by its first term would make y / y 1 where a / 0 is 0. Every cluster
  // cancelling exactly is b = 0, and the quotient 0.
  const LeadAnswer answer = lead(b, Rational(1));
  switch (answer.is()) {
  case LeadAnswer::Is::zero:
    return zero_series();
  case LeadAnswer::Is::none:
    return std::nullopt;
  case LeadAnswer::Is::found:
    break;
  }
  const Lead *l = &answer.found();
  const auto [first, w] = *b.terms.begin(); // copies: building makes nodes
  if (l->e0 != first || l->w != w) {
    return std::nullopt; // the lead is a cluster of several terms, which the long division would not read
  }
  // the power of the quotient's last term (its least), past which only a remainder is left
  const Integer last = a.terms.empty() ? Integer(0) : a.terms.rbegin()->first - b.terms.rbegin()->first;
  Series rest = a;
  Series out{.terms = {}, .rho = Rational(0), .top = Integer(0)};
  while (!rest.terms.empty()) {
    const auto [lead, c] = *rest.terms.begin();
    const Integer e = lead - first;
    if (last < e) {
      return std::nullopt; // a remainder: b does not divide a
    }
    const XId q = x_.quotient(c, w);
    if (!put(out, e, q) || a.terms.size() + b.terms.size() < out.terms.size()) {
      return std::nullopt; // the meter's limit, or more terms than a and b hold: the inverse's truncated series reads
                           // it
    }
    for (const auto &[eb, cb] : b.terms) {
      if (!put(rest, e + eb, x_.neg(x_.mul(q, cb)))) {
        return std::nullopt;
      }
    }
    if (!rest.terms.empty() && !(lead < rest.terms.begin()->first)) {
      return std::nullopt; // the lead did not cancel by its form
    }
  }
  return out;
}

std::optional<Series> Small::scaled(const Series &s, XId c, const Rational &bound, const Integer &shift) {
  Series out{.terms = {}, .rho = s.rho * bound, .top = s.top + shift};
  for (const auto &[e, d] : s.terms) {
    if (!put(out, e + shift, x_.mul(c, d))) {
      return std::nullopt;
    }
  }
  // a rational c with q^v in its denominator moves its terms v powers on (put): those at top or past it join the rest,
  // which lead() reads from top
  return settle(out) ? std::optional(std::move(out)) : std::nullopt;
}

LeadAnswer Small::lead(Series a, const Rational &share) {
  while (!a.terms.empty()) {
    const Integer e0 = a.terms.begin()->first;
    XId w = a.terms.begin()->second;
    auto next = std::next(a.terms.begin());
    for (;;) {
      Rational after = a.rho; // the rest past the cluster, at most after·t^gap relative to t^e0
      for (auto at = next; at != a.terms.end(); ++at) {
        const std::optional<Rational> u = upper(at->second);
        if (!u) {
          return LeadAnswer::none(Stop::open);
        }
        after = after + *u;
      }
      const Integer gap = (next == a.terms.end() ? a.top : next->first) - e0;
      const Truth zero = x_.is_zero(w);
      if (zero == Truth::yes) { // the cluster cancels exactly: the next decides
        a.terms.erase(a.terms.begin(), next);
        break;
      }
      const std::optional<RealBall> b = zero == Truth::no ? x_.real_ball(w) : std::nullopt;
      const std::optional<int> sign = b ? b->sign() : std::nullopt;
      // the least |w| over its ball, exactly: positive where the ball has a sign
      const std::optional<Rational> lo = sign ? b->least_magnitude(x_.context().budget().number_bits) : std::nullopt;
      if (lo && smaller(after, gap, share * *lo)) {
        a.terms.erase(a.terms.begin(), next);
        return LeadAnswer::of(Lead{.w = w, .e0 = e0, .sign = *sign, .lo = *lo, .rest = std::move(a)});
      }
      if (next == a.terms.end()) { // a cluster of a known size the rest outweighs: more powers lower the rest
        if (!lo || a.rho == Rational(0)) {
          return LeadAnswer::none(Stop::open); // its sign undecided, or no rest to lower
        }
        deeper_ = true;
        return LeadAnswer::none(Stop::shallow);
      }
      const std::optional<XId> p = tpow(next->first - e0);
      if (!p) {
        return LeadAnswer::none(Stop::open);
      }
      w = x_.add(w, x_.mul(next->second, *p));
      ++next;
    }
  }
  // every cluster cancelled: with no rest the value is 0
  return a.rho == Rational(0) ? LeadAnswer::zero() : LeadAnswer::none(Stop::cancelled);
}

} // namespace marble::math::small
