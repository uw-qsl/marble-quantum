// Expands each operation of a value as a series in t (ExactSmall.h). Sums and products are exact. A quotient, square
// root, arctan or arccos reduces to power series around its operand's leading cluster, summed to `order` terms with a
// bounded remainder; requiring the rest to be at most half the lead keeps factors like 1/(1 − |β|) at most 2. No t^e
// is ever built: exponents are only added and compared, so the work is polylog in them. A series that cancels to its
// rest goes to Zeros, which proves it 0 or shows its lead lies deeper.

#include "Cost.h"
#include "ExactSmall.h"
#include "Metered.h"

namespace marble::math::small {

namespace {

Rational half() { return *Rational::fraction(Integer(1), Integer(2)); }

} // namespace

std::optional<Series> Small::relative(const Lead &l) {
  const XId inverse = x_.quotient(x_.number(Rational(1)), l.w);
  return scaled(l.rest, inverse, *divide(Rational(1), l.lo), -l.e0);
}

std::optional<Series> Small::power_series(const Series &beta, const std::vector<Rational> &k, const Rational &tail) {
  const std::optional<Size> b = size(beta);
  if (!b) {
    return std::nullopt;
  }
  Series out = constant(x_.number(k.front()));
  Series power = constant(x_.number(Rational(1)));
  for (std::size_t n = 1; n < k.size(); ++n) {
    std::optional<Series> next = mul(power, beta);
    if (!next) {
      return std::nullopt;
    }
    power = *std::move(next);
    if (!(k[n] == Rational(0))) {
      std::optional<Series> term = scaled(power, x_.number(k[n]), abs(k[n]), Integer(0));
      std::optional<Series> sum = term ? add(out, *term) : std::nullopt;
      if (!sum) {
        return std::nullopt;
      }
      out = *std::move(sum);
    }
  }
  // The terms past the last are at most tail·(sum·t^low)^(order + 1); the power is metered before it is computed.
  const auto n = static_cast<std::uint64_t>(k.size());
  const SaturatingCount bits = SaturatingCount(n) * std::max(b->sum.numerator_bits(), b->sum.denominator_bits());
  if (!detail::meter_of(x_.context()).spend_ops(detail::power_ops(bits) * 2, "a small power's rest").has_value()) {
    return std::nullopt;
  }
  const std::expected<Rational, Error> reach = pow(b->sum, n, x_.context().budget());
  if (!reach) {
    return std::nullopt;
  }
  return add(out, Series{.terms = {}, .rho = tail * *reach, .top = b->low * Integer(static_cast<std::int64_t>(n))});
}

std::optional<Series> Small::inverse(const Series &a) {
  const LeadAnswer answer = lead(a, half());
  switch (answer.is()) {
  case LeadAnswer::Is::zero:
    return zero_series(); // 1/0 = 0, matching a / 0 = 0
  case LeadAnswer::Is::none:
    return std::nullopt;
  case LeadAnswer::Is::found:
    break;
  }
  const Lead *l = &answer.found();
  const std::optional<Series> beta = relative(*l);
  if (!beta) {
    return std::nullopt;
  }
  std::vector<Rational> k; // 1/(1 + β) = Σ (−β)^n, the rest at most 2|β|^(n + 1)
  for (std::uint64_t n = 0; n <= order_; ++n) {
    k.emplace_back(n % 2 == 0 ? 1 : -1);
  }
  const std::optional<Series> s = power_series(*beta, k, Rational(2));
  return s ? scaled(*s, x_.quotient(x_.number(Rational(1)), l->w), *divide(Rational(1), l->lo), -l->e0) : std::nullopt;
}

std::optional<Series> Small::root(const Series &a) {
  const LeadAnswer answer = lead(a, half());
  switch (answer.is()) {
  case LeadAnswer::Is::zero:
    return zero_series(); // √0
  case LeadAnswer::Is::none:
    return std::nullopt;
  case LeadAnswer::Is::found:
    break;
  }
  const Lead *l = &answer.found();
  if (l->sign < 0) {
    return std::nullopt;
  }
  const std::optional<Series> beta = relative(*l);
  if (!beta) {
    return std::nullopt;
  }
  // √(1 + β) = Σ binom(1/2, n)·β^n, each |binom(1/2, n)| ≤ 1/2 past the first: the rest at most |β|^(n + 1)
  std::vector<Rational> k{Rational(1)};
  for (std::uint64_t n = 1; n <= order_; ++n) {
    const auto m = static_cast<std::int64_t>(n);
    const Rational step = *Rational::fraction(Integer(3 - (2 * m)), Integer(2 * m));
    if (!detail::meter_of(x_.context())
             .spend_ops(detail::product_ops(k.back(), step), "a small power's binomials")
             .has_value()) {
      return std::nullopt;
    }
    k.push_back(k.back() * step);
  }
  const std::optional<Series> s = power_series(*beta, k, Rational(1));
  if (!s) {
    return std::nullopt;
  }
  // √(w·t^e0) = √w·t^(e0/2); for odd e0 the extra √t moves into the coefficient as √(w·t)
  const bool odd = bit(l->e0, 0);
  const XId w = odd ? x_.mul(l->w, x_.number(s_.t)) : l->w;
  const XId sqrt = x_.sqrt(w);
  const std::optional<Rational> bound = upper(sqrt);
  return bound ? scaled(*s, sqrt, *bound, divexact(odd ? l->e0 - Integer(1) : l->e0, Integer(2))) : std::nullopt;
}

std::optional<Series> Small::arctanSmall(const Series &a) {
  const std::optional<Size> s = size(a);
  if (!s || s->low <= Integer(0) || !smaller(s->sum, s->low, half())) {
    return std::nullopt; // the series needs |a| below 1/2 proved and every exponent positive
  }
  std::vector<Rational> k{Rational(0)}; // arctan y = Σ (−1)^j y^(2j + 1)/(2j + 1), the rest at most 2|y|^(n + 1)
  for (std::uint64_t n = 1; n <= order_; ++n) {
    k.push_back(n % 2 == 0 ? Rational(0)
                           : *Rational::fraction(Integer(n % 4 == 1 ? 1 : -1), Integer(static_cast<std::int64_t>(n))));
  }
  return power_series(a, k, Rational(2));
}

std::optional<Series> Small::arctan(const Series &a) {
  const LeadAnswer answer = lead(a, half());
  switch (answer.is()) {
  case LeadAnswer::Is::zero:
    return zero_series(); // arctan 0
  case LeadAnswer::Is::none:
    return std::nullopt;
  case LeadAnswer::Is::found:
    break;
  }
  const Lead *l = &answer.found();
  if (l->e0 > Integer(0)) {
    return arctanSmall(a);
  }
  if (l->e0 < Integer(0)) { // arctan a = sign·π/2 − arctan(1/a), 1/a small
    const std::optional<Series> inv = inverse(a);
    const std::optional<Series> small = inv ? arctanSmall(*inv) : std::nullopt;
    const std::optional<Series> neg =
        small ? scaled(*small, x_.number(Rational(-1)), Rational(1), Integer(0)) : std::nullopt;
    const XId quarter = x_.mul(x_.number(*Rational::fraction(Integer(l->sign), Integer(2))), x_.pi());
    return neg ? add(constant(quarter), *neg) : std::nullopt;
  }
  // a = w + δ, δ small: arctan a = arctan w + arctan(δ/(1 + w·a)), 1 + w·a ≥ 1 + w² − |w||δ| > 0 as |δ| ≤ |w|/2
  const Series w = constant(l->w);
  const std::optional<Series> wa = mul(w, a);
  const std::optional<Series> den = wa ? add(constant(x_.number(Rational(1))), *wa) : std::nullopt;
  const std::optional<Series> inv = den ? inverse(*den) : std::nullopt;
  const std::optional<Series> y = inv ? mul(l->rest, *inv) : std::nullopt;
  const std::optional<Series> small = y ? arctanSmall(*y) : std::nullopt;
  return small ? add(constant(x_.atan(l->w)), *small) : std::nullopt;
}

std::optional<Series> Small::finished(XId c, std::optional<Series> out) {
  if (out && !(out->rho == Rational(0))) {
    // Every cluster cancelled, leaving the rest: Zeros may prove the value 0, or that more powers will find its lead.
    if (const LeadAnswer l = lead(*out, Rational(1)); l.is() == LeadAnswer::Is::none && l.why() == Stop::cancelled) {
      switch (s_.zeros.cancelled(c, out->rho, out->top)) {
      case Cancelled::zero:
        out = zero_series();
        break;
      case Cancelled::deeper:
        deeper_ = true;
        break;
      case Cancelled::open:
        break;
      }
    }
  }
  memo_.emplace(c.value, out);
  return out;
}

auto Small::series_of(XId c) {
  std::optional<std::optional<Series>> known;
  if (const auto found = memo_.find(c.value); found != memo_.end()) {
    known = found->second;
  } else if (!s_.open.at(c.value)) {
    known = finished(c, constant(c));
  }
  return ChildRequest{.known = std::move(known),
                      .make = [this, c] { return build_step(c); },
                      .take = [this, c](std::optional<Series> out) { return finished(c, std::move(out)); }};
}

std::optional<Series> Small::expand(XId c) { return answerOf(series_of(c)); }

// Made by series_of only, for a node that reads an open power.
Traversal<std::optional<Series>> Small::build_step(XId c) {
  const ExactExprs::Node &n = x_.node(c); // the arena is a deque, so n stays valid as reading adds nodes
  switch (n.op) {
  case XOp::add:
  case XOp::mul: {
    std::optional<Series> out = co_await series_of(n.args.front());
    for (std::size_t i = 1; i < n.args.size() && out; ++i) {
      const std::optional<Series> next = co_await series_of(n.args[i]);
      out = next ? (n.op == XOp::add ? add(*out, *next) : mul(*out, *next)) : std::nullopt;
    }
    co_return out;
  }
  case XOp::quotient: { // a / b, a / 0 = 0: exactly where b divides a, else a times b's inverse to `order` powers
    const std::optional<Series> a = co_await series_of(n.args[0]);
    const std::optional<Series> b = co_await series_of(n.args[1]);
    if (std::optional<Series> exact = a && b ? divided(*a, *b) : std::nullopt) {
      co_return exact;
    }
    const std::optional<Series> inv = a && b ? inverse(*b) : std::nullopt;
    co_return inv ? mul(*a, *inv) : std::nullopt;
  }
  case XOp::sqrt: {
    const std::optional<Series> a = co_await series_of(n.args[0]);
    co_return a ? root(*a) : std::nullopt;
  }
  case XOp::atan: {
    const std::optional<Series> a = co_await series_of(n.args[0]);
    co_return a ? arctan(*a) : std::nullopt;
  }
  case XOp::acos: { // arccos a = 2·arctan √((1 − a)/(1 + a)) for a in (−1, 1], and π at a = −1
    const std::optional<Series> a = co_await series_of(n.args[0]);
    const std::optional<Series> minus = a ? scaled(*a, x_.number(Rational(-1)), Rational(1), Integer(0)) : std::nullopt;
    const Series one = constant(x_.number(Rational(1)));
    const std::optional<Series> below = minus ? add(one, *minus) : std::nullopt;
    const std::optional<Series> above = a ? add(one, *a) : std::nullopt;
    if (!above) {
      co_return std::nullopt;
    }
    const LeadAnswer positive = lead(*above, Rational(1));
    switch (positive.is()) {
    case LeadAnswer::Is::zero:
      co_return constant(x_.pi()); // 1 + a is 0
    case LeadAnswer::Is::none:
      co_return std::nullopt;
    case LeadAnswer::Is::found:
      break;
    }
    if (!below || positive.found().sign < 0) {
      co_return std::nullopt;
    }
    const std::optional<Series> inv = inverse(*above);
    const std::optional<Series> ratio = inv ? mul(*below, *inv) : std::nullopt;
    const std::optional<Series> r = ratio ? root(*ratio) : std::nullopt;
    const std::optional<Series> angle = r ? arctan(*r) : std::nullopt;
    co_return angle ? scaled(*angle, x_.number(Rational(2)), Rational(2), Integer(0)) : std::nullopt;
  }
  case XOp::abs: {
    const std::optional<Series> a = co_await series_of(n.args[0]);
    if (!a) {
      co_return std::nullopt;
    }
    const LeadAnswer l = lead(*a, Rational(1));
    switch (l.is()) {
    case LeadAnswer::Is::zero:
      co_return zero_series(); // |0|
    case LeadAnswer::Is::none:
      co_return std::nullopt;
    case LeadAnswer::Is::found:
      co_return scaled(*a, x_.number(Rational(l.found().sign)), Rational(1), Integer(0));
    }
    co_return std::nullopt;
  }
  case XOp::pow: {
    const std::optional<Rational> k = x_.rational(n.args[1]);
    if (!k || !k->is_integer()) {
      co_return std::nullopt;
    }
    if (const std::optional<Rational> base = x_.rational(n.args[0])) { // an open power: t^(±k)
      if (*base == s_.t) {
        co_return Series{.terms = {{k->numerator(), x_.number(Rational(1))}}, .rho = Rational(0), .top = Integer(0)};
      }
      if (*base * s_.t == Rational(1)) {
        co_return Series{.terms = {{-k->numerator(), x_.number(Rational(1))}}, .rho = Rational(0), .top = Integer(0)};
      }
      co_return std::nullopt; // a base other than t or 1/t
    }
    std::optional<Series> b = co_await series_of(n.args[0]); // a power of a series, by squaring
    if (b && k->sign() < 0) {
      b = inverse(*b);
    }
    std::optional<Series> out = constant(x_.number(Rational(1)));
    for (Integer e = abs(k->numerator()); out && b && e > Integer(0); e = floor(*Rational::fraction(e, Integer(2)))) {
      if (bit(e, 0)) {
        out = mul(*out, *b);
      }
      if (e > Integer(1) && out) {
        b = mul(*b, *b);
      }
    }
    co_return out &&b ? out : std::nullopt;
  }
  case XOp::number: // a leaf reads no open power, so it became a constant above; the rest have no expansion
  case XOp::size:
  case XOp::scalar:
  case XOp::pi:
  case XOp::root:
  case XOp::max:
  case XOp::cos:
  case XOp::sin:
  case XOp::exp:
  case XOp::log:
  case XOp::conj:
  case XOp::arg:
  case XOp::width:
  case XOp::tz:
  case XOp::mod:
  case XOp::popcount:
  case XOp::tcount:
  case XOp::rcount:
  case XOp::positive:
  case XOp::call:
  case XOp::found:
  case XOp::algebraic:
    break;
  }
  co_return std::nullopt;
}

} // namespace marble::math::small
