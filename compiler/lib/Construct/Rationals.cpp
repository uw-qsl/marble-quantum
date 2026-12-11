#include "Construct/Rationals.h"

#include "marble/math/Vectors.h"

namespace marble::construct {

using math::Integer;
using math::Rational;

RVector multiply(const RMatrix &a, const RVector &v) {
  RVector out(a.size(), Rational(0));
  for (std::size_t x = 0; x < a.size(); ++x) {
    for (std::size_t y = 0; y < v.size(); ++y) {
      if (!v[y].is_zero() && !a[x][y].is_zero()) {
        out[x] += a[x][y] * v[y];
      }
    }
  }
  return out;
}

std::uint64_t bitsOf(const RVector &v) {
  std::uint64_t out = 1;
  for (const Rational &q : v) {
    out = std::max(out, q.numerator_bits() + q.denominator_bits());
  }
  return out;
}

namespace {

// v·c for c the least common multiple of its denominators, as integers; c in `scale`.
IVector integral(const RVector &v, Integer &scale) {
  scale = Integer(1);
  for (const Rational &q : v) {
    if (!q.is_zero()) {
      scale = math::lcm(scale, q.denominator());
    }
  }
  IVector out(v.size(), Integer(0));
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (!v[i].is_zero()) {
      out[i] = v[i].numerator() * math::divexact(scale, v[i].denominator());
    }
  }
  return out;
}

// The gcd of the entries, 0 for the zero vector.
Integer content(const IVector &v) {
  Integer out(0);
  for (const Integer &e : v) {
    if (!e.is_zero()) {
      out = math::gcd(out, e);
    }
  }
  return out;
}

// The bits of p's largest entry.
std::uint64_t largest(const IVector &p) {
  std::uint64_t out = 0;
  for (const Integer &e : p) {
    out = std::max<std::uint64_t>(out, e.bits());
  }
  return out;
}

// v = ρ·p with p primitive; p is empty for the zero vector. nullopt where the meter refuses p's norm.
std::optional<Orthogonal::Primitive> primitiveOf(const RVector &v, const math::Context &ctx, std::string_view what) {
  Integer scale;
  IVector p = integral(v, scale);
  const Integer g = content(p);
  if (g.is_zero()) {
    return Orthogonal::Primitive{.p = {}, .rho = Rational(0), .q = Integer(0)};
  }
  for (Integer &e : p) {
    e = math::divexact(e, g);
  }
  std::expected<Integer, math::Error> q = math::inner_product(ctx, p, p, what);
  if (!q.has_value()) {
    return std::nullopt;
  }
  const std::uint64_t bits = largest(p);
  return Orthogonal::Primitive{
      .p = std::move(p), .rho = *Rational::fraction(g, scale), .q = *std::move(q), .bits = bits};
}

// o's primitives filled for the vectors appended without them; false where the meter refuses one (those before it
// kept: a cache of o's own vectors).
bool fill(const Orthogonal &o, const math::Context &ctx, std::string_view what) {
  if (o.primitive.size() > o.g.size()) {
    o.primitive.clear();
  }
  for (std::size_t k = o.primitive.size(); k < o.g.size(); ++k) {
    std::optional<Orthogonal::Primitive> primitive = primitiveOf(o.g[k], ctx, what);
    if (!primitive.has_value()) {
      return false;
    }
    o.primitive.push_back(*std::move(primitive));
  }
  return true;
}

} // namespace

std::optional<Reduction> reduce(const Orthogonal &o, const RVector &v, const math::Context &ctx,
                                std::string_view what) {
  // the step's work, charged before it: `products` products and `gcds` gcds of numbers of those bits (the inner
  // products are math::inner_product's, which charges them itself)
  const auto charge = [&](std::uint64_t products, std::uint64_t gcds, std::uint64_t a, std::uint64_t b) {
    return ctx.spend_products(math::SaturatingCount(products), a, b, what).has_value() &&
           (gcds == 0 || ctx.spend_gcds(math::SaturatingCount(gcds), a, b, what).has_value());
  };
  const std::uint64_t length = v.size();
  std::uint64_t numerator = 1;
  std::uint64_t denominator = 1;
  for (const Rational &q : v) {
    numerator = std::max(numerator, q.numerator_bits());
    denominator = std::max(denominator, q.denominator_bits());
  }
  if (!charge(length, 2 * length, numerator + denominator, denominator)) {
    return std::nullopt;
  }
  if (!fill(o, ctx, what)) {
    return std::nullopt;
  }
  Reduction out;
  Integer scale;
  const IVector b = integral(v, scale); // v = b/scale
  const Integer gamma = content(b);
  if (gamma.is_zero()) {
    out.mu.assign(o.g.size(), Rational(0));
    return out;
  }
  // The residual is kept as r·scale = H/T with H primitive and T = tn/td, starting at H = b/γ.
  IVector h = b;
  for (Integer &e : h) {
    e = math::divexact(e, gamma);
  }
  Integer tn(1);
  Integer td = gamma;
  bool zero = false; // the residual is 0 from here: only the coefficients remain
  for (std::size_t k = 0; k < o.g.size(); ++k) {
    const Orthogonal::Primitive &pk = o.primitive[k];
    std::expected<Integer, math::Error> product = math::inner_product(ctx, b, pk.p, what);
    if (!product.has_value()) {
      return std::nullopt;
    }
    const Integer lambda = *std::move(product);
    out.mu.push_back(*math::divide(Rational(lambda), Rational(scale) * pk.rho * Rational(pk.q)));
    if (lambda.is_zero() || zero) {
      continue;
    }
    // H̃ = td·q·H − tn·λ·p, over q·tn: the residual after k
    const Integer a = td * pk.q;
    const Integer c = tn * lambda;
    const std::uint64_t hBits = largest(h);
    const std::uint64_t grown = std::max(a.bits() + hBits, c.bits() + pk.bits) + 1;
    if (!charge(2 * length, length, grown, grown) || !charge(length, 0, grown, grown)) { // the update, its content
      return std::nullopt;
    }
    for (std::size_t i = 0; i < h.size(); ++i) {
      h[i] = a * h[i] - (pk.p[i].is_zero() ? Integer(0) : c * pk.p[i]);
    }
    const Integer g = content(h);
    if (g.is_zero()) {
      zero = true; // dependent
      continue;
    }
    for (Integer &e : h) {
      e = math::divexact(e, g);
    }
    const Rational t = *Rational::fraction(pk.q * tn, g); // T′ = q·tn/γ, td′ = its denominator
    tn = t.numerator();
    td = t.denominator();
  }
  if (zero) {
    return out;
  }
  // r = H/(T·scale) = ρ·H, ρ = td/(tn·scale)
  std::expected<Integer, math::Error> norm = math::inner_product(ctx, h, h, what);
  if (!norm.has_value()) {
    return std::nullopt;
  }
  out.dependent = false;
  out.residual.rho = *Rational::fraction(td, tn * scale);
  out.residual.q = *std::move(norm);
  out.residual.bits = largest(h);
  out.residual.p = std::move(h);
  return out;
}

bool append(Orthogonal &o, Reduction &&r, const math::Context &ctx, std::string_view what) {
  if (!fill(o, ctx, what)) {
    return false;
  }
  RVector g(r.residual.p.size(), Rational(0));
  for (std::size_t i = 0; i < g.size(); ++i) {
    if (!r.residual.p[i].is_zero()) {
      g[i] = Rational(r.residual.p[i]) * r.residual.rho;
    }
  }
  o.norm2.push_back(r.residual.rho * r.residual.rho * Rational(r.residual.q));
  o.g.push_back(std::move(g));
  o.primitive.push_back(std::move(r.residual));
  return true;
}

Extended extend(Orthogonal &o, const RVector &v, const math::Context &ctx, std::size_t span, std::string_view what) {
  if (o.g.size() >= std::min(span, v.size())) {
    return Extended::dependent; // the space is spanned
  }
  std::optional<Reduction> r = reduce(o, v, ctx, what);
  if (!r) {
    return Extended::refused;
  }
  if (r->dependent) {
    return Extended::dependent;
  }
  return append(o, *std::move(r), ctx, what) ? Extended::added : Extended::refused;
}

} // namespace marble::construct
