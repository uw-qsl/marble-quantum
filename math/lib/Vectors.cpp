// Vectors of numbers (Vectors.h).

#include "marble/math/Vectors.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>
#include <cassert>

#include "Cost.h"

namespace marble::math {
namespace {

// a's conjugate: a itself where it is decided real.
XId conjugate(ExactExprs &x, XId a) { return x.is_real(a) == Truth::yes ? a : x.conj(a); }

// The visit of `entries` entries charged before it; a refusal stays on the meter (ExactExprs's convention).
void visit(const ExactExprs &x, std::size_t entries) {
  const std::expected<void, Error> charged =
      x.context().spend_ops(SaturatingCount(entries) * detail::kVectorEntryOps, "a vector's entries");
  static_cast<void>(charged); // the next charge returns the refusal
}

// The arithmetic of a product and of its sum into the running total, each charged before it is done.
SaturatingCount product_ops(const Integer &a, const Integer &b) {
  return detail::product_ops(detail::limbs(a.bits()), detail::limbs(b.bits()));
}
SaturatingCount sum_ops(const Integer &a, const Integer &b) {
  return SaturatingCount(detail::limbs(a.bits())) + detail::limbs(b.bits());
}
SaturatingCount product_ops(const Rational &a, const Rational &b) { return detail::product_ops(a, b); }
SaturatingCount sum_ops(const Rational &a, const Rational &b) { return detail::sum_ops(a, b); }

template <class Number>
std::expected<Number, Error> sum_of_products(const Context &ctx, std::span<const Number> a, std::span<const Number> b,
                                             std::string_view what) {
  assert(a.size() == b.size() && "an inner product of two vectors of one size");
  if (std::expected<void, Error> visited = ctx.spend_ops(SaturatingCount(a.size()) * detail::kNumberEntryOps, what);
      !visited.has_value()) {
    return std::unexpected(visited.error());
  }
  Number out(0);
  for (std::size_t k = 0; k < a.size(); ++k) {
    if (a[k].is_zero() || b[k].is_zero()) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(ctx));
      continue;
    }
    if (std::expected<void, Error> multiplied = ctx.spend_ops(product_ops(a[k], b[k]), what); !multiplied.has_value()) {
      return std::unexpected(multiplied.error());
    }
    const Number product = a[k] * b[k];
    if (std::expected<void, Error> added = ctx.spend_ops(sum_ops(out, product), what); !added.has_value()) {
      return std::unexpected(added.error());
    }
    out += product;
  }
  return out;
}

} // namespace

XId inner_product(ExactExprs &x, std::span<const XId> a, std::span<const XId> b) {
  assert(a.size() == b.size() && "an inner product of two vectors of one size");
  visit(x, a.size());
  std::vector<XId> terms;
  terms.reserve(a.size());
  for (std::size_t k = 0; k < a.size(); ++k) {
    terms.push_back(x.mul(conjugate(x, a[k]), b[k]));
  }
  return x.add(terms);
}

XId squared_norm(ExactExprs &x, std::span<const XId> a) {
  visit(x, a.size());
  std::vector<XId> terms;
  terms.reserve(a.size());
  for (const XId e : a) {
    const XId modulus = x.is_real(e) == Truth::yes ? e : x.abs(e);
    terms.push_back(x.mul(modulus, modulus));
  }
  return x.add(terms);
}

std::vector<XId> conj(ExactExprs &x, std::span<const XId> a) {
  visit(x, a.size());
  std::vector<XId> out;
  out.reserve(a.size());
  for (const XId e : a) {
    out.push_back(conjugate(x, e));
  }
  return out;
}

Truth is_real(ExactExprs &x, std::span<const XId> a) {
  visit(x, a.size());
  Truth out = Truth::yes;
  for (const XId e : a) {
    const Truth real = x.is_real(e);
    if (real == Truth::no) {
      return Truth::no;
    }
    if (real == Truth::unknown) {
      out = Truth::unknown;
    }
  }
  return out;
}

std::optional<PhaseTimesReal> as_phase_times_real(ExactExprs &x, std::span<const XId> a) {
  visit(x, a.size());
  const auto first = std::ranges::find_if(a, [&](XId e) { return x.is_zero(e) != Truth::yes; });
  if (first == a.end() || x.is_zero(*first) != Truth::no) {
    return std::nullopt;
  }
  const XId modulus = x.abs(*first);
  const XId inverse = x.quotient(conjugate(x, *first), modulus); // conj(phase)
  PhaseTimesReal out{.phase = x.quotient(*first, modulus), .direction = {}};
  out.direction.reserve(a.size());
  for (const XId e : a) {
    const XId real = x.mul(inverse, e);
    if (x.is_real(real) != Truth::yes) {
      return std::nullopt;
    }
    const std::optional<std::pair<XId, XId>> parts = x.parts(real);
    if (!parts.has_value()) {
      return std::nullopt;
    }
    out.direction.push_back(parts->first);
  }
  return out;
}

std::expected<Integer, Error> inner_product(const Context &ctx, std::span<const Integer> a, std::span<const Integer> b,
                                            std::string_view what) {
  return sum_of_products(ctx, a, b, what);
}

std::expected<Rational, Error> inner_product(const Context &ctx, std::span<const Rational> a,
                                             std::span<const Rational> b, std::string_view what) {
  return sum_of_products(ctx, a, b, what);
}

std::expected<Rational, Error> squared_norm(const Context &ctx, std::span<const Rational> a, std::string_view what) {
  return sum_of_products(ctx, a, a, what);
}

} // namespace marble::math
