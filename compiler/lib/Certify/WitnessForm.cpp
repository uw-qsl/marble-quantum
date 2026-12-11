// A witness vector and the closed forms of its quotient (WitnessForm.h).

#include "marble/math/PolynomialSum.h"

#include "Certify/Ring.h"
#include "Certify/WitnessForm.h"

#include <algorithm>

#include "Certify/Failures.h"
#include "Certify/Phase.h"

namespace marble::certify {

using math::PolyId;
using math::Rational;
using math::XId;

std::string key(const Witness &w) {
  std::string out;
  for (const Profile &p : w) {
    if (p.support) {
      out += "(" + std::to_string(p.support->first.value()) + ".." + std::to_string(p.support->second.value()) + ")";
    }
    out += p.turn.text() + "[";
    for (const PolyId c : p.taper) {
      out += std::to_string(c.value()) + ";";
    }
    out += ']';
  }
  return out;
}

namespace {

// The product of index polynomials.
std::optional<IndexPoly> product(math::Context &ctx, Failures &failures, const std::vector<IndexPoly> &factors) {
  IndexPoly out{ctx.constant(Rational(1))};
  for (const IndexPoly &f : factors) {
    std::optional<IndexPoly> next = failures.keep(times(ctx, out, f));
    if (!next) {
      return std::nullopt;
    }
    out = *std::move(next);
  }
  return out;
}

// One component of one term: the factor of the form (a complex value) it contributes.
std::optional<XId> component(math::ExactExprs &x, Failures &failures, const Pairing &g, const Profile &y,
                             const Profile &w) {
  math::Context &ctx = x.context();
  const std::optional<IndexPoly> rowPower = monomial(ctx, g.rowPower);
  const std::optional<IndexPoly> colPower = monomial(ctx, g.colPower);
  if (!rowPower || !colPower) {
    return std::nullopt;
  }
  if (g.periodic) {
    return std::nullopt; // the sum wraps: left to the push (CertifierApply.cpp)
  }
  if (g.paired) {
    // Σ_(i ∈ [lower, upper)) taper_y(i)·i^a·(i + d)^b·taper_x(i + d), the characters e^(−2πi·turn_y·i)·e^(2πi·turn_x·(i
    // + d)) a constant z^d where the turns agree
    if (!(y.turn == w.turn)) {
      return std::nullopt;
    }
    const std::optional<IndexPoly> moved = failures.keep(shifted(ctx, w.taper, g.offset));
    const std::optional<IndexPoly> column = failures.keep(shifted(ctx, *colPower, g.offset));
    const std::optional<IndexPoly> all =
        moved && column ? product(ctx, failures, {y.taper, *rowPower, *column, *moved}) : std::nullopt;
    const std::optional<PolyId> sum =
        all ? failures.keep(math::sum_polynomial_over_interval(ctx, *all, g.lower, g.upper)) : std::nullopt;
    return sum ? std::optional(x.mul(phase(x, w.turn, g.offset), x.size(*sum))) : std::nullopt;
  }
  // (Σ_(i ∈ rows) taper_y(i)·i^a)·(Σ_(j ∈ columns) j^b·taper_x(j)), characters of turn 0 only
  if (!y.turn.is_zero() || !w.turn.is_zero()) {
    return std::nullopt;
  }
  const std::optional<IndexPoly> rowPart = product(ctx, failures, {y.taper, *rowPower});
  const std::optional<IndexPoly> colPart = product(ctx, failures, {w.taper, *colPower});
  const std::optional<PolyId> rows =
      rowPart ? failures.keep(math::sum_polynomial_over_interval(ctx, *rowPart, g.lower, g.upper)) : std::nullopt;
  const std::optional<PolyId> cols =
      colPart ? failures.keep(math::sum_polynomial_over_interval(ctx, *colPart, g.colLower, g.colUpper)) : std::nullopt;
  return rows && cols ? std::optional(x.mul(x.size(*rows), x.size(*cols))) : std::nullopt;
}

} // namespace

std::optional<XId> bilinear(math::ExactExprs &x, Failures &failures, const Entries &entries, const Witness &left,
                            const Witness &right) {
  if (std::ranges::any_of(left, [](const Profile &p) { return p.support.has_value(); }) ||
      std::ranges::any_of(right, [](const Profile &p) { return p.support.has_value(); }) || !entries.square() ||
      left.size() != entries.rowExtents.size() || right.size() != entries.rowExtents.size()) {
    return std::nullopt;
  }
  std::vector<XId> terms;
  for (const EntryTerm &t : entries.terms) {
    std::vector<XId> factors{t.coefficient};
    for (std::size_t k = 0; k < left.size(); ++k) {
      const std::optional<XId> c = component(x, failures, t.pairings[k], left[k], right[k]);
      if (!c) {
        return std::nullopt;
      }
      factors.push_back(*c);
    }
    terms.push_back(x.mul(factors));
  }
  return x.add(terms);
}

std::optional<PolyId> overlap(math::Context &ctx, Failures &failures, PolyId extent, const Profile &left,
                              const Profile &right) {
  if (!(left.turn == right.turn) || left.support != right.support) {
    return std::nullopt;
  }
  const std::optional<IndexPoly> both = failures.keep(times(ctx, left.taper, right.taper));
  const auto [low, high] = rangeOf(ctx, left, extent);
  return both ? failures.keep(math::sum_polynomial_over_interval(ctx, *both, low, high)) : std::nullopt;
}

std::pair<PolyId, PolyId> rangeOf(math::Context &ctx, const Profile &p, PolyId extent) {
  return p.support ? *p.support : std::pair(ctx.constant(Rational(0)), extent);
}

std::optional<PolyId> inner(math::Context &ctx, Failures &failures, const std::vector<PolyId> &extents,
                            const Witness &left, const Witness &right) {
  if (left.size() != extents.size() || right.size() != extents.size()) {
    return std::nullopt;
  }
  const Ring ring(ctx, failures);
  PolyId out = ctx.constant(Rational(1));
  for (std::size_t k = 0; k < left.size(); ++k) {
    const std::optional<PolyId> sum = overlap(ctx, failures, extents[k], left[k], right[k]);
    const std::optional<PolyId> next = sum ? ring.mul(out, *sum) : std::nullopt;
    if (!next) {
      return std::nullopt;
    }
    out = *next;
  }
  return out;
}

std::optional<XId> entryAt(math::ExactExprs &x, Failures &failures, const Profile &p, std::int64_t v, Side side) {
  math::Context &ctx = x.context();
  const math::Integer at(v);
  if (p.support) {
    const std::optional<Rational> low = ctx.constant_value(p.support->first);
    const std::optional<Rational> high = ctx.constant_value(p.support->second);
    if (!low || !high) {
      return std::nullopt;
    }
    if (Rational(at) < *low || !(Rational(at) < *high)) {
      return x.number(Rational(0));
    }
  }
  // taper(v), the sum over [v, v + 1)
  const std::optional<PolyId> taper = failures.keep(math::sum_polynomial_over_interval(
      ctx, p.taper, ctx.constant(Rational(at)), ctx.constant(Rational(at + math::Integer(1)))));
  if (!taper) {
    return std::nullopt;
  }
  if (ctx.constant_value(*taper) == Rational(0)) {
    return x.number(Rational(0));
  }
  return x.mul(x.size(*taper), phase(x, p.turn, side == Side::row ? -at : at));
}

} // namespace marble::certify
