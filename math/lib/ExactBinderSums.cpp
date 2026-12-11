// Waves r^k·P(k) (ExactBinders.h): their arithmetic, and their closed sums and products over a piece [lo, hi) of a
// binder's range, as exact expressions whose long powers stay open where the Denoter keeps them so.
//
// Σ_{lo ≤ k < hi} k^j = S_j(hi) − S_j(lo), S_j Faulhaber's polynomial (OpenPoly.h's power_sum, the closed sums'
// coefficients). For r ≠ 1, Σ_{lo ≤ k < hi} P(k)·r^k = Q(hi)·r^hi − Q(lo)·r^lo where Q, of P's degree, has
// r·Q(k + 1) − Q(k) = P(k): its coefficients from the top down, (r − 1)·q_m + r·Σ_{i > m} C(i, m)·q_i = p_m.
// Π_{lo ≤ k < hi} c·r^k = c^(hi − lo)·r^((hi − lo)(lo + hi − 1)/2).

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "Cost.h"
#include "ExactBinders.h"
#include "Metered.h"
#include "OpenPoly.h"
#include "RationalPolynomial.h"

namespace marble::math {

BinderForms::Waves BinderForms::fixedWaves(XId v) {
  const std::optional<Rational> r = denoter_.exprs_.rational(v);
  if (r && r->is_zero()) {
    return {};
  }
  return Waves{Wave{.ratio = number(Rational(1)), .coefficients = {v}}};
}

BinderForms::Waves BinderForms::indexWaves(const IndexForm &f) {
  Waves out = fixedWaves(f.rest);
  if (!f.slope.is_zero()) {
    out = added(out, Waves{Wave{.ratio = number(Rational(1)),
                                .coefficients = {number(Rational(0)), number(Rational(f.slope))}}});
  }
  if (!f.high.is_zero()) { // high·base^shift·base^k
    const XId base = number(Rational(f.base));
    const XId scale = denoter_.power(base, number(Rational(f.shift)));
    out = added(out, Waves{Wave{.ratio = base, .coefficients = {denoter_.exprs_.mul(number(f.high), scale)}}});
  }
  return out;
}

namespace {

// Its trailing zero coefficients dropped, and its waves left with none.
BinderForms::Waves trimmed(const ExactExprs &x, BinderForms::Waves w) {
  for (BinderForms::Wave &wave : w) {
    while (!wave.coefficients.empty()) {
      const std::optional<Rational> r = x.rational(wave.coefficients.back());
      if (!r || !r->is_zero()) {
        break;
      }
      wave.coefficients.pop_back();
    }
  }
  std::erase_if(w, [](const BinderForms::Wave &wave) { return wave.coefficients.empty(); });
  return w;
}

// The coefficients as numbers, where each is one.
std::optional<std::vector<Rational>> numbers(const ExactExprs &x, const std::vector<XId> &coefficients) {
  std::vector<Rational> out;
  out.reserve(coefficients.size());
  for (const XId c : coefficients) {
    const std::optional<Rational> r = x.rational(c);
    if (!r.has_value()) {
      return std::nullopt;
    }
    out.push_back(*r);
  }
  return out;
}

} // namespace

std::optional<XId> BinderForms::fixedOf(const Waves &w) {
  if (w.empty()) {
    return number(Rational(0));
  }
  if (w.size() == 1 && w.front().coefficients.size() == 1 && denoter_.exprs_.rational(w.front().ratio) == Rational(1)) {
    return w.front().coefficients.front();
  }
  return std::nullopt;
}

bool BinderForms::isZero(const Waves &w) { return w.empty(); }

BinderForms::Waves BinderForms::added(const Waves &a, const Waves &b) {
  ExactExprs &x = denoter_.exprs_;
  Waves out = a;
  for (const Wave &wave : b) {
    const auto same = std::ranges::find_if(out, [&](const Wave &o) { return o.ratio == wave.ratio; });
    if (same == out.end()) {
      out.push_back(wave);
      continue;
    }
    std::vector<XId> &c = same->coefficients;
    c.resize(std::max(c.size(), wave.coefficients.size()), number(Rational(0)));
    for (std::size_t j = 0; j < wave.coefficients.size(); ++j) {
      c[j] = x.add(c[j], wave.coefficients[j]);
    }
  }
  return trimmed(x, std::move(out));
}

BinderForms::Waves BinderForms::scaled(const Waves &a, XId c) {
  ExactExprs &x = denoter_.exprs_;
  Waves out = a;
  for (Wave &wave : out) {
    for (XId &coefficient : wave.coefficients) {
      coefficient = x.mul(coefficient, c);
    }
  }
  return trimmed(x, std::move(out));
}

std::expected<std::optional<BinderForms::Waves>, Error> BinderForms::multiplied(const Waves &a, const Waves &b) {
  ExactExprs &x = denoter_.exprs_;
  const std::uint64_t most = x.context().budget().closed_sum_degree;
  // A product of sums of waves has a wave for each DISTINCT product of two ratios: k factors 1 + p^k of k primes have
  // 2^k, and (1 + (1/2)^k)^12 has 13, the powers of 1/2, whatever the pairs its squarings multiply. The reading holds
  // at most a few forms' terms for each of the body's nodes, as it visits at most that many points (kPointsPerNode):
  // past that many distinct ratios there is no form here, and the piece is its points'. The ratios are made first,
  // one product a pair (the pairs past the limit charged: operands within it had at most its pairs before), so that
  // no coefficient is multiplied for a product that has no form.
  const SaturatingCount limit = SaturatingCount(kPointsPerNode) * bodyNodes();
  const SaturatingCount pairs = SaturatingCount(a.size()) * b.size();
  if (pairs.exceeds(limit)) {
    MARBLE_RETURN_IF_ERROR(detail::meter_of(x.context()).spend(pairs, "a binder's form"));
  }
  std::unordered_map<std::uint32_t, std::size_t> byRatio; // the product's wave of each ratio
  std::vector<XId> ratios;
  std::vector<std::size_t> waveOf; // of each pair, in order
  waveOf.reserve(a.size() * b.size());
  for (const Wave &p : a) {
    for (const Wave &q : b) {
      const XId ratio = x.mul(p.ratio, q.ratio);
      const auto [place, isNew] = byRatio.try_emplace(ratio.value, ratios.size());
      if (isNew) {
        ratios.push_back(ratio);
        if (SaturatingCount(ratios.size()).exceeds(limit)) {
          return std::nullopt;
        }
      }
      waveOf.push_back(place->second);
    }
  }
  Waves out;
  out.reserve(ratios.size());
  for (const XId ratio : ratios) {
    out.push_back(Wave{.ratio = ratio, .coefficients = {}});
  }
  std::size_t pair = 0;
  for (const Wave &p : a) {
    const std::optional<std::vector<Rational>> pNumbers = numbers(x, p.coefficients);
    for (const Wave &q : b) {
      if (p.coefficients.size() + q.coefficients.size() - 2 > most) {
        return std::nullopt; // past the degree a closed sum takes
      }
      const std::optional<std::vector<Rational>> qNumbers = pNumbers ? numbers(x, q.coefficients) : std::nullopt;
      std::vector<XId> c;
      if (qNumbers.has_value()) {
        MARBLE_TRY(product, detail::polynomial_product(*pNumbers, *qNumbers, detail::meter_of(x.context())));
        for (const Rational &r : product) {
          c.push_back(number(r));
        }
      } else {
        c.assign(p.coefficients.size() + q.coefficients.size() - 1, number(Rational(0)));
        for (std::size_t i = 0; i < p.coefficients.size(); ++i) {
          for (std::size_t j = 0; j < q.coefficients.size(); ++j) {
            c[i + j] = x.add(c[i + j], x.mul(p.coefficients[i], q.coefficients[j]));
          }
        }
      }
      std::vector<XId> &sum = out[waveOf[pair++]].coefficients; // a ratio met again: its coefficients added
      if (sum.empty()) {
        sum = std::move(c);
        continue;
      }
      sum.resize(std::max(sum.size(), c.size()), number(Rational(0)));
      for (std::size_t j = 0; j < c.size(); ++j) {
        sum[j] = x.add(sum[j], c[j]);
      }
    }
  }
  return trimmed(x, std::move(out));
}

bool BinderForms::pointsAreShorter(const Waves &base, std::uint64_t exponent) {
  const ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> lo = x.rational(piece_.lo);
  const std::optional<Rational> hi = x.rational(piece_.hi);
  if (!lo || !hi || !lo->is_integer() || !hi->is_integer()) {
    return false;
  }
  // The power's terms, at least: its degree where the base is one polynomial, a wave for each of its factors where it
  // is several.
  std::uint64_t coefficients = 0;
  for (const Wave &wave : base) {
    coefficients += wave.coefficients.size();
  }
  if (coefficients <= 1) {
    return false; // c^m·(r^m)^k: one term whatever m
  }
  const std::uint64_t terms = exponent * (coefficients - 1);
  const Integer points = hi->numerator() - lo->numerator();
  if (!(Integer(static_cast<std::int64_t>(terms)) < points)) {
    return true;
  }
  const std::optional<std::vector<Rational>> polynomial =
      base.size() == 1 && x.rational(base.front().ratio) == Rational(1) ? numbers(x, base.front().coefficients)
                                                                        : std::nullopt;
  if (!polynomial.has_value()) {
    return false;
  }
  // By the meter's prices. A point's power, a value of at most `value` bits: its last square, of a value of half the
  // bits, and the squares before it, that product twice, and a step. The closed form: the sum of a polynomial of terms
  // + 1 coefficients, each at most (Σ|c_i|)^m, with the Bernoulli numbers it reads.
  std::uint64_t numerator = 0;
  std::uint64_t denominators = 0;
  for (const Rational &c : *polynomial) {
    numerator = std::max(numerator, c.numerator_bits());
    denominators += c.denominator_bits() > 1 ? c.denominator_bits() : 0;
  }
  const std::uint64_t end = std::max(lo->numerator().bits(), hi->numerator().bits());
  const auto width = static_cast<std::uint64_t>(std::bit_width(coefficients));
  const SaturatingCount value = (SaturatingCount(end) * (coefficients - 1) + numerator + width) * exponent;
  const SaturatingCount half = detail::limbs(value.dividedBy(2));
  const SaturatingCount atPoints = count_of(points) * ((detail::product_ops(half, half) * 2) + detail::kStepOps);
  const std::optional<std::uint64_t> coefficientBits =
      (SaturatingCount(numerator + width) * exponent).atMost(x.context().budget().number_bits);
  const std::optional<std::uint64_t> denominatorBits =
      (SaturatingCount(denominators) * exponent).atMost(x.context().budget().number_bits);
  if (!coefficientBits || !denominatorBits) {
    return true; // a coefficient past what a number may take: no polynomial to sum
  }
  const SaturatingCount closed = detail::polynomial_sum_ops(terms + 1, *coefficientBits, *denominatorBits, end) +
                                 (detail::bernoulli_steps(terms + 1) * detail::kStepOps);
  return !atPoints.exceeds(closed);
}

std::expected<std::optional<BinderForms::Waves>, Error> BinderForms::raised(const Waves &base, const Rational &m) {
  const ExactExprs &x = denoter_.exprs_;
  const std::uint64_t most = x.context().budget().closed_sum_degree;
  const std::optional<std::uint64_t> exponent = m.is_integer() ? m.numerator().as_natural_at_most(most) : std::nullopt;
  if (!exponent.has_value()) {
    return std::nullopt;
  }
  if (pointsAreShorter(base, *exponent)) {
    return std::nullopt;
  }
  Waves out = fixedWaves(number(Rational(1)));
  for (auto bit = static_cast<unsigned>(std::bit_width(*exponent)); bit-- > 0;) { // from the exponent's top bit
    std::optional<Waves> squared;
    MARBLE_ASSIGN_OR_RETURN(squared, multiplied(out, out));
    if (!squared.has_value()) {
      return std::nullopt;
    }
    out = *std::move(squared);
    if (((*exponent >> bit) & 1U) != 0) {
      std::optional<Waves> next;
      MARBLE_ASSIGN_OR_RETURN(next, multiplied(out, base));
      if (!next.has_value()) {
        return std::nullopt;
      }
      out = *std::move(next);
    }
  }
  return out;
}

std::expected<std::optional<XId>, Error> BinderForms::sumOfNumbers(const std::vector<XId> &p, const Piece &piece) {
  const ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> lo = x.rational(piece.lo);
  const std::optional<Rational> hi = x.rational(piece.hi);
  if (!lo || !hi || !lo->is_integer() || !hi->is_integer()) {
    return std::nullopt;
  }
  const std::optional<std::vector<Rational>> coefficients = numbers(x, p);
  if (!coefficients.has_value() || detail::polynomial_sum_bits(*coefficients, lo->numerator(), hi->numerator())
                                       .exceeds(x.context().budget().number_bits)) {
    return std::nullopt;
  }
  MARBLE_TRY(sum,
             detail::polynomial_sum(*coefficients, lo->numerator(), hi->numerator(), detail::meter_of(x.context())));
  return number(sum);
}

std::expected<std::vector<XId>, Error> BinderForms::powerSums(std::size_t degree, XId at) {
  ExactExprs &x = denoter_.exprs_;
  detail::Meter &meter = detail::meter_of(x.context());
  MARBLE_TRY(bernoulli, detail::bernoulli(degree + 2, meter));
  std::vector<XId> powers{number(Rational(1))}; // at^i
  std::vector<XId> out;
  for (std::size_t j = 0; j <= degree; ++j) {
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(detail::power_sum_ops(static_cast<std::uint32_t>(j), bernoulli), "a closed-form sum"));
    const std::vector<Rational> row = detail::power_sum(static_cast<std::uint32_t>(j), bernoulli);
    std::vector<XId> terms;
    for (std::size_t i = 0; i < row.size(); ++i) {
      while (powers.size() <= i) {
        powers.push_back(denoter_.power(at, number(Rational(static_cast<std::int64_t>(powers.size())))));
      }
      if (!row[i].is_zero()) {
        terms.push_back(x.mul(number(row[i]), powers[i]));
      }
    }
    out.push_back(x.add(terms));
  }
  return out;
}

std::expected<std::optional<XId>, Error> BinderForms::sumOver(const Waves &w, const Piece &piece) {
  ExactExprs &x = denoter_.exprs_;
  std::vector<XId> parts;
  for (const Wave &wave : w) {
    const std::vector<XId> &p = wave.coefficients;
    if (x.rational(wave.ratio) == Rational(1)) {
      MARBLE_TRY(ofNumbers, sumOfNumbers(p, piece));
      if (ofNumbers.has_value()) {
        parts.push_back(*ofNumbers);
        continue;
      }
      // Σ_j p_j (S_j(hi) − S_j(lo)), an end or a coefficient open
      MARBLE_TRY(high, powerSums(p.size() - 1, piece.hi));
      MARBLE_TRY(low, powerSums(p.size() - 1, piece.lo));
      for (std::size_t j = 0; j < p.size(); ++j) {
        parts.push_back(x.mul(p[j], x.sub(high[j], low[j])));
      }
      continue;
    }
    const XId r = wave.ratio;
    if (x.equals(r, number(Rational(1))) != Truth::no) {
      return std::nullopt; // a ratio not proved other than 1
    }
    // Q from the top down: q_m = (p_m − r·Σ_{i > m} C(i, m)·q_i) / (r − 1)
    const XId less = x.sub(r, number(Rational(1)));
    std::vector<XId> q(p.size(), number(Rational(0)));
    for (std::size_t m = p.size(); m-- > 0;) {
      std::vector<XId> above;
      Integer binomial(1); // C(i, m), i from m + 1 up
      for (std::size_t i = m + 1; i < p.size(); ++i) {
        binomial = binomial * Integer(static_cast<std::int64_t>(i));
        const Rational choose = *Rational::fraction(binomial, Integer(static_cast<std::int64_t>(i - m)));
        binomial = choose.numerator();
        above.push_back(x.mul(number(choose), q[i]));
      }
      q[m] = x.quotient(x.sub(p[m], x.mul(r, x.add(above))), less);
    }
    const auto at = [&](XId k) {
      std::vector<XId> terms;
      terms.reserve(q.size());
      for (std::size_t i = 0; i < q.size(); ++i) {
        terms.push_back(x.mul(q[i], denoter_.power(k, number(Rational(static_cast<std::int64_t>(i))))));
      }
      return x.mul(x.add(terms), denoter_.power(r, k));
    };
    parts.push_back(x.sub(at(piece.hi), at(piece.lo)));
  }
  return x.add(parts);
}

std::expected<std::optional<XId>, Error> BinderForms::productOver(const Waves &w, const Piece &piece) {
  ExactExprs &x = denoter_.exprs_;
  if (w.empty()) {
    return number(Rational(0)); // a factor 0, at the piece's points (at least one)
  }
  // s·k + t with a root −t/s at an integer of the piece: a factor 0 (k! over Range m reads k = 0)
  if (w.size() == 1 && w.front().coefficients.size() == 2 && x.rational(w.front().ratio) == Rational(1)) {
    const std::optional<Rational> t = x.rational(w.front().coefficients[0]);
    const std::optional<Rational> s = x.rational(w.front().coefficients[1]);
    if (t && s && !s->is_zero()) {
      const Rational root = *divide(-*t, *s);
      if (root.is_integer() && atMost(piece.lo, number(root)) == true && below(number(root), piece.hi) == true) {
        return number(Rational(0));
      }
    }
  }
  if (w.size() != 1 || w.front().coefficients.size() != 1) {
    return std::nullopt; // a product of a polynomial in k with no 0 (a rising factorial): no closed form here
  }
  const XId c = w.front().coefficients.front();
  const XId r = w.front().ratio;
  const XId length = x.sub(piece.hi, piece.lo);
  const XId constant = denoter_.power(c, length);
  if (x.rational(r) == Rational(1)) {
    return constant;
  }
  // Σ k over the piece, (hi − lo)(lo + hi − 1)/2: a number where its ends are, else kept open for r > 0 alone (a power
  // to it, not proved an integer by its form, is the principal one, equal for r > 0)
  const XId exponent = x.mul(std::vector<XId>{number(*Rational::fraction(Integer(1), Integer(2))), length,
                                              x.add(std::vector<XId>{piece.lo, piece.hi, number(Rational(-1))})});
  const std::optional<Rational> ratio = x.rational(r);
  if (!x.rational(exponent).has_value() && !(ratio && ratio->sign() > 0)) {
    return std::nullopt;
  }
  const XId powers = denoter_.power(r, exponent);
  return denoter_.powers_ == Powers::open ? x.mul_open(constant, powers) : x.mul(constant, powers);
}

} // namespace marble::math
