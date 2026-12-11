// A cone's share of a weighted lattice-point sum (Polytope.h), read off as the constant term of a Laurent series. The
// cone's points are p + G n, n in N^d, so on the line xi = t l
//   sum_x w(x) e^(t <l, x>) = sum_p e^(t <l, p>) sum_beta c_beta prod_j L_(beta_j)(t <l, g_j>),
// where w(p + G n) = sum_beta c_beta n^beta and L_b(s) = sum_(n >= 0) n^b e^(s n) = (d/ds)^b 1 / (1 - e^s), whose
// Laurent series is -sum_k B_k / k! falling(k - 1, b) s^(k - 1 - b) (Bernoulli numbers, B_1 = -1/2). Each factor
// has a pole at t = 0; their sum over all cones does not, and its constant term is the sum of the weight.

#include <algorithm>
#include <map>
#include <span>
#include <utility>

#include <flint/fmpq.h>

#include "Polytope.h"

namespace marble::math::detail {
namespace {

// A truncated Laurent series: the coefficient of t^(low + i) is c[i].
struct Laurent {
  std::int64_t low = 0;
  std::vector<Rational> c;
};

// a * b, keeping orders up to `top` (the terms above cannot reach the constant term).
Laurent multiply(const Laurent &a, const Laurent &b, std::int64_t top) {
  Laurent out{.low = a.low + b.low};
  const std::int64_t size = std::max<std::int64_t>(0, top - out.low + 1);
  out.c.resize(static_cast<std::size_t>(size));
  for (std::size_t i = 0; i < a.c.size(); ++i) {
    if (a.c[i].is_zero()) {
      continue;
    }
    for (std::size_t j = 0; j < b.c.size() && std::cmp_less(i + j, size); ++j) {
      out.c[i + j] += a.c[i] * b.c[j];
    }
  }
  return out;
}

// L_b(t * slope), up to order `top` (slope != 0).
Laurent power_sum_series(std::uint32_t b, const Rational &slope, std::int64_t top, std::span<const Rational> numbers) {
  Laurent out{.low = -1 - static_cast<std::int64_t>(b)};
  Rational factorial(1); // k!
  Rational power;        // slope^(low + k), the power of s, and of t
  fmpq_pow_si(power.raw(), slope.raw(), out.low);
  for (std::int64_t k = 0; out.low + k <= top; ++k) {
    if (k > 0) {
      factorial *= Rational(k);
      power *= slope;
    }
    Rational falling(1); // (k - 1)(k - 2) ... (k - b)
    for (std::uint32_t i = 0; i < b; ++i) {
      falling *= Rational(k - 1 - static_cast<std::int64_t>(i));
    }
    out.c.push_back(-numbers[static_cast<std::size_t>(k)] * falling * power * *divide(Rational(1), factorial));
  }
  return out;
}

} // namespace

std::expected<Rational, Error> cone_contribution(const ConeTerm &cone, const OpenPoly &weight,
                                                 const std::vector<Integer> &direction,
                                                 std::span<const Rational> numbers, Meter &meter) {
  const std::size_t d = cone.generators.size();
  std::vector<Rational> slopes; // <l, g_j>
  for (const std::vector<Integer> &g : cone.generators) {
    Integer s(0);
    for (std::size_t k = 0; k < d; ++k) {
      s += direction[k] * g[k];
    }
    if (s.is_zero()) {
      return internal_error("cone_contribution: the direction is orthogonal to a generator");
    }
    slopes.push_back(Rational(s));
  }
  const auto top = static_cast<std::int64_t>(d + weight.degree()); // `numbers` holds 2 top + 3 Bernoulli numbers
  // The weight in the cone's coordinates with the point left symbolic, once per cone: w(x + G n), with n_j in slot j
  // and x_k in slot d + k; grouped by the monomial n^beta, its coefficient C_beta(x).
  std::vector<OpenPoly> coordinates;
  for (std::size_t k = 0; k < d; ++k) {
    OpenPoly x = OpenPoly::slot(d + k);
    for (std::size_t j = 0; j < d; ++j) {
      if (!cone.generators[j][k].is_zero()) {
        x += OpenPoly::slot(j).scaled(Rational(cone.generators[j][k]));
      }
    }
    coordinates.push_back(std::move(x));
  }
  OpenPoly symbolic;
  for (const auto &[exponents, coefficient] : weight.terms()) {
    OpenPoly term(coefficient);
    for (std::size_t k = 0; k < exponents.size(); ++k) {
      if (exponents[k] != 0) {
        MARBLE_TRY(raised, raise(coordinates[k], exponents[k], meter));
        MARBLE_ASSIGN_OR_RETURN(term, multiply(term, raised, meter));
      }
    }
    symbolic += term;
  }
  std::map<OpenPoly::Exponents, OpenPoly> by_beta;
  for (const auto &[exponents, coefficient] : symbolic.terms()) {
    OpenPoly::Exponents beta(exponents.begin(),
                             exponents.begin() + static_cast<std::ptrdiff_t>(std::min(d, exponents.size())));
    OpenPoly::Exponents x_part;
    if (exponents.size() > d) {
      x_part.assign(exponents.begin() + static_cast<std::ptrdiff_t>(d), exponents.end());
    }
    while (!beta.empty() && beta.back() == 0) {
      beta.pop_back();
    }
    by_beta[beta].add(x_part, coefficient);
  }
  // Each point adds C_beta(p) e^(t <l, p>) to the series of beta; the series of n^beta is then needed once per cone.
  std::map<OpenPoly::Exponents, std::vector<Rational>> accumulated;
  for (const std::vector<Integer> &point : cone.points) {
    MARBLE_RETURN_IF_ERROR(meter.spend(by_beta.size() * static_cast<std::uint64_t>(top + 1), "a cone's series"));
    Integer offset(0); // <l, p>
    for (std::size_t k = 0; k < d; ++k) {
      offset += direction[k] * point[k];
    }
    std::vector<Rational> exponential; // (<l, p> t)^k / k!
    Rational term(1);
    for (std::int64_t k = 0; k <= top; ++k) {
      if (k > 0) {
        term = term * Rational(offset) * *divide(Rational(1), Rational(k));
      }
      exponential.push_back(term);
    }
    for (const auto &[beta, polynomial] : by_beta) {
      const Rational value = polynomial.at(point); // C_beta(point)
      if (value.is_zero()) {
        continue;
      }
      std::vector<Rational> &series = accumulated[beta];
      series.resize(static_cast<std::size_t>(top + 1));
      for (std::size_t k = 0; k < series.size(); ++k) {
        series[k] += value * exponential[k];
      }
    }
  }
  std::map<std::pair<std::size_t, std::uint32_t>, Laurent> power_sums; // L_b(t <l, g_j>), by (j, b)
  Rational out;
  for (const auto &[beta, series] : accumulated) {
    MARBLE_RETURN_IF_ERROR(meter.spend(static_cast<std::uint64_t>(d * top * top), "a cone's series"));
    Laurent product{.low = 0, .c = series};
    for (std::size_t j = 0; j < d; ++j) {
      const std::uint32_t b = j < beta.size() ? beta[j] : 0;
      auto [it, inserted] = power_sums.try_emplace(std::pair(j, b));
      if (inserted) {
        it->second = power_sum_series(b, slopes[j], top, numbers);
      }
      product = multiply(product, it->second, top);
    }
    const std::int64_t at_zero = -product.low;
    if (at_zero >= 0 && std::cmp_less(at_zero, product.c.size())) {
      out += product.c[static_cast<std::size_t>(at_zero)];
    }
  }
  return cone.sign > 0 ? out : -out;
}

} // namespace marble::math::detail
