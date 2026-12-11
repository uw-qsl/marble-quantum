#include "OpenPoly.h"

#include "Cost.h"
#include "Store.h"
#include "marble/math/PolynomialSum.h"

#include <algorithm>
#include <bit>
#include <format>
#include <ranges>

#include <flint/arith.h>
#include <flint/fmpq.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz.h>

namespace marble::math::detail {

std::vector<Rational> power_sum(std::uint32_t a, std::span<const Rational> b) {
  std::vector<Rational> s(std::size_t{a} + 2);
  Integer choose(1); // C(a + 1, j)
  const Rational scale = *Rational::fraction(Integer(1), Integer(std::int64_t{a} + 1));
  for (std::uint32_t j = 0; j <= a; ++j) {
    s[a + 1 - j] = Rational(choose) * b[j] * scale;
    choose = divexact(choose * Integer(std::int64_t{a} + 1 - j), Integer(std::int64_t{j} + 1));
  }
  return s;
}

SaturatingCount power_sum_ops(std::uint32_t a, std::span<const Rational> b) {
  const std::uint64_t choose = limbs(std::uint64_t{a} + 1);
  SaturatingCount out(0);
  for (std::uint32_t j = 0; j <= a; ++j) {
    const std::uint64_t number = limbs(b[j].numerator_bits() + b[j].denominator_bits()); // a number in memory
    out = out + product_ops(choose, number) + gcd_ops(choose + number, choose);
  }
  return out;
}

std::expected<std::vector<Rational>, Error> bernoulli(std::size_t n, Meter &meter) {
  // Charged by FLINT's measured time (bernoulli_steps, Cost.h). Past 2^24 numbers (the charge alone would pass any
  // budget's 64 bits), refused whatever the budget.
  if (n > (std::size_t{1} << 24U)) {
    return meter.over("math.bernoulli", "bernoulli", n, std::size_t{1} << 24U,
                      std::format("{} Bernoulli numbers are past 2^24", n));
  }
  MARBLE_RETURN_IF_ERROR(meter.spend(bernoulli_steps(n), "Bernoulli numbers"));
  std::vector<Rational> out(n);
  fmpq *numbers = _fmpq_vec_init(static_cast<slong>(n));
  arith_bernoulli_number_vec(numbers, static_cast<slong>(n));
  for (std::size_t i = 0; i < n; ++i) {
    fmpq_set(out[i].raw(), numbers + i);
  }
  _fmpq_vec_clear(numbers, static_cast<slong>(n));
  return out;
}

OpenPoly::OpenPoly(const Rational &constant) {
  if (!constant.is_zero()) {
    terms_.emplace(Exponents{}, constant);
  }
}

OpenPoly OpenPoly::slot(std::size_t index) {
  OpenPoly out;
  Exponents exponents(index + 1, 0);
  exponents[index] = 1;
  out.terms_.emplace(std::move(exponents), Rational(1));
  return out;
}

std::optional<Rational> OpenPoly::constant() const {
  if (terms_.empty()) {
    return Rational(0);
  }
  if (terms_.size() == 1 && terms_.begin()->first.empty()) {
    return terms_.begin()->second;
  }
  return std::nullopt;
}

std::uint64_t OpenPoly::degree() const {
  std::uint64_t out = 0;
  for (const auto &[exponents, coefficient] : terms_) {
    std::uint64_t total = 0;
    for (const std::uint32_t e : exponents) {
      total += e;
    }
    out = std::max(out, total);
  }
  return out;
}

Rational OpenPoly::at(std::span<const Integer> point) const {
  Rational out;
  for (const auto &[exponents, coefficient] : terms_) {
    Rational term = coefficient;
    for (std::size_t k = 0; k < exponents.size(); ++k) {
      Integer power;
      fmpz_pow_ui(power.raw(), point[k].raw(), exponents[k]);
      term *= Rational(power);
    }
    out += term;
  }
  return out;
}

void OpenPoly::add(Exponents exponents, const Rational &coefficient) {
  if (coefficient.is_zero()) {
    return;
  }
  while (!exponents.empty() && exponents.back() == 0) {
    exponents.pop_back();
  }
  const auto [slot, inserted] = terms_.try_emplace(std::move(exponents), coefficient);
  if (!inserted) {
    slot->second += coefficient;
    if (slot->second.is_zero()) {
      terms_.erase(slot);
    }
  }
}

OpenPoly &OpenPoly::operator+=(const OpenPoly &other) {
  for (const auto &[exponents, coefficient] : other.terms_) {
    add(exponents, coefficient);
  }
  return *this;
}

OpenPoly &OpenPoly::operator-=(const OpenPoly &other) {
  for (const auto &[exponents, coefficient] : other.terms_) {
    add(exponents, -coefficient);
  }
  return *this;
}

OpenPoly OpenPoly::scaled(const Rational &factor) const {
  OpenPoly out;
  for (const auto &[exponents, coefficient] : terms_) {
    out.add(exponents, coefficient * factor);
  }
  return out;
}

std::expected<OpenPoly, Error> multiply(const OpenPoly &a, const OpenPoly &b, Meter &meter) {
  MARBLE_RETURN_IF_ERROR(meter.spend(a.terms().size() * b.terms().size(), "a closed-form sum"));
  OpenPoly out;
  for (const auto &[x, c] : a.terms()) {
    for (const auto &[y, d] : b.terms()) {
      OpenPoly::Exponents sum(std::max(x.size(), y.size()), 0);
      for (std::size_t i = 0; i < sum.size(); ++i) {
        const std::uint64_t e = std::uint64_t{i < x.size() ? x[i] : 0} + (i < y.size() ? y[i] : 0);
        if (e > kMaxExponent) {
          return meter.over("math.exponent", "exponent", e, kMaxExponent,
                            std::format("an exponent of {} is too large", e));
        }
        sum[i] = static_cast<std::uint32_t>(e);
      }
      out.add(std::move(sum), c * d);
    }
  }
  return out;
}

std::expected<OpenPoly, Error> raise(const OpenPoly &p, std::uint32_t k, Meter &meter) {
  OpenPoly out(Rational(1));
  OpenPoly square = p;
  for (std::uint32_t rest = k; rest > 0; rest >>= 1U) {
    if ((rest & 1U) != 0) {
      MARBLE_ASSIGN_OR_RETURN(out, multiply(out, square, meter));
    }
    if (rest > 1) {
      MARBLE_ASSIGN_OR_RETURN(square, multiply(square, square, meter));
    }
  }
  return out;
}

std::expected<std::optional<Bounds>, Error> bounds(const OpenPoly &p, const std::vector<std::optional<Integer>> &max,
                                                   Meter &meter) {
  Bounds out;
  for (const auto &[exponents, coefficient] : p.terms()) {
    Rational at_max = coefficient; // the term's value with every slot at its maximum
    for (std::size_t s = 0; s < exponents.size(); ++s) {
      if (exponents[s] == 0) {
        continue;
      }
      if (s >= max.size()) {
        return std::nullopt;
      }
      const std::optional<Integer> &top = max[s];
      if (!top.has_value()) {
        return std::nullopt;
      }
      MARBLE_TRY(raised, pow_charged(*top, exponents[s], meter)); // charged and within the bits budget
      at_max *= Rational(raised);
    }
    if (exponents.empty() || coefficient.sign() < 0) {
      out.low += at_max;
    }
    if (exponents.empty() || coefficient.sign() > 0) {
      out.high += at_max;
    }
  }
  return out;
}

std::expected<OpenPoly, Error> sum_out(const OpenPoly &body, std::size_t index, const OpenPoly &extent, Meter &meter) {
  // body = sum_a C_a * slot^a, with C_a free of the slot.
  std::map<std::uint32_t, OpenPoly> by_degree;
  std::uint32_t top = 0;
  for (const auto &[exponents, coefficient] : body.terms()) {
    const std::uint32_t a = index < exponents.size() ? exponents[index] : 0;
    OpenPoly::Exponents rest = exponents;
    if (index < rest.size()) {
      rest[index] = 0;
    }
    by_degree[a].add(std::move(rest), coefficient);
    top = std::max(top, a);
  }
  MARBLE_TRY(numbers, bernoulli(std::size_t{top} + 1, meter));
  std::vector<OpenPoly> powers{OpenPoly(Rational(1))}; // extent^i
  for (std::uint32_t i = 1; i <= top + 1; ++i) {
    MARBLE_TRY(next, multiply(powers.back(), extent, meter));
    powers.push_back(next);
  }
  OpenPoly out;
  for (const auto &[a, c] : by_degree) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(power_sum_ops(a, numbers), "a closed-form sum"));
    const std::vector<Rational> row = power_sum(a, numbers);
    OpenPoly s; // S_a(extent)
    for (std::size_t i = 0; i < row.size(); ++i) {
      for (const auto &[exponents, coefficient] : powers[i].terms()) {
        s.add(exponents, coefficient * row[i]);
      }
    }
    MARBLE_TRY(term, multiply(c, s, meter));
    out += term;
  }
  return out;
}

} // namespace marble::math::detail

namespace marble::math {
namespace {

std::expected<PolyId, Error> evaluate_row(Context &ctx, std::span<const Rational> row, std::uint32_t power, PolyId at) {
  if (ctx.constant_value(at) == Rational(0)) {
    return ctx.constant(row.front());
  }
  if (ctx.constant_value(at) == Rational(1)) {
    return ctx.constant(Rational(power == 0 ? 1 : 0));
  }
  PolyId value = ctx.constant(Rational(0));
  for (const Rational &coefficient : std::ranges::reverse_view(row)) {
    MARBLE_ASSIGN_OR_RETURN(value, ctx.mul(value, at));
    MARBLE_ASSIGN_OR_RETURN(value, ctx.add(value, ctx.constant(coefficient)));
  }
  return value;
}

} // namespace

std::expected<PolyId, Error> sum_polynomial_over_interval(Context &ctx, std::span<const PolyId> coefficients,
                                                          PolyId lower, PolyId upper) {
  const PolyId zero = ctx.constant(Rational(0));
  while (!coefficients.empty() && coefficients.back() == zero) {
    coefficients = coefficients.first(coefficients.size() - 1);
  }
  if (coefficients.empty() || lower == upper) {
    return zero;
  }
  if (ctx.constant_value(lower) == Rational(0) &&
      (ctx.constant_value(upper) == Rational(1) || ctx.constant_value(upper) == Rational(2))) {
    // At 0 only the constant coefficient contributes. At 1 every power contributes its coefficient.
    if (ctx.constant_value(upper) == Rational(1)) {
      return coefficients.front();
    }
    MARBLE_TRY(at_one, ctx.sum(coefficients));
    return ctx.add(coefficients.front(), at_one);
  }
  const SaturatingCount degree = SaturatingCount(coefficients.size()) * std::max(ctx.degree(lower), ctx.degree(upper));
  if (coefficients.size() > ctx.budget().closed_sum_degree || coefficients.size() > ctx.budget().value_size ||
      degree.exceeds(ctx.budget().closed_sum_degree)) {
    return fail(ErrorCode::domain, "a polynomial interval sum is too large to close");
  }
  detail::Meter &meter = ctx.store().metering->active();
  MARBLE_TRY(numbers, detail::bernoulli(coefficients.size(), meter));
  PolyId value = zero;
  for (std::uint32_t power = 0; power < coefficients.size(); ++power) {
    if (coefficients[power] == zero) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::power_sum_ops(power, numbers), "an interval sum's closed form"));
    const std::vector<Rational> row = detail::power_sum(power, numbers);
    MARBLE_TRY(top, evaluate_row(ctx, row, power, upper));
    MARBLE_TRY(bottom, evaluate_row(ctx, row, power, lower));
    MARBLE_TRY(width, ctx.sub(top, bottom));
    MARBLE_TRY(term, ctx.mul(coefficients[power], width));
    MARBLE_ASSIGN_OR_RETURN(value, ctx.add(value, term));
  }
  return value;
}

} // namespace marble::math
