#include "LocalPoly.h"
#include "marble/math/CheckForCompilationStop.h"

#include <algorithm>
#include <cstdlib>
#include <format>

#include "Flint.h"
#include "Store.h"

namespace marble::math::detail {
namespace {

std::unexpected<Error> over_terms(Meter &meter) {
  return meter.over("math.nodes", knobName(Knob::value_size), std::nullopt, meter.budget().value_size,
                    std::format("a polynomial of more than {} terms, the nodes budget", meter.budget().value_size));
}

std::unexpected<Error> over_bits(Meter &meter) {
  return meter.over("math.value-bits", knobName(Knob::number_bits), std::nullopt, meter.budget().number_bits,
                    std::format("a coefficient of more than {} bits (the budget)", meter.budget().number_bits));
}

std::uint64_t max_limbs(const std::map<LocalPoly::Exponents, Integer> &terms) {
  std::uint64_t bits = 0;
  for (const auto &[exponents, c] : terms) {
    bits = std::max(bits, c.bits());
  }
  return limbs(bits);
}

} // namespace

std::uint32_t LocalPoly::exponent_at(const Exponents &exponents, std::size_t var) {
  const auto at = std::ranges::lower_bound(exponents, var, std::less<>(), &Exponent::variable);
  return at != exponents.end() && at->variable == var ? at->power : 0;
}

void LocalPoly::set_exponent(Exponents &exponents, std::size_t var, std::uint32_t power) {
  const auto at = std::ranges::lower_bound(exponents, var, std::less<>(), &Exponent::variable);
  if (at != exponents.end() && at->variable == var) {
    if (power == 0) {
      exponents.erase(at);
    } else {
      at->power = power;
    }
  } else if (power != 0) {
    exponents.insert(at, Exponent{.variable = var, .power = power});
  }
}

void LocalPoly::add(const Exponents &exponents, const Integer &c) {
  if (c.is_zero()) {
    return;
  }
  const auto [slot, inserted] = terms_.try_emplace(exponents, c);
  if (!inserted) {
    slot->second += c;
    if (slot->second.is_zero()) {
      terms_.erase(slot);
    }
  }
}

LocalPoly LocalPoly::constant(std::size_t vars, const Integer &c) {
  LocalPoly out(vars);
  out.add({}, c);
  return out;
}

LocalPoly LocalPoly::variable(std::size_t vars, std::size_t var) {
  LocalPoly out(vars);
  out.add({Exponent{.variable = var, .power = 1}}, Integer(1));
  return out;
}

LocalPoly LocalPoly::negated() const {
  LocalPoly out(vars_);
  for (const auto &[exponents, c] : terms_) {
    out.add(exponents, -c);
  }
  return out;
}

LocalPoly LocalPoly::plus(const LocalPoly &other) const {
  LocalPoly out = *this;
  for (const auto &[exponents, c] : other.terms_) {
    out.add(exponents, c);
  }
  return out;
}

std::expected<LocalPoly, Error> LocalPoly::times(const LocalPoly &other, Meter &meter) const {
  // Every pair, its exponents added and its coefficients multiplied, at the largest coefficients' cost.
  if (max_limbs(terms_) + max_limbs(other.terms_) > limbs(meter.budget().number_bits) + 1) {
    return over_bits(meter);
  }
  const SaturatingCount pairs = SaturatingCount(terms_.size()) * other.terms_.size();
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(pairs * (local_term_ops(vars_) + product_ops(max_limbs(terms_), max_limbs(other.terms_))),
                      "the decider's product"));
  LocalPoly out(vars_);
  Exponents exponents;
  for (const auto &[a, x] : terms_) {
    for (const auto &[b, y] : other.terms_) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      exponents.clear();
      auto left = a.begin();
      auto right = b.begin();
      while (left != a.end() && right != b.end()) {
        MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
        if (left->variable < right->variable) {
          exponents.push_back(*left++);
        } else if (right->variable < left->variable) {
          exponents.push_back(*right++);
        } else {
          const std::uint64_t power = std::uint64_t{left->power} + right->power;
          if (power > kMaxExponent) {
            return meter.over("math.exponent", "exponent", power, kMaxExponent,
                              std::format("an exponent of {} is too large", power));
          }
          exponents.push_back(Exponent{.variable = left->variable, .power = static_cast<std::uint32_t>(power)});
          ++left;
          ++right;
        }
      }
      exponents.insert(exponents.end(), left, a.end());
      exponents.insert(exponents.end(), right, b.end());
      out.add(exponents, x * y);
      if (out.terms_.size() > meter.budget().value_size) {
        return over_terms(meter);
      }
    }
  }
  return out;
}

std::expected<LocalPoly, Error> LocalPoly::shifted(std::size_t var, const Integer &k, Meter &meter) const {
  if (k.is_zero()) {
    return *this;
  }
  // Group the terms by their exponents in the other variables: each group is a polynomial in x_var.
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(local_term_ops(vars_) * terms_.size() * 2, "the decider's shift"));
  std::map<Exponents, std::vector<std::pair<std::uint32_t, Integer>>> groups;
  for (const auto &[exponents, c] : terms_) {
    Exponents rest = exponents;
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
    set_exponent(rest, var, 0);
    groups[rest].emplace_back(exponent_at(exponents, var), c);
  }
  LocalPoly out(vars_);
  IntPoly poly;
  for (const auto &[rest, members] : groups) {
    // A Taylor shift (taylor_shift_steps, Cost.h), charged before the dense polynomial is built, since a huge degree
    // makes the dense form itself unaffordable. Then each coefficient is added to the result.
    std::uint64_t n = 0;
    std::uint64_t bits = 0;
    for (const auto &[degree, c] : members) {
      n = std::max<std::uint64_t>(n, std::uint64_t{degree} + 1);
      bits = std::max(bits, c.bits());
    }
    MARBLE_RETURN_IF_ERROR(meter.spend(taylor_shift_steps(n, bits, k.bits()), "the decider's shift"));
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(n) * local_term_ops(vars_), "the decider's shift"));
    fmpz_poly_zero(poly.get());
    for (const auto &[degree, c] : members) {
      fmpz_poly_set_coeff_fmpz(poly.get(), static_cast<slong>(degree), c.raw());
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
    }
    fmpz_poly_taylor_shift(poly.get(), poly.get(), k.raw());
    Exponents exponents = rest;
    for (slong d = 0; d < fmpz_poly_length(poly.get()); ++d) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      Integer c;
      fmpz_poly_get_coeff_fmpz(c.raw(), poly.get(), d);
      set_exponent(exponents, var, static_cast<std::uint32_t>(d));
      out.add(exponents, c);
    }
    if (out.terms_.size() > meter.budget().value_size) {
      return over_terms(meter);
    }
  }
  return out;
}

std::expected<LocalPoly, Error> LocalPoly::substituted(std::size_t var, const LocalPoly &value, Meter &meter) const {
  LocalPoly out(vars_);
  std::vector<LocalPoly> powers = {constant(vars_, Integer(1))}; // value^0, value^1, ...
  for (const auto &[exponents, c] : terms_) {
    const std::uint32_t power = exponent_at(exponents, var);
    while (powers.size() <= power) {
      std::expected<LocalPoly, Error> next = powers.back().times(value, meter);
      if (!next.has_value()) {
        return next;
      }
      powers.push_back(*std::move(next));
    }
    Exponents rest = exponents;
    set_exponent(rest, var, 0);
    LocalPoly monomial(vars_);
    monomial.add(rest, c);
    MARBLE_TRY(term, monomial.times(powers[power], meter));
    for (const auto &[e, d] : term.terms_) { // added in place: a copy of `out` per term would be quadratic
      out.add(e, d);
    }
    if (out.terms_.size() > meter.budget().value_size) {
      return over_terms(meter);
    }
  }
  return out;
}

std::expected<LocalPoly, Error> LocalPoly::divided(std::size_t var, const Integer &f, Meter &meter) const {
  if (max_limbs(terms_) + limbs(f.bits()) >
      limbs(meter.budget().number_bits) + 1) { // splits stack: each multiplies e by f
    return over_bits(meter);
  }
  LocalPoly out(vars_);
  for (const auto &[exponents, c] : terms_) {
    const std::uint32_t power = exponent_at(exponents, var);
    if (power > 1) {
      return internal_error("LocalPoly::divided: a prime's power has degree at most 1");
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(local_term_ops(vars_) + product_ops(limbs(c.bits()), limbs(f.bits())),
                                           "the decider's division"));
    out.add(exponents, power == 0 ? c * f : c);
  }
  return out;
}

std::vector<bool> LocalPoly::occurring() const {
  std::vector<bool> out(vars_, false);
  for (const auto &[exponents, c] : terms_) {
    for (const auto &[variable, power] : exponents) {
      out[variable] = true;
    }
  }
  return out;
}

} // namespace marble::math::detail
