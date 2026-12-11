#include "marble/math/ExactExpr.h"

#include <algorithm>
#include <map>
#include <ranges>

#include "Cost.h"
#include "Metered.h"

namespace marble::math {
namespace {

std::span<const XId> linear_operands(const ExactExprs &x, const ExactExprs::Node &node) {
  if (node.op == XOp::add) {
    return node.args;
  }
  if (node.op == XOp::mul && node.args.size() == 2 && x.node(node.args.front()).op == XOp::number) {
    return std::span(node.args).subspan(1);
  }
  return {};
}

// p / q = 1 / (q / p) for rational p ≠ 0, including q = 0 by MARBLE's division convention.
XId arctangent_with_unit_numerator(ExactExprs &x, XId term) {
  const ExactExprs::Node &node = x.node(term);
  if (node.op != XOp::atan) {
    return term;
  }
  const ExactExprs::Node &argument = x.node(node.args.front());
  if (argument.op != XOp::quotient) {
    return term;
  }
  const std::optional<Rational> numerator = x.rational(argument.args.front());
  if (!numerator || numerator->is_zero() || *numerator == Rational(1)) {
    return term;
  }
  return x.atan(x.quotient(x.number(Rational(1)), x.quotient(argument.args.back(), argument.args.front())));
}

struct RationalSlope {
  Rational tangent;
  Rational pi_multiple;
  bool half_angle = false;
};

std::optional<Rational> rational_square_root(const Rational &square, detail::Meter &meter) {
  if (!meter.spend_ops(detail::product_ops(square, square), "exact arithmetic")) {
    return std::nullopt;
  }
  const auto rise = exact_root(square.numerator(), Integer(2));
  const auto run = exact_root(square.denominator(), Integer(2));
  return rise && run ? std::optional(*Rational::fraction(*rise, *run)) : std::nullopt;
}

std::optional<RationalSlope> cosine_slope(const ExactExprs &x, XId argument, detail::Meter &meter) {
  const auto square = x.rational_square(argument);
  if (!square || square->first <= Rational(0) || square->first > Rational(1)) {
    return std::nullopt;
  }
  // acos(c) is atan(sqrt((1−c²)/c²)) for positive c, reflected about π/2 for negative c.
  const auto tangent = rational_square_root(*divide(Rational(1) - square->first, square->first), meter);
  if (!tangent) {
    return std::nullopt;
  }
  return RationalSlope{.tangent = square->second < 0 ? -*tangent : *tangent,
                       .pi_multiple = Rational(square->second < 0 ? 1 : 0)};
}

RationalSlope half_angle_slope(Rational tangent, int run_sign, int radical_sign) {
  // The radical dominates the run. When their signs differ, the principal arctangent has an extra signed π/2.
  const int correction = run_sign == radical_sign ? 0 : -tangent.sign();
  return RationalSlope{.tangent = std::move(tangent),
                       .pi_multiple = *Rational::fraction(Integer(correction), Integer(2)),
                       .half_angle = true};
}

std::optional<RationalSlope> rational_slope(const ExactExprs &x, XId argument, detail::Meter &meter) {
  if (const auto direct = x.rational(argument)) {
    return RationalSlope{.tangent = *direct, .pi_multiple = Rational(0)};
  }
  const auto &quotient = x.node(argument);
  if (quotient.op != XOp::quotient) {
    return std::nullopt;
  }
  const XId rise = quotient.args.front();
  const auto &denominator = x.node(quotient.args.back());
  if (denominator.op != XOp::add || denominator.args.size() != 2) {
    return std::nullopt;
  }
  const XId run = denominator.args.front();
  const XId radical = denominator.args.back();
  const auto real = x.rational(run);
  const auto imaginary = x.rational(rise);
  auto radical_square = x.rational_square(radical);
  if (real && !real->is_zero() && imaginary && !imaginary->is_zero() && radical_square &&
      radical_square->first == *real * *real + *imaginary * *imaginary) {
    return half_angle_slope(*divide(*imaginary, *real), real->sign(), radical_square->second);
  }

  // The radius has the larger squared magnitude, regardless of the denominator's order or which term is rational.
  // The signed rise/run has a rational value where its square does.
  auto run_square = x.rational_square(run);
  const auto rise_square = x.rational_square(rise);
  if (!run_square || !radical_square || !rise_square || rise_square->first <= Rational(0)) {
    return std::nullopt;
  }
  if (radical_square->first < run_square->first) {
    std::swap(run_square, radical_square);
  }
  if (run_square->first <= Rational(0) || radical_square->first != run_square->first + rise_square->first) {
    return std::nullopt;
  }
  const auto tangent = rational_square_root(*divide(rise_square->first, run_square->first), meter);
  if (!tangent) {
    return std::nullopt;
  }
  return half_angle_slope(rise_square->second == run_square->second ? *tangent : -*tangent, run_square->second,
                          radical_square->second);
}

// The sum of principal arctangents as pi_multiple·π + atan(tangent). Collecting in pairs keeps the rational work
// balanced.
struct ArctangentSum {
  Rational pi_multiple;
  Rational tangent;
};

std::optional<ArctangentSum> add_arctangents(detail::Meter &meter, const ArctangentSum &a, const ArctangentSum &b) {
  if (!meter.spend_ops(detail::product_ops(a.tangent, b.tangent) + detail::sum_ops(a.tangent, b.tangent),
                       "exact arithmetic")) {
    return std::nullopt;
  }
  const Rational re = Rational(1) - a.tangent * b.tangent;
  const Rational im = a.tangent + b.tangent;
  Rational pi_multiple = a.pi_multiple + b.pi_multiple;
  // (1+i·a)(1+i·b) = re+i·im. Each summand is in (−π/2, π/2), so the quadrant fixes the sum in (−π, π).
  if (re.is_zero()) {
    pi_multiple += *Rational::fraction(Integer(im.sign()), Integer(2));
    return ArctangentSum{.pi_multiple = std::move(pi_multiple), .tangent = Rational(0)};
  }
  if (re.sign() < 0) {
    pi_multiple += Rational(im.sign());
  }
  if (!meter.spend_ops(detail::product_ops(re, im), "exact arithmetic")) {
    return std::nullopt;
  }
  auto tangent = divide(im, re);
  return tangent ? std::optional(ArctangentSum{.pi_multiple = std::move(pi_multiple), .tangent = *std::move(tangent)})
                 : std::nullopt;
}

// Choose the nearest quarter of π to atan(tangent) by minimizing the magnitude of the residual's tangent.
void split_quarter(ArctangentSum &angle) {
  const int sign = angle.tangent.sign();
  if (sign == 0) {
    return;
  }
  const Rational magnitude = sign > 0 ? angle.tangent : -angle.tangent;
  const Rational from_quarter = *divide(magnitude - Rational(1), magnitude + Rational(1));
  const Rational from_axis = *divide(Rational(1), magnitude);
  const Rational distance = from_quarter.sign() < 0 ? -from_quarter : from_quarter;
  if (distance < magnitude && distance <= from_axis) {
    angle.pi_multiple += *Rational::fraction(Integer(sign), Integer(4));
    angle.tangent = sign > 0 ? from_quarter : -from_quarter;
  } else if (from_axis < magnitude) {
    angle.pi_multiple += *Rational::fraction(Integer(sign), Integer(2));
    angle.tangent = sign > 0 ? -from_axis : from_axis;
  }
}

std::optional<XId> fold_rational_arctangents(ExactExprs &x, detail::Meter &meter,
                                             const std::map<std::uint32_t, Rational> &combination) {
  std::map<Rational, std::vector<ArctangentSum>> groups;
  std::vector<XId> terms;
  Rational pi_multiple(0);
  for (const auto &[value, weight] : combination) {
    if (weight.is_zero()) {
      continue;
    }
    const XId term{value};
    if (x.node(term).op == XOp::pi) {
      pi_multiple += weight;
      continue;
    }
    const auto &node = x.node(term);
    auto slope = node.op == XOp::atan   ? rational_slope(x, node.args.front(), meter)
                 : node.op == XOp::acos ? cosine_slope(x, node.args.front(), meter)
                                        : std::nullopt;
    if (!slope) {
      terms.push_back(x.mul(x.number(weight), x.normalize_angle_terms(term)));
      continue;
    }
    pi_multiple += weight * slope->pi_multiple;
    Rational coefficient = weight;
    if (slope->half_angle) {
      coefficient *= *Rational::fraction(Integer(1), Integer(2));
    }
    if (coefficient.sign() < 0) {
      coefficient = -coefficient;
      slope->tangent = -slope->tangent;
    }
    groups[coefficient].push_back(ArctangentSum{.pi_multiple = Rational(0), .tangent = std::move(slope->tangent)});
  }
  for (auto &[coefficient, parts] : groups) {
    while (parts.size() > 1) {
      std::size_t written = 0;
      for (std::size_t i = 0; i + 1 < parts.size(); i += 2) {
        auto combined = add_arctangents(meter, parts[i], parts[i + 1]);
        if (!combined) {
          return std::nullopt;
        }
        parts[written++] = *std::move(combined);
      }
      if (parts.size() % 2 != 0) {
        if (written != parts.size() - 1) {
          parts[written] = std::move(parts.back());
        }
        ++written;
      }
      parts.resize(written);
    }
    auto &combined = parts.front();
    if (!meter.spend_ops(detail::product_ops(combined.tangent, combined.tangent), "exact arithmetic")) {
      return std::nullopt;
    }
    split_quarter(combined);
    pi_multiple += coefficient * combined.pi_multiple;
    terms.push_back(x.mul(x.number(coefficient), x.atan(x.number(combined.tangent))));
  }
  terms.push_back(x.mul(x.number(pi_multiple), x.pi()));
  return x.add(terms);
}

} // namespace

XId ExactExprs::normalize_angle_terms(XId angle) {
  std::vector<std::pair<XId, bool>> pending{{angle, false}};
  while (!pending.empty()) {
    const auto [term, visited] = pending.back();
    pending.pop_back();
    if (normalizedAngleTerms_.contains(term.value)) {
      continue;
    }
    const auto &original = node(term);
    const auto operands = linear_operands(*this, original);
    if (operands.empty()) {
      charge(SaturatingCount(1));
      normalizedAngleTerms_.emplace(term.value, arctangent_with_unit_numerator(*this, term));
    } else if (visited) {
      charge(SaturatingCount(operands.size()) + 1);
      XId normalized = term;
      if (std::ranges::any_of(operands,
                              [&](XId operand) { return normalizedAngleTerms_.at(operand.value) != operand; })) {
        if (original.op == XOp::mul) {
          normalized = mul(original.args.front(), normalizedAngleTerms_.at(operands.front().value));
        } else if (shared_sum(term)) {
          const XId left = normalizedAngleTerms_.at(operands.front().value);
          const XId right = normalizedAngleTerms_.at(operands.back().value);
          const auto &right_node = node(right);
          const auto right_operands = linear_operands(*this, right_node);
          const bool subtract = right_node.op == XOp::mul && !right_operands.empty() &&
                                node(right_node.args.front()).number == Rational(-1);
          normalized = subtract ? butterfly(left, right_operands.front(), true) : butterfly(left, right, false);
        } else {
          std::vector<XId> terms;
          for (const XId operand : operands) {
            terms.push_back(normalizedAngleTerms_.at(operand.value));
          }
          normalized = add(terms);
        }
      }
      normalizedAngleTerms_.emplace(term.value, normalized);
    } else {
      pending.emplace_back(term, true);
      for (const XId operand : operands) {
        pending.emplace_back(operand, false);
      }
    }
  }
  return normalizedAngleTerms_.at(angle.value);
}

std::optional<std::map<std::uint32_t, Rational>> ExactExprs::rational_combination(XId angle) {
  auto &meter = detail::meter_of(ctx_);
  std::map<std::uint32_t, Rational> coefficients;
  std::vector<XId> postorder;
  std::vector<std::pair<XId, bool>> pending{{angle, false}};
  while (!pending.empty()) {
    const auto [term, visited] = pending.back();
    pending.pop_back();
    if (visited) {
      postorder.push_back(term);
    } else if (coefficients.try_emplace(term.value, Rational(0)).second) {
      const auto operands = linear_operands(*this, node(term));
      if (!meter.spend_ops(SaturatingCount(operands.size()) + 1, "exact arithmetic")) {
        return std::nullopt;
      }
      pending.emplace_back(term, true);
      for (const XId operand : operands) {
        pending.emplace_back(operand, false);
      }
    }
  }

  // Every parent passes its coefficient to a shared operand before that operand is read. The work follows the
  // expression graph even when expanding the sums as a tree would repeat a subexpression exponentially.
  coefficients.at(angle.value) = Rational(1);
  for (const XId term : std::views::reverse(postorder)) {
    const auto &current = node(term);
    const auto operands = linear_operands(*this, current);
    if (operands.empty()) {
      continue;
    }
    Rational coefficient = std::move(coefficients.at(term.value));
    coefficients.erase(term.value);
    if (coefficient.is_zero()) {
      continue;
    }
    if (current.op == XOp::mul) {
      const Rational &factor = node(current.args.front()).number;
      if (!meter.spend_ops(detail::product_ops(coefficient, factor), "exact arithmetic")) {
        return std::nullopt;
      }
      coefficient *= factor;
    }
    for (const XId operand : operands) {
      Rational &weight = coefficients.at(operand.value);
      if (!meter.spend_ops(detail::sum_ops(weight, coefficient), "exact arithmetic")) {
        return std::nullopt;
      }
      weight += coefficient;
    }
  }
  return coefficients;
}

std::optional<XId> ExactExprs::collect_angle_terms(XId angle) {
  if (const auto found = collectedAngles_.find(angle.value); found != collectedAngles_.end()) {
    return found->second;
  }
  const auto collected = detail::decided_within(ctx_, [&]() -> std::optional<XId> {
    const auto combination = rational_combination(normalize_angle_terms(angle));
    return combination ? fold_rational_arctangents(*this, detail::meter_of(ctx_), *combination) : std::nullopt;
  });
  if (collected) {
    collectedAngles_.emplace(angle.value, *collected);
  }
  return collected;
}

} // namespace marble::math
