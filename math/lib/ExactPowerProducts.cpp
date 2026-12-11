// Two products of numbers and of numbers' integer powers compared by their form (ExactExpr.h, power_products_equal):
// their quotient over a pairwise coprime basis of its bases, where it is 1 exactly when every exponent adds to 0. The
// basis is refined by gcds and exact divisions alone, as the radicals' is (ExactRadicals.cpp): no number is factored.

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "Cost.h"
#include "Metered.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

// An integer raised to an integer: a part of a product of numbers' powers. A base of 1 or an exponent of 0 is the
// factor 1.
struct IntegerPower {
  Integer base;
  Integer exponent;
};

} // namespace

std::optional<bool> ExactExprs::power_products_equal(XId a, XId b) const {
  // The shape first, with nothing copied: most pairs asked are two plain numbers, or hold another kind of factor.
  bool sawPower = false;
  const auto isNumbersPower = [&](XId factor) {
    const Node &read = node(factor);
    if (read.op == XOp::number) {
      return !read.number.is_zero();
    }
    if (read.op != XOp::pow || node(read.args[0]).op != XOp::number || node(read.args[1]).op != XOp::number) {
      return false;
    }
    const Rational &exponent = node(read.args[1]).number;
    if (node(read.args[0]).number.is_zero() || !exponent.is_integer() || exponent.is_zero()) {
      return false;
    }
    sawPower = true;
    return true;
  };
  // the factors of a side: its own where it is a product, itself otherwise (a view of `side`, which must outlive it)
  const auto factorsOf = [&](const XId &side) {
    const Node &read = node(side);
    return read.op == XOp::mul ? std::span<const XId>(read.args) : std::span<const XId>(&side, 1);
  };
  // a side is a product of powers, or one over another (a negative power of a number is 1 over its positive power)
  struct Side {
    XId above;
    std::optional<XId> below;
  };
  const auto sideOf = [&](XId side) -> std::optional<Side> {
    const Node &read = node(side);
    const Side parts = read.op == XOp::quotient ? Side{.above = read.args[0], .below = read.args[1]}
                                                : Side{.above = side, .below = std::nullopt};
    const std::array<XId, 2> each{parts.above, parts.below.value_or(parts.above)};
    for (const XId &part : each) {
      for (const XId factor : factorsOf(part)) {
        if (!isNumbersPower(factor)) {
          return std::nullopt;
        }
      }
    }
    return parts;
  };
  const std::optional<Side> left = sideOf(a);
  const std::optional<Side> right = sideOf(b);
  if (!left.has_value() || !right.has_value() || !sawPower) {
    return std::nullopt;
  }
  std::vector<IntegerPower> quotient; // a / b
  bool quotientNegative = false;
  // number^exponent, the number other than 0, as its numerator's and its denominator's powers and its sign
  const auto takePower = [&](const Rational &number, const Integer &exponent) {
    if (number.sign() < 0 && math::bit(exponent, 0)) {
      quotientNegative = !quotientNegative;
    }
    if (number.numerator_bits() >= 2) {
      quotient.push_back({.base = math::abs(number.numerator()), .exponent = exponent});
    }
    if (!number.is_integer()) {
      quotient.push_back({.base = number.denominator(), .exponent = -exponent});
    }
  };
  const auto takeProduct = [&](const XId &product, bool divisor) {
    for (const XId factor : factorsOf(product)) {
      const Node &read = node(factor);
      if (read.op == XOp::number) {
        takePower(read.number, Integer(divisor ? -1 : 1));
      } else {
        const Integer exponent = node(read.args[1]).number.numerator();
        takePower(node(read.args[0]).number, divisor ? -exponent : exponent);
      }
    }
  };
  takeProduct(left->above, false);
  if (left->below.has_value()) {
    takeProduct(*left->below, true);
  }
  takeProduct(right->above, true);
  if (right->below.has_value()) {
    takeProduct(*right->below, false);
  }
  if (quotientNegative) {
    return false; // two values other than 0 of opposite signs
  }
  // The basis: pairwise coprime integers above 1, each with the sum of the exponents it carries. A power whose base
  // shares a factor with a basis element splits both: every power of the common factor out of each at once, their
  // exponents added on it, and what is left of each read again. The product of the bases falls by the common factor or
  // more each time, so the splits end. A recipe of its own, within the decisions' allowance; past it, no answer.
  return detail::decided_within(ctx_, [&]() -> std::optional<bool> {
    detail::Meter &meter = detail::meter_of(ctx_);
    std::vector<IntegerPower> basis;
    while (!quotient.empty()) {
      IntegerPower incoming = std::move(quotient.back());
      quotient.pop_back();
      if (incoming.base.bits() < 2 || incoming.exponent.is_zero()) {
        continue;
      }
      bool split = false;
      for (std::size_t at = 0; at < basis.size() && !split; ++at) {
        const std::uint64_t knownLimbs = detail::limbs(basis[at].base.bits());
        const std::uint64_t incomingLimbs = detail::limbs(incoming.base.bits());
        if (!meter.spend_ops(detail::gcd_ops(knownLimbs, incomingLimbs), "a comparison of powers").has_value()) {
          return std::nullopt;
        }
        const Integer common = gcd(basis[at].base, incoming.base);
        if (common.bits() < 2) {
          continue;
        }
        const IntegerPower known = std::move(basis[at]);
        if (at + 1 != basis.size()) {
          basis[at] = std::move(basis.back()); // the order is no part of a basis
        }
        basis.pop_back();
        const std::uint64_t commonLimbs = detail::limbs(common.bits());
        if (!meter
                 .spend_ops((detail::division_ops(knownLimbs, commonLimbs) +
                             detail::division_ops(incomingLimbs, commonLimbs)) *
                                2,
                            "a comparison of powers")
                 .has_value()) {
          return std::nullopt;
        }
        const Valuation ofKnown = remove_prime(known.base, common); // of any factor above 1 (fmpz_remove)
        const Valuation ofIncoming = remove_prime(incoming.base, common);
        quotient.push_back({.base = common,
                            .exponent = known.exponent * Integer::from_natural(ofKnown.exponent) +
                                        incoming.exponent * Integer::from_natural(ofIncoming.exponent)});
        quotient.push_back({.base = ofKnown.rest, .exponent = known.exponent});
        quotient.push_back({.base = ofIncoming.rest, .exponent = incoming.exponent});
        split = true;
      }
      if (!split) {
        basis.push_back(std::move(incoming));
      }
    }
    return basis.empty(); // every basis element left has an exponent other than 0
  });
}

} // namespace marble::math
