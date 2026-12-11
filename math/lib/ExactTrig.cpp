// cos and sin (ExactExpr.h), in which a complex value's parts are written (ExactParts.cpp). At a rational multiple of
// π both reduce to ±cos(tπ) with t in [0, 1/2], so the parts of e^(2πir) and e^(2πi(1 − r)) cancel by form, and fold
// to closed values at t = 0, 1/6, 1/4, 1/3 and 1/2. Elsewhere parity applies, cos(−a) = cos a and sin(−a) = −sin a,
// where a is negative by its form (a negative number, or one times the rest), so e^(ia) + e^(−ia)'s parts cancel too.

#include "ExactDecider.h"
#include "ExactNumbers.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

Rational frac(std::int64_t p, std::int64_t q) { return *Rational::fraction(Integer(p), Integer(q)); }

} // namespace

// −a, where a is negative by its form (a negative number, a product led by one, or a quotient of such): a reading of
// the form, not a sign decision.
std::optional<XId> ExactExprs::negated_by_form(XId rootA) {
  using Walk = TraversalFrame<XId, std::optional<XId>>;
  return Walk::run(rootA, [this](XId a) -> Walk {
    const Node &n = nodes_[a.value];
    if (n.op == XOp::quotient) { // (−x)/y = −(x/y), the negation in the numerator: −log 3/(2·log 2)
      const XId y = n.args[1];   // copied before building new nodes
      const std::optional<XId> x = (co_await n.args[0]);
      co_return x ? std::optional(quotient(*x, y)) : std::nullopt;
    }
    const bool negative = (n.op == XOp::number && n.number.sign() < 0) ||
                          (n.op == XOp::mul && !n.args.empty() && nodes_[n.args[0].value].op == XOp::number &&
                           nodes_[n.args[0].value].number.sign() < 0);
    co_return negative ? std::optional(neg(a)) : std::nullopt;
  });
}

std::optional<Rational> ExactExprs::multiple_of_pi(XId a) const {
  const Node &n = nodes_[a.value];
  if (n.op == XOp::pi) {
    return Rational(1);
  }
  if (n.op == XOp::number && n.number.is_zero()) {
    return Rational(0);
  }
  if (n.op == XOp::mul && n.args.size() == 2 && nodes_[n.args[0].value].op == XOp::number &&
      nodes_[n.args[1].value].op == XOp::pi) {
    return nodes_[n.args[0].value].number;
  }
  return std::nullopt;
}

namespace {

RotationClass classify_pi_multiple(const Rational &multiple) {
  const Rational quarters = multiple * Rational(4);
  if (quarters.denominator() != Integer(1)) {
    return {.rotation = Rotation::r, .decided = true, .pi_multiple = multiple};
  }
  const Integer quarter_count = quarters.numerator();
  return {.rotation = fmpz_fdiv_ui(quarter_count.raw(), 2) == 0 ? Rotation::clifford : Rotation::t,
          .decided = true,
          .quarters = quarter_count,
          .pi_multiple = multiple};
}

std::optional<RotationClass> rotation_by_form(const ExactExprs &x, XId angle) {
  if (const auto multiple = x.multiple_of_pi(angle)) {
    return classify_pi_multiple(*multiple);
  }
  if (x.rational(angle)) {
    // Every nonzero rational is off the grid of multiples of π/4.
    return RotationClass{.rotation = Rotation::r, .decided = true};
  }
  return std::nullopt;
}

} // namespace

RotationClass ExactExprs::rotation(XId angle) {
  if (const auto found = rotationClasses_.find(angle.value); found != rotationClasses_.end()) {
    return found->second;
  }
  // Literal classes are already proved. A scope can run out of work before rebuilding a real form.
  if (const auto literal = rotation_by_form(*this, angle)) {
    rotationClasses_.emplace(angle.value, *literal);
    return *literal;
  }
  const BudgetCuts cuts(ctx_);
  const auto real = real_form(angle);
  if (!real) {
    return {};
  }
  const auto classify = [&](XId value) {
    if (const auto known = rotation_by_form(*this, value)) {
      return *known;
    }
    return rotation_by_enclosure(value);
  };
  XId proof_angle = *real;
  bool collected = false;
  const auto collect = [&] {
    collected = true;
    proof_angle = collect_angle_terms(*real).value_or(*real);
  };
  if (!shared_sum(*real) && !multiple_of_pi(*real) && !rational(*real)) {
    const std::optional<RealBall> enclosure = real_ball(*real);
    if (enclosure && !enclosure->sign()) { // its ball holds 0
      collect();
    }
  }
  RotationClass result = classify(proof_angle);
  if (!result.decided && !collected) {
    collect();
    if (proof_angle != *real) {
      result = classify(proof_angle);
    }
  }
  if (!result.decided) { // decided exactly: a rational multiple of π, which one, or none (then off the grid of π/4)
    const PiMultiple exact = pi_multiple_of(proof_angle);
    if (exact.holds == Truth::yes) {
      result = classify_pi_multiple(exact.multiple);
    } else if (exact.holds == Truth::no) {
      result = {.rotation = Rotation::r, .decided = true};
    }
  }
  if (result.decided || !cuts.seen()) {
    rotationClasses_.emplace(angle.value, result);
  }
  return result;
}

std::expected<ExactExprs::ReducedAngle, std::string> ExactExprs::reduce_angle(XId angle, bool rotation_gate,
                                                                              bool unreduced) {
  const auto key = std::tuple(angle, rotation_gate, unreduced);
  auto &memo = decider().reducedAngles;
  if (const auto found = memo.find(key); found != memo.end()) {
    return found->second;
  }
  const auto decide = [&]() -> std::expected<ReducedAngle, std::string> {
    const Rational period_multiple(rotation_gate ? 4 : 2);
    const auto multiple = rotation(angle).pi_multiple;
    if (multiple) {
      const Rational offset = rotation_gate ? *multiple - Rational(2) : *multiple;
      const Rational units = *divide(offset, period_multiple);
      const Integer periods = unreduced ? Integer(0) : rotation_gate ? -floor(-units) : floor(units);
      const Rational reduced = *multiple - Rational(periods) * period_multiple;
      return ReducedAngle{.value = mul(number(reduced), pi()), .pi_multiple = reduced, .negative = reduced.sign() < 0};
    }
    const auto real = real_form(angle);
    if (!real) {
      return std::unexpected("an angle not written in real operations: " + real.error().message);
    }
    const XId period = mul(number(period_multiple), pi());
    const auto reduce = [&](XId rest, const Rational &pi_multiple) -> std::optional<XId> {
      if (unreduced) {
        return pi_multiple.is_zero() ? rest : add(rest, mul(number(pi_multiple), pi()));
      }
      const Rational offset = *divide(pi_multiple, period_multiple);
      const XId rest_units = quotient(rest, period);
      const XId floor_argument =
          rotation_gate ? sub(number(frac(1, 2) - offset), rest_units) : add(number(offset), rest_units);
      const auto periods = floor_of(floor_argument);
      if (!periods) {
        return std::nullopt;
      }
      const Rational removed = Rational(rotation_gate ? -*periods : *periods) * period_multiple;
      const Rational remainder = pi_multiple - removed;
      return remainder.is_zero() ? rest : add(rest, mul(number(remainder), pi()));
    };
    const auto sign = [&](XId value) { // negative: by its ball where it misses 0, else exactly
      if (const std::optional<RealBall> ball = real_ball(value)) {
        if (const std::optional<int> s = ball->sign()) {
          return *s < 0 ? Truth::yes : Truth::no;
        }
      }
      return less(value, number(Rational(0)));
    };
    auto reduced = reduce(*real, Rational(0));
    Truth negative = reduced ? sign(*reduced) : Truth::unknown;
    auto digits = negative != Truth::unknown ? nearest(*reduced) : std::nullopt;
    if (!digits) {
      if (const auto collected = collect_angle_terms(*real)) {
        // Divide the π part exactly first. Near a period boundary the remaining floor depends on a small residual,
        // which can be separated from zero even when the enclosure of the original quotient straddles the boundary.
        XId rest = *collected;
        Rational pi_multiple(0);
        if (node(rest).op == XOp::add && !shared_sum(rest)) {
          std::vector<XId> terms;
          for (const XId term : node(rest).args) {
            if (const auto part = multiple_of_pi(term)) {
              pi_multiple += *part;
            } else {
              terms.push_back(term);
            }
          }
          rest = add(terms);
        }
        if (const auto again = reduce(rest, pi_multiple)) {
          reduced = again;
          negative = sign(*reduced);
          digits = negative != Truth::unknown ? nearest(*reduced) : std::nullopt;
        }
      }
    }
    if (!reduced) {
      return std::unexpected("an angle whose turn is not decided: " + text(*real));
    }
    if (negative == Truth::unknown) {
      return std::unexpected("an angle whose sign is not decided: " + text(*real));
    }
    if (!digits) {
      return std::unexpected("an angle whose nearest double is not decided: " + text(*real));
    }
    return ReducedAngle{.value = *reduced, .negative = rotation_gate && negative == Truth::yes, .nearest = digits};
  };
  auto result = decide();
  if (result) {
    memo.emplace(key, *result);
  }
  return result;
}

// cos(qπ) as ±cos(tπ), t in [0, 1/2]: q mod 2 lies in [0, 2), cos(2π − x) = cos x brings it into [0, 1], and
// cos(π − x) = −cos x into [0, 1/2].
XId ExactExprs::cos(XId rootA) {
  using Walk = TraversalFrame<XId, XId>;
  return Walk::run(rootA, [this](XId a) -> Walk {
    const std::optional<Rational> q = multiple_of_pi(a);
    if (!q.has_value()) {
      if (const std::optional<XId> b = negated_by_form(a)) {
        co_return (co_await *b);
      }
      co_return make(Node{.op = XOp::cos, .args = {a}});
    }
    Rational t = *q - Rational(2) * Rational(floor(*q * frac(1, 2)));
    if (t > Rational(1)) {
      t = Rational(2) - t;
    }
    const bool negative = t > frac(1, 2);
    if (negative) {
      t = Rational(1) - t;
    }
    XId value;
    if (t.is_zero()) {
      value = number(Rational(1));
    } else if (t == frac(1, 6)) {
      value = mul(number(frac(1, 2)), sqrt(number(Rational(3))));
    } else if (t == frac(1, 4)) {
      value = mul(number(frac(1, 2)), sqrt(number(Rational(2))));
    } else if (t == frac(1, 3)) {
      value = number(frac(1, 2));
    } else if (t == frac(1, 2)) {
      value = number(Rational(0));
    } else {
      value = make(Node{.op = XOp::cos, .args = {mul(number(t), pi())}});
    }
    co_return negative ? neg(value) : value;
  });
}

// sin(qπ) = cos((q − 1/2)π): one form for both at a rational multiple of π.
XId ExactExprs::sin(XId rootA) {
  using Walk = TraversalFrame<XId, XId>;
  return Walk::run(rootA, [this](XId a) -> Walk {
    if (const std::optional<Rational> q = multiple_of_pi(a)) {
      co_return cos(mul(number(*q - frac(1, 2)), pi()));
    }
    if (const std::optional<XId> b = negated_by_form(a)) {
      co_return neg((co_await *b));
    }
    co_return make(Node{.op = XOp::sin, .args = {a}});
  });
}

} // namespace marble::math
