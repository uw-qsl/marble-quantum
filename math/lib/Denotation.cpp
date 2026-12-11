#include "marble/math/Denotation.h"

#include <format>
#include <limits>

#include "Store.h"
#include "marble/math/Faults.h"

namespace marble::math::denotation {

Integer div(const Integer &a, const Integer &b) {
  if (b.is_zero()) {
    return Integer(0);
  }
  Integer out;
  if (fault_on(Fault::div_trunc)) {
    fmpz_tdiv_q(out.raw(), a.raw(), b.raw());
    return out;
  }
  fmpz_fdiv_q(out.raw(), a.raw(), b.raw());
  return out;
}

Integer mod(const Integer &a, const Integer &b) {
  if (b.is_zero()) {
    return a;
  }
  Integer quotient;
  Integer out;
  if (fault_on(Fault::mod_sign)) {
    fmpz_tdiv_qr(quotient.raw(), out.raw(), a.raw(), b.raw());
    return out;
  }
  fmpz_fdiv_qr(quotient.raw(), out.raw(), a.raw(), b.raw());
  return out;
}

Integer bit_xor(const Integer &a, const Integer &b) {
  Integer out;
  fmpz_xor(out.raw(), a.raw(), b.raw());
  return out;
}

Integer bit_and(const Integer &a, const Integer &b) {
  Integer out;
  fmpz_and(out.raw(), a.raw(), b.raw());
  return out;
}

namespace {

// a * 2^amount for amount >= 0, or floor(a / 2^-amount) for amount < 0.
std::expected<Integer, Error> shift_left(const Integer &a, const Integer &amount, const Budget &budget) {
  Integer out;
  if (amount.sign() >= 0) {
    if (a.is_zero()) {
      return out;
    }
    // a·2^k has bits(a) + k bits: compared without a sum that could wrap under a raised budget
    const std::optional<std::uint64_t> k = amount.as_natural_at_most(budget.number_bits);
    if (!k.has_value() || a.bits() > budget.number_bits || *k > budget.number_bits - a.bits()) {
      return over_resource("math.value-bits", knobName(Knob::number_bits), std::nullopt, budget.number_bits,
                           std::format("{} << {} would have more than {} bits (the budget)", a.text(), amount.text(),
                                       budget.number_bits),
                           std::nullopt,
                           BudgetRemedy::forSetting(knobName(Knob::number_bits), budget.number_bits,
                                                    (amount + Integer(static_cast<std::int64_t>(a.bits()))).text()));
    }
    fmpz_mul_2exp(out.raw(), a.raw(), static_cast<ulong>(*k));
    return out;
  }
  const std::optional<std::uint64_t> right = (-amount).as_natural_at_most(a.bits());
  if (!right.has_value()) {
    return Integer(a.sign() < 0 ? -1 : 0); // every bit shifted out: floor(a / 2^k) is -1 or 0
  }
  fmpz_fdiv_q_2exp(out.raw(), a.raw(), static_cast<ulong>(*right));
  return out;
}

} // namespace

std::expected<Integer, Error> shl(const Integer &a, const Integer &amount, const Budget &budget) {
  return shift_left(a, amount, budget);
}

std::expected<Integer, Error> shr(const Integer &a, const Integer &amount, const Budget &budget) {
  return shift_left(a, -amount, budget);
}

Integer parity(const Integer &a) {
  const Integer magnitude = abs(a);
  return Integer(static_cast<std::int64_t>(fmpz_popcnt(magnitude.raw()) % 2));
}

std::expected<Integer, Error> pow(const Integer &a, const Integer &e, const Budget &budget) {
  if (e.sign() < 0) {
    if (fault_on(Fault::pow_negative)) {
      return Integer(1);
    }
    if (a == Integer(1)) {
      return Integer(1);
    }
    if (a == Integer(-1)) {
      return Integer(fmpz_is_even(e.raw()) != 0 ? 1 : -1);
    }
    return Integer(0); // a total convention, like s / 0 = 0: the obligations refuse a point a true path reaches
  }
  if (a.bits() <= 1) { // 0, 1, -1: the exponent may be any size
    if (e.is_zero()) {
      return Integer(1);
    }
    if (a.sign() < 0) {
      return Integer(fmpz_is_even(e.raw()) != 0 ? 1 : -1);
    }
    return a;
  }
  const std::optional<std::uint64_t> k = e.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!k.has_value()) {
    return over_resource(
        "math.value-bits", knobName(Knob::number_bits), std::nullopt, budget.number_bits,
        std::format("{}^{} would have more than {} bits (the budget)", a.sign() < 0 ? "(" + a.text() + ")" : a.text(),
                    e.text(), budget.number_bits),
        std::nullopt,
        BudgetRemedy::forSetting(knobName(Knob::number_bits), budget.number_bits, fewest_power_bits(a, e).text()));
  }
  return math::pow(a, *k, budget);
}

std::expected<Integer, Error> pow(const Integer &a, const Integer &e, const Context &context) {
  if (e.sign() >= 0 && a.bits() > 1) {
    if (const auto exponent = e.as_natural_at_most(std::numeric_limits<std::uint64_t>::max())) {
      return detail::pow_charged(a, *exponent, detail::meter_of(context));
    }
  }
  return pow(a, e, context.budget());
}

} // namespace marble::math::denotation

namespace marble::math::detail {

namespace {

std::expected<Integer, Error> value_of(OpaqueOp op, std::span<const Integer> args, const Budget &budget) {
  switch (op) {
  case OpaqueOp::mod:
    return denotation::mod(args[0], args[1]);
  case OpaqueOp::div:
    return denotation::div(args[0], args[1]);
  case OpaqueOp::xor_:
    return denotation::bit_xor(args[0], args[1]);
  case OpaqueOp::and_:
    return denotation::bit_and(args[0], args[1]);
  case OpaqueOp::shr:
    return denotation::shr(args[0], args[1], budget);
  case OpaqueOp::shl:
    return denotation::shl(args[0], args[1], budget);
  case OpaqueOp::parity:
    return denotation::parity(args[0]);
  case OpaqueOp::pow:
    return denotation::pow(args[0], args[1], budget);
  case OpaqueOp::floor:
    return args[0]; // an integer's floor
  case OpaqueOp::value:
  case OpaqueOp::im:
  case OpaqueOp::pi:
  case OpaqueOp::exp:
  case OpaqueOp::log:
  case OpaqueOp::sqrt:
  case OpaqueOp::conj:
  case OpaqueOp::inv:
  case OpaqueOp::eq:
  case OpaqueOp::lt:
  case OpaqueOp::slookup:
  case OpaqueOp::spow:
    return fail(ErrorCode::misuse, std::format("{} is a scalar operation, with no integer value", name(op)));
  case OpaqueOp::lookup:
  case OpaqueOp::isum:
  case OpaqueOp::iprod:
    break;
  }
  return internal_error("denote: a lookup or a binder");
}

} // namespace

std::expected<Integer, Error> denote(OpaqueOp op, std::span<const Integer> args, Meter &meter) {
  std::expected<Integer, Error> value = recorded_on(meter, value_of(op, args, meter.budget()));
  if (!value.has_value()) {
    return value;
  }
  SaturatingCount ops = SaturatingCount(limbs(value->bits())) * kBuiltLimbOps;
  for (const Integer &arg : args) {
    ops = ops + limbs(arg.bits());
  }
  if (op == OpaqueOp::pow) {
    ops = ops + power_ops(args[0], value->bits());
  } else if (op == OpaqueOp::mod || op == OpaqueOp::div) {
    ops = ops + product_ops(limbs(args[0].bits()), limbs(args[1].bits()));
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a value"));
  return value;
}

} // namespace marble::math::detail
