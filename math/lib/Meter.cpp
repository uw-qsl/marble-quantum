// The meter (Metered.h): the work a compilation spends against its budget, its refusal, and the metered powers and
// prime factors of numbers.

#include <cassert>
#include <format>
#include <limits>
#include <utility>

#include "Flint.h"
#include "Store.h"
#include "marble/math/CompilationStop.h"
#include "marble/math/ExactExpr.h"

namespace marble::math::detail {

std::string where_work(const WorkSite *site) {
  if (site == nullptr) {
    return {};
  }
  std::string where = std::format(" during {}", site->stage.empty() ? "compilation" : site->stage);
  if (!site->ruleOrConstruction.empty()) {
    where += std::format(" (`{}`)", site->ruleOrConstruction);
  }
  if (site->target != nullptr && !site->target->params.empty()) {
    where += " at target ";
    std::string_view separator;
    for (const auto &[name, value] : site->target->params) {
      where += std::format("{}{} = {}", separator, name, value.text());
      separator = ", ";
    }
  }
  return where;
}

std::unexpected<Error> Meter::refuse(Error error) {
  const bool ends = error.code == ErrorCode::budget_exceeded || implementation_fault(error.code);
  if (!ends) { // a question's own answer, as misuse or domain, is no compilation's refusal
    return std::unexpected(std::move(error));
  }
  if (!refused_ || (implementation_fault(error.code) && !implementation_fault(refused_->code))) {
    refused_ = std::move(error);
  }
  unsettled_->room = 0; // a refusal answers every charge from here on
  return std::unexpected(*refused_);
}

std::uint64_t Meter::left() const {
  settle();
  std::uint64_t left = ownLeft();
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (meter->exhausted()) {
      return 0;
    }
    left = std::min(left, meter->ownLeft());
  }
  return left;
}

bool Meter::exhausted() const {
  if (refused_) {
    return true;
  }
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (meter->allowance_->refusal_) {
      return true;
    }
  }
  return false;
}

std::uint64_t Meter::stepsAllowed() const { return spent() + left(); }

bool Meter::isOutermostForAllowance() const {
  for (const Meter *outer = outerScope_; outer != nullptr; outer = outer->outerScope_) {
    if (outer->allowance_ == allowance_) {
      return false;
    }
  }
  return true;
}

bool Meter::isFirstDebit(const Meter &owner) const {
  for (const Meter *earlier = this; earlier != &owner; earlier = earlier->debitParent_) {
    if (earlier->allowance_ == owner.allowance_) {
      return false;
    }
  }
  return true;
}

bool Meter::isWorkLimit(std::string_view resource) const {
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (resource == meter->stepsName()) {
      return true;
    }
  }
  return false;
}

Meter &Meter::limitingWorkAccount() {
  Meter *owner = this;
  for (Meter *parent = debitParent_; parent != nullptr; parent = parent->debitParent_) {
    if (parent->ownLeft() < owner->ownLeft()) {
      owner = parent;
    }
  }
  return *owner;
}

std::unexpected<Error> Meter::refuseWorkFrom(const Meter &owner, std::string_view what,
                                             std::optional<SaturatingCount> charge, bool estimate) {
  const auto used = owner.stepsSettingValue_ - std::min(owner.ownLeft(), owner.stepsSettingValue_);
  const auto remedy = charge ? BudgetRemedy::forCount(owner.stepsSetting_, owner.stepsSettingValue_, *charge + used)
                             : BudgetRemedy::forSetting(owner.stepsSetting_, owner.stepsSettingValue_);
  std::string message =
      std::format("the work, {} {} at {}, would pass {} steps of work (the budget){}", owner.spent(),
                  site_ == nullptr ? "spent" : "charged steps", what, owner.allowance_->steps_, where_work(site_));
  if (site_ != nullptr && charge) {
    message += std::format(". {}: {} steps", estimate ? "Additional work estimate" : "Next work charge",
                           charge->decimal().value_or("more than can be counted"));
  }
  std::unexpected<Error> refused = over("math.work", owner.stepsName(), owner.spent(), owner.allowance_->steps_,
                                        std::move(message), std::nullopt, remedy);
  // a certificate's allowance refusing, or one above it, is the certificate's cut: it ends it (MeterAllowance)
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (meter->allowance_->kind_ == ScopeKind::certificate && !meter->allowance_->refusal_) {
      meter->allowance_->refusal_ = refused.error();
    }
    if (meter == &owner) {
      break;
    }
  }
  return refused;
}

std::unexpected<Error> Meter::work_refusal(std::string_view what, std::optional<SaturatingCount> charge) {
  settle();
  if (refused_) {
    return std::unexpected(*refused_);
  }
  return refuseWorkFrom(limitingWorkAccount(), what, charge, true);
}

std::expected<void, Error> Meter::spend(SaturatingCount steps, std::string_view what) {
  return spend_ops(steps * kStepOps, what);
}

void Meter::settle_carried_operations() {
  settle();
  if (allowance_->fraction_ == 0) {
    return;
  }
  allowance_->fraction_ = 0;
  // past the budget it is refused, recorded as every charge (the refusal is the meter's, read where it is asked)
  [[maybe_unused]] const std::expected<void, Error> spent = spend(SaturatingCount(1), "a step begun before");
}

std::expected<void, Error> Meter::spend(std::uint64_t steps, std::string_view what) {
  return spend(SaturatingCount(steps), what);
}

bool Meter::affords_ops(SaturatingCount ops) const {
  settle();
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (meter->refusal() || (ops + meter->allowance_->fraction_).dividedBy(kStepOps).exceeds(meter->ownLeft())) {
      return false;
    }
  }
  return true;
}

std::uint64_t Meter::compilationSpent() const {
  const Meter *root = this;
  while (root->outerScope_ != nullptr) {
    root = root->outerScope_;
  }
  return root->spent();
}

std::expected<void, Error> Meter::checkWork(SaturatingCount ops, std::string_view what, bool estimate) {
  // A stop asked from outside the compilation (CompilationStop.h) ends it here, as a fault.
  if (CompilationStop *stop = compilation_stop_of_this_thread(); stop != nullptr && stop->requested()) {
    return refuse(stop->answerWithFault(where_work(site_), compilationSpent()));
  }
  // Check every allowance before committing the charge. A parent's fractional work remains its own.
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (meter->refusal()) {
      return refuse(*meter->refusal());
    }
    if (const std::optional<Error> &cutBefore = meter->allowance_->refusal_; cutBefore) {
      return refuse(*cutBefore); // a certificate cut before
    }
    // A scope with no local limit must report its enclosing allowance even for an unrepresentable charge.
    const auto &allowance = *meter->allowance_;
    if (allowance.steps_ == std::numeric_limits<std::uint64_t>::max() && meter->debitParent_ != nullptr) {
      continue;
    }
    const auto steps = (ops + allowance.fraction_).dividedBy(kStepOps);
    if (steps.exceeds(meter->ownLeft())) {
      return refuseWorkFrom(*meter, what, steps, estimate);
    }
  }
  return {};
}

bool Meter::fits_ops(SaturatingCount ops, std::string_view what) {
  settle();
  return checkWork(ops, what, true).has_value();
}

std::expected<void, Error> Meter::debit(SaturatingCount ops) {
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (!isFirstDebit(*meter)) {
      continue;
    }
    MeterAllowance &account = *meter->allowance_;
    const auto total = ops + account.fraction_;
    const auto steps = total.dividedBy(kStepOps).atMost(meter->ownLeft());
    const auto fraction = total.remainder(kStepOps);
    if (!steps || !fraction) {
      return refuse(internal_error("A checked work charge must fit its allowance").error());
    }
    account.spent_ += *steps;
    account.fraction_ = *fraction;
  }
  return {};
}

void Meter::settle() const {
  Unsettled &unsettled = *unsettled_;
  if (unsettled.ops != 0) {
    // within the room it was given, so no account refuses it (a fault would be recorded on its meter all the same)
    [[maybe_unused]] const std::expected<void, Error> settled =
        unsettled.meter->debit(SaturatingCount(std::exchange(unsettled.ops, 0)));
    assert(settled.has_value());
  }
  unsettled = {};
}

std::uint64_t Meter::roomBeforeALimit() const {
  SaturatingCount room(std::numeric_limits<std::uint64_t>::max());
  for (const Meter *meter = this; meter != nullptr; meter = meter->debitParent_) {
    if (meter->refusal() || meter->allowance_->refusal_) {
      return 0;
    }
    // an account refuses once (its fraction + the operations) / kStepOps passes the steps it has left
    const MeterAllowance &account = *meter->allowance_;
    room = lesser(room, SaturatingCount(meter->ownLeft()) * kStepOps + (kStepOps - 1 - account.fraction_));
  }
  return room.atMost(std::numeric_limits<std::uint64_t>::max()).value_or(std::numeric_limits<std::uint64_t>::max());
}

std::expected<void, Error> Meter::spend_ops(SaturatingCount ops, std::string_view what) {
  Unsettled &unsettled = *unsettled_;
  if (unsettled.meter == this && (unsettled.stop == nullptr || !unsettled.stop->requested())) {
    if (const std::optional<std::uint64_t> within = ops.atMost(unsettled.room)) {
      unsettled.room -= *within;
      unsettled.ops += *within;
      return {};
    }
  }
  settle();
  MARBLE_RETURN_IF_ERROR(checkWork(ops, what, false));
  MARBLE_RETURN_IF_ERROR(debit(ops));
  unsettled = {.meter = this, .ops = 0, .room = roomBeforeALimit(), .stop = compilation_stop_of_this_thread()};
  return {};
}

std::expected<void, Error> Meter::spend_ops(std::uint64_t ops, std::string_view what) {
  return spend_ops(SaturatingCount(ops), what);
}

std::expected<Integer, Error> pow_charged(const Integer &base, std::uint64_t k, Meter &meter) {
  if (base.bits() > 1 && fewest_power_bits(base, k).exceeds(meter.budget().number_bits)) {
    return meter.over(
        "math.power-bits", knobName(Knob::number_bits), fewest_power_bits(base, k), meter.budget().number_bits,
        std::format("{}^{} would have more than {} bits (the budget)", base.text(), k, meter.budget().number_bits));
  }
  // 0, 1 and -1 have powers of one bit, whatever k.
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(
      power_ops(base, base.bits() <= 1 ? SaturatingCount(1) : SaturatingCount(k) * base.bits()), "a power"));
  return recorded_on(meter, pow(base, k, meter.budget()));
}

std::expected<Rational, Error> pow_charged(const Rational &base, std::uint64_t k, Meter &meter) {
  Integer numerator;
  Integer denominator;
  MARBLE_ASSIGN_OR_RETURN(numerator, pow_charged(base.numerator(), k, meter));
  MARBLE_ASSIGN_OR_RETURN(denominator, pow_charged(base.denominator(), k, meter));
  // powers of a reduced fraction's coprime parts are coprime: kept as they are, no gcd taken
  return reduced_fraction(std::move(numerator), std::move(denominator));
}

std::expected<Rational, Error> laurent_power(const Integer &base, const Integer &exponent, Meter &meter) {
  const Integer magnitude = abs(exponent);
  const std::optional<std::uint64_t> k = magnitude.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!k.has_value() && base.bits() > 1) { // past 2^64 - 1, so past any bits budget
    const auto leastBits = fewest_power_bits(base, magnitude);
    return meter.over(
        "math.power-bits", knobName(Knob::number_bits), std::nullopt, meter.budget().number_bits,
        std::format("{}^{} would have more than {} bits (the budget)", base.text(), exponent.text(),
                    meter.budget().number_bits),
        std::nullopt,
        BudgetRemedy::forSetting(knobName(Knob::number_bits), meter.budget().number_bits, leastBits.text()));
  }
  // A base of 0, 1 or -1 has the same power for every k of one parity (spow's base can be -1), so a k past
  // 2^64 - 1 reduces to 1 or 2 by its parity.
  const std::uint64_t reduced = k.value_or(divides(Integer(2), magnitude) ? 2 : 1);
  MARBLE_TRY(value, pow_charged(base, reduced, meter));
  return exponent.sign() < 0 ? divide(Rational(1), Rational(value)) : std::expected<Rational, Error>(Rational(value));
}

std::expected<std::vector<PrimePower>, Error> prime_factors_charged(const Integer &a, Meter &meter,
                                                                    std::string_view what) {
  // A pass for each division by a small prime that prime_factors reports, and Pollard-Brent for what remains past 32
  // bits with two primes or more (Cost.h).
  // Past the work budget a refusal is the compilation's; a remainder that does not split (error.domain) is the method's
  // limit, part of its definition, on which a caller may fall back (a power's base stays the atom pow(c, m)).
  std::uint64_t divisions = 0;
  std::expected<std::vector<PrimePower>, Error> parts =
      recorded_on(meter, prime_factors_with_limit(a, meter.stepsAllowed(), meter.stepsName(), &divisions));
  std::uint64_t large = 0; // the primes past 2^16, with their exponents
  for (const PrimePower &part :
       parts.has_value() ? std::span<const PrimePower>(*parts) : std::span<const PrimePower>()) {
    large += part.prime.bits() > 16 ? part.exponent : 0;
  }
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops((SaturatingCount(divisions) * kSmallPrimeDivisionOps) + (large >= 2 ? kPollardOps : 0), what));
  return parts;
}

} // namespace marble::math::detail
