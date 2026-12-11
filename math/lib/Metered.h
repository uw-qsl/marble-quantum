#pragma once

// Operations under a Meter: the work an operation spends against its budget, and the library's metered operations.
// Internal to math/lib; Store.h includes it.

#include <algorithm>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "Cost.h"
#include "marble/math/Budget.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/BudgetStops.h"
#include "marble/math/CompilationStop.h"
#include "marble/math/Context.h"
#include "marble/math/Decide.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"
#include "marble/math/Integer.h"

namespace marble::math::detail {

class Meter;

// The operations a meter was charged since the accounts were last settled. A charge within `room` only adds here; the
// accounts take the sum at the next settling, which a charge past the room, a charge of another meter, any reader of
// the accounts and the meter's end make first. `room` is at most what can still be added before a charge could be
// refused, so every refusal falls on the same charge as if each charge were settled at once. `stop` is the request
// to stop this thread's compilation answers to (CompilationStop.h; none outside a watched compilation), read at
// every charge: a stop asked from outside is answered at the next charge, however much room is left.
struct Unsettled {
  Meter *meter = nullptr;
  std::uint64_t ops = 0;
  std::uint64_t room = 0;
  const CompilationStop *stop = nullptr;
};

// A scope's refusal and its connection to work accounts. The root owns its own work account.
class Meter {
public:
  explicit Meter(const Budget &budget)
      : budget_(budget), owned_(ScopeKind::check, budget.compilation_steps), allowance_(&owned_) {}
  Meter(Meter &parent, MeterAllowance &allowance, bool debitParent, bool inheritRefusal, bool check,
        std::string_view stepsName, std::uint64_t stepsValue, bool independentAttempt = false)
      : budget_(parent.budget_), owned_(ScopeKind::check, 0), allowance_(&allowance), outerScope_(&parent),
        site_(parent.site_),
        debitParent_(debitParent ? (parent.allowance_ == &allowance ? parent.debitParent_ : &parent) : nullptr),
        nonAttemptDebitTarget_(isAttempt(allowance.kind_) && debitParent_ ? debitParent_->nonAttemptDebitTarget_
                                                                          : this),
        stepsSetting_(stepsName), stepsSettingValue_(stepsValue), initialSpent_(allowance.spent_),
        optional_(debitParent && !parent.refusal()), check_(check || parent.check_), unsettled_(parent.unsettled_) {
    if (independentAttempt && debitParent_) {
      debitParent_ = debitParent_->nonAttemptDebitTarget_;
    }
    if (parent.refusal() &&
        (inheritRefusal || parent.allowance_ == &allowance || implementation_fault(parent.refusal()->code))) {
      refused_ = parent.refusal();
    }
    // a scope opened on a certificate's allowance after its cut, or within one: refused from the start
    for (const Meter *meter = this; meter != nullptr && !refused_; meter = meter->debitParent_) {
      refused_ = meter->allowance_->refusal_;
    }
  }
  Meter(const Budget &&) = delete;
  Meter(const Meter &) = delete;
  Meter &operator=(const Meter &) = delete;
  ~Meter() {
    if (unsettled_->meter == this) {
      settle();
    }
  }
  // The accounts take what is unsettled (Unsettled), whichever meter it was charged to.
  void settle() const;
  [[nodiscard]] const Budget &budget() const { return budget_; }
  [[nodiscard]] const WorkSite *site() const { return site_; }
  const WorkSite *setSite(const WorkSite *site) { return std::exchange(site_, site); }
  [[nodiscard]] std::uint64_t stepsAllowed() const;
  [[nodiscard]] std::string_view stepsName() const { return stepsSetting_; }
  // Whether it has refused, or an account it debits has (a certificate's, cut: MeterAllowance).
  [[nodiscard]] bool exhausted() const;
  [[nodiscard]] std::uint64_t spent() const {
    settle();
    return allowance_->spent_;
  }
  [[nodiscard]] bool isOutermostForAllowance() const;
  [[nodiscard]] std::uint64_t spentHere() const { return spent() - initialSpent_; }
  [[nodiscard]] SaturatingCount spentOps() const {
    const std::uint64_t steps = spentHere();
    return SaturatingCount(steps) * kStepOps + allowance_->fraction_;
  }
  // Ends the step that the operations carried short of one began: charged as a whole step, so that the work after it
  // is counted from a step's start, whatever came before (the pipeline after the obligations' check: Context's
  // settle_work).
  void settle_carried_operations();
  // The first compiler fault, or the first budget refusal until a fault occurs. Other errors stay with the caller.
  std::unexpected<Error> refuse(Error error);
  // The refusal of `what` over the budget's work, recorded as above.
  std::unexpected<Error> work_refusal(std::string_view what, std::optional<SaturatingCount> charge = std::nullopt);
  // A budget's refusal with `message`, recorded as above: every error.budget_exceeded made under a meter is made here,
  // so no caller that falls back on an error loses one. `site` is its row in
  // tests/ledger/refusal_sites.tsv, `resource` what ran out, with the amount used where known and the amount allowed
  // (over_resource).
  std::unexpected<Error> over(std::string_view site, std::string_view resource, std::optional<std::uint64_t> used,
                              std::uint64_t allowed, std::string message,
                              std::optional<std::uint32_t> offset = std::nullopt,
                              std::optional<BudgetRemedy> remedy = std::nullopt) {
    return refuse(over_resource(site, resource, used, allowed, std::move(message), offset, std::move(remedy)).error());
  }
  std::unexpected<Error> over(std::string_view site, std::string_view resource, SaturatingCount used,
                              std::uint64_t allowed, std::string message) {
    return over(site, resource, used.atMost(std::numeric_limits<std::uint64_t>::max()), allowed, std::move(message),
                std::nullopt, BudgetRemedy::forCount(resource, allowed, used));
  }
  // Spends `steps`, exactly as many (Budget.h's SaturatingCount, exact below 2^128); the refusal once the total passes
  // the budget, and for a saturated count, past every budget.
  std::expected<void, Error> spend(SaturatingCount steps, std::string_view what);
  std::expected<void, Error> spend(std::uint64_t steps, std::string_view what);
  // Spends limb operations (the cost model, Cost.h), a step for every 1,024 as they add up: many small operations cost
  // their share, where a step apiece would charge each the time of a large one.
  std::expected<void, Error> spend_ops(SaturatingCount ops, std::string_view what);
  std::expected<void, Error> spend_ops(std::uint64_t ops, std::string_view what);
  [[nodiscard]] const std::optional<Error> &refusal() const { return refused_; }
  [[nodiscard]] bool recipe_refused() const { return optional_ && refused_.has_value(); }
  [[nodiscard]] std::uint64_t left() const;
  [[nodiscard]] bool isWorkLimit(std::string_view resource) const;
  [[nodiscard]] bool affords_ops(SaturatingCount ops) const;
  [[nodiscard]] bool fits_ops(SaturatingCount ops, std::string_view what);
  // The steps the compilation's own meter has spent (the outermost scope's allowance): what compilation_steps limits.
  [[nodiscard]] std::uint64_t compilationSpent() const;

private:
  friend class Probe;
  static bool isAttempt(ScopeKind kind) { return kind == ScopeKind::attempt || kind == ScopeKind::independent_attempt; }
  [[nodiscard]] std::uint64_t ownLeft() const { return allowance_->steps_ - allowance_->spent_; }
  [[nodiscard]] bool isFirstDebit(const Meter &owner) const;
  [[nodiscard]] Meter &limitingWorkAccount();
  std::unexpected<Error> refuseWorkFrom(const Meter &owner, std::string_view what,
                                        std::optional<SaturatingCount> charge, bool estimate);
  std::expected<void, Error> checkWork(SaturatingCount ops, std::string_view what, bool estimate);
  // The accounts debited `ops`, which checkWork passed (or the room of what was unsettled allowed).
  std::expected<void, Error> debit(SaturatingCount ops);
  // The operations it can be charged before any account's limit or refusal could answer a charge differently.
  [[nodiscard]] std::uint64_t roomBeforeALimit() const;
  const Budget &budget_;
  MeterAllowance owned_;
  MeterAllowance *allowance_;
  const Meter *outerScope_ = nullptr;
  const WorkSite *site_ = nullptr;
  Meter *debitParent_ = nullptr;
  // Where a new independent offer starts debiting. Stop at the first other account or at a detached meter's root.
  Meter *nonAttemptDebitTarget_ = this;
  std::optional<Error> refused_;
  std::string_view stepsSetting_ = knobName(Knob::compilation_steps);
  std::uint64_t stepsSettingValue_ = budget_.compilation_steps;
  std::uint64_t initialSpent_ = 0;
  bool optional_ = false;
  bool check_ = false;
  Unsettled ownUnsettled_; // the root's; the scopes within share it
  Unsettled *unsettled_ = &ownUnsettled_;
};

// A search point assesses affordability on its own, then debits all its work, including fractional steps.
class Probe {
public:
  explicit Probe(Meter &parent)
      : allowance_(ScopeKind::check, parent.left()),
        meter_(parent, allowance_, false, false, false, parent.limitingWorkAccount().stepsName(),
               parent.limitingWorkAccount().stepsSettingValue_) {}
  Probe(const Probe &) = delete;
  Probe &operator=(const Probe &) = delete;
  [[nodiscard]] Meter &meter() { return meter_; }
  std::expected<void, Error> charge(Meter &parent, std::string_view what) {
    const auto &refused = meter_.refusal();
    if (refused && implementation_fault(refused->code)) {
      return parent.refuse(*refused);
    }
    MARBLE_RETURN_IF_ERROR(parent.spend_ops(meter_.spentOps(), what));
    if (refused && refused->resource() && refused->resource()->name == meter_.stepsName()) {
      return parent.refuse(*refused);
    }
    return {};
  }

private:
  MeterAllowance allowance_;
  Meter meter_;
};

// A compilation's budget and its meter, held by its Contexts (Store::metering). Never moved: the meter reads the
// budget by reference.
struct Metering {
  explicit Metering(const Budget &limits) : budget(limits), meter(budget) {}
  Metering(const Metering &) = delete;
  Metering &operator=(const Metering &) = delete;

  // The meter charged now: the innermost scope's (MeterScope), else the compilation's.
  [[nodiscard]] Meter &active() { return scope != nullptr ? *scope : meter; }

  Budget budget;
  Meter meter;
  Meter *scope = nullptr;
  SaturatingCount sizes{0};                   // certificate steps, counted separately from the enclosing work
  std::uint64_t undecided = 0;                // the decisions stopped at their limits (ScopeKind::decision)
  std::uint64_t uncollectedDecisionStops = 0; // stops outside a caller's BudgetStops, reported by the enclosing phase
  std::map<BudgetRemedy, std::uint64_t> lastDecisionStop;
  std::uint64_t cuts_read = 0; // the answers a cut made, read back where they are kept for a while (read_a_cut)

  BudgetStops *reportStops = nullptr; // collects the limiting fields while a caller asks for them
  // The nodes the compilation's Contexts hold (detail::count_held, Context::hold_nodes): the report's work.held, which
  // growth tests read.
  std::uint64_t held = 0;
};

inline bool decision_was_refused(const MeterScope &scope) {
  const auto &refused = scope.refusal();
  return refused && !implementation_fault(refused->code);
}

// An optional exact decision (the tower's, qqbar's, the radicals', the formal expansions', the small powers'): a
// recipe, `decide` in a scope of its own (ScopeKind::decision, within decision_steps) that its work
// is charged to; none where a budget refused it, undecided (the safe answer), and the scope counts a stop at its limits
// (Context::undecided).
template <class F> auto decided(Context &ctx, F &&decide) -> std::optional<decltype(std::forward<F>(decide)())> {
  const MeterScope scope(ctx, ScopeKind::decision, ctx.budget().decision_steps);
  if (scope.refusal()) {
    return std::nullopt;
  }
  auto out = std::forward<F>(decide)();
  return scope.refusal() ? std::nullopt : std::optional<decltype(out)>(std::in_place, std::move(out));
}
// The same, the type's empty value where a budget refused it.
template <class F> auto decided_within(Context &ctx, F &&decide) -> decltype(std::forward<F>(decide)()) {
  return decided(ctx, std::forward<F>(decide)).value_or(decltype(std::forward<F>(decide)())());
}

// The meter of ctx's compilation, its innermost scope's while one lives (MeterScope); a const Context's too, since
// metering does not change its values.
Meter &meter_of(const Context &ctx);
// Where the compiler's work is, as a message says it: " during selection (`diagonal`) at target N = 4", or "" with no
// site.
std::string where_work(const WorkSite *site);

// An answer a cut made, read back from where it is kept for the rest of a request (an enclosure: ExactDecide.cpp): its
// reader is under that cut too (BudgetCuts, which counts these with cuts_read), though no decision stops and no meter
// refuses while it reads.
void read_a_cut(const Context &ctx);

// `out`, a budget's refusal in it (of a primitive that takes a Budget, as Integer's pow) recorded as the compilation's.
template <class T> std::expected<T, Error> recorded_on(Meter &meter, std::expected<T, Error> out) {
  if (!out && (out.error().code == ErrorCode::budget_exceeded || implementation_fault(out.error().code))) {
    return meter.refuse(std::move(out).error());
  }
  return out;
}

// Spends `ops` on `meter` when there is one: the operations that return a plain value (Context::symbol, to_scalar)
// build without a meter what is within the budget already; every other one has its compilation's.
inline std::expected<void, Error> charge(Meter *meter, SaturatingCount ops, std::string_view what) {
  return meter == nullptr ? std::expected<void, Error>() : meter->spend_ops(ops, what);
}
inline std::expected<void, Error> charge(Meter *meter, std::uint64_t ops, std::string_view what) {
  return charge(meter, SaturatingCount(ops), what);
}

// floor(a / m) is 0 for every a in [lo, hi]: 0 <= lo and hi <= m - 1 decided, the ends and m sizes of a degree the
// decider takes (Opaque.cpp).
std::expected<bool, Error> floor_is_zero(Context &ctx, PolyId lo, PolyId hi, PolyId m, Meter &meter);
// floor(Re x) of a number: x where it is an integer, X div L of a fraction X / L over a constant,
// else the atom floor(x) (Opaque.cpp).
std::expected<PolyId, Error> floor_within(Context &ctx, PolyId x, Meter &meter);

// base^k within the meter's budget (Pow.cpp).
std::expected<PolyId, Error> pow_within(Context &ctx, PolyId base, std::uint32_t k, Meter &meter);
// A literal Index power used as part of another computation, with an exact symbolic alternative.
std::expected<PolyId, Error> compact_power_within(Context &ctx, PolyId base, std::uint32_t exponent, Meter &meter);
// base^k for a base of two or more terms, in time linear in the output (Powers.cpp).
std::expected<PolyId, Error> expand_power(Context &ctx, PolyId base, std::uint32_t k, Meter &meter);

// p's scalar embedding (Context::to_scalar), memoized, built as a value is, its work charged to `meter` (if any;
// Arith.cpp).
std::expected<PolyId, Error> scalar_within(Context &ctx, PolyId p, Meter *meter);
// The language's joint sort of `parts`: index when every one is, else scalar, each part embedded in place then (the
// ring operations' rule, Context::add), charged to `meter` (if any; Arith.cpp).
std::expected<Sort, Error> joined(Context &ctx, std::span<PolyId> parts, Meter *meter);
// a + b and a - b, joint (Context::add), their work charged to `meter` (if any; Arith.cpp).
std::expected<PolyId, Error> add_within(Context &ctx, PolyId a, PolyId b, Meter *meter);
std::expected<PolyId, Error> sub_within(Context &ctx, PolyId a, PolyId b, Meter *meter);
// The sum of `parts`, in one pass over their terms, its work charged to `meter` (if any; Normalize.cpp).
std::expected<PolyId, Error> sum_within(Context &ctx, std::span<const PolyId> parts, Meter *meter);
// a * factor, its work charged to `meter` (if any): linear, as a sum, with no check of its result (Arith.cpp).
std::expected<PolyId, Error> scale(Context &ctx, PolyId a, const Rational &factor, Meter *meter);
// a * b, memoized by the pair of ids, its work charged to `meter` as it is done, and refused over the meter's budget:
// work, terms, or bits of a coefficient (Product.cpp).
std::expected<PolyId, Error> mul_within(Context &ctx, PolyId a, PolyId b, Meter &meter);
// The product of `parts`, each a single term, built at once: its factors merged and sorted once, not a product at a
// time (Product.cpp). One part is it.
std::expected<PolyId, Error> monomials_product(Context &ctx, std::vector<PolyId> parts, Meter &meter);
std::expected<std::vector<PrimePower>, Error> prime_factors_with_limit(const Integer &a, std::uint64_t steps,
                                                                       std::string_view resource, std::uint64_t *spent);

// base^k, refused over the meter's bits, and charged its cost (Cost.h) before it is computed (Meter.cpp); a fraction's
// numerator and denominator each so.
std::expected<Integer, Error> pow_charged(const Integer &base, std::uint64_t k, Meter &meter);
std::expected<Rational, Error> pow_charged(const Rational &base, std::uint64_t k, Meter &meter);
// c^e for any integer e, 1/c^-e below 0 (a Laurent power), as pow_charged (Meter.cpp): c >= 1 for
// a power symbol, any nonzero c for spow (Evaluate.cpp).
std::expected<Rational, Error> laurent_power(const Integer &base, const Integer &exponent, Meter &meter);
// The prime factors of a >= 2 (prime_factors), the divisions made charged to `meter` as `what`, whether the split
// succeeds or is refused (Arith.cpp).
std::expected<std::vector<PrimePower>, Error> prime_factors_charged(const Integer &a, Meter &meter,
                                                                    std::string_view what);
// Context::power, its decision and its prime factors charged to `meter` (Symbols.cpp). A decision cut short by the
// meter refuses over the budget, not as undecided.
std::expected<PolyId, Error> power_within(Context &ctx, const PowerBase &base, PolyId exponent, Meter &meter);
// b^x as a Laurent power (Context::power) where b is a power's base (power_base_of) and x an exponent in parameters;
// nullopt where none is made (error.domain: a base that may be 0 and x undecided, a literal that does not split), so
// the caller keeps an atom; a refusal stays one (PowerSymbols.cpp).
std::expected<std::optional<PolyId>, Error> laurent_within(Context &ctx, PolyId b, PolyId x, Meter &meter);
enum class IndexPowers : std::uint8_t { compact, expand };

// The index power b^x: the Laurent monomial where x is decided >= 0 for a positive literal or a parameter base,
// an expansion for a natural constant x when requested or compact, else the atom pow(b, x) (PowerSymbols.cpp).
std::expected<PolyId, Error> index_power_within(Context &ctx, PolyId b, PolyId x, Meter &meter,
                                                IndexPowers powers = IndexPowers::expand);
// e >= 0, decided on the Context's domain, charged to `meter` (Decide.cpp); refused when a budget
// cuts the decision short, so unknown depends only on e and the domain.
std::expected<Tri, Error> nonneg_within(Context &ctx, PolyId e, Meter &meter);
// e >= 0 by steps 1 to 5 alone, without step 5b: what step 5b asks once it has replaced e's atoms by their ends
// (AtomBounds.cpp), and the atom table of its side conditions, so that no decision recurses through atoms.
std::expected<Tri, Error> nonneg_polynomial(Context &ctx, PolyId e, Meter &meter);
// e >= 0 proved (nonneg_within answered true, or e's form shows it: trivially_nonneg): false for false or unknown;
// refused as above (Decide.cpp).
std::expected<bool, Error> proved_nonneg(Context &ctx, PolyId e, Meter &meter);
// Step 5b (AtomBounds.cpp): nonneg or neg for e affine in atoms whose ends, from the atom table, decide, else nullopt;
// a variable's high end is its extent in `scope`, less 1.
std::expected<std::optional<Sign>, Error> bounded_atoms(Context &ctx, PolyId e, const Scope &scope, Meter &meter);
// A public operation on ctx's compilation: its refusal once the compilation has one, else `op`'s result, whose refusal
// (error.budget_exceeded) becomes the compilation's.
template <class Op> auto metered(const Context &ctx, Op &&op) -> decltype(op()) {
  Meter &meter = meter_of(ctx);
  if (meter.exhausted()) {
    return meter.work_refusal("");
  }
  auto out = op();
  if (!out && (out.error().code == ErrorCode::budget_exceeded || implementation_fault(out.error().code))) {
    const auto refusal = meter.refuse(out.error());
    // The returned error can have a more specific location. An earlier fault still outranks a budget refusal.
    return implementation_fault(refusal.error().code) && !implementation_fault(out.error().code)
               ? decltype(out)(refusal)
               : out;
  }
  if (meter.exhausted()) { // a refusal met and recorded inside, past which nothing it made is an answer
    return meter.work_refusal("");
  }
  return out;
}

// The denotation of op on integer arguments, for every operation but lookup and the binders (Denotation.cpp),
// charged to `meter` by its operands and result, each bounded by the bits budget (Cost.h): a power by its size, a
// division as a product, the rest in a pass.
std::expected<Integer, Error> denote(OpaqueOp op, std::span<const Integer> args, Meter &meter);
// Context::opaque, its folding and expansions charged to `meter` (Symbols.cpp).
std::expected<PolyId, Error> opaque_within(Context &ctx, OpaqueOp op, std::span<const PolyId> args,
                                           std::string_view table, Meter &meter,
                                           IndexPowers powers = IndexPowers::expand);

} // namespace marble::math::detail
