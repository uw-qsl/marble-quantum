// Meter scopes (Context.h: MeterScope): a scope's own meter, its refusals its own, its steps charged as its kind says
// (attempts, decisions, pricing and circuits debit the enclosing meter); at the outermost check's end, what the memos
// made in it erased (ApartTable.h).

#include <format>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "Store.h"

#include "Metered.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/BudgetStops.h"

namespace marble::math {

std::optional<Error> BudgetCuts::refusal() const {
  if (const auto &error = ctx_.meter_refusal(); error.has_value()) {
    return error;
  }
  if (!seen()) {
    return std::nullopt;
  }
  const auto steps = ctx_.budget().decision_steps;
  return over_resource("math.decision-steps", knobName(Knob::decision_steps), std::nullopt, steps,
                       "an exact decision reached its work budget")
      .error();
}

namespace {
// The development checks running on this thread: a compilation and its checks run on one thread.
thread_local unsigned checksOnThisThread = 0;
// The memos holding entries made while they run, forgotten when the outermost ends (Forgetting).
thread_local std::vector<detail::Forgetting *> memosOfTheCheck;
// The first check's entry read while no check ran (note_check_entry_read_outside), until taken.
thread_local std::optional<std::string> checkEntryReadOutside;
} // namespace

bool development_check_running() { return checksOnThisThread > 0; }

namespace detail {

void Forgetting::joinCheck(Forgetting *memo) { memosOfTheCheck.push_back(memo); }

void Forgetting::leaveCheck(Forgetting *memo) { std::erase(memosOfTheCheck, memo); }

void note_check_entry_read_outside(const char *table) {
  if (!checkEntryReadOutside.has_value()) {
    checkEntryReadOutside = std::format("an entry a development check made of the {} was read after the check ended: "
                                        "a check's value reached the compilation",
                                        table);
  }
}

std::optional<std::string> take_check_entry_read_outside() {
  return std::exchange(checkEntryReadOutside, std::nullopt);
}

} // namespace detail

namespace {

bool chargedToParent(ScopeKind kind) {
  return kind == ScopeKind::attempt || kind == ScopeKind::independent_attempt || kind == ScopeKind::decision ||
         kind == ScopeKind::optional_read || kind == ScopeKind::pricing || kind == ScopeKind::circuit;
}

bool usesEnclosingWork(ScopeKind kind) {
  return kind == ScopeKind::pricing || kind == ScopeKind::circuit || kind == ScopeKind::optional_read;
}

Knob stepsKnob(ScopeKind kind) {
  switch (kind) {
  case ScopeKind::attempt:
  case ScopeKind::independent_attempt:
    return Knob::attempt_steps;
  case ScopeKind::decision:
    return Knob::decision_steps;
  case ScopeKind::certificate:
    return Knob::certificate_steps_per_size;
  case ScopeKind::pricing:
  case ScopeKind::circuit:
  case ScopeKind::optional_read:
  case ScopeKind::check:
    return Knob::compilation_steps; // development checks use a fixed allowance
  }
  std::unreachable();
}

} // namespace

MeterAllowance::MeterAllowance(ScopeKind kind) : MeterAllowance(kind, std::numeric_limits<std::uint64_t>::max()) {}

MeterAllowance::MeterAllowance(ScopeKind kind, std::uint64_t steps)
    : kind_(kind), steps_(kind == ScopeKind::optional_read ? std::numeric_limits<std::uint64_t>::max() : steps) {}

struct MeterScope::State {
  State(Context &ctx, ScopeKind phase, std::uint64_t steps, MeterAllowance *account)
      : metering(*ctx.store().metering), owned(phase, steps), meter(makeMeter(metering, account ? *account : owned)),
        kind(phase), inherited(meter.exhausted()) {
    previous = std::exchange(metering.scope, &meter);
    checksOnThisThread += kind == ScopeKind::check ? 1 : 0;
  }

  static detail::Meter makeMeter(detail::Metering &metering, MeterAllowance &account) {
    detail::Meter &around = metering.active();
    around.settle(); // the scope's meter reads its account as it is now
    const ScopeKind kind = account.kind_;
    const bool nested = chargedToParent(kind);
    const Knob stepsId = stepsKnob(kind);
    return detail::Meter(around, account, nested, nested || kind == ScopeKind::check, kind == ScopeKind::check,
                         kind == ScopeKind::check ? "development check steps" : knobName(stepsId),
                         kind == ScopeKind::check || usesEnclosingWork(kind) ? account.steps_
                                                                             : knob(stepsId).value(metering.budget),
                         kind == ScopeKind::independent_attempt);
  }

  [[nodiscard]] const Resource *stoppingResource() const {
    const std::optional<Error> &own = meter.refusal();
    if (inherited || !own || own->code != ErrorCode::budget_exceeded || !own->resource())
      return nullptr;
    const Resource &resource = *own->resource();
    return meter.isWorkLimit(resource.name) ? &resource : nullptr;
  }
  detail::Metering &metering;
  MeterAllowance owned;
  detail::Meter meter;
  detail::Meter *previous = nullptr;
  ScopeKind kind;
  bool inherited = false; // the meter around it had refused already
};

MeterSite::MeterSite(const Context &context, WorkSite site)
    : meter_(detail::meter_of(context)), site_(site), previous_(meter_.setSite(&site_)) {
  if (previous_ != nullptr) {
    if (site_.stage.empty())
      site_.stage = previous_->stage;
    if (site_.ruleOrConstruction.empty())
      site_.ruleOrConstruction = previous_->ruleOrConstruction;
    if (site_.target == nullptr)
      site_.target = previous_->target;
  }
}

MeterSite::~MeterSite() { meter_.setSite(previous_); }

MeterScope::MeterScope(Context &ctx, ScopeKind kind, std::uint64_t steps)
    : state_(std::make_unique<State>(ctx, kind, steps, nullptr)) {}

MeterScope::MeterScope(Context &ctx, MeterAllowance &allowance)
    : state_(std::make_unique<State>(ctx, allowance.kind_, 0, &allowance)) {}

MeterScope::~MeterScope() {
  state_->meter.settle(); // first: what this scope reads and hands on below is the accounts as they are
  detail::Metering &metering = state_->metering;
  if (const auto &error = refusal();
      !development_check_running() && error && error->code == ErrorCode::budget_exceeded && error->resource()) {
    if (metering.reportStops) {
      metering.reportStops->record(*error, *error->resource());
    }
    if (state_->kind == ScopeKind::optional_read && !state_->inherited) {
      ++metering.cuts_read; // the enclosing calculation saw an unfinished dependency
    }
  }
  metering.scope = state_->previous;
  if (const auto &error = refusal(); error && implementation_fault(error->code)) {
    (void)metering.active().refuse(*error);
  }
  switch (state_->kind) {
  case ScopeKind::decision:
    if (const Resource *resource = state_->stoppingResource()) {
      ++metering.undecided;
      if (!metering.reportStops)
        metering.lastDecisionStop[resource->remedy] = ++metering.uncollectedDecisionStops;
    }
    break;
  case ScopeKind::attempt:
  case ScopeKind::independent_attempt:
  case ScopeKind::optional_read:
  case ScopeKind::pricing:
  case ScopeKind::circuit:
    break;
  case ScopeKind::certificate:
    if (state_->meter.isOutermostForAllowance()) {
      metering.sizes = metering.sizes + state_->meter.spentHere();
    }
    break;
  case ScopeKind::check:
    break;
  }
  if (state_->kind == ScopeKind::check && --checksOnThisThread == 0) { // the outermost check: what it memoized is
    for (detail::Forgetting *memo : memosOfTheCheck) {                 // computed again outside
      memo->forget();
    }
    memosOfTheCheck.clear();
  }
}

const std::optional<Error> &MeterScope::refusal() const { return state_->meter.refusal(); }

bool MeterScope::stopped() const { return state_->stoppingResource() != nullptr; }

std::uint64_t MeterScope::spent() const { return state_->meter.spentHere(); }

BudgetStops::BudgetStops(const Context &ctx, Causes &causes)
    : ctx_(ctx), causes_(causes), previous_(std::exchange(ctx.store().metering->reportStops, this)) {}

BudgetStops::~BudgetStops() { ctx_.store().metering->reportStops = previous_; }

void BudgetStops::note(const Context &ctx, const Error &error) {
  const detail::Metering &metering = *ctx.store().metering;
  if (metering.reportStops && !development_check_running() && error.code == ErrorCode::budget_exceeded &&
      error.resource()) {
    metering.reportStops->record(error, *error.resource());
  }
}

void BudgetStops::record(const Error &error, const Resource &resource) const {
  const BudgetRemedy &remedy = resource.remedy;
  const bool compilationAlarm = error.site() == "math.work" && resource.name == knobName(Knob::compilation_steps);
  for (const BudgetStops *observer = this; observer != nullptr; observer = observer->previous_) {
    observer->causes_.try_emplace(remedy.limit.empty() ? resource.name : remedy.limit, remedy,
                                  compilationAlarm ? error.message : std::string());
  }
}

} // namespace marble::math
