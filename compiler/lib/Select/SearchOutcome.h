#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "marble/compiler/Report.h"
#include "marble/math/Context.h"
#include "llvm/Support/ErrorHandling.h"

namespace marble::select {

// Why an attempt, such as building a dense core, did not finish. These are report vocabulary, not policy.
enum class UnfinishedReason : std::uint8_t {
  budget,
  sizeLimit,
  numberLimit,
  unresolvedNorm,
  unwritableAngle,
  unprovedCut,
  memberRestriction,
  scopeRestriction,
  cycle,
  frontierLimit,
  unresolvedDecision,
  last = unresolvedDecision
};

inline std::string_view reasonText(UnfinishedReason reason) {
  switch (reason) {
  case UnfinishedReason::budget:
    return "unresolved decision";
  case UnfinishedReason::sizeLimit:
    return "fixed limit: construction size";
  case UnfinishedReason::numberLimit:
    return "fixed limit: machine word";
  case UnfinishedReason::unresolvedNorm:
    return "unresolved norm";
  case UnfinishedReason::unwritableAngle:
    return "unwritable angle";
  case UnfinishedReason::unprovedCut:
    return "unproved cut";
  case UnfinishedReason::memberRestriction:
    return "member restriction";
  case UnfinishedReason::scopeRestriction:
    return "scope restriction";
  case UnfinishedReason::cycle:
    return "cycle";
  case UnfinishedReason::frontierLimit:
    return math::knobName(math::Knob::candidates_per_class);
  case UnfinishedReason::unresolvedDecision:
    return "unresolved decision";
  }
  // The compiler produces every attempt reason as a named enumerator, all handled above.
  llvm_unreachable("unknown unfinished-attempt reason");
}

inline UnfinishedReason refusalReason(const math::Error &error) {
  if (error.site() == "math.unseparated-roots")
    return UnfinishedReason::unresolvedNorm;
  if (const std::optional<math::Resource> &resource = error.resource();
      resource && resource->name == math::knobName(math::Knob::number_bits))
    return UnfinishedReason::numberLimit;
  return error.code == math::ErrorCode::budget_exceeded ? UnfinishedReason::budget
                                                        : UnfinishedReason::unresolvedDecision;
}

// A matrix enumerator reads positive extents into one unsigned word.
inline math::BudgetRemedy matrixExtentLimit(const math::Integer &extent) {
  if (extent.sign() <= 0)
    return math::BudgetRemedy::fixed("positive matrix extent");
  return {.kind = math::BudgetRemedy::Kind::fixed,
          .limit = "matrix extent",
          .need = extent.text(),
          .maximum = std::numeric_limits<std::uint64_t>::max()};
}

struct NotFinished {
  std::string attempt;
  UnfinishedReason reason;
  math::BudgetRemedy remedy;

  static NotFinished fromRefusal(std::string_view attempt, const math::Error &error) {
    return {.attempt = std::string(attempt),
            .reason = refusalReason(error),
            .remedy = error.resource() ? math::BudgetRemedy{} : error.remedy(),
            .resource = error.resource()};
  }

  static NotFinished forPlanSize(std::string_view attempt, math::SaturatingCount need, std::uint64_t allowed) {
    const auto setting = math::knobName(math::Knob::construction_plan_size);
    return {.attempt = std::string(attempt),
            .reason = UnfinishedReason::sizeLimit,
            .resource = math::Resource{.name = std::string(setting),
                                       .used = need.atMost(std::numeric_limits<std::uint64_t>::max()),
                                       .allowed = allowed,
                                       .remedy = math::BudgetRemedy::forCount(setting, allowed, need)}};
  }

  std::optional<math::Resource> resource;
  std::string detail;

  [[nodiscard]] std::string reasonForReport() const {
    if (!detail.empty())
      return detail;
    if (resource && resource->remedy.kind != math::BudgetRemedy::Kind::fixed &&
        reason != UnfinishedReason::unresolvedNorm)
      return resource->name;
    const auto &resolution = resource ? resource->remedy : remedy;
    if (resolution.kind == math::BudgetRemedy::Kind::setting ||
        resolution.kind == math::BudgetRemedy::Kind::beyondMaximum) {
      if (reason == UnfinishedReason::sizeLimit || reason == UnfinishedReason::numberLimit ||
          reason == UnfinishedReason::budget || reason == UnfinishedReason::frontierLimit)
        return resolution.limit;
    }
    if (resolution.kind == math::BudgetRemedy::Kind::fixed &&
        (reason == UnfinishedReason::sizeLimit || reason == UnfinishedReason::numberLimit ||
         reason == UnfinishedReason::budget))
      return "fixed limit: " + resolution.limit;
    return std::string(reasonText(reason));
  }

  [[nodiscard]] std::string adviceForReport() const {
    if (resource) {
      if (auto advice = resource->adviceFor(attempt))
        return *std::move(advice);
    }
    const auto &resolution = resource ? resource->remedy : remedy;
    if (resolution.kind != math::BudgetRemedy::Kind::none)
      return resolution.advice();
    switch (reason) {
    case UnfinishedReason::sizeLimit:
    case UnfinishedReason::numberLimit:
      return "This is the construction's own limit.";
    case UnfinishedReason::budget:
    case UnfinishedReason::frontierLimit:
      return "The operation stopped before finishing.";
    case UnfinishedReason::unresolvedNorm:
    case UnfinishedReason::unwritableAngle:
    case UnfinishedReason::unprovedCut:
    case UnfinishedReason::memberRestriction:
    case UnfinishedReason::scopeRestriction:
    case UnfinishedReason::cycle:
    case UnfinishedReason::unresolvedDecision:
      return "There is no setting for this restriction.";
    }
    // The compiler produces every attempt reason as a named enumerator, all handled above.
    llvm_unreachable("unknown unfinished-attempt reason");
  }
};

// Selection's record of unfinished work. Cache reuse cannot clear an outcome. Attempts with the same reason and
// remedy share one entry, including when several candidates reach the same limit.
class SearchOutcome {
public:
  void include(const NotFinished &answer) {
    unfinished_.insert(
        {.attempt = answer.attempt, .reason = answer.reasonForReport(), .advice = answer.adviceForReport()});
  }
  void include(const SearchOutcome &other) {
    unfinished_.insert(other.unfinished_.begin(), other.unfinished_.end());
    if (!fault_)
      fault_ = other.fault_;
  }
  [[nodiscard]] const std::optional<math::Error> &fault() const { return fault_; }
  [[nodiscard]] const std::set<compiler::UnfinishedAttempt> &unfinished() const { return unfinished_; }
  static bool permitsNodes(SearchOutcome *outcome, std::string_view attempt, math::SaturatingCount need,
                           std::uint64_t allowed) {
    if (!need.exceeds(allowed))
      return true;
    if (outcome != nullptr)
      outcome->include(NotFinished::forPlanSize(attempt, need, allowed));
    return false;
  }
  void budgetStopped(const math::Error &refusal) {
    include(NotFinished::fromRefusal("candidate", refusal));
    ++budgetCuts_;
    if (!firstBudgetCut_)
      firstBudgetCut_ = refusal.message;
  }
  [[nodiscard]] std::uint64_t budgetCuts() const { return budgetCuts_; }
  [[nodiscard]] const std::optional<std::string> &firstBudgetCut() const { return firstBudgetCut_; }

  // A capacity decision is made and recorded together, including prechecks that deliberately spend no work.
  bool permits(bool condition, std::string_view attempt, UnfinishedReason reason) {
    if (!condition)
      include({.attempt = std::string(attempt), .reason = reason});
    return condition;
  }

  // A stage starts without a conclusion. Each exit must finish it or state the reason at that exit. A meter
  // refusal supplies its own evidence; any other unexplained exit is an internal error, recorded in the selection
  // outcome.
  class Attempt {
  public:
    Attempt(SearchOutcome &outcome, std::string_view attempt) : outcome_(&outcome), attempt_(attempt) {}
    Attempt(SearchOutcome *outcome, const math::Context &context, std::string_view attempt)
        : outcome_(outcome), context_(&context), attempt_(attempt) {}
    ~Attempt() {
      if (!resolved_) {
        if (context_ != nullptr && context_->meter_refused())
          notFinished(UnfinishedReason::budget);
        else if (outcome_ && !outcome_->fault_) {
          outcome_->fault_ =
              math::internal_error(std::format("unfinished selection attempt '{}' has no reason", attempt_)).error();
        }
      }
    }
    Attempt(const Attempt &) = delete;
    Attempt &operator=(const Attempt &) = delete;
    Attempt(Attempt &&) = delete;
    Attempt &operator=(Attempt &&) = delete;
    void finished() {
      if (context_ != nullptr && context_->meter_refused())
        notFinished(UnfinishedReason::budget);
      else
        resolved_ = true;
    }
    // A diagnostic ends this attempt. An optional candidate may absorb it after a meter refusal.
    void failed() { finished(); }
    void notFinished(UnfinishedReason reason, math::BudgetRemedy remedy = {}) {
      if (context_ != nullptr && context_->meter_refusal()) {
        notFinished(*context_->meter_refusal());
        return;
      }
      if (outcome_ != nullptr)
        outcome_->include({.attempt = attempt_, .reason = reason, .remedy = std::move(remedy)});
      resolved_ = true;
    }
    void notFinished(const math::Error &error) {
      if (outcome_ != nullptr)
        outcome_->include(NotFinished::fromRefusal(attempt_, error));
      resolved_ = true;
    }

  private:
    SearchOutcome *outcome_;
    const math::Context *context_ = nullptr;
    std::string attempt_;
    bool resolved_ = false;
  };

private:
  std::optional<math::Error> fault_;
  std::set<compiler::UnfinishedAttempt> unfinished_;
  std::uint64_t budgetCuts_ = 0;
  std::optional<std::string> firstBudgetCut_;
};

// An absent candidate must say why: no default construction or conversion from optional/empty containers. The
// only value accessor records its outcome first, so callers cannot discard the reason while taking the value.
template <class T> class AttemptResult {
public:
  static AttemptResult finished(T value) { return AttemptResult(std::move(value), std::nullopt); }
  static AttemptResult notApplicable() { return AttemptResult(std::nullopt, std::nullopt); }
  static AttemptResult notFinished(std::string_view attempt, UnfinishedReason reason) {
    return AttemptResult(std::nullopt, NotFinished{.attempt = std::string(attempt), .reason = reason});
  }
  static AttemptResult notFinished(NotFinished refusal) { return AttemptResult(std::nullopt, std::move(refusal)); }
  std::optional<T> take(SearchOutcome *outcome) && {
    if (outcome != nullptr && unfinished_)
      outcome->include(*unfinished_);
    return std::move(value_);
  }

private:
  AttemptResult(std::optional<T> value, std::optional<NotFinished> unfinished)
      : value_(std::move(value)), unfinished_(std::move(unfinished)) {}
  std::optional<T> value_;
  std::optional<NotFinished> unfinished_;
};

} // namespace marble::select
