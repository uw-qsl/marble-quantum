// The names of the error codes and of the answers (Error.h, Sign.h), and the internal error.

#include "marble/math/Error.h"
#include "marble/math/BudgetMessages.h"

#include <utility>

#include <charconv>
#include <format>
#include <limits>
#include <type_traits>

#include "marble/math/BudgetKnobs.h"
#include "marble/math/Faults.h"
#include "marble/math/Sign.h"
#include "llvm/Support/FormatVariadic.h"

namespace marble::math {

std::string_view name(ErrorCode code) {
  switch (code) {
  case ErrorCode::budget_exceeded:
    return "budget_exceeded";
  case ErrorCode::parse:
    return "parse";
  case ErrorCode::domain:
    return "domain";
  case ErrorCode::misuse:
    return "misuse";
  case ErrorCode::internal:
    return "internal";
  }
  return "internal"; // a value that is not an enumerator
}

std::string_view name(Tri value) {
  switch (value) {
  case Tri::false_:
    return "false";
  case Tri::true_:
    return "true";
  case Tri::unknown:
    return "unknown";
  }
  return "unknown"; // a value that is not an enumerator
}

std::string_view name(SignKind kind) {
  switch (kind) {
  case SignKind::nonneg:
    return "nonneg";
  case SignKind::neg:
    return "neg";
  case SignKind::mixed:
    return "mixed";
  case SignKind::unknown:
    return "unknown";
  }
  return "unknown"; // a value that is not an enumerator
}

std::string_view name(RefusalKind kind) {
  switch (kind) {
  case RefusalKind::target:
    return "outside a target";
  case RefusalKind::undecided:
    return "undecided";
  case RefusalKind::resource:
    return "out of a resource";
  }
  return "out of a resource"; // a value that is not an enumerator
}

namespace {
thread_local bool optMessages = false;
thread_local bool pythonMessages = false;

std::string budgetOption(const BudgetRemedy &remedy) {
  if (pythonMessages) {
    return std::format("`compile(..., {}={})`", remedy.limit, remedy.need.empty() ? "VALUE" : remedy.need);
  }
  return std::format("--budget {}={}", remedy.limit, remedy.need.empty() ? "VALUE" : remedy.need);
}
} // namespace

void use_opt_budget_messages() { optMessages = true; }

bool use_python_budget_messages(bool enabled) { return std::exchange(pythonMessages, enabled); }

bool python_budget_messages_enabled() { return pythonMessages; }

const BudgetKnob *find_budget_knob(std::string_view name) {
  for (const auto &field : budgetKnobs) {
    if (field.name == name) {
      return &field;
    }
  }
  return nullptr;
}

std::string removed_budget_option(std::string_view name) {
  if (name == "compilation_memory" || name == "attempt_memory" || name == "decision_memory") {
    return std::format("Budget '{}' was removed: no memory limit changes a result, and a compilation that reaches 90% "
                       "of the memory the process may use ends with a fault that says so.",
                       name);
  }
  std::string_view limits;
  if (name == "pricing_steps_per_size" || name == "reduction_terms") {
    limits = "compilation_steps";
  } else if (name == "circuit_steps") {
    limits = "compilation_steps and circuit_gates";
  } else {
    return {};
  }
  return std::format("Budget '{}' was removed and its work is now bounded by {}.", name, limits);
}

std::optional<std::uint64_t> budget_maximum(std::string_view field) {
  const BudgetKnob *setting = find_budget_knob(field);
  return setting ? std::optional(setting->maximum) : std::nullopt;
}

std::expected<void, std::string> set_budget_knob(Budget &budget, const BudgetKnob &field, std::string_view text) {
  std::uint64_t value = 0;
  const char *const begin = text.empty() ? "" : text.data();
  const char *const end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, value);
  if (parsed.ec == std::errc::invalid_argument || parsed.ptr != end) {
    return std::unexpected(std::format("{} needs an integer from 0 through {}.", field.name, field.maximum));
  }
  if (parsed.ec == std::errc::result_out_of_range || value > field.maximum) {
    return std::unexpected(std::format("{} exceeds its maximum of {} (given {}).", field.name, field.maximum, text));
  }
  std::visit(
      [&](auto member) {
        using Value = std::remove_reference_t<decltype(budget.*member)>;
        budget.*member = static_cast<Value>(value);
      },
      field.member);
  return {};
}

BudgetRemedy BudgetRemedy::forSetting(std::string_view field, std::uint64_t current, std::string need) {
  const auto maximum = budget_maximum(field);
  if (!maximum)
    return {};
  const std::string ceiling = std::to_string(*maximum);
  const bool past = need.empty()                    ? current >= *maximum
                    : need.size() != ceiling.size() ? need.size() > ceiling.size()
                                                    : need > ceiling;
  return {.kind = past ? Kind::beyondMaximum : Kind::setting,
          .limit = std::string(field),
          .need = std::move(need),
          .maximum = *maximum};
}

BudgetRemedy BudgetRemedy::forCount(std::string_view field, std::uint64_t current, SaturatingCount need) {
  const auto count = need.decimal();
  return forSetting(field, count ? current : std::numeric_limits<std::uint64_t>::max(), count.value_or(""));
}

BudgetRemedy BudgetRemedy::fixed(std::string limit) { return {.kind = Kind::fixed, .limit = std::move(limit)}; }

std::string BudgetRemedy::advice() const {
  switch (kind) {
  case Kind::none:
    return {};
  case Kind::fixed:
    if (need.empty())
      return std::format("This operation reached its {} limit.", limit);
    return std::format("This operation needs a {} of {}, beyond its fixed limit of {}.", limit, need, maximum);
  // Each text names the setting (the limit) the operation needs, never a count of what the input holds: the need is
  // what the refused check compared with its limit, which can be an upper bound (a circuit's gates counted at most).
  case Kind::beyondMaximum:
    return need.empty() ? std::format("This input needs a {} setting beyond the maximum setting of {}.", limit, maximum)
                        : std::format("This input needs a {} setting of at least {}, beyond the maximum setting of {}.",
                                      limit, need, maximum);
  case Kind::setting:
    if (optMessages)
      return std::format("Use {}.", budgetOption(*this));
    return need.empty() ? std::format("Raise {} with {}.", limit, budgetOption(*this))
                        : std::format("Raise {} to at least {} with {}.", limit, need, budgetOption(*this));
  }
  return {};
}

std::optional<std::string> Resource::adviceFor(std::string_view operation) const {
  const auto *setting = find_budget_knob(name);
  if (!setting || remedy.limit != name || remedy.kind != BudgetRemedy::Kind::setting) {
    return std::nullopt;
  }
  const auto command = budgetOption(remedy);
  if (!used) {
    return llvm::formatv("The {0} needs more than {1:N} {2} ({3}); raise it with {4}.", operation, allowed,
                         setting->unit, name, command)
        .str();
  }
  if (*used <= allowed) {
    return llvm::formatv("The {0} used {1:N} {2}, with {3} = {4:N}; raise it with {5}.", operation, *used,
                         setting->unit, name, allowed, command)
        .str();
  }
  return llvm::formatv("The {0} needs {1:N} {2}, more than {3} = {4:N}; raise it with {5}.", operation, *used,
                       setting->unit, name, allowed, command)
      .str();
}

namespace {
std::string resourceText(const BudgetRemedy &remedy, std::string_view resource, std::optional<std::uint64_t> used,
                         std::uint64_t allowed) {
  const auto advice = remedy.advice();
  return std::format("{}{} [{}: {}: {}, allowed {}]", advice.empty() ? "" : ". ", advice, name(RefusalKind::resource),
                     resource, used.has_value() ? std::format("used {}", *used) : std::string("used more"), allowed);
}
} // namespace

std::string refusal_text(std::string_view site, std::string_view resource, std::optional<std::uint64_t> used,
                         std::uint64_t allowed) {
  (void)site;
  if (fault_on(Fault::refusal_no_kind)) {
    return "";
  }
  return resourceText(BudgetRemedy::forSetting(resource, allowed, used && *used > allowed ? std::to_string(*used) : ""),
                      resource, used, allowed);
}

std::string refusal_text(std::string_view site, std::string_view resource, SaturatingCount needed,
                         std::uint64_t allowed) {
  (void)site;
  if (fault_on(Fault::refusal_no_kind)) {
    return "";
  }
  return resourceText(BudgetRemedy::forCount(resource, allowed, needed), resource,
                      needed.atMost(std::numeric_limits<std::uint64_t>::max()), allowed);
}

std::unexpected<Error> over_resource(std::string_view site, std::string_view resource,
                                     std::optional<std::uint64_t> used, std::uint64_t allowed, std::string message,
                                     std::optional<std::uint32_t> offset, std::optional<BudgetRemedy> remedy) {
  Error error{.code = ErrorCode::budget_exceeded, .message = std::move(message), .offset = offset};
  if (!fault_on(Fault::refusal_no_kind)) {
    Resource ran_out{.name = std::string(resource),
                     .used = used,
                     .allowed = allowed,
                     .remedy = remedy ? std::move(*remedy)
                                      : BudgetRemedy::forSetting(resource, allowed,
                                                                 used && *used > allowed ? std::to_string(*used) : "")};
    error.message += resourceText(ran_out.remedy, resource, used, allowed);
    error.refusal_details = std::make_shared<const RefusalDetails>(
        RefusalDetails{.kind = RefusalKind::resource, .resource = std::move(ran_out), .site = std::string(site)});
  }
  return std::unexpected(std::move(error));
}

std::unexpected<Error> over_resource(std::string_view site, std::string_view resource, SaturatingCount needed,
                                     std::uint64_t allowed, std::string message) {
  return over_resource(site, resource, needed.atMost(std::numeric_limits<std::uint64_t>::max()), allowed,
                       std::move(message), std::nullopt, BudgetRemedy::forCount(resource, allowed, needed));
}

std::unexpected<Error> refuse_undecided(std::string_view site, std::string message, BudgetRemedy remedy) {
  Error error{.code = ErrorCode::domain, .message = std::move(message)};
  if (!fault_on(Fault::refusal_no_kind)) {
    if (const auto advice = remedy.advice(); !advice.empty())
      error.message += ". " + advice;
    error.message += std::format(" [{}]", name(RefusalKind::undecided));
    error.refusal_details = std::make_shared<const RefusalDetails>(
        RefusalDetails{.kind = RefusalKind::undecided, .site = std::string(site), .remedy = std::move(remedy)});
  }
  return std::unexpected(std::move(error));
}

std::optional<RefusalKind> Error::kind() const {
  return refusal_details ? std::optional(refusal_details->kind) : std::nullopt;
}

const std::optional<Resource> &Error::resource() const {
  static const std::optional<Resource> kNoResource;
  return refusal_details ? refusal_details->resource : kNoResource;
}

std::string_view Error::site() const { return refusal_details ? refusal_details->site : std::string_view(); }

const BudgetRemedy &Error::remedy() const {
  static const BudgetRemedy kNoRemedy;
  return refusal_details ? refusal_details->remedy : kNoRemedy;
}

bool operator==(const Error &a, const Error &b) {
  const bool same_details = a.refusal_details == nullptr || b.refusal_details == nullptr
                                ? a.refusal_details == b.refusal_details
                                : *a.refusal_details == *b.refusal_details;
  return a.code == b.code && a.outside_stop == b.outside_stop && a.message == b.message && a.offset == b.offset &&
         same_details;
}

std::unexpected<Error> internal_error(std::string_view condition, std::source_location where) {
  return fail(ErrorCode::internal,
              std::format("broken invariant `{}` at {}:{}", condition, where.file_name(), where.line()));
}

} // namespace marble::math
