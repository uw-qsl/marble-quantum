#pragma once

// Errors are values: every failure is returned in a std::expected, never thrown.

#include "marble/math/Budget.h"
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>

namespace marble::math {

enum class ErrorCode : std::uint8_t { budget_exceeded, parse, domain, misuse, internal };

// "budget_exceeded", "parse", "domain", "misuse" or "internal".
std::string_view name(ErrorCode code);
// Whether an error is the implementation's mistake (internal), which ends the compilation from whatever scope or probe
// it was met in; a budget's, an undecided answer's, a parse's and a misuse's (an evaluation at a point that has no
// value there: a binder's body read outside its binder) stay the scope's.
inline bool implementation_fault(ErrorCode code) { return code == ErrorCode::internal; }

// The three kinds of refusal. A refusal is an error that stops an operation for a reason that is not a mistake of the
// caller: outside a target (a fact about the program, which no construction of the compiler builds), undecided (a
// precision limit: the operation needed an answer the decider does not give; elsewhere an undecided answer is no
// refusal, but Tri::unknown or an undecided state), or out of a resource (a budget or a fixed cap, a fact about the
// implementation).
enum class RefusalKind : std::uint8_t { target, undecided, resource };

// "outside a target", "undecided" or "out of a resource".
std::string_view name(RefusalKind kind);

// A refusal's remedy, decided at the operation that stopped. Counts are kept as decimal text even past a machine word.
struct BudgetRemedy {
  enum class Kind : std::uint8_t { none, setting, beyondMaximum, fixed };
  Kind kind = Kind::none;
  std::string limit;
  std::string need;
  std::uint64_t maximum = 0;

  static BudgetRemedy forSetting(std::string_view field, std::uint64_t current, std::string need = {});
  static BudgetRemedy forCount(std::string_view field, std::uint64_t current, SaturatingCount need);
  static BudgetRemedy fixed(std::string limit);
  [[nodiscard]] std::string advice() const;
  friend auto operator<=>(const BudgetRemedy &, const BudgetRemedy &) = default;
};

// Maximum accepted by a binding or command for this field; none for a resource with no setting.
std::optional<std::uint64_t> budget_maximum(std::string_view field);
// For marble-opt, the remedy gives the setting as a command-line option.
void use_opt_budget_messages();

// The resource a refusal ran out of: its name (a Budget entry, or a fixed cap), the amount the
// operation needed where it is known, and the amount allowed.
struct Resource {
  std::string name;
  std::optional<std::uint64_t> used;
  std::uint64_t allowed = 0;
  BudgetRemedy remedy;

  // The usage and one way to raise an adjustable limit for this operation, where the limit can be raised.
  [[nodiscard]] std::optional<std::string> adviceFor(std::string_view operation) const;
  friend bool operator==(const Resource &, const Resource &) = default;
};

// What a refusal says beside its message: its kind, for a resource what ran out, and its site, its row in
// tests/ledger/refusal_sites.tsv. The message ends with the kind and the amounts, "[out of a resource: work: used 12,
// allowed 10]", whatever precedes it.
struct RefusalDetails {
  RefusalKind kind;
  std::optional<Resource> resource;
  std::string site;
  BudgetRemedy remedy; // a precision limit on an undecided answer, independent of its error code

  friend bool operator==(const RefusalDetails &, const RefusalDetails &) = default;
};

// Why an internal error is a compilation ended from outside it (CompilationStop.h), and no mistake of the
// implementation: none for every other error. It ends the compilation from whatever scope, as a fault does, and its
// message, which says where it stopped and what to do, is rendered as itself.
enum class OutsideStop : std::uint8_t { none, interrupt, memory };

struct Error {
  ErrorCode code = ErrorCode::internal;
  OutsideStop outside_stop = OutsideStop::none;
  std::string message;
  std::optional<std::uint32_t> offset; // for a parse error: the byte offset in the text where it was found
  // A refusal's details; null for any other error. Made once and never changed, they are shared by the error's copies
  // and kept out of line, so that every std::expected<T, Error> stays small: the recursive readers hold several in each
  // frame, and their limits on nesting hold the stack only while the frames are small (DeepestNestingTest.cpp).
  std::shared_ptr<const RefusalDetails> refusal_details;

  // A refusal's kind, resource, site and remedy, read from its details: none, none, "" and no remedy for an error
  // that is no refusal. A reference or view into the details is valid while the error lives.
  [[nodiscard]] std::optional<RefusalKind> kind() const;
  [[nodiscard]] const std::optional<Resource> &resource() const;
  [[nodiscard]] std::string_view site() const;
  [[nodiscard]] const BudgetRemedy &remedy() const;

  // The fields, and the details by their values, wherever each error keeps its own.
  friend bool operator==(const Error &a, const Error &b);
};

inline std::unexpected<Error> fail(ErrorCode code, std::string message,
                                   std::optional<std::uint32_t> offset = std::nullopt) {
  return std::unexpected(Error{.code = code, .message = std::move(message), .offset = offset});
}

// The kind and the amounts of a refusal out of a resource, as a message ends: " [out of a resource: work: used 12,
// allowed 10]", "used more" where the amount is not known. The compiler's own refusals (an operation's diagnostic) end
// with it too, `site` being their row in tests/ledger/refusal_sites.tsv. Empty under the fault refusal-no-kind.
std::string refusal_text(std::string_view site, std::string_view resource, std::optional<std::uint64_t> used,
                         std::uint64_t allowed);
// The same where the amount needed is a count (Budget.h), which can pass 2^64: its advice is that count, or, past the
// setting's maximum, that no setting suffices, at every budget (never "Raise Budget.X." alone, which no setting can
// follow there).
std::string refusal_text(std::string_view site, std::string_view resource, SaturatingCount needed,
                         std::uint64_t allowed);

// A refusal out of a resource (error.budget_exceeded): the message, then the kind and the amounts; `site` is the
// refusal's row in tests/ledger/refusal_sites.tsv, which tests/test_refusal_sites.py compares with the first argument
// of these calls. The fault refusal-no-kind leaves the kind and the amounts out.
std::unexpected<Error> over_resource(std::string_view site, std::string_view resource,
                                     std::optional<std::uint64_t> used, std::uint64_t allowed, std::string message,
                                     std::optional<std::uint32_t> offset = std::nullopt,
                                     std::optional<BudgetRemedy> remedy = std::nullopt);
// The same where the amount needed is a count, as refusal_text's count: the advice is that count, or that no setting
// suffices where it passes the setting's maximum.
std::unexpected<Error> over_resource(std::string_view site, std::string_view resource, SaturatingCount needed,
                                     std::uint64_t allowed, std::string message);

// A refusal because an answer is undecided (error.domain): a question the decider leaves open that the operation needs.
std::unexpected<Error> refuse_undecided(std::string_view site, std::string message, BudgetRemedy remedy = {});

// The error of a broken invariant: error.internal, with where it broke.
std::unexpected<Error> internal_error(std::string_view condition,
                                      std::source_location where = std::source_location::current());

} // namespace marble::math

// The CO forms propagate the same error from a suspended traversal frame.
// MARBLE_RETURN_IF_ERROR(expression): evaluates a std::expected (of any value type, void included) and returns its
// error from the enclosing function.
#define MARBLE_RETURN_IF_ERROR(expression) MARBLE_DETAIL_RETURN_IF_ERROR(return, expression)
#define MARBLE_CO_RETURN_IF_ERROR(expression) MARBLE_DETAIL_RETURN_IF_ERROR(co_return, expression)
#define MARBLE_DETAIL_RETURN_IF_ERROR(exit_frame, expression)                                                          \
  do {                                                                                                                 \
    auto marble_status_ = (expression);                                                                                \
    if (!marble_status_.has_value()) [[unlikely]] {                                                                    \
      exit_frame std::unexpected(std::move(marble_status_).error());                                                   \
    }                                                                                                                  \
  } while (false)

// MARBLE_TRY(variable, expression): evaluates a std::expected and returns its error from the enclosing function, or
// binds its value to the constant `variable`. (The argument `variable` is a name being declared, so it cannot be
// parenthesized.)
// NOLINTBEGIN(bugprone-macro-parentheses)
#define MARBLE_TRY(variable, expression) MARBLE_DETAIL_TRY(return, variable, expression)
#define MARBLE_CO_TRY(variable, expression) MARBLE_DETAIL_TRY(co_return, variable, expression)
#define MARBLE_DETAIL_TRY(exit_frame, variable, expression)                                                            \
  auto variable##_result = (expression);                                                                               \
  if (!variable##_result.has_value()) [[unlikely]] {                                                                   \
    exit_frame std::unexpected(std::move(variable##_result).error());                                                  \
  }                                                                                                                    \
  const auto variable = *std::move(variable##_result)
// NOLINTEND(bugprone-macro-parentheses)

// MARBLE_ASSIGN_OR_RETURN(target, expression): as MARBLE_TRY, but moves the value into the existing `target`.
#define MARBLE_ASSIGN_OR_RETURN(target, expression) MARBLE_DETAIL_ASSIGN_OR_RETURN(return, target, expression)
#define MARBLE_CO_ASSIGN_OR_RETURN(target, expression) MARBLE_DETAIL_ASSIGN_OR_RETURN(co_return, target, expression)
#define MARBLE_DETAIL_ASSIGN_OR_RETURN(exit_frame, target, expression)                                                 \
  do {                                                                                                                 \
    auto marble_assign_ = (expression);                                                                                \
    if (!marble_assign_.has_value()) [[unlikely]] {                                                                    \
      exit_frame std::unexpected(std::move(marble_assign_).error());                                                   \
    }                                                                                                                  \
    (target) = *std::move(marble_assign_);                                                                             \
  } while (false)
