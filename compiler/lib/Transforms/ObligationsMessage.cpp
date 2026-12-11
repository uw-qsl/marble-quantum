// The diagnostics of the obligations: one per site that is not proved, at the site's term, with the convention, the
// requirement, the path condition and the witness, or the reason, or the budget in the refusal's shape.

#include "marble/Transforms/Obligations.h"

#include <algorithm>
#include <format>

namespace marble::obligations {
namespace {

std::string joined(const std::vector<std::string> &parts, std::string_view separator) {
  std::string out;
  for (const std::string &part : parts) {
    out += (out.empty() ? "" : std::string(separator)) + part;
  }
  return out;
}

} // namespace

Severity severity(const Obligation &obligation, const Policy &policy) {
  Severity out = Severity::none;
  switch (obligation.state) {
  case State::proved:
    return Severity::none;
  case State::witnessed:
    // a witnessed lookup is a warning, as is, at compile, one the given values witness; --strict makes them errors
    out =
        (obligation.convention == Convention::lookupOutside || (policy.compile && obligation.byData)) && !policy.strict
            ? Severity::warning
            : Severity::error;
    break;
  case State::refused:
    out = policy.compile || policy.strict ? Severity::error : Severity::warning;
    break;
  case State::undecided:
    out = policy.strict ? Severity::error : Severity::warning;
    break;
  }
  return policy.exploratory ? Severity::warning : out;
}

std::string message(const Obligation &o, std::span<const Guard> guards) {
  std::string out = std::format("{}: `{}` ", code(o.convention), o.site);
  if (o.state == State::witnessed) {
    std::vector<std::string> at;
    at.reserve(o.witness.size());
    for (const auto &[name, value] : o.witness) {
      at.push_back(std::format("{} = {}", name, value));
    }
    const std::vector<std::string> path = pathCondition(guards, o.innermostGuard);
    out += std::format("reaches the convention \"{}\"{}{}; the obligation is {}", label(o.convention),
                       at.empty() ? "" : " at " + joined(at, ", "),
                       path.empty() ? "" : ", where " + joined(path, " and ") + " holds", o.requirement);
    if (o.byData) {
      out += " (with the values given: the program is checked, and the data reach the convention)";
    }
    if (o.convention == Convention::lookupOutside && !o.band.empty()) {
      out += std::format("; write the band as a guard: `{}`", o.band);
    } else if (!o.suggestion.empty()) {
      out += std::format("; `param {}` rules it out", o.suggestion);
    } else if (!o.guard.empty()) {
      out += std::format("; guard it with `{}`", o.guard);
    }
    return out;
  }
  if (o.state == State::refused && o.refusal.has_value()) {
    return out +
           std::format("cannot be checked for the convention \"{}\": {}", label(o.convention), o.refusal->message);
  }
  out += std::format("may reach the convention \"{}\": {} is not proved", label(o.convention), o.requirement);
  return o.reason.empty() ? out : out + " (" + o.reason + ")";
}

bool emitDiagnostics(const Analysis &found, const Policy &policy) {
  bool failed = false;
  for (const Obligation &o : found.obligations) {
    switch (severity(o, policy)) {
    case Severity::error:
      mlir::emitError(o.op->getLoc()) << message(o, found.guards); // at the op, with no dump of it per diagnostic
      failed = true;
      break;
    case Severity::warning:
      mlir::emitWarning(o.op->getLoc()) << message(o, found.guards);
      break;
    case Severity::none:
      break;
    }
  }
  return failed;
}

} // namespace marble::obligations
