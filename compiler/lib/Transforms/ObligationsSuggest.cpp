// The advice attached to a witnessed error: the least lower bound on one parameter (`n >= k`) under which the analyzer
// proves the site. Candidates come from where the site's end polynomials stop being negative; the least that works is
// found by re-running the analyzer with the bound added and bisecting, since a proof at a bound holds above it.

#include <algorithm>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "mlir/IR/Diagnostics.h"

#include "ObligationsAnalyzer.h"
#include "marble/Support/Check.h"
#include "marble/math/Runs.h"
#include "marble/math/Sorting.h"

namespace marble::obligations {

namespace {

// Whether the site keyed `key` is proved once the domain also requires `param >= value` (a full re-analysis).
mlir::FailureOr<bool> provedAt(ProgramOp program, const Options &options, const SiteKey &key, const std::string &param,
                               const math::Integer &value) {
  Options raised = options;
  raised.bound = std::format("{} >= {}", param, value.text());
  Analyzer analyzer(program, raised);
  MARBLE_CHECK(found, analyzer.run());
  const Analysis &again = *found; // NOLINT(bugprone-unchecked-optional-access): checked above
  return std::ranges::any_of(again.obligations, [&](const Obligation &o) {
    return o.state == State::proved && keyOf(o, again.guards) == key;
  });
}

// The least x in (low, high] where `reached` holds, given that it holds at high and is monotone: a binary search by
// descending powers of 2, so O(log(high - low)) calls.
template <typename Reached> math::Integer bisected(math::Integer low, math::Integer high, Reached reached) {
  for (std::uint64_t bit = (high - low).bits(); bit-- > 0;) {
    if (math::Integer middle = low + math::power2(bit); middle < high) {
      (reached(middle) ? high : low) = std::move(middle);
    }
  }
  return high;
}

// The candidate starts of a bound, least first. For each end that mentions the parameter: one past the last natural
// where it is negative (exact by negative_runs), or, for an end over an atom that negative_runs cannot read, where its
// value turns nonnegative, found by bisecting on values, which are cheap. By Cauchy's root bound no candidate has more
// bits than the ends' coefficients, kept in `bits`.
struct Reach {
  std::vector<math::Integer> past;
  std::uint64_t bits = 0;
};
Reach reachOf(const Obligation &o, const std::string &name) {
  Reach out;
  math::Context ctx; // no minimum: the runs cover all the naturals
  const auto param = ctx.param(name);
  for (const std::string &end : o.ends) {
    const auto poly = ctx.parse(end);
    if (!param.has_value() || !mentions(end, name) || !poly.has_value()) {
      continue;
    }
    out.bits = std::max(out.bits, math::coefficient_bits(ctx, *poly));
    const auto runs = math::negative_runs(ctx, *poly);
    const auto atLeastZero = [&](const math::Integer &x) {
      math::Assignment at;
      at.set(*param, x);
      const auto value = ctx.evaluate(*poly, at);
      return value.has_value() && value->sign() >= 0;
    };
    if (const math::Integer top = math::power2(out.bits + 1); !runs.has_value() || !runs->has_value()) {
      if (atLeastZero(top)) {
        out.past.push_back(bisected(math::Integer(0), top, atLeastZero));
      }
    } else if (!(*runs)->empty() && (*runs)->back().last.has_value()) {
      out.past.push_back(*(*runs)->back().last + math::Integer(1));
    }
  }
  marble::sort(out.past.begin(), out.past.end());
  return out;
}

// The least bound `name >= k` on one parameter that proves the site (keyed `key`), or empty. The candidate starts are
// tried first; past them (an end with a floor is proved only a little after its sign turns) the distance squares each
// step up to Cauchy's bound, then bisection finds the least, valid since a proof at a bound holds at every larger one.
std::string leastBound(ProgramOp program, const Options &options, const Obligation &o, const SiteKey &key,
                       const std::vector<std::string> &params) {
  for (const auto &[name, written] : o.witness) {
    const std::expected<math::Integer, math::Error> witness = math::Integer::from_decimal(written);
    if (!llvm::is_contained(params, name) || !witness.has_value()) {
      continue;
    }
    const auto proved = [&](const math::Integer &k) {
      const mlir::FailureOr<bool> yes = provedAt(program, options, key, name, k);
      return mlir::succeeded(yes) && *yes;
    };
    const auto bound = [&](const math::Integer &k) { return std::format("{} >= {}", name, k.text()); };
    const Reach reach = reachOf(o, name);
    math::Integer low = *witness; // not proved here
    for (const math::Integer &k : reach.past) {
      if (proved(k)) {
        return bound(k);
      }
      low = std::max(low, k);
    }
    for (std::uint64_t e = 0; e <= 2 * reach.bits + 1; e = e == 0 ? 1 : 2 * e) {
      math::Integer at = low + math::power2(std::min(e, reach.bits + 1));
      if (proved(at)) {
        return bound(bisected(low, std::move(at), proved));
      }
      low = std::move(at);
    }
  }
  return {};
}

} // namespace

// Attaches a suggested bound to each witnessed error where a bound can help: not under a path condition, which a bound
// could only make false (the matrix then all 0), nor on a parameter another constraint reads (a given size is exact,
// and a bound would empty the domain). The trial analyses' failures are silenced: they are not the program's.
void suggest(ProgramOp program, const Options &options, const Policy &policy, Analysis &found) {
  const std::expected<math::Domain, math::Error> domain = math::Domain::parse(checkedDomain(program, options));
  if (!domain.has_value()) {
    return;
  }
  std::vector<std::string> params;
  for (const math::Domain::Minimum &minimum : domain->minima()) {
    const bool constrained = std::ranges::any_of(
        domain->constraints(), [&](const math::Domain::Constraint &c) { return mentions(c.expr, minimum.param); });
    if (!constrained) {
      params.push_back(minimum.param);
    }
  }
  const mlir::ScopedDiagnosticHandler quiet(program->getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
  for (Obligation &o : found.obligations) {
    if (o.state == State::witnessed && !o.innermostGuard.has_value() && o.convention != Convention::lookupOutside &&
        severity(o, policy) == Severity::error) {
      o.suggestion = leastBound(program, options, o, keyOf(o, found.guards), params);
    }
  }
}

} // namespace marble::obligations
