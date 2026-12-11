// Sign questions about polynomials in one parameter (Decided.h).

#include "Certify/Decided.h"

#include "Certify/PowersOfTwo.h"
#include "Certify/Ring.h"

#include <algorithm>
#include <functional>
#include <map>
#include <ranges>
#include <set>
#include <utility>
#include <vector>

#include "marble/math/Decide.h"
#include "marble/math/Denotation.h"
#include "marble/math/Rational.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::certify {

using math::Integer;
using math::PolyId;
using math::Rational;

namespace {

// The most bits of v the search tries (2^40): past it no threshold.
constexpr std::uint64_t kMostBits = 40;

// Whether every polynomial holds on the box {param ≥ v}.
bool holdsFrom(math::Context &ctx, Failures &failures, const std::string &param, const Integer &v,
               const std::vector<PolyId> &nonnegative, const std::vector<PolyId> &positive) {
  math::Domain domain = ctx.domain();
  if (!domain.require_at_least(param, domain.minimum(param) < v ? v : domain.minimum(param))) {
    return false;
  }
  math::Context cut(domain, ctx);
  const auto check = [&](PolyId p, bool strict) {
    // p carried into the cut by its text: past the text budget the text is the marker `unprinted`, which does not read
    // (a parse error is that, a decline, not a fault)
    std::expected<PolyId, math::Error> read = cut.parse(ctx.text(p));
    if (!read && read.error().code == math::ErrorCode::parse) {
      return false;
    }
    const std::optional<PolyId> q = failures.keep(std::move(read));
    const std::optional<PolyId> shifted = q && strict ? failures.keep(cut.sub(*q, cut.constant(Rational(1)))) : q;
    const std::optional<math::Tri> answer = shifted ? failures.keep(math::nonneg(cut, *shifted)) : std::nullopt;
    return answer && *answer == math::Tri::true_;
  };
  return std::ranges::all_of(nonnegative, [&](PolyId p) { return check(p, false); }) &&
         std::ranges::all_of(positive, [&](PolyId p) { return check(p, true); });
}

} // namespace

void parameters(const math::Context &ctx, PolyId p, std::set<std::string> &into) {
  llvm::SmallVector<PolyId, 8> waiting{p}; // the polynomials still to read (a set: any order), at any depth
  while (!waiting.empty()) {
    for (const math::Term &t : ctx.terms(waiting.pop_back_val())) {
      for (const math::Factor &f : ctx.factors(t.monomial)) {
        const math::Symbol &s = ctx.data(f.symbol);
        if (s.kind == math::SymbolKind::param) {
          into.insert(s.name);
        }
        waiting.append(s.args.begin(), s.args.end());
      }
    }
  }
}

bool parametersOnly(const math::Context &ctx, PolyId p) {
  llvm::SmallVector<PolyId, 8> waiting{p}; // the polynomials still to read (a conjunction: any order), at any depth
  while (!waiting.empty()) {
    for (const math::Term &t : ctx.terms(waiting.pop_back_val())) {
      for (const math::Factor &f : ctx.factors(t.monomial)) {
        const math::Symbol &s = ctx.data(f.symbol);
        if (s.kind == math::SymbolKind::power) {
          waiting.append(s.args.begin(), s.args.end()); // a power of parameters alone
        } else if (s.kind != math::SymbolKind::param) {
          return false;
        }
      }
    }
  }
  return true;
}

std::optional<PowerOfTwo> powerOfTwo(const math::Context &ctx, const math::Symbol &s) {
  if (s.kind != math::SymbolKind::power || !s.name.empty() || s.prime != Integer(2) || s.args.size() != 1) {
    return std::nullopt;
  }
  PowerOfTwo out;
  for (const math::Term &t : ctx.terms(s.args[0])) {
    const auto factors = ctx.factors(t.monomial);
    if (factors.empty()) {
      out.offset = t.coefficient;
    } else if (factors.size() == 1 && factors.front().exponent == 1 &&
               ctx.data(factors.front().symbol).kind == math::SymbolKind::param && out.param.empty()) {
      out.param = ctx.data(factors.front().symbol).name;
      out.slope = t.coefficient;
    } else {
      return std::nullopt;
    }
  }
  return out;
}

std::optional<Thresholds> leastFrom(math::Context &ctx, Failures &failures, const std::vector<PolyId> &nonnegativeAsked,
                                    const std::vector<PolyId> &positiveAsked) {
  // each sign asked of the polynomial over its content, which is positive (a gcd over an lcm): a factor the
  // polynomials' coefficients share (2^−k of k scales by 1/2, in α and lo alike) leaves the numbers the search below
  // reads
  const Ring ring(ctx, failures);
  const auto primitiveParts = [&](const std::vector<PolyId> &asked) {
    std::vector<PolyId> out;
    out.reserve(asked.size());
    for (const PolyId p : asked) {
      const Rational content = ctx.content(p);
      const std::expected<Rational, math::Error> inverse =
          content.is_zero() ? Rational(1) : math::divide(Rational(1), content);
      out.push_back((inverse ? ring.scale(p, *inverse) : std::nullopt).value_or(p));
    }
    return out;
  };
  const std::vector<PolyId> nonnegative = primitiveParts(nonnegativeAsked);
  const std::vector<PolyId> positive = primitiveParts(positiveAsked);
  std::set<std::string> names;
  for (const std::vector<PolyId> *list : {&nonnegative, &positive}) {
    for (const PolyId p : *list) {
      parameters(ctx, p, names);
    }
  }
  if (names.size() > 1) {
    return std::nullopt;
  }
  const std::string param = names.empty() ? std::string("n") : *names.begin(); // any name: the polynomials read none
  // polynomials in 2^param, which the decider's one-parameter step does not take: Taylor coefficients at 2^v
  std::vector<std::vector<TwoTerm>> pows;
  std::vector<std::vector<TwoTerm>> posPows;
  bool powers = !names.empty();
  for (const PolyId p : nonnegative) {
    const auto c = inPowerOfTwo(ctx, p, param);
    powers = powers && c.has_value();
    if (c) {
      pows.push_back(*c);
    }
  }
  for (const PolyId p : positive) {
    const auto c = inPowerOfTwo(ctx, p, param);
    powers = powers && c.has_value();
    if (c) {
      posPows.push_back(*c);
    }
  }
  const auto holds = [&](const Integer &v) {
    if (holdsFrom(ctx, failures, param, v, nonnegative, positive)) {
      return true;
    }
    return powers && std::ranges::all_of(pows, [&](const auto &c) { return nonnegativeFrom(c, v, 0); }) &&
           std::ranges::all_of(posPows, [&](const auto &c) { return nonnegativeFrom(c, v, 1); });
  };
  Integer high = ctx.domain().minimum(param);
  Integer low = high; // the least v not known to fail
  Integer step(1);
  // holding from v is monotone in v: failing at the farthest v the doubling below tries, it fails at every one, so one
  // decision settles a set that holds nowhere, in place of every doubling's
  if (!names.empty() && !holds(high + math::power2(kMostBits) - Integer(1))) {
    return std::nullopt;
  }
  while (!holds(high)) {
    if (names.empty() || step.bits() > kMostBits) {
      return std::nullopt;
    }
    low = high + Integer(1);
    high = high + step;
    step = step + step;
  }
  if (names.empty()) {
    return Thresholds{};
  }
  while (low < high) {
    const Integer mid = math::denotation::div(low + high, Integer(2));
    if (holds(mid)) {
      high = mid;
    } else {
      low = mid + Integer(1);
    }
  }
  return Thresholds{{param, high}};
}

} // namespace marble::certify
