// Negative runs (Runs.h): the maximal intervals of naturals on which a polynomial in one parameter is negative, found
// with the sign decider.

#include "marble/math/TraversalFrame.h"

#include "marble/math/Runs.h"

#include <algorithm>
#include <bit>
#include <format>
#include <set>
#include <string>
#include <utility>

#include "Flint.h"
#include "Metered.h"
#include "marble/math/Decide.h"

namespace marble::math {
namespace {

// What e reads, including through its powers' exponents: the parameters' names; whether it is supported, meaning only
// parameters and powers (a prime's or a parameter's power, or the opaque pow(c, m) whose exponent is not decided
// nonnegative; any other opaque symbol or a variable is unsupported); whether it has a power; and the largest degree
// and the total coefficient bits, which make up kappa.
struct Reading {
  std::set<std::string> params;
  bool supported = true;
  bool powers = false;
  std::uint64_t degree = 0;
  std::uint64_t bits = 0;
};

void read(const Context &ctx, PolyId p, Reading &out) {
  using Walk = TraversalFrame<PolyId, std::monostate>;
  (void)Walk::run(p, [&](PolyId value) -> Walk {
    out.degree = std::max(out.degree, ctx.degree(value));
    for (const Term &term : ctx.terms(value)) {
      out.bits += term.coefficient.numerator_bits() + term.coefficient.denominator_bits();
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &symbol = ctx.data(factor.symbol);
        switch (symbol.kind) {
        case SymbolKind::param:
          out.params.insert(symbol.name);
          break;
        case SymbolKind::power:
          out.powers = true;
          if (!symbol.name.empty()) { // a parameter's power
            out.params.insert(symbol.name);
          }
          for (const PolyId exponent : symbol.args) {
            co_await exponent;
          }
          break;
        case SymbolKind::opaque:
          if (symbol.op == OpaqueOp::pow) {
            out.powers = true;
            for (const PolyId arg : symbol.args) {
              co_await arg;
            }
            break;
          }
          out.supported = false;
          for (const PolyId arg : symbol.args) {
            co_await arg;
          }
          break;
        case SymbolKind::var:
          out.supported = false;
          break;
        }
      }
    }
    co_return std::monostate{};
  });
}

// e(p + offset) as a polynomial in the parameter p: e seen from offset on, so a sign question about a tail of the
// naturals is a question about all of them.
class Shifts {
public:
  Shifts(Context &ctx, SymbolId p) : ctx_(ctx), p_(p) {}

  std::expected<PolyId, Error> by(PolyId e, const Integer &offset) {
    MARBLE_TRY(moved, ctx_.add(ctx_.symbol(p_), ctx_.constant(Rational(offset))));
    const std::pair<SymbolId, PolyId> image{p_, moved};
    return ctx_.substitute(e, std::span(&image, 1));
  }

private:
  Context &ctx_;
  SymbolId p_;
};

using Runs = std::vector<NegativeRun>;

// The value of p in a decider's witness.
std::optional<Integer> witness_of(const Sign &sign, SymbolId p) {
  const Integer *value = sign.witness.has_value() ? sign.witness->find(p) : nullptr;
  return value != nullptr ? std::optional<Integer>(*value) : std::nullopt;
}

// The runs of a polynomial without powers: each starts at the least x with e(x) < 0 (the decider's witness) and ends
// just before the least later x with e(x) >= 0, which is the least x with -e(x) - 1 < 0 since e is integer-valued.
std::expected<std::optional<Runs>, Error> exact_runs(Context &ctx, PolyId e, SymbolId p) {
  Shifts shifts(ctx, p);
  Runs runs;
  Integer offset = 0;
  for (PolyId rest = e;;) {
    MARBLE_TRY(below, sign(ctx, rest));
    if (below.kind == SignKind::nonneg) {
      return runs;
    }
    if (below.kind == SignKind::neg) {
      runs.push_back({.first = offset, .last = std::nullopt});
      return runs;
    }
    const std::optional<Integer> start = below.kind == SignKind::mixed ? witness_of(below, p) : std::nullopt;
    if (!start.has_value()) {
      return std::nullopt;
    }
    MARBLE_TRY(at_start, shifts.by(rest, *start)); // at_start(y) = rest(start + y), negative at y = 0
    MARBLE_TRY(flipped, ctx.neg(at_start));
    MARBLE_TRY(inverse, ctx.sub(flipped, ctx.constant(Rational(1))));
    MARBLE_TRY(after, sign(ctx, inverse));
    if (after.kind == SignKind::nonneg) { // at_start < 0 at every y
      runs.push_back({.first = offset + *start, .last = std::nullopt});
      return runs;
    }
    const std::optional<Integer> end = after.kind == SignKind::mixed ? witness_of(after, p) : std::nullopt;
    if (!end.has_value()) {
      return std::nullopt;
    }
    runs.push_back({.first = offset + *start, .last = offset + *start + *end - Integer(1)});
    MARBLE_ASSIGN_OR_RETURN(rest, shifts.by(at_start, *end));
    offset = offset + *start + *end;
  }
}

// kappa, the search's horizon: the bits of all the coefficients in e and in its exponents plus (D + 1) bits(D + 1) for
// the largest degree D. A power's offset that the search can find is no more than its coefficients' bits allow, and a
// polynomial's lead over an exponential ends no later than its degree allows.
std::uint64_t kappa_of(const Reading &reading) {
  const std::uint64_t degree = reading.degree + 1;
  return reading.bits + degree * std::bit_width(degree);
}

// evaluated_runs (below) handles polynomials with powers. A shift by k of c^(x + d) makes c^k a coefficient, a number
// of k bits, so no shift exceeds kappa: the work stays polylog in the values, and an offset past kappa is undecided.
// The decider proves e >= 0 from some `high` <= kappa on, found by doubling and then bisection (its proofs need not be
// monotone in k, so `high` bounds what is proved and is not always the least such k), and the at most kappa values
// below `high` are evaluated. nullopt where the decider proves nothing up to kappa, or e is negative from some x on.
// negative_exponent_at: whether some integer power pow(c, m) in p, at any depth, has m < 0 at `at`. There it is a
// fraction, not an integer, so a size that reads it is not a natural: outside the domain, as a negative value is.
std::expected<bool, Error> negative_exponent_at(Context &ctx, PolyId p, const Assignment &at) {
  using Walk = TraversalFrame<PolyId, std::expected<bool, Error>>;
  return Walk::run(p, [&](PolyId value) -> Walk {
    for (const Term &term : ctx.terms(value)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &data = ctx.data(factor.symbol); // interned symbols have stable addresses
        if (data.kind != SymbolKind::opaque) {
          continue;
        }
        if (data.op == OpaqueOp::pow) {
          MARBLE_CO_TRY(exponent, ctx.evaluate(data.args[1], at));
          if (exponent.sign() < 0) {
            co_return true;
          }
        }
        for (const PolyId arg : data.args) {
          MARBLE_CO_TRY(inside, (co_await arg));
          if (inside) {
            co_return true;
          }
        }
      }
    }
    co_return false;
  });
}

std::expected<std::optional<Runs>, Error> evaluated_runs(Context &ctx, PolyId e, SymbolId p, const Reading &reading) {
  Shifts shifts(ctx, p);
  const Integer kappa(static_cast<std::int64_t>(kappa_of(reading)));
  const auto proved = [&](const Integer &k) -> std::expected<Tri, Error> {
    MARBLE_TRY(moved, shifts.by(e, k));
    return nonneg(ctx, moved);
  };
  Integer low = 0; // e >= 0 is not proved from low on
  Integer high;    // and is from high on
  for (Integer k = 0;; k = std::min(k.is_zero() ? Integer(1) : k * Integer(2), kappa)) { // the last probe is at kappa
    MARBLE_TRY(verdict, proved(k));
    if (verdict == Tri::true_) {
      high = k;
      break;
    }
    if (verdict == Tri::false_) { // e < 0 from k on: all of it when k is 0, else from somewhere before k
      return k.is_zero() ? std::optional<Runs>(Runs{{.first = Integer(0), .last = std::nullopt}}) : std::nullopt;
    }
    if (k >= kappa) {
      return std::nullopt;
    }
    low = k;
  }
  while (high > low + Integer(1)) {
    Integer middle;
    fmpz_fdiv_q_2exp(middle.raw(), (low + high).raw(), 1);
    MARBLE_TRY(verdict, proved(middle));
    if (verdict == Tri::unknown) {
      low = middle;
    } else if (verdict == Tri::true_) {
      high = middle;
    } else {
      return std::nullopt;
    }
  }
  Runs runs;
  for (Integer x = 0; x < high; x += Integer(1)) {
    Assignment at;
    at.set(p, x);
    std::expected<Rational, Error> value = ctx.evaluate(e, at);
    if (!value.has_value()) {
      MARBLE_TRY(fraction, negative_exponent_at(ctx, e, at));
      if (!fraction) {
        return std::unexpected(std::move(value).error());
      }
    } else if (value->sign() >= 0) {
      continue;
    }
    if (!runs.empty() && runs.back().last == x - Integer(1)) {
      runs.back().last = x;
    } else {
      runs.push_back({.first = x, .last = x});
    }
  }
  return runs;
}

} // namespace

std::uint64_t coefficient_bits(const Context &ctx, PolyId e) {
  Reading reading;
  read(ctx, e, reading);
  return reading.bits;
}

std::expected<std::optional<std::vector<NegativeRun>>, Error> negative_runs(Context &ctx, PolyId e) {
  Reading reading;
  read(ctx, e, reading);
  if (!reading.supported || reading.params.size() > 1) {
    return std::nullopt;
  }
  if (reading.params.empty()) {
    const std::optional<Rational> value = ctx.constant_value(e);
    if (!value.has_value()) {
      return internal_error("a polynomial without parameters is a constant");
    }
    return value->sign() < 0 ? Runs{{.first = Integer(0), .last = std::nullopt}} : Runs{};
  }
  const std::string &name = *reading.params.begin();
  if (!ctx.domain().minimum(name).is_zero()) {
    return fail(ErrorCode::misuse, std::format("negative runs are found on the naturals, but {} has a minimum", name));
  }
  MARBLE_TRY(p, ctx.param(name));
  // The search runs under its own recipe budget: exhausting it means "undecided" for the caller, who keeps the
  // constraint as written, rather than ending the compilation; such stops are counted under ScopeKind::decision.
  const MeterScope scope(ctx, ScopeKind::decision, ctx.budget().decision_steps);
  std::expected<std::optional<Runs>, Error> found =
      reading.powers ? evaluated_runs(ctx, e, p, reading) : exact_runs(ctx, e, p);
  if (detail::decision_was_refused(scope) || (!found.has_value() && !implementation_fault(found.error().code))) {
    return std::nullopt; // a budget or an undecided answer; the implementation's mistake is the caller's
  }
  if (scope.refusal().has_value()) {
    return std::unexpected(*scope.refusal());
  }
  return found;
}

} // namespace marble::math
