// The signs step 5b reads (AtomBounds.h): a coefficient's, through the factors its terms share, each signed once for
// the decision, and a sum's, from its terms', each a product signed by its factors' quick ranges. Signing factor by
// factor avoids proving a product whole, which sets its atoms aside one at a time (a new polynomial for each of the
// 2^k subsets of k factors) or, bounding one atom a round, expands the product each round. An even power is at least
// 0 only for an integer factor: a scalar atom may not be real (im()^2 is -1).

#include <algorithm>
#include <functional>
#include <span>
#include <utility>

#include "AtomBounds.h"
#include "Monomials.h"

namespace marble::math::detail {

auto AtomBounds::quick_range(SymbolId s) {
  std::optional<std::expected<QuickRange, Error>> known;
  if (const auto found = proofs_.quick.find(s.value()); found != proofs_.quick.end()) {
    known = found->second;
  }
  return ChildRequest{
      .known = std::move(known), .make = [this, s] { return computed_quick_range(s); }, .take = std::identity{}};
}

Step<AtomBounds::ByTerms> AtomBounds::by_terms(PolyId e) {
  bool up = true;
  bool down = true;
  bool below = false;             // a negative constant
  std::vector<const Term *> open; // the terms at most 0 with no factor that steps 1 to 5 prove 0
  for (const Term &term : ctx_.terms(e)) {
    bool rising = term.coefficient.sign() > 0;
    bool zero = false;    // a factor is 0, so the term is, whatever its other factors
    bool unknown = false; // a factor has no sign
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      MARBLE_CO_TRY(range, (co_await quick_range(factor.symbol)));
      if (range.nonneg && range.nonpos) {
        zero = true;
        break;
      }
      if (square(factor)) {
        continue;
      }
      unknown = unknown || (!range.nonneg && !range.nonpos);
      rising = rising == (range.nonneg || factor.exponent % 2 == 0);
    }
    if (zero) {
      continue;
    }
    if (unknown) {
      co_return ByTerms{};
    }
    below = below || (ctx_.factors(term.monomial).empty() && !rising);
    if (!rising) {
      open.push_back(&term);
    }
    up = up && rising;
    down = down && !rising;
    if (!up && !down) {
      co_return ByTerms{};
    }
  }
  if (up) {
    co_return ByTerms{.kind = SignKind::nonneg, .decided = true};
  }
  if (below) {
    co_return ByTerms{.kind = SignKind::neg, .decided = true};
  }
  for (const Term *term : open) { // e >= 0 where each term is 0: a factor proved 0, each proved once
    bool zero = false;
    for (const Factor &factor : ctx_.factors(term->monomial)) {
      MARBLE_CO_ASSIGN_OR_RETURN(zero, (co_await visit(&AtomBounds::is_zero, this, factor.symbol)));
      if (zero) {
        break;
      }
    }
    if (!zero) {
      co_return ByTerms{.decided = true};
    }
  }
  co_return ByTerms{.kind = SignKind::nonneg, .decided = true};
}

Step<QuickRange> AtomBounds::computed_quick_range(SymbolId s) {
  proofs_.quick.emplace(s.value(), QuickRange{});                  // inside its own range, no sign
  const auto prove = [this](PolyId p) { return quick_nonneg(p); }; // an end's terms' ranges read the scope
  const PolyId f = ctx_.symbol(s);
  QuickRange out;
  MARBLE_CO_ASSIGN_OR_RETURN(out.nonneg, steps_nonneg(f));
  MARBLE_CO_ASSIGN_OR_RETURN(out.nonpos, negated(f).and_then([this](PolyId p) { return steps_nonneg(p); }));
  if (bounded(ctx_, s) && !(out.nonneg && out.nonpos)) {
    const Asking asking{.ctx = ctx_, .scope = scope_, .prove = prove, .meter = meter_};
    if (!out.nonneg) {
      MARBLE_CO_TRY(low, (co_await visit(&ends, asking, s, End::low, false)));
      if (low.exact.has_value()) {
        MARBLE_CO_ASSIGN_OR_RETURN(out.nonneg, (co_await visit(&AtomBounds::quick_nonneg, this, *low.exact)));
      }
    }
    if (!out.nonpos) {
      MARBLE_CO_TRY(high, (co_await visit(&ends, asking, s, End::high, false)));
      if (high.exact.has_value()) {
        MARBLE_CO_TRY(below, negated(*high.exact));
        MARBLE_CO_ASSIGN_OR_RETURN(out.nonpos, (co_await visit(&AtomBounds::quick_nonneg, this, below)));
      }
    }
  }
  proofs_.quick[s.value()] = out;
  co_return out;
}

Step<bool> AtomBounds::quick_nonneg(PolyId p) {
  MARBLE_CO_TRY(by_steps, steps_nonneg(p));
  if (by_steps) {
    co_return true;
  }
  MARBLE_CO_TRY(terms, (co_await visit(&AtomBounds::by_terms, this, p)));
  co_return terms.kind == SignKind::nonneg;
}

bool AtomBounds::square(const Factor &factor) const {
  return factor.exponent % 2 == 0 && ctx_.sort(ctx_.symbol(factor.symbol)) == Sort::index;
}

Step<std::optional<bool>> AtomBounds::sign_of(PolyId c) {
  MARBLE_CO_TRY(split, shared_factors(c));
  if (!split.has_value()) { // a sum by its terms first; then through its atoms within the allowance (Proofs)
    const bool sum = ctx_.terms(c).size() > 1;
    if (sum) {
      MARBLE_CO_TRY(terms, (co_await visit(&AtomBounds::by_terms, this, c)));
      if (terms.decided) { // every term at least 0, or every term at most 0
        co_return terms.kind == SignKind::nonneg;
      }
    }
    const bool fresh = sum && !proofs_.done.contains(c.value());
    if (!fresh || proofs_.sums < proofs_.allowance) {
      proofs_.sums += fresh ? 1 : 0;
      co_return co_await visit(&AtomBounds::proved_sign, this, c, Proof::through_atoms);
    }
    co_return co_await visit(&AtomBounds::proved_sign, this, c, Proof::steps);
  }
  bool up = true;
  bool known = true;
  for (const Factor &factor : split->factors) {
    if (square(factor)) {
      continue;
    }
    MARBLE_CO_TRY(rising,
                  (co_await visit(&AtomBounds::proved_sign, this, ctx_.symbol(factor.symbol), Proof::through_atoms)));
    known = rising.has_value();
    if (!known) {
      break;
    }
    up = up == (*rising || factor.exponent % 2 == 0);
  }
  if (known) {
    MARBLE_CO_TRY(rest, (co_await visit(&AtomBounds::sign_of, this, split->rest)));
    if (rest.has_value()) {
      co_return up == *rest;
    }
  }
  for (const Factor &factor : split->factors) { // c is 0 where a factor every term has is
    MARBLE_CO_TRY(zero, (co_await visit(&AtomBounds::is_zero, this, factor.symbol)));
    if (zero) {
      co_return true;
    }
  }
  co_return co_await visit(&AtomBounds::proved_sign, this, c, Proof::steps);
}

Step<bool> AtomBounds::is_zero(SymbolId s) {
  MARBLE_CO_TRY(range, (co_await quick_range(s)));
  if (range.nonneg && range.nonpos) {
    co_return true;
  }
  MARBLE_CO_TRY(at_least, (co_await visit(&AtomBounds::nonneg, this, ctx_.symbol(s))));
  if (!at_least) {
    co_return false;
  }
  MARBLE_CO_TRY(minus_s, negated(ctx_.symbol(s)));
  co_return co_await visit(&AtomBounds::nonneg, this, minus_s);
}

std::expected<std::optional<AtomBounds::Shared>, Error> AtomBounds::shared_factors(PolyId c) {
  const std::span<const Term> terms = ctx_.terms(c);
  if (terms.empty()) {
    return std::nullopt;
  }
  ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> shared; // by symbol: the least exponent in every term
  for (const Factor &f : ctx_.factors(terms[0].monomial)) {
    shared.emplace(f.symbol.value(), f.exponent);
  }
  for (const Term &term : terms.subspan(1)) {
    ankerl::unordered_dense::map<std::uint32_t, std::uint32_t> both;
    for (const Factor &f : ctx_.factors(term.monomial)) {
      if (const auto found = shared.find(f.symbol.value()); found != shared.end()) {
        both.emplace(f.symbol.value(), std::min(found->second, f.exponent));
      }
    }
    shared = std::move(both);
  }
  std::vector<Factor> factors; // in c's first term's order: canonical
  for (const Factor &f : ctx_.factors(terms[0].monomial)) {
    if (const auto found = shared.find(f.symbol.value()); found != shared.end()) {
      factors.push_back(Factor{.symbol = f.symbol, .exponent = found->second});
    }
  }
  if (factors.empty() ||
      (terms.size() == 1 && factors.size() == 1 && factors[0].exponent == 1 && terms[0].coefficient == Rational(1))) {
    return std::nullopt;
  }
  std::vector<Term> rest;
  rest.reserve(terms.size());
  for (const Term &term : terms) {
    std::vector<Factor> left;
    for (const Factor &f : ctx_.factors(term.monomial)) {
      const auto found = shared.find(f.symbol.value());
      const std::uint32_t taken = found == shared.end() ? 0 : found->second;
      if (f.exponent > taken) {
        left.push_back(Factor{.symbol = f.symbol, .exponent = f.exponent - taken});
      }
    }
    MARBLE_TRY(monomial, canonical_monomial(ctx_, std::move(left), &meter_));
    rest.push_back(Term{.coefficient = term.coefficient * monomial.coefficient, .monomial = monomial.monomial});
  }
  MARBLE_TRY(cofactor, sum_terms(ctx_, std::move(rest), Sort::scalar, &meter_));
  return Shared{.factors = std::move(factors), .rest = cofactor};
}

std::expected<bool, Error> AtomBounds::steps_nonneg(PolyId p) {
  MARBLE_TRY(answer, nonneg_polynomial(ctx_, p, meter_));
  return answer == Tri::true_;
}

std::expected<PolyId, Error> AtomBounds::negated(PolyId p) { return scale(ctx_, p, Rational(-1), &meter_); }

Step<std::optional<bool>> AtomBounds::proved_sign(PolyId p, Proof proof) {
  const auto prove = [this, proof](PolyId q) { // by steps 1 to 5 at once, or a proof through atoms, a frame
    std::optional<std::expected<bool, Error>> known;
    if (proof == Proof::steps) {
      known = steps_nonneg(q);
    }
    return ChildRequest{.known = std::move(known), .make = [this, q] { return nonneg(q); }, .take = std::identity{}};
  };
  MARBLE_CO_TRY(up, (co_await prove(p)));
  if (up) {
    co_return true;
  }
  MARBLE_CO_TRY(minus_p, negated(p));
  MARBLE_CO_TRY(down, (co_await prove(minus_p)));
  co_return down ? std::optional(false) : std::nullopt;
}

} // namespace marble::math::detail
