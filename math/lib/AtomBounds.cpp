// Step 5b of the decider: e is affine in an atom t whose ends the atom table knows (AtomTable.h: div, mod, parity, a
// lookup, pow, the shifts, and, xor, and a variable below its extent), and t's side conditions hold. Writing
// e = c t + r with c's sign decided, e >= r + c b for t's end b on the side that makes c t least, and e <= r + c b' for
// the other end. A div whose ends are not exact polynomials is bounded by its defining inequalities multiplied through
// by m: m r + c (a - m + 1) or m r + c a, whichever has the bound's sign. Proving e >= 0 takes low ends and proving
// e < 0 high ends, until no atom's end applies; steps 1 to 5 then decide the bound. Each round bounds, in one pass over
// e, every atom e is affine in whose end applies and leaves the others in r, so there are as many rounds as the atoms
// nest deep, not as many as there are atoms.
// A coefficient's sign, or an atom's side condition, may need atoms of its own (mod(n, 2) mod(n, 3) >= 0 needs
// mod(n, 3) >= 0; and(div(j, pow(2, p)), 1) >= 0 needs pow(2, p) >= 0). Such a polynomial is proved the same way, once
// per decision (Proofs), never inside its own proof, and through at most kMaxDepth nested proofs.

#include "AtomBounds.h"

#include <algorithm>
#include <array>
#include <format>

namespace marble::math::detail {
namespace {

// The candidate multiplied through when no exact end applies: its index, its scaled end and its coefficient.
struct Through {
  std::size_t i = 0;
  Scaled bound;
  PolyId c;
};

} // namespace

Step<std::optional<Sign>> AtomBounds::sign(PolyId e) {
  MARBLE_CO_TRY(terms, (co_await visit(&AtomBounds::by_terms, this, e)));
  if (terms.kind.has_value()) {
    co_return Sign{.kind = *terms.kind};
  }
  if (!terms.decided) {
    MARBLE_CO_TRY(at_least_zero, (co_await visit(&AtomBounds::proves, this, e, Side::lower)));
    if (at_least_zero) {
      co_return Sign{.kind = SignKind::nonneg};
    }
  }
  MARBLE_CO_TRY(below_zero, (co_await visit(&AtomBounds::proves, this, e, Side::upper)));
  if (below_zero) {
    co_return Sign{.kind = SignKind::neg};
  }
  co_return std::nullopt;
}

Step<bool> AtomBounds::proves(PolyId e, Side side) {
  weak_ = false;
  weak_offered_ = false;
  MARBLE_CO_TRY(strict, (co_await visit(&AtomBounds::attempt, this, e, side)));
  if (strict || !weak_offered_) {
    co_return strict;
  }
  weak_ = true;
  co_return co_await visit(&AtomBounds::attempt, this, e, side);
}

Step<bool> AtomBounds::attempt(PolyId e, Side side) {
  bounded_.clear();
  PolyId x = e;
  while (true) {
    MARBLE_CO_RETURN_IF_ERROR(meter_.spend(1, "an atom's bound"));
    MARBLE_CO_TRY(next, (co_await visit(&AtomBounds::step, this, x, side)));
    if (!next.has_value()) {
      break;
    }
    x = *next;
  }
  if (x == e) {
    co_return false;
  }
  MARBLE_CO_TRY(answer, nonneg_polynomial(ctx_, x, meter_));
  co_return side == Side::lower ? answer == Tri::true_ : answer == Tri::false_;
}

Step<std::optional<PolyId>> AtomBounds::step(PolyId x, Side side) {
  Ids aside; // the atoms whose coefficient has no sign, or that have no end, this round
  const auto prove = [this](PolyId p) { return nonneg(p); }; // the table's side conditions, proved as coefficients
  const Asking asking{.ctx = ctx_, .scope = scope_, .prove = prove, .meter = meter_};
  while (true) {
    Split round;
    MARBLE_CO_ASSIGN_OR_RETURN(round, splitter_.split(x, aside));
    std::vector<Candidate> &candidates = round.candidates;
    std::vector<Term> &r = round.r;
    if (candidates.empty() ||
        std::ranges::any_of(candidates, [&](const Candidate &k) { return bounded_.contains(k.t.value()); })) {
      co_return std::nullopt;
    }
    std::vector<PolyId> parts; // c_t b_t for each candidate bounded exactly
    std::vector<SymbolId> done;
    std::optional<Through> through;
    bool stepped_aside = false; // split never offers an atom set aside
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      Candidate &k = candidates[i];
      MARBLE_CO_TRY(c, sum_terms(ctx_, std::move(k.c), Sort::scalar, &meter_));
      MARBLE_CO_TRY(rising, (co_await visit(&AtomBounds::sign_of, this, c)));
      std::optional<PolyId> b;
      std::optional<Scaled> scaled;
      if (rising.has_value()) { // split offers only atoms the table bounds
        const End end = (side == Side::lower) == *rising ? End::low : End::high;
        MARBLE_CO_TRY(found, (co_await visit(&ends, asking, k.t, end, weak_)));
        weak_offered_ = weak_offered_ || found.offers_weak;
        b = found.weak.has_value() ? found.weak : found.exact; // the second proof takes a weak end first
        scaled = b.has_value() || through.has_value() ? std::nullopt : found.scaled;
      }
      if (b.has_value()) {
        MARBLE_CO_TRY(cb, mul_within(ctx_, c, *b, meter_));
        parts.push_back(cb);
        done.push_back(k.t);
        continue;
      }
      if (scaled.has_value()) { // no exact end: a div multiplied through, if nothing else is bounded
        through = Through{.i = i, .bound = *scaled, .c = c};
        continue; // its terms join r if it is not multiplied through
      }
      r.insert(r.end(), k.with.begin(), k.with.end());
      if (!rising.has_value() || !through.has_value()) {
        aside.insert(k.t.value()); // no sign or no end: the next atom of its terms may stand in
        stepped_aside = true;
      }
    }
    if (!parts.empty()) {
      if (through.has_value()) {
        r.insert(r.end(), candidates[through->i].with.begin(), candidates[through->i].with.end());
      }
      MARBLE_CO_TRY(rest, sum_terms(ctx_, std::move(r), Sort::scalar, &meter_));
      for (const SymbolId t : done) {
        bounded_.insert(t.value());
      }
      parts.push_back(rest);
      co_return sum_within(ctx_, parts, &meter_);
    }
    if (through.has_value()) {
      co_return multiplied_through(candidates[through->i].t, through->bound, through->c, std::move(r));
    }
    if (!stepped_aside) {
      co_return std::nullopt;
    }
    MARBLE_CO_RETURN_IF_ERROR(meter_.spend(1, "an atom's bound"));
  }
}

std::expected<std::optional<PolyId>, Error> AtomBounds::multiplied_through(SymbolId t, const Scaled &bound, PolyId c,
                                                                           std::vector<Term> r) {
  MARBLE_TRY(rest, sum_terms(ctx_, std::move(r), Sort::scalar, &meter_));
  MARBLE_TRY(mr, mul_within(ctx_, bound.m, rest, meter_));
  MARBLE_TRY(cb, mul_within(ctx_, c, bound.end, meter_));
  bounded_.insert(t.value());
  const std::array both = {mr, cb};
  return sum_within(ctx_, both, &meter_);
}

Step<bool> AtomBounds::nonneg(PolyId p) {
  if (const auto found = proofs_.done.find(p.value()); found != proofs_.done.end()) {
    co_return found->second;
  }
  MARBLE_CO_TRY(answer, nonneg_polynomial(ctx_, p, meter_));
  if (answer == Tri::true_) {
    proofs_.done.emplace(p.value(), true);
    co_return true;
  }
  if (!proofs_.open.insert(p.value()).second) {
    co_return false;
  }
  if (proofs_.open.size() > kMaxDepth) {
    co_return meter_.over("math.depth", "depth", proofs_.open.size(), kMaxDepth,
                          std::format("a proof through atoms nests deeper than {} levels", kMaxDepth));
  }
  AtomBounds inner(&ctx_, &scope_, &meter_, &proofs_); // a proof of its own, with the decision's memos
  MARBLE_CO_TRY(proved, (co_await visit(&AtomBounds::proves, &inner, p, Side::lower)));
  proofs_.open.erase(p.value());
  proofs_.done.emplace(p.value(), proved);
  co_return proved;
}

std::expected<std::optional<Sign>, Error> bounded_atoms(Context &ctx, PolyId e, const Scope &scope, Meter &meter) {
  Proofs proofs;
  ankerl::unordered_dense::set<std::uint32_t> symbols; // e's atoms
  for (const Term &term : ctx.terms(e)) {
    for (const Factor &factor : ctx.factors(term.monomial)) {
      symbols.insert(factor.symbol.value());
    }
  }
  proofs.allowance = symbols.size() * symbols.size(); // atoms in memory: far below 2^32
  AtomBounds bounds(&ctx, &scope, &meter, &proofs);
  return Step<std::optional<Sign>>::run(visit(&AtomBounds::sign, &bounds, e));
}

} // namespace marble::math::detail
