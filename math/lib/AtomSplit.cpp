// A round of the decider's step 5b (AtomBounds.cpp): the atoms of x it can bound, each with its coefficient.

#include "marble/math/TraversalFrame.h"

#include "AtomSplit.h"

#include <algorithm>

#include "AtomTable.h"
#include "marble/math/Sorting.h"

namespace marble::math::detail {

// Charged for the factors it reads and the atoms it merges; each atom's inner atoms are merged once.
std::expected<Split, Error> AtomSplitter::split(PolyId x, const Ids &aside) {
  Ids bounded;
  Ids excluded(aside.begin(), aside.end());
  Ids merged; // the atoms whose inner bounded atoms are excluded
  std::uint64_t read = 0;
  for (const Term &term : ctx_.terms(x)) {
    for (const Factor &factor : ctx_.factors(term.monomial)) {
      ++read;
      if (detail::bounded(ctx_, factor.symbol)) {
        bounded.insert(factor.symbol.value());
        if (factor.exponent > 1) {
          excluded.insert(factor.symbol.value());
        }
      }
      if (merged.insert(factor.symbol.value()).second) {
        MARBLE_TRY(inner, inside(factor.symbol));
        MARBLE_RETURN_IF_ERROR(merge(excluded, *inner));
      }
    }
  }
  MARBLE_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(read) * kTermPairOps, "an atom's bound"));
  const auto owner = [&](std::span<const Factor> factors) {
    return std::ranges::find_if(factors, [&](const Factor &f) {
      return bounded.contains(f.symbol.value()) && !excluded.contains(f.symbol.value());
    });
  };
  for (const Term &term : ctx_.terms(x)) { // a term's factors are in canonical order: its first bounded atom owns it
    const std::span<const Factor> factors = ctx_.factors(term.monomial);
    const auto first = owner(factors);
    for (auto f = first == factors.end() ? first : std::next(first); f != factors.end(); ++f) {
      if (bounded.contains(f->symbol.value())) {
        excluded.insert(f->symbol.value());
      }
    }
  }
  ankerl::unordered_dense::map<std::uint32_t, std::size_t> slot; // a candidate's id, its index
  Split out;
  for (const Term &term : ctx_.terms(x)) {
    const std::span<const Factor> factors = ctx_.factors(term.monomial);
    const auto at = owner(factors);
    if (at == factors.end()) {
      out.r.push_back(term);
      continue;
    }
    const auto [found, added] = slot.try_emplace(at->symbol.value(), out.candidates.size());
    if (added) {
      out.candidates.push_back(Candidate{.t = at->symbol});
    }
    Candidate &k = out.candidates[found->second];
    std::vector<Factor> rest(factors.begin(), at); // without the atom: still canonical
    rest.insert(rest.end(), std::next(at), factors.end());
    k.c.push_back(Term{.coefficient = term.coefficient, .monomial = intern_monomial(ctx_, std::move(rest))});
    k.with.push_back(term);
  }
  marble::sort(out.candidates, [&](const Candidate &a, const Candidate &b) { return ctx_.compare(a.t, b.t) < 0; });
  return out;
}

// The bounded atoms in s's arguments, at any depth, memoized for the proof since they never change: walking every
// argument tree each round would be quadratic in the atoms' nesting. Each atom's set is merged once, however many
// terms hold it, not once per term. The pointer is valid until the next call.
std::expected<const AtomSplitter::Ids *, Error> AtomSplitter::inside(SymbolId s) {
  using Walk = TraversalFrame<SymbolId, std::expected<const Ids *, Error>>;
  return Walk::run(s, [this](SymbolId value) -> Walk {
    if (const auto found = inside_.find(value.value()); found != inside_.end()) {
      co_return &found->second;
    }
    Ids out;
    Ids merged;
    std::uint64_t read = 0;
    for (const PolyId arg : ctx_.data(value).args) {
      for (const Term &term : ctx_.terms(arg)) {
        for (const Factor &factor : ctx_.factors(term.monomial)) {
          ++read;
          if (!merged.insert(factor.symbol.value()).second) {
            continue;
          }
          if (bounded(ctx_, factor.symbol)) {
            out.insert(factor.symbol.value());
          }
          MARBLE_CO_TRY(deeper, (co_await factor.symbol));
          MARBLE_CO_RETURN_IF_ERROR(merge(out, *deeper));
        }
      }
    }
    MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(read) * (2 * kIdInsertOps), "an atom's bound"));
    co_return &inside_.emplace(value.value(), std::move(out)).first->second;
  });
}

// Adds the ids of `from` to `to`, charging before it inserts.
std::expected<void, Error> AtomSplitter::merge(Ids &to, const Ids &from) {
  MARBLE_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(from.size()) * kIdInsertOps, "an atom's bound"));
  to.insert(from.begin(), from.end());
  return {};
}

} // namespace marble::math::detail
