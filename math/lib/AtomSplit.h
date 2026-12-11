#pragma once

// The atoms of a round of the decider's step 5b (AtomBounds.cpp, AtomSplit.cpp): those the atom table bounds
// (AtomTable.h). Internal to math/lib.

#include <expected>
#include <vector>

#include "Store.h"

namespace marble::math::detail {

// An atom of a round: x = c t + the rest, by the terms of x that hold t.
struct Candidate {
  SymbolId t;
  std::vector<Term> c;    // its coefficient's terms
  std::vector<Term> with; // the terms of x that hold it, left in the rest unless t is bounded
};
// A round's atoms: its candidates, in canonical order, and the terms that hold none.
struct Split {
  std::vector<Candidate> candidates;
  std::vector<Term> r;
};

// Splits each round's x, with the bounded atoms inside each atom memoized for the proof.
class AtomSplitter {
public:
  using Ids = ankerl::unordered_dense::set<std::uint32_t>;
  AtomSplitter(Context *ctx, Meter *meter) : ctx_(*ctx), meter_(*meter) {}

  // x's candidates: its factors the atom table bounds, to the first power, in no argument of a factor of x, not in
  // `aside`, and the first such of a term that holds several (the others are its coefficient's).
  std::expected<Split, Error> split(PolyId x, const Ids &aside);

private:
  std::expected<const Ids *, Error> inside(SymbolId s);
  std::expected<void, Error> merge(Ids &to, const Ids &from);

  Context &ctx_;
  Meter &meter_;
  ankerl::unordered_dense::map<std::uint32_t, Ids> inside_;
};

} // namespace marble::math::detail
