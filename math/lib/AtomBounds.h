#pragma once

// Step 5b of the decider (Decide.cpp): an expression's sign proved through its atoms' ends (AtomTable.h).
// AtomBounds.cpp holds the rounds of a proof, AtomSigns.cpp the signs of coefficients and terms. A proof asks for the
// proofs and the ranges it needs as steps (AtomTable.h: Step), each a frame on the one explicit stack however deep
// they nest. Internal to math/lib.

#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "AtomSplit.h"
#include "AtomTable.h"
#include "marble/math/Sign.h"

namespace marble::math::detail {

// Which inequality a bound serves: the lower bound proves e >= 0, the upper e < 0.
enum class Side : std::uint8_t { lower, upper };
// An atom at least 0, or at most 0, without a proof through atoms (AtomBounds::quick_range).
struct QuickRange {
  bool nonneg = false;
  bool nonpos = false;
};

// The proofs of p >= 0 a decision has made (memoized), and those in progress, which answer false to a question inside
// themselves, and nest no deeper than kMaxDepth.
struct Proofs {
  ankerl::unordered_dense::map<std::uint32_t, bool> done;
  AtomSplitter::Ids open;
  // The coefficients (sums with no shared factor that their terms do not sign) whose proofs through atoms the decision
  // has started (one proved before costs nothing), and how many it allows: its atoms squared, the coefficients one
  // proof reads (at most a round per atom and a candidate per atom). Past the allowance such a coefficient is signed by
  // steps 1 to 5 alone. The allowance keeps the work polynomial in the atoms where proving every coefficient would
  // prove every subset of a sum's terms, while still letting a proof use an atom's end several levels down.
  std::uint64_t sums = 0;
  std::uint64_t allowance = 0;
  ankerl::unordered_dense::map<std::uint32_t, QuickRange> quick; // quick_range's, by symbol, once for the decision
};

class AtomBounds {
public:
  AtomBounds(Context *ctx, const Scope *scope, Meter *meter, Proofs *proofs)
      : ctx_(*ctx), scope_(*scope), meter_(*meter), proofs_(*proofs), splitter_(ctx, meter) {}

  // e's sign through its atoms (step 5b): by its terms first, else e >= 0, then e < 0, each proved through e's atoms'
  // ends; nullopt when none is.
  Step<std::optional<Sign>> sign(PolyId e);

private:
  // e >= 0 (Side::lower) or e < 0 (Side::upper), proved through e's atoms' ends; refused as the decider is.
  // Where an atom offered weak ends, a second proof takes them; the first proof ignores them, so weak ends can only
  // decide more.
  Step<bool> proves(PolyId e, Side side);

  // e's sign from its terms', each a product signed by its factors' quick ranges, which is cheaper than bounding a
  // product's atoms round by round (that expands it each round). A term with a factor 0 is left out whatever its other
  // factors. Every term at least 0 gives nonneg. Every term at most 0 gives neg when a negative constant is among them,
  // else nonneg where each term has a factor proved 0 (with the scope, each factor once), and nothing more is tried:
  // such a sum is 0 only where each term is, and a proof through atoms that might find more is exponential in the
  // atoms of such a product. `decided` is true when e >= 0 is settled this way, proved or deliberately not tried.
  struct ByTerms {
    std::optional<SignKind> kind;
    bool decided = false;
  };
  Step<ByTerms> by_terms(PolyId e);

  // A factor at least 0, or at most 0, by steps 1 to 5, or by table ends whose signs and side conditions steps 1 to 5
  // or their terms' quick ranges prove. It never proves through atoms, so signing a sum's terms costs what reading
  // them does. The terms' ranges read the scope, which steps 1 to 5 do not (mod(n, $i + 1) with $i < 1 is 0, as its
  // end $i is). Computed once per symbol for the decision; inside its own computation a symbol has no sign. A request
  // (ChildRequest, TraversalFrame.h): a range the decision keeps is known at once, without a frame.
  auto quick_range(SymbolId s);
  Step<QuickRange> computed_quick_range(SymbolId s);
  // p >= 0 as a quick range proves an end's sign or side condition: by steps 1 to 5, else by p's terms' quick ranges.
  Step<bool> quick_nonneg(PolyId p);

  Step<bool> attempt(PolyId e, Side side);

  // One round: x = r + the sum of c_t t over the candidates t; every candidate whose exact end applies is replaced by
  // it, the others left in r. If none applies, the first candidate with a sign and a scaled end is multiplied through
  // (a div's inequality). A candidate whose coefficient has no sign, or that has no end on its side, steps aside so the
  // next atom of its terms can stand in, once each, in a round that would bound nothing else (mod(n, 3) div(n, 2) -
  // div(n, 2) + n >= 0 needs div's bound). An atom is bounded only once no other atom holds it, and its end holds only
  // what its arguments do, so a bounded atom never returns and there are at most as many rounds as atoms; an atom that
  // does return (a broken memo) ends the proof.
  Step<std::optional<PolyId>> step(PolyId x, Side side);

  // m x >= m r + c (a - m + 1), or <= m r + c a, for x = c t + r and t = div(a, m): of x's sign, since m >= 1.
  std::expected<std::optional<PolyId>, Error> multiplied_through(SymbolId t, const Scaled &bound, PolyId c,
                                                                 std::vector<Term> r);

  // c's sign: true for c >= 0, false for c <= 0, nullopt when neither is proved. The factors every term of c shares
  // come out first, each signed once for the decision (an integer's even power is at least 0), then the rest, because
  // a product proved whole sets its atoms aside one at a time, a new polynomial for each of the 2^k subsets of k
  // factors. Where a shared factor or the rest has no sign, c is 0 where a shared factor is, and is otherwise signed
  // by steps 1 to 5 alone, since a proof through its atoms would split every sub-product again. A c with no shared
  // factor is proved whole (n^5000 - n is n (n^4999 - 1), its rest proved whole).
  Step<std::optional<bool>> sign_of(PolyId c);
  // An integer factor's even power, at least 0 whatever the factor's sign.
  [[nodiscard]] bool square(const Factor &factor) const;
  // The atom is 0: by its quick range, else proved at least 0 and at most 0, each proof once.
  Step<bool> is_zero(SymbolId s);

  // c = the product of `factors` times `rest`, where every term of c has those factors: nullopt when none is shared, or
  // c is one factor alone.
  struct Shared {
    std::vector<Factor> factors;
    PolyId rest;
  };
  std::expected<std::optional<Shared>, Error> shared_factors(PolyId c);

  // p's sign, proved whole: true for p >= 0, else false for -p >= 0, else nullopt; by steps 1 to 5 alone, or through
  // p's atoms as well.
  enum class Proof : std::uint8_t { steps, through_atoms };
  Step<std::optional<bool>> proved_sign(PolyId p, Proof proof);
  std::expected<bool, Error> steps_nonneg(PolyId p);
  std::expected<PolyId, Error> negated(PolyId p);

  // p >= 0 decided by steps 1 to 5, or through p's own atoms: once for the decision, false inside its own proof.
  Step<bool> nonneg(PolyId p);

  using Ids = AtomSplitter::Ids;

  Context &ctx_;
  const Scope &scope_;
  Meter &meter_;
  Proofs &proofs_;
  Ids bounded_;               // the atoms bounded so far in this proof
  bool weak_ = false;         // the second proof: weak ends taken
  bool weak_offered_ = false; // an atom of the first proof had weak ends
  AtomSplitter splitter_;
};

} // namespace marble::math::detail
