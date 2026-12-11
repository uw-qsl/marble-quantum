#pragma once

// Types for ExactExprs::small_sign (ExactSmall.cpp), which decides the sign of a closed real value that reads powers
// r^k of one positive rational r ≠ 1, kept open (pow_open) because they have more bits than the enclosures read. The
// value is expanded in t = min(r, 1/r) < 1 as a finite sum Σ c·t^e plus a bounded rest, and its sign is the leading
// cluster's. Series arithmetic is in ExactSmallSeries.cpp, the operations' expansions in ExactSmallExpand.cpp, and
// the proof that a fully cancelled series is 0 or has its lead deeper in ExactSmallZero.cpp. Internal to math/lib.

#include <cassert>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <vector>

#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::small {

// Σ c·t^e with |value − Σ| ≤ rho·t^top: exact when rho is 0 (top unused), and otherwise every e lies below top.
struct Series {
  std::map<Integer, XId> terms;
  Rational rho;
  Integer top;
};

// An upper bound sum·t^low on |s|, valid because t < 1: sum adds the coefficients' bounds and rho, and low is the
// least exponent, counting top when there is a rest.
struct Size {
  Rational sum;
  Integer low;
};

// The leading cluster w·t^e0 (w ≠ 0 of sign `sign`, |w| ≥ lo) and the rest of the series, proved at most a given share
// of the cluster, so that the cluster dominates.
struct Lead {
  XId w;
  Integer e0;
  int sign = 0;
  Rational lo;
  Series rest;
};

// Why a series has no lead. open: a coefficient or a gap cannot be decided, and more powers do not help. shallow: a
// nonzero cluster is still outweighed by the rest, which more powers shrink. cancelled: every cluster was decided 0
// and a rest is left: the value is 0 or its lead lies past the rest (Zeros tells which). With no rest the answer is
// zero, not a stop (LeadAnswer).
enum class Stop : std::uint8_t { open, shallow, cancelled };

// What a value whose series cancelled to its rest is: 0 (proved), not 0 with its lead past the rest (more powers will
// find it), or unknown.
enum class Cancelled : std::uint8_t { zero, deeper, open };

// What lead() found: the one answer every reader of a lead switches on, so that none takes the first term of a series
// whose value is 0 or forgets that case. found: the leading cluster. zero: every cluster was decided 0 and the series
// has no rest, so its value is 0; put merges equal powers only, so the terms of a 0 can stay apart (H² for
// H = √(2^(2N + 1)) − √2·2^N is (1/2)·t^(−2N − 2) − 2·t^(−2N − 1) + 2·t^(−2N)), and a series with no terms is this
// too. none: no lead, and why.
class LeadAnswer {
public:
  enum class Is : std::uint8_t { found, zero, none };
  static LeadAnswer of(Lead lead) { return LeadAnswer(Is::found, std::move(lead), Stop::open); }
  static LeadAnswer zero() { return LeadAnswer(Is::zero, Lead{}, Stop::open); }
  static LeadAnswer none(Stop why) { return LeadAnswer(Is::none, Lead{}, why); }

  [[nodiscard]] Is is() const { return is_; }
  // The lead, where one was found.
  [[nodiscard]] const Lead &found() const {
    assert(is_ == Is::found && "a lead is read only where one was found");
    return lead_;
  }
  // Why there is none, where there is none.
  [[nodiscard]] Stop why() const { return why_; }

private:
  LeadAnswer(Is is, Lead lead, Stop why) : is_(is), lead_(std::move(lead)), why_(why) {}
  Is is_;
  Lead lead_;
  Stop why_;
};

// Proves a·t^gap < 2^(−s) from t^m ≤ 1/2 (m = halving) and the bit lengths of a; false for a negative gap.
[[nodiscard]] bool below(const Rational &a, const Integer &gap, const Integer &s, std::uint64_t halving);

// Decides whether a value whose series cancelled to its rest is 0 (ExactSmallZero.cpp). What it computes (a value's
// separation bound, its angles' decisions) does not depend on the order, so one instance serves every order tried.
class Zeros {
public:
  Zeros(ExactExprs &x, const Rational &t, std::uint64_t halving);
  // Classifies c, whose series has no terms left, only the rest rho·t^top.
  Cancelled cancelled(XId c, const Rational &rho, const Integer &top);

private:
  // The size data behind c's separation bound, for c = A/B with A, B algebraic integers and B = p^ps·q^qs·B′, t = p/q:
  // upper and lower are ⌈log₂⌉ of bounds on every conjugate of A and of B′. The powers of p and q are kept apart so a
  // sum's denominator takes their larger powers rather than their product: a degree-d polynomial in ε = t^k then has
  // q^(d·k), not q^(d(d + 1)k/2). None for a value not algebraic by its form (the algebraic forms: rationals, open
  // powers, sums, products, quotients, square roots, |·| and integer powers).
  struct Measure {
    Integer upper;
    Integer lower;
    Integer ps;
    Integer qs;
  };
  [[nodiscard]] Integer denominator(const Measure &m) const { return m.ps * lp_ + m.qs * lq_ + m.lower; }
  // A sum's measure, A₁B₂′·p^(P − ps₁)·q^(Q − qs₁) ± A₂B₁′·p^(P − ps₂)·q^(Q − qs₂) over p^P·q^Q·B₁′B₂′ with P and
  // Q the larger powers; a product's, A₁A₂ over B₁B₂.
  [[nodiscard]] Measure sum(const Measure &a, const Measure &b) const;
  [[nodiscard]] static Measure product(const Measure &a, const Measure &b);
  // c written as A + Σ c_j·θ_j: A algebraic by its form, each θ_j an angle (arctan or arccos of an algebraic value, or
  // π) with a rational coefficient c_j.
  struct Angles {
    std::vector<XId> algebraic;
    std::map<std::uint32_t, Rational> angles;
  };
  const std::optional<Measure> &measure(XId c);
  // An s with |c| > 2^(−s) whenever c ≠ 0; none where c is not algebraic by its form.
  std::optional<Integer> separation(XId c);
  bool linear(XId e, const Rational &scale, Angles &out);
  // Whether c is 0 (yes), not 0 (no) or unknown, from its algebraic part and the product of its angles' points.
  // `winding` gets d, the coefficients' common denominator: the angles' sum is a multiple of 2π/d exactly where that
  // product is a positive real.
  Truth angles(XId c, Integer &winding);

  ExactExprs &x_;
  Rational t_;
  Integer lp_; // ⌈log₂ p⌉ and ⌈log₂ q⌉
  Integer lq_;
  std::uint64_t halving_;
  std::map<std::uint32_t, std::optional<Measure>> measures_;
  std::map<std::uint32_t, std::optional<Integer>> separations_;
  std::map<std::uint32_t, std::pair<Truth, Integer>> angles_;
};

// State shared by the expansions at every order: t, its halving, which nodes read an open power, and the zero proofs.
struct Shared {
  ExactExprs &x;
  Rational t;
  std::uint64_t halving; // the least m with t^m ≤ 1/2, so that t^g ≤ 2^(−⌊g/m⌋)
  std::map<std::uint32_t, bool> open;
  Zeros zeros;
};

// The expansion at one order: each quotient, square root and arctan is expanded to `order` powers of the rest relative
// to its leading cluster. The driver raises the order while `deeper` says more powers can help.
class Small {
  friend struct SmallSeriesTest; // math/tests/ExactSmallSeriesTest.cpp: the series' own invariants

public:
  Small(Shared &shared, std::uint64_t order) : s_(shared), x_(shared.x), order_(order) {}

  // c's series, memoized; none where c uses an operation without an expansion or a lead it needs is missing. Sets
  // `deeper` where more powers would make progress: a cluster the rest outweighs, or a cancellation not yet proved 0.
  std::optional<Series> expand(XId c);
  // The leading cluster with the rest proved at most `share` of it (share 1 gives the sign), after dropping every
  // cluster decided 0.
  LeadAnswer lead(Series a, const Rational &share);
  [[nodiscard]] bool deeper() const { return deeper_; }

private:
  // expand's walk, on one explicit stack (TraversalFrame.h) since values nest as deeply as the API builds them: a
  // memoized series or a leaf's (a node that reads no open power) is known at once (series_of); another is built by
  // build_step from its operands' and finished (finished: a cancellation proved 0 or deeper, memoized).
  auto series_of(XId c);
  Traversal<std::optional<Series>> build_step(XId c);
  std::optional<Series> finished(XId c, std::optional<Series> out);
  [[nodiscard]] std::optional<Rational> upper(XId c);
  [[nodiscard]] std::optional<XId> tpow(const Integer &d);
  // Proves a·t^gap < b (a ≥ 0, b > 0, gap ≥ 0).
  [[nodiscard]] bool smaller(const Rational &a, const Integer &gap, const Rational &b);
  [[nodiscard]] std::optional<Size> size(const Series &s);
  bool put(Series &s, const Integer &e, XId c);
  // put, its rational coefficient's powers of q (t = 1/q) moved into the power: the long division's terms, which must
  // meet at one power where they are one value
  bool put_normal(Series &s, const Integer &e, XId c);
  bool settle(Series &s);
  std::optional<Series> add(const Series &a, const Series &b);
  std::optional<Series> mul(const Series &a, const Series &b);
  // s·c·t^shift; |c| ≤ bound scales the rest
  std::optional<Series> scaled(const Series &s, XId c, const Rational &bound, const Integer &shift);
  // Σ_{n ≤ order} k_n·β^n for |β| ≤ 1/2, and the rest past `order` at most tail·|β|^(order + 1)
  std::optional<Series> power_series(const Series &beta, const std::vector<Rational> &k, const Rational &tail);
  // β = rest / (w·t^e0), so the value is w·t^e0·(1 + β); the caller rescales by the lead
  std::optional<Series> relative(const Lead &l);
  std::optional<Series> inverse(const Series &a);
  // a / b, both exact, where b divides a in at most as many terms as a and b hold: their exact quotient, by long
  // division from the leading terms (in t < 1 the least power leads); none where a remainder, a rest, a lead that does
  // not cancel by its form or more terms stay ((2^N − 1) / (2^K − 1) has N / K: the inverse's truncated series reads it
  // instead).
  std::optional<Series> divided(const Series &a, const Series &b);
  std::optional<Series> root(const Series &a);
  std::optional<Series> arctan(const Series &a);
  std::optional<Series> arctanSmall(const Series &a);
  static Series constant(XId c) { return Series{.terms = {{Integer(0), c}}, .rho = Rational(0), .top = Integer(0)}; }
  static Series zero_series() { return Series{.terms = {}, .rho = Rational(0), .top = Integer(0)}; }

  Shared &s_;
  ExactExprs &x_;
  std::uint64_t order_;
  bool deeper_ = false;
  std::map<std::uint32_t, std::optional<Series>> memo_;
};

} // namespace marble::math::small
