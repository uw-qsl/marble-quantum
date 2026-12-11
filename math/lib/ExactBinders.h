#pragma once

// A binder's value at a point in closed form (ExactEval.h, Denoter::closedBinderStep): what the Denoter reads a sum or
// a product by before it visits its points, and what a size polynomial's isum and iprod are read by once written as
// formulas (ExactAt.cpp, through Denoter::closedScalar). Its work is the body's nodes times a count of pieces fixed by
// the body and the runs of the values it reads, plus at most kPointsPerNode points for each of the body's nodes, which
// it visits itself; past that it declines before visiting any. It never grows with the extent's value.
//
// The body of a binder of one variable k over [0, E) is read in pieces [lo, hi) of the range. On a piece, each node's
// form is proved from its operands' by a rule (ExactBinderForms.cpp): an index node's as h·b^(k + e) + s·k + c, a
// value's as a sum of waves r^k·P(k), P a polynomial in k, the constant among them; the closed forms of their sums and
// products over the piece do the rest (ExactBinderSums.cpp). A rule that proves no form on its piece names the cuts
// that would let it: where a comparison of k with a value free of k turns, where a residue of k wraps, where a digit
// of a value free of k leaves one run of its digits (ExactBinderDigits.cpp: 2^L − 1 is one run, so its bits are one
// piece), the least k past a number's bits that a bare shift reads. The piece is cut there and its parts read again; a
// piece with no form and no cut inside it has its points visited, as Denoter::pointsStep visits them. A form is only
// ever proved, never sampled: a rule answers "none" wherever a fact it needs is not decided exactly.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "ExactEvalRequests.h"
#include "marble/math/ExactEval.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

// The turns of a residue's quotient across a piece past which its cuts are not named: a residue by the range's own
// extent ((k + a) mod E, its ring's wrap) turns once or twice; one that turns more is periodic, which this reading does
// not close (its pieces are visited).
inline constexpr std::int64_t kResidueTurns = 2;
// The points the reading visits itself, for each node of the body, past which it declines at once: the points of the
// pieces no rule reads are then the binder's, visited by each as before, and its own work never follows the extent.
inline constexpr std::uint64_t kPointsPerNode = 4;

// Its readings are steps on the Denoter's one explicit stack (ExactEval.h): a rule asks for an operand's form, and a
// node free of k for its value, with co_await, so no nesting of the body exhausts the native stack.
class BinderForms {
public:
  template <class Value> using Step = Denoter::Step<Value>;

  // The body `body` of a binder over `axes` axes, read at `frame`, which the reading extends by the binder's variable.
  BinderForms(Denoter &denoter, Denoter::Frame &frame, ExprId body, std::size_t axes);

  // Whether e reads the variable of the binder `depth` binders out from it (1: the innermost binder around e).
  bool reads(ExprId e, std::uint32_t depth);
  // The value of e, a node of the body that reads no variable of the binder: the Denoter's, the binder's variable
  // given any value (none of e's nodes reads it). Kept for the reading: it is the same on every piece. A request
  // (ChildRequest): a kept value or a leaf's is known at once.
  auto fixedValue(ExprId e);
  // The sum (or the product) of the body over [0, extent), a binder of one axis: the closed form of each piece whose
  // form is proved, plus the points of the others, visited. nullopt where no piece has a form (the Denoter visits them
  // all, as before) or a point to visit is no number (an open extent).
  Step<std::optional<XId>> overStep(XId extent, bool sum);

  // Whether the product of the body over [0, extent) has a factor that is a multiple of m ≥ 2: 0 then, its residue
  // modulo m. Read where its body is s·k + t on the whole range, s = ±1 (its factors consecutive integers): at least m
  // of them, or a multiple of m between the first and the last. nullopt where that is not read so.
  Step<std::optional<Integer>> productResidueStep(XId extent, const Integer &m);

  // ---- The forms (ExactBinderForms.cpp, ExactBinderSums.cpp).

  // An index node's value at every k of a piece: high·base^(k + shift) + slope·k + rest, the rest free of k, the base
  // an integer at least 2 (2 for a shift's and a bit's rules); the shift kept apart from high, so that 2^(k + 1 − n) is
  // no number of n bits. A form is fixed where high and slope are 0.
  struct IndexForm {
    Rational high;
    Integer shift;
    Integer slope;
    XId rest;
    Integer base{2};
    [[nodiscard]] bool fixed() const { return high.is_zero() && slope.is_zero(); }
  };
  // An index form proved a whole number at every k of the piece. The rules of the integer operations read these
  // only: a shift, a bit operation, a floor division, a residue, a parity and a digit floor an operand that is not
  // whole, which none of those rules does ((k + 1/2) xor 0 is k; (2^k + 1/2) mod 1 is 1/2). Only `whole` and
  // `wholeNumber` make one, so a rule cannot be handed a form nobody proved whole.
  struct WholeForm : IndexForm {
  private:
    friend class BinderForms;
    explicit WholeForm(IndexForm form) : IndexForm(std::move(form)) {}
  };
  // ratio^k · Σ_j coefficients[j]·k^j; a value's form is a sum of waves of distinct ratios, 0 none.
  struct Wave {
    XId ratio;
    std::vector<XId> coefficients;
  };
  using Waves = std::vector<Wave>;
  // [lo, hi), lo < hi.
  struct Piece {
    XId lo;
    XId hi;
  };

private:
  // A node's form on the piece being read, or none (the rule cannot prove one there); the cuts it names are added to
  // cuts_. Each node once a piece (memo), its operands all read so that one reading names every cut. A request: a
  // form this piece has read, or a kept value's, is known at once; any other is its step's, which reads a node free
  // of k by its value, else charges the meter for the node and applies its rule.
  auto indexForm(ExprId e);
  auto waves(ExprId e);
  Step<std::optional<IndexForm>> indexFormStep(ExprId e);
  Step<std::optional<Waves>> wavesStep(ExprId e);
  Step<std::optional<IndexForm>> indexRuleStep(ExprId e);
  Step<std::optional<Waves>> waveRuleStep(ExprId e);
  // [a op b] of index operands (a tuple's componentwise): 0 or 1 on the piece, or none.
  Step<std::optional<Waves>> comparisonStep(FormulaOp op, ExprId a, ExprId b);
  // The predicate op of g = a − b (eq: g = 0, lt: g < 0, …) on the piece, for g's form.
  std::optional<bool> holdsOnPiece(FormulaOp op, const IndexForm &g);
  // The shifts, bits and residues of an index form, each a rule of ExactBinderForms.cpp.
  std::optional<IndexForm> shiftedLeft(const WholeForm &x, const WholeForm &count);
  std::optional<IndexForm> shiftedRight(const WholeForm &x, const WholeForm &count);
  // A shift by a count fixed on the piece, `count` a whole number m ≥ 0: x·2^m, and x >> m.
  std::optional<IndexForm> shiftedLeftBy(const WholeForm &x, const WholeForm &count);
  std::optional<IndexForm> shiftedRightBy(const WholeForm &x, const WholeForm &count);
  std::optional<IndexForm> bitwise(FormulaOp op, const WholeForm &x, const WholeForm &y);
  std::optional<IndexForm> quotient(const WholeForm &x, const WholeForm &m, bool residue);
  std::optional<IndexForm> parityOf(const WholeForm &x);
  // g where it is proved whole on the piece: its rest a whole number (its number, or by its form: integerByForm), and
  // its high part h·b^(k + e) whole from the piece's first point on (where that is not proved, the cut from which it
  // is, is named). None otherwise: the node then has no form by an integer operation's rule.
  std::optional<WholeForm> whole(const IndexForm &g);
  // An integer's form.
  WholeForm wholeNumber(const Integer &v);
  // Whether a written operand of a tuple is one coordinate: not a tuple itself, and not a variable of several axes.
  bool oneCoordinate(ExprId side);
  std::optional<IndexForm> power(const IndexForm &base, const IndexForm &exponent);
  // c div b^(k + a) and c mod b^(k + a) for a natural c and b ≥ 2 free of k: 0 and c where b^(lo + a) > c.
  Step<std::optional<IndexForm>> byGrowingPowerStep(ExprId e, bool residue);
  [[nodiscard]] IndexForm fixedForm(XId v) const;
  // A value whose index count reads k (x << s, b ^ s): its wave, where the count is s·k + a on the piece with s ≠ 0.
  Step<std::optional<Waves>> geometricStep(ExprId e);

  // ExactBinderDigits.cpp: the digits of a natural free of k, by its runs.
  // A natural's digits in base b as runs of one digit, the lowest first: d ≠ 0 at every position of [low, high), 0
  // between runs. Read from its form, never digit by digit: a number's digits; an open value Σ c·b^e (numbers, powers
  // of b, of one of b's powers or of a power b is of, their number multiples) by carries and borrows across its terms,
  // so that 2^n − 1 in base 2 is [0, n) of 1s and d^L − 1 in base d is [0, L) of d − 1s. nullopt for a negative value
  // or another form.
  struct DigitRun {
    Integer low;
    Integer high;
    Integer digit;
  };
  // (The answer is the kept one, digits_: a reader holds it by reference, and none is copied for a piece.)
  const std::optional<std::vector<DigitRun>> &digitRuns(XId c, const Integer &base);
  // The digit of c's runs at the positions first..last (the ends of a k-linear position on the piece, in either
  // order): one digit where they lie in one run or between two; else none, the cut at each run's end inside them named
  // through `cutAt` (the k at which the position reaches that end).
  std::optional<Integer> digitOver(const std::vector<DigitRun> &runs, XId first, XId last,
                                   FunctionRef<XId(const Integer &)> cutAt);
  // A digit of c free of k at a position reading k, base b: (c >> s) & 1 and (c div 2^s) & 1 for b = 2, (c div b^s)
  // mod b and (c >> s) mod 2; nullopt for another node. Its position s·k + a with s = ±1 and at least 0 on the piece.
  Step<std::optional<IndexForm>> digitStep(ExprId x, const Integer &base);
  // c xor P·2^(k + w) and c & P·2^(k + w) for c free of k and a pattern of bits P (1 << k, 3 << k): by c's bits at
  // P's positions, each constant where it lies in one run of c (c + Σ ±2^(k + w + j), Σ c_j·2^(k + w + j)).
  std::optional<IndexForm> withPattern(FormulaOp op, const WholeForm &fixed, const WholeForm &pattern);

  // ExactBinderSums.cpp: waves' arithmetic, and their sums and products over a piece.
  Waves fixedWaves(XId v);
  Waves indexWaves(const IndexForm &f);
  std::optional<XId> fixedOf(const Waves &w);
  bool isZero(const Waves &w);
  Waves added(const Waves &a, const Waves &b);
  Waves scaled(const Waves &a, XId c);
  // a·b: none past the degree a closed sum takes. Coefficients that are numbers are multiplied as polynomials
  // (RationalPolynomial.h), others one product a pair.
  std::expected<std::optional<Waves>, Error> multiplied(const Waves &a, const Waves &b);
  // base^m for a natural m, by squares. None past the degree a closed sum takes, and none where the piece's points,
  // each a power, are the shorter sum (pointsAreShorter).
  std::expected<std::optional<Waves>, Error> raised(const Waves &base, const Rational &m);
  // Whether the piece being read is summed in fewer operations at its points, each base^exponent, than by that
  // power's closed form: where it has no more points than the power has terms, and, the base one polynomial of
  // numbers, where the points' powers cost less than the polynomial's sum by the meter's prices (Cost.h). A piece
  // with an open end has no points to visit.
  bool pointsAreShorter(const Waves &base, std::uint64_t exponent);
  std::expected<std::optional<XId>, Error> sumOver(const Waves &w, const Piece &piece);
  // Σ_{lo ≤ k < hi} Σ_j p[j]·k^j where the coefficients and the piece's ends are numbers: the number, as visiting
  // the points would give it, where it is within what a number may take (Budget::number_bits); none otherwise.
  std::expected<std::optional<XId>, Error> sumOfNumbers(const std::vector<XId> &p, const Piece &piece);
  std::expected<std::optional<XId>, Error> productOver(const Waves &w, const Piece &piece);
  // Σ_{x < at} x^j for j < sums.size(), the rows of Faulhaber's polynomials (OpenPoly.h's power_sum) at `at`.
  std::expected<std::vector<XId>, Error> powerSums(std::size_t degree, XId at);

  // The body's distinct nodes (kPointsPerNode's measure).
  std::uint64_t bodyNodes();
  // The piece's ends and the values the rules compare.
  XId number(const Rational &r);
  XId at(const IndexForm &f, XId k); // f's value at k
  // a ≤ b, a < b, decided: by their numbers, else by ExactExprs; nullopt where not decided.
  std::optional<bool> atMost(XId a, XId b);
  std::optional<bool> below(XId a, XId b);
  // The bit length of a natural c free of k (a number's bits, an open value's highest run); nullopt for a negative c or
  // one not read so.
  std::optional<Integer> bitLength(XId c);
  // A cut of the piece being read: between two of its points, so at an integer. A number that is none (a rule's
  // crossing of a form whose rest is a fraction: (k + 1/2) div 1 turns at k = q − 1/2) is cut at the first point past
  // it; an open value is a cut only where it is an integer by its form (integerByForm), and is no cut otherwise: the
  // piece then has no form and is its points'.
  void cut(XId k);
  // Whether c is an integer by its form: integers, their sums and products, and powers of them to exponents that
  // are natural numbers by their form.
  bool integerByForm(XId c);
  // The cuts at which g = s·k + t changes sign: around −t/s.
  void cutAtRoot(const IndexForm &g);
  // The cuts at which floor((s·k + t)/m) changes, where it changes at most kResidueTurns times on the piece.
  void cutAtTurns(const IndexForm &x, XId m, const Integer &low, const Integer &high);

  // The binder's pieces, each with its closed sum (or product) or none, to be visited.
  struct Planned {
    Piece piece;
    std::optional<XId> value;
  };
  Step<std::vector<Planned>> planStep(XId extent, bool sum);
  // The piece's closed sum (or product): its body's form on it, summed; none where no form is proved or none closes.
  // A piece of one point is its body's value there (pointValueStep).
  Step<std::optional<XId>> readPieceStep(const Piece &piece, bool sum);
  // The body's value at k by the same rules, k read as that number (or open value): its shifts and bits kept open
  // where the Denoter would write their digits (1 << (n − 1) at n = 2^40); none where a rule does not read a node.
  Step<std::optional<XId>> pointValueStep(XId k);
  // The value of base-2 runs of ones, Σ 2^high − 2^low.
  XId ofRuns(const std::vector<DigitRun> &runs);

  Denoter &denoter_;
  Denoter::Frame &frame_;
  ExprId body_;
  std::size_t axes_;
  std::uint64_t bodyNodes_ = 0;                                 // bodyNodes', once counted
  Piece piece_{};                                               // the piece being read
  std::optional<XId> point_;                                    // k's value, where the piece is read at one point
  std::vector<XId> cuts_;                                       // the cuts its rules named
  std::map<std::uint32_t, std::optional<IndexForm>> indexMemo_; // this piece's
  std::map<std::uint32_t, std::optional<Waves>> waveMemo_;      // this piece's
  std::map<std::uint32_t, XId> fixed_;                          // fixedValue's, every piece's
  std::map<std::pair<std::uint32_t, Integer>, std::optional<std::vector<DigitRun>>> digits_; // digitRuns', by base
  std::map<std::pair<std::uint32_t, std::uint32_t>, bool> reads_;
};

inline auto BinderForms::fixedValue(ExprId e) {
  std::optional<std::expected<XId, Error>> known;
  if (const auto found = fixed_.find(e.value()); found != fixed_.end()) {
    known = found->second;
  } else {
    frame_.bound.push_back(IndexValue(axes_, Integer(0))); // the binder's variable, a component for each axis
    known = denoter_.leafScalar(e, frame_);
    frame_.bound.pop_back();
    if (known.has_value() && known->has_value()) {
      fixed_.emplace(e.value(), **known);
    }
  }
  return ChildRequest{.known = std::move(known),
                      .make =
                          [this, e] {
                            frame_.bound.push_back(IndexValue(axes_, Integer(0)));
                            return denoter_.scalarStep(e, frame_);
                          },
                      .take =
                          [this, e](std::expected<XId, Error> value) {
                            frame_.bound.pop_back();
                            if (value.has_value()) {
                              fixed_.emplace(e.value(), *value);
                            }
                            return value;
                          }};
}

inline auto BinderForms::indexForm(ExprId e) {
  std::optional<std::expected<std::optional<IndexForm>, Error>> known;
  if (!reads(e, 1)) {
    if (const auto found = fixed_.find(e.value()); found != fixed_.end()) {
      known.emplace(std::optional<IndexForm>(fixedForm(found->second)));
    }
  } else if (const auto found = indexMemo_.find(e.value()); found != indexMemo_.end()) {
    known.emplace(found->second);
  }
  return ChildRequest{
      .known = std::move(known), .make = [this, e] { return indexFormStep(e); }, .take = std::identity{}};
}

inline auto BinderForms::waves(ExprId e) {
  std::optional<std::expected<std::optional<Waves>, Error>> known;
  if (!reads(e, 1)) {
    if (const auto found = fixed_.find(e.value()); found != fixed_.end()) {
      known.emplace(std::optional<Waves>(fixedWaves(found->second)));
    }
  } else if (const auto found = waveMemo_.find(e.value()); found != waveMemo_.end()) {
    known.emplace(found->second);
  }
  return ChildRequest{.known = std::move(known), .make = [this, e] { return wavesStep(e); }, .take = std::identity{}};
}

} // namespace marble::math
