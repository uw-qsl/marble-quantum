#pragma once

// What the σ₁ certificate knows of a class: lower bounds on its
// matrix's σ₁, each an expression in the parameters with the rule that gave it and the sizes it holds from, the
// upper bounds its results' α give, and the structure the rules read.
// Every member of a class's frontier denotes the class's matrix, so a fact any of them proves holds for the class: the
// facts of a class are its members' joined.

#include "Saturate/ClassSymbol.h"
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Certify/Thresholds.h"
#include "marble/compiler/Report.h"
#include "marble/math/Dyadic.h"
#include "marble/math/ExactExpr.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"

namespace marble::normalize {
struct Family;
}

namespace marble::construct {
struct Leaf;
struct MatchContext;
} // namespace marble::construct

namespace marble::certify {

class Failures;
mlir::LogicalResult certifyMatchedPiece(construct::MatchContext &context, const std::vector<normalize::Family> &env,
                                        construct::Leaf &leaf);

// How a bound was found, as the report writes it: a text ("σ₁ of compression⟨…⟩"), or a text around how its parts'
// bounds were found, joined ("a scale of " and the part's; "⊗ of (", the parts' joined by " · ", and ")"). A part's
// derivation is shared, never copied, so that a nest of k levels holds k pieces where texts would hold k texts of up to
// k pieces each (a chain of 100,000 scales held gigabytes); it is written out, in one pass, only where a bound is
// reported.
class Derivation {
public:
  Derivation() = default;
  // A text is a derivation of no parts, so it converts implicitly: written where a text was.
  Derivation(std::string text);
  Derivation(const char *text);
  // `before`, the parts' derivations joined by `between`, then `after`.
  static Derivation around(std::string before, std::vector<Derivation> parts, std::string between = {},
                           std::string after = {});

  // The whole text, written out on an explicit stack (a nest is as deep as the program).
  [[nodiscard]] std::string text() const;
  friend bool operator==(const Derivation &a, const Derivation &b) {
    return a.piece_ == b.piece_ || a.text() == b.text();
  }

private:
  struct Piece {
    std::string before;
    std::vector<Derivation> parts;
    std::string between;
    std::string after;
    Piece() = default;
    Piece(const Piece &) = delete;
    Piece &operator=(const Piece &) = delete;
    // Frees its nest on an explicit list (a nest is as deep as the program): the destructor the compiler writes frees
    // a piece's parts by calling itself, a call per level.
    ~Piece();
  };
  // none: the empty text. A piece is made whole (around) and not changed while a derivation holds it; its last owner's
  // end empties it (~Piece).
  std::shared_ptr<Piece> piece_;
};

// σ₁ ≥ value (a lower bound) or σ₁ ≤ value (an upper bound), wherever every parameter p is at least from[p] (none:
// on the whole domain); `rule` names how, for the report ("σ₁ of compression⟨…⟩", "⊗ of …").
struct Bound {
  math::XId value;
  Derivation rule;
  Thresholds from;
  // For a Ritz value, the characteristic polynomial whose largest root λ gives it: value = ritzModulus·√λ, ritzModulus
  // the modulus of the scales above the class whose matrix χ is of (Certifier::BelowScales::modulus; none: 1). Its
  // coefficients are that matrix's, whatever the scales (k scales by 1/2 would put 2^(−6k) into χ's lowest one).
  std::vector<math::PolyId> squaredRitzPolynomial = {};
  std::optional<math::XId> ritzModulus = std::nullopt;
};

// A sum of cyclic shifts, Σ_d c_d·S^(d_1) ⊗ … ⊗ S^(d_r), S the shift by one modulo m_j on component j: a (block)
// circulant, its symbol a(t) = Σ_d c_d·e^(i d·t), σ₁ = max over the characters' frequencies of |a|.
using Symbol = saturate::ClassSymbol;

// xᴴMx for a witness x: a closed form (a complex expression in the parameters) valid from `from`.
struct Form {
  math::XId numerator;
  Thresholds from;
};

struct Facts {
  std::vector<Bound> lo;
  std::vector<Bound> hi; // a class's: its frontier's α, each an upper bound of the matrix's σ₁ (no rule reads a part's)
  bool isometry = false; // UᴴU = I: σ₁(U·A) = σ₁(A)
  bool coisometry = false; // VVᴴ = I: σ₁(A·V) = σ₁(A)
  // Every row of the matrix sums to rowSum (every column to colSum), any complex numbers: M1 = r·1 and 1ᵀM = c·1ᵀ, the
  // entries total r·rows = c·columns, and ‖M1‖/‖1‖ = |r|·√(rows/columns) = √(|r|·|c|) ≤ σ₁ by the uniform vector.
  // It holds for any sign and any phase; the entries need not be nonnegative.
  std::optional<math::XId> rowSum;
  std::optional<math::XId> colSum;
  std::optional<math::XId> entrySum; // the exact sum of all entries

  [[nodiscard]] bool hasExactNormOnDomain() const;
};

// Whether a bound holds at the target: every parameter at least its threshold there (a parameter the target has no
// value for: not).
bool holdsAt(const Bound &b, const math::Names &target);

// `from` with `other`'s thresholds too: each parameter's larger.
Thresholds laterOf(Thresholds from, const Thresholds &other);

// The bounds' values at one requested size, each expression evaluated once: a size is certified on its own, so every
// choice among bounds (the one carried on, the witnesses kept, the frequency searched) is made at this size alone,
// whatever other sizes the compile has.
struct BoundValue {
  math::XId exact;
  // Proved: by its exact rational, or a ball of it whose real part's lower end is positive (a bound is real by its
  // rule). Not proved, it is false.
  bool positive;
  // Its enclosure, lo ≤ value ≤ hi, as exact dyadic ends: the real part of its ball (a bound is real by its rule,
  // though its form may pass through complex numbers); none where the ball is not finite. Bounds are ordered by it
  // where two are apart (below).
  std::optional<std::pair<math::Dyadic, math::Dyadic>> enclosure;
  bool operator==(const BoundValue &) const = default;
};

class BoundValues {
public:
  // Both sets of names are owned by the compile request for the lifetime of the certificate.
  BoundValues(math::ExactExprs &x, Failures &failures, const math::Names &names, const math::Names &fixed)
      : x_(x), failures_(failures), names_(names), fixed_(fixed) {}

  // A completed target evaluation, with its enclosure where its ball is finite.
  std::optional<BoundValue> at(const Bound &b);
  // A bound of the results' class, noted the moment it is established (a fact of the class: Certifier::ofStep; a
  // bound the witness search finds: Certifier::noteFound): for each result's α seeded here, whether it is now the
  // strongest bound of its side. Only that is kept. Its digits (a decimal, its end of α/σ₁) are an output and are
  // made only for a bound that is shown (certified(), CertificatePublication::publishNoted); after a cut ended a
  // certificate, the strongest bound noted can be shown without them (strongestNotedFor). A size's certificate cut
  // refuses every charge after the cut (MeterAllowance), so a larger allowance repeats a smaller one's work up to its
  // cut and notes all it noted.
  void noteBound(const Bound &bound, bool lower);
  // The strongest bound of a side noted for `alpha` (noteBound), as the report writes it, and its end of α/σ₁ (a
  // lower bound's α/lo up, an upper bound's α/hi down). Without `digits`: its expression, rule and thresholds, its
  // exact value at the size and that value's enclosure; the decimal and the end "unknown": no decimal or ratio is made.
  // With `digits`: the decimal and the end too, where the work left makes them (none is left after a certificate's
  // cut). None before a bound is noted.
  struct NotedBound {
    compiler::BoundReport bound;
    std::string ratio = std::string(compiler::kUnknown);
  };
  [[nodiscard]] std::optional<NotedBound> strongestNotedFor(math::XId alpha, bool lower,
                                                            std::optional<int> digits) const;
  // That bound's expression, to tell it from another without writing either out.
  [[nodiscard]] std::optional<math::XId> strongestNotedValue(math::XId alpha, bool lower) const;
  // The exact evaluated lower bound already proved at this target.
  [[nodiscard]] std::optional<math::XId> lowerAt(math::XId alpha) const;
  // b's fields at the size: its value where the results' values are not `past` a budget there and b holds (and is
  // positive, for a lower bound), as text, a decimal rounded toward its safe end (a lower bound's down, an upper
  // bound's up) and a certified enclosure; "unknown" otherwise.
  [[nodiscard]] compiler::BoundReport report(const Bound &b, bool past, bool lower, int digits);
  // A lower bound's decimal at the size, `at` its value there, rounded down: a Ritz value's through its characteristic
  // polynomial over its modulus (Bound::squaredRitzPolynomial, ritzModulus), else its value's; none where it cannot be
  // written with the work left.
  [[nodiscard]] std::optional<std::string> lowerDecimal(const Bound &b, math::XId at, int digits) const;
  // A Ritz value's modulus at the size (Bound::ritzModulus; 1 where it has none), where it is decided positive: the
  // readers of its characteristic polynomial divide their limit by it.
  [[nodiscard]] std::optional<math::XId> ritzModulusAt(const Bound &b) const;
  // `value`'s value at the size known already (a result's priced α, with its real ball as its enclosure where it is
  // given none; none where it is past a budget there), kept so that it is not evaluated again (another result's α past
  // a budget would cut this one's certificate); a result's α, for which noteBound keeps the strongest bound of each
  // side.
  void seed(math::XId value, std::optional<BoundValue> priced);
  // The size's Names: its parameters' values, the consts and the tables.
  [[nodiscard]] const math::Names &names() const { return names_; }
  // The consts' values and the tables, the same at every size: where a value is read that reads no size (a tight
  // constant, a growth).
  [[nodiscard]] const math::Names &fixedNames() const { return fixed_; }
  [[nodiscard]] math::ExactExprs &exact() const { return x_; }

private:
  math::ExactExprs &x_;
  Failures &failures_;
  const math::Names &names_;
  const math::Names &fixed_;
  // b's report at the size, its value `v` and its decimal given
  [[nodiscard]] compiler::BoundReport reportWith(const Bound &b, const BoundValue &v, std::string decimal) const;
  struct Noted {
    Bound bound;
    BoundValue value; // at the size, as it was when the bound was noted
  };
  std::vector<Noted> noted_; // in the order noted, each once for a side it was the strongest of
  // by α's id: the place in noted_ of the strongest bound of each side
  llvm::DenseMap<std::uint32_t, std::size_t> strongestLowerFor_;
  llvm::DenseMap<std::uint32_t, std::size_t> strongestUpperFor_;
  llvm::SetVector<std::uint32_t> alphas_;                   // the ids of the results' α seeded here
  std::map<std::uint32_t, std::optional<BoundValue>> memo_; // by the value's id
};

// The ratio's end r = α/σ₁ ≤ α/lo as the report writes it where they are one value (r = 1 from below).
std::string unitRatio(int digits);
// The report's text of an enclosure lo ≤ c ≤ hi of two doubles (a bound's `ball`): "[lo, hi]", each end's exact value
// rounded outward (lo down, hi up) to the 17 significant digits that tell any two doubles apart, as printf's %.17g
// writes a decimal, so that the two decimals enclose c too. 0.49999904632568359375, one double, is written
// "[0.49999904632568359, 0.4999990463256836]", and an end exact in those digits as itself ("[0.5, 0.5]").
std::string enclosureText(std::pair<double, double> enclosure);
// The same of a ball's exact ends, each first rounded outward to a double (lo down, hi up: the text is an output); none
// where an end is past the doubles.
std::optional<std::string> enclosureText(const math::RealBall &ball);
// The decimal of α/b at the size, `alpha` and `value` their values there, rounded `way` (up for a lower bound b: the
// upper end of r = α/σ₁; down for an upper one): the unit ratio where they are one value; a Ritz value's that is no
// rational from the enclosure of the ratio (its polynomial certifies the bound, so no exact decision about the same
// root is asked near a decimal boundary); else the exact quotient's, so that one value has one decimal whichever bound
// gives it. None where it cannot be written with the work left.
std::optional<std::string> ratioDecimal(math::ExactExprs &x, const BoundValue &alpha, const Bound &b,
                                        const BoundValue &value, math::ExactExprs::Round way, int digits);

// Whether a's value is below b's at the size, where that is proved without an exact decision: by their enclosures where
// those are apart (yes where a's upper end lies below b's lower end, no where b's upper end is at most a's lower end),
// else exactly where both are numbers; unknown otherwise (two values that agree past both enclosures: no order is
// claimed, and every reader keeps what it has: the first bound, both bounds). A value is not below itself.
math::Truth below(const math::ExactExprs &x, const BoundValue &a, const BoundValue &b);
// A number as a bound's value (a tight constant): proved positive by its sign, its enclosure exact where it is dyadic
// (a multiple of 1/16 is), else as narrow as the number's own bits.
BoundValue numberValue(math::ExactExprs &x, const math::Rational &q);

// The bound a rule carries on and the report gives (`want`: the greatest of lower bounds, positive at the size; the
// least of upper bounds): the strongest known at the size (strongerAt), the first of equal ones; none where none is.
enum class Pick : std::uint8_t { greatest, least };
// Whether `a` is stronger than `b` at the size (the greater of lower bounds, the lesser of upper ones), proved (below):
// two values their enclosures tell apart are ordered however close (4 − 10^-30 and 4 − 10^-60 are one double), and of
// values no proof orders, equal ones among them, the first is kept.
bool strongerAt(BoundValues &values, const Bound &a, const Bound &b, Pick want);
std::optional<std::size_t> pick(BoundValues &values, const std::vector<Bound> &bounds, Pick want);

// Whether both reads finished, both values are proved positive, and `by` supplies at least the lower bound b, over b's
// thresholds: by's value not below b's, decided (below).
bool dominates(BoundValues &values, const Bound &by, const Bound &b);

} // namespace marble::certify
