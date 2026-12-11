#pragma once

// The algebraic numbers of the exact expressions (ExactExpr.h, XOp::algebraic): a root of an integer polynomial, held
// exactly by FLINT's qqbar (its minimal polynomial and an isolating enclosure), and the real part, imaginary part or
// squared modulus of one. A node's enclosure at any precision is certified; exact equality, sign and order are decided
// by qqbar's arithmetic where the degrees stay within the decision's limit, and are otherwise left unknown. A degree
// is the stencil's, never a size's, so this cost never grows with the problem size.
//
// What builds a number (the roots of a polynomial, a part's value) charges the meter in force before it runs and
// returns its refusal (the candidate that asked is declined). A question the decider asks (`is_zero`, `sign`) is a
// recipe of its own (detail::decided_within), as the tower of square roots' is (ExactTower.cpp): past its limit, the
// answer is unknown. Internal to math/lib.

#include <algorithm>
#include <compare>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <flint/acb.h>
#include <flint/qqbar.h>

#include "Cost.h"
#include "Flint.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

// An owned qqbar.
class Qqbar {
public:
  Qqbar() { qqbar_init(value_); }
  Qqbar(const Qqbar &other) {
    qqbar_init(value_);
    qqbar_set(value_, other.value_);
  }
  Qqbar(Qqbar &&other) noexcept {
    qqbar_init(value_);
    qqbar_swap(value_, other.value_);
  }
  Qqbar &operator=(const Qqbar &other) {
    qqbar_set(value_, other.value_);
    return *this;
  }
  Qqbar &operator=(Qqbar &&other) noexcept {
    qqbar_swap(value_, other.value_);
    return *this;
  }
  ~Qqbar() { qqbar_clear(value_); }
  qqbar_ptr get() { return value_; }
  [[nodiscard]] qqbar_srcptr get() const { return value_; }

private:
  qqbar_t value_{};
};

// A root of an integer polynomial, its place among its irreducible factor's roots in qqbar's canonical order, and its
// factor's exponent in the polynomial.
struct LocatedRoot {
  Qqbar value;
  std::uint32_t place = 0;
  std::uint64_t multiplicity = 1;
};
// The distinct roots of a polynomial of degree at least 1: its irreducible factors over Z (FLINT's order), each
// factor's roots in qqbar's canonical order. Uncharged: the caller charges (algebraic_roots_ops) first.
std::vector<LocatedRoot> locate_roots(const detail::IntPoly &polynomial);

// A number's degree and its height in bits (at least 1), as the cost model reads them.
inline std::uint64_t degree_of(qqbar_srcptr v) { return static_cast<std::uint64_t>(qqbar_degree(v)); }
inline std::uint64_t height_of(qqbar_srcptr v) {
  return static_cast<std::uint64_t>(std::max<slong>(qqbar_height_bits(v), 1));
}

struct ExactExprs::Algebraic {
  // What a table entry is: a root, or a part of one (the part of a real root is itself, 0 or its square: no entry).
  enum class Kind : std::uint8_t { root, re, im, abs2 };

  explicit Algebraic(ExactExprs &owner);

  // ---- Making (ExactAlgebraic.cpp). A rational folds to a number, a real quadratic to its radicals; the rest is an
  // entry, one for each number (interned), with its place among its minimal polynomial's roots where the caller has it.
  XId node(Qqbar value, std::optional<std::uint32_t> place = std::nullopt);
  // The real part, imaginary part or squared modulus of an algebraic node (a number or an entry's), as a real node.
  std::expected<XId, Error> part(XId a, Kind kind);
  // The entries held.
  [[nodiscard]] std::size_t size() const { return entries_.size(); }
  std::expected<XId, Error> adopt(const Algebraic &source, std::uint32_t entry);

  // ---- What an entry is (ExactAlgebraic.cpp).
  [[nodiscard]] bool is_real(std::uint32_t entry) const;
  // The sign of a real entry (−1, 0 or 1); nullopt for a root that is not real.
  [[nodiscard]] std::optional<int> sign_of(std::uint32_t entry) const;
  [[nodiscard]] bool nonnegative(std::uint32_t entry) const;
  [[nodiscard]] bool positive(std::uint32_t entry) const;
  // The enclosure of an entry at `bits` of precision, certified.
  void enclose(std::uint32_t entry, std::int64_t bits, acb_ptr out) const;
  // The entry's text, `alg[c0, c1, …; k]`, `algre[…]`, `algim[…]` or `algmod[…]` (the minimal polynomial's
  // coefficients lowest first, and the root's place k among its roots); the words it holds, as TextSize counts.
  [[nodiscard]] std::string text(std::uint32_t entry) const;
  [[nodiscard]] std::uint64_t words(std::uint32_t entry) const;
  // The order of two entries by their forms: a root, then a real part, an imaginary part, a squared modulus; then
  // the roots they are, or are parts of, by their minimal polynomials (the degree, then the coefficients, lowest
  // first); two roots of one polynomial as FLINT orders roots (qqbar_cmp_root_order: the real ones first, from the
  // largest down). Equal only for one entry: nothing here reads an entry's place in the table.
  [[nodiscard]] std::strong_ordering order_by_forms(std::uint32_t a, std::uint32_t b) const;
  // The expression `word[…]` names (ExactParse.cpp), from the text after the word: one of the four words exactly.
  std::expected<XId, Error> read(std::string_view word, std::string_view body);

  // ---- Exact decisions (ExactAlgebraicEval.cpp, ExactAlgebraicExact.cpp), each a recipe of its own.
  enum class Feature : std::uint8_t {
    algebraic_node,
    sine_or_cosine,
    rational_power,   // a power whose exponent is a rational number, integers included: z^3 and z^(1/2)
    fractional_power, // a power whose exponent is a rational number that is not an integer: z^(1/2), not z^3
    root_of_unity,
    quotient,
    logarithm
  };
  // Whether c reads the given feature, including through shared operands. Only a fractional power needs the
  // additional algebraic zero calculation; an integer power does not.
  [[nodiscard]] bool reads(XId c, Feature feature = Feature::algebraic_node);
  // c as a qqbar, including sines and cosines with algebraic phases, within the decision allowance.
  std::optional<Qqbar> exact(XId c);
  // exp(i*c) for a supported real angle; for example, exp(i*arccos(3/5)) = (3+4i)/5.
  std::optional<Qqbar> phase_value(XId c);
  // A closed algebraic value interned within the optional exact decision's allowance.
  std::optional<XId> as_exact_expression(XId c);
  // 0 for a value that is exactly 0, 1 for one that is not, nullopt where it is not decided.
  std::optional<bool> is_zero(XId c);
  // The sign of a real value: -1, 0 or 1; nullopt where it is not real by qqbar, or not decided.
  std::optional<int> sign(XId c);
  // For a sum θ of rational multiples of π and of arccos(a), arctan(t) and arg(z), a and t real and z any value qqbar
  // holds (|a| ≤ 1), with one arccos, arctan or arg at least: θ = π·k₀ + u·Σ nⱼφⱼ, the angles φⱼ that are no rational
  // multiple of π alone (the others folded into k₀; u = 0 where none is left) and the nⱼ coprime integers, and s in
  // [0, 1) with e^(2i·Σ nⱼφⱼ) = e^(2πi·s) where that is a root of unity, which it is exactly when θ is a rational
  // multiple of π (θ = π(k₀ + u(s + j)) then, for an integer j a ball of θ gives); no s where it is none. nullopt for
  // another value or past the limit. arccos(1/3) − π/4 − ½·arccos(4√2/9) is 0 exactly, which no ball can show (such
  // sums arise as a loader's Walsh angles), and so is −5π/192 + ⅛·arctan(tan(5π/24)), tan(5π/24) a nested radical.
  struct ScaledTurn {
    Rational pi;                  // k₀
    Rational unit;                // u
    std::optional<Rational> turn; // s
  };
  // An angle (or any value) as the decision reads it: the rational content of each sum under a square root taken out
  // (√(2·(P − 1)) is √2·√(P − 1), the same radical as another √(P − 1) beside it, which a quotient or product of them
  // then cancels), through sums, products, quotients, powers, moduli and conjugates, so that powers kept open as atoms
  // (P = 2^N) cancel as atoms, never as digits. Only where a power kept open is read: a value without one is left to
  // the algebra, its digits fixed.
  XId prepared(XId a);
  std::optional<ScaledTurn> rational_turn(XId c);
  // arg(c)/π, mod 2, where qqbar holds c exactly (roots of unity, their sums and products, square roots, algebraic
  // nodes) and that angle is a rational multiple of π: ζ = c/c̄ = e^(2i·arg c) is then a root of unity e^(2πi·p/q), so
  // arg c is π·p/q or π more, which the sign of c·e^(−πi·p/q), a real number, tells. Its cost is c's degree's alone:
  // arg(c^k) = k·arg(c), so no power of c is built (ExactExprs::arg). nullopt for 0, another angle, or past the limit.
  std::optional<Rational> turn(XId c);

  // The slot of the circulant module's memo (Circulant*.cpp): its routes by stencil, typed there.
  std::shared_ptr<void> routes;

private:
  // A phase asks for the exact arguments of its angles. A sine or cosine asks for the phase of its operand.
  enum class Evaluation : std::uint8_t { number, phase };
  struct Request {
    XId value;
    Evaluation operation = Evaluation::number;
  };
  using Frame = TraversalFrame<Request, std::optional<Qqbar>>;
  std::optional<Qqbar> evaluate(Request root);
  Frame exactFrame(XId c);
  // exp(i*c) for a supported real angle; for example, exp(i*arccos(3/5)) = (3+4i)/5.
  Frame phaseFrame(XId c);
  // An angle θ = π·k₀ + Σ kⱼ·φⱼ, each φⱼ the arccos, arctan or arg of its argument, the like terms collected.
  struct PhaseTerm {
    Rational k;
    XOp op;
    XId arg; // arccos's, arctan's or arg's
  };
  struct PhaseTerms {
    Rational pi; // k₀
    std::vector<PhaseTerm> angles;
  };
  std::optional<PhaseTerms> phase_terms(XId c);
  std::optional<Qqbar> unit_phase(XOp op, const Qqbar &a);
  std::optional<Qqbar> power_of(Qqbar u, slong p);
  // One angle alone: e^(2iφ), and φ/π where φ is a rational multiple of π.
  struct AngleTurn {
    std::optional<Rational> multiple;
    Qqbar doubled;
  };
  std::optional<AngleTurn> angle_turn(XOp op, XId arg);
  // Whether c holds no power of a number kept open (a number past the digit limit: the canonical form's own mark of
  // a value whose digits grow with a size). The decision builds its algebraic number from digits: for such a value its
  // work is linear in the size, so it is not made (ExactExprs::open_power_limit's walk, for the integer exponents).
  [[nodiscard]] bool without_open_powers(XId c);

  struct Entry {
    Kind kind = Kind::root;
    std::uint32_t source = 0; // a part's root entry
    Qqbar value;              // a root's number; a part's once decided exactly (`known`)
    bool known = false;
    mutable std::optional<std::uint32_t> place; // a root's place among its minimal polynomial's roots, once known
  };
  // The entry of a root or a part, interned; the node it is.
  XId entry_node(Entry entry, std::uint64_t key);
  const Qqbar *value_of(std::uint32_t entry); // exact value of an entry, a part's computed in the decision
  bool afford(SaturatingCount ops);

  ExactExprs &x;
  std::deque<Entry> entries_;
  std::map<std::uint64_t, std::vector<std::uint32_t>> table_; // entries by qqbar's hash, or by a part's key
  std::vector<std::optional<Qqbar>> values_;                  // exact()'s, by node (set once asked)
  std::vector<bool> valued_;                                  // which of values_ are set
  std::map<Feature, std::vector<std::int8_t>> readers_; // reads()'s by feature and node: -1 not asked, 0 no, 1 yes
  std::map<std::uint32_t, ScaledTurn> turns_;           // rational_turn's decided answers, by node
  std::map<std::uint32_t, bool> open_;                  // without_open_powers' answers, by node (true: one is read)
  std::map<std::uint32_t, XId> prepared_;               // prepared()'s, by node
  std::map<std::pair<std::uint32_t, std::uint32_t>, AngleTurn> angles_; // angle_turn's, by operation and argument
};

} // namespace marble::math
