#pragma once

// Exact expressions: the numbers the compiler reasons about and writes out. A realization's α, T, R and qubits are
// expressions in the parameters, built from the constructions' lemmas and the combinators' rows, never from values at
// a target size, so pricing does not depend on N; taken at a target size they are closed expressions, as are the
// circuits' angles and the stored values lowering writes.
//
// The language's conventions are part of the expressions: a / 0 = 0, log 0 = 0, and a negative power of 0 is 0.
// Expressions are built in normal forms that make the identities the compiler meets hold by their form: rationals
// fold, so a count at a point is an integer; like terms collect; a square root of a rational is c·√d with d free of
// the squares found; i and every exp(2π·i·r), r rational, are one root of unity, whose products add their r; arccos of
// such a root of a rational is taken in [0, π/4]-reflected form (arccos(−a) = π − arccos(a), arccos(√t) = π/2 −
// arccos(√(1 − t)) for t > 1/2), so θ + θ′ = π cancels by its form. Every yes/no question about a closed expression is
// answered exactly or left unknown: by its form and its rational value, then by ball arithmetic (Arb) at rising
// precision, which proves an inequality or that a value is not 0. Nothing else is asked. Floating point only prints
// them.

#include <compare>
#include <complex>
#include <cstdint>
#include <cstdlib> // unordered_dense.h calls abort()
#include <deque>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "marble/math/ApartTable.h"
#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/Ids.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"
#include "marble/math/RealBall.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

enum class XOp : std::uint8_t {
  number,   // a rational
  size,     // an index polynomial in the parameters
  scalar,   // a scalar formula in the parameters and the consts
  pi,       // π
  root,     // exp(2π·i·r), r rational in [0, 1): i is the root of r = 1/4
  add,      // n-ary
  mul,      // n-ary
  quotient, // a / b, with a / 0 = 0
  max,      // n-ary, of real values
  abs,      // |a|
  sqrt,     // the principal root
  pow,      // a^k, k an integer, else the principal power exp(k Log a); a power of 0 is 0 but 0^0
  acos,     // the principal arccos
  atan,     // the principal arctan of a real value
  cos,      // of a real value (complex values written for OpenQASM 3: ExactParts.cpp)
  sin,      // of a real value
  exp,
  log, // the principal logarithm, log 0 = 0
  conj,
  arg,       // the principal argument, in (−π, π]; arg 0 = 0
  width,     // w(m) = ⌈log₂ m⌉, w(1) = 0, of an integer m ≥ 1
  tz,        // the trailing zero bits of an integer m ≥ 1
  mod,       // a mod m for integers, the remainder with the sign of m (a mod 0 = a): in [0, m) for m ≥ 1
  popcount,  // the one bits of an integer m ≥ 0
  tcount,    // 1 where a rotation by the angle costs a T (an odd multiple of π/4), else 0
  rcount,    // 1 where it costs an R (no multiple of π/4 proved: the safe branch), else 0
  positive,  // [e ≥ 1] of an integer count e: 1 or 0, so a lemma's "where any" grows as a constant
  call,      // f(a₁, …, aₖ) for a function the host registered (ExactExprs::function): an integer of integers, open
             // until its arguments have values (a circuit's gate counts at a size, which no formula in N gives)
  found,     // the largest modulus of a piece's values at the target, found by lowering where no bound by their form is
             // known: open until Names::found gives it
  algebraic, // an algebraic number (ExactAlgebraic.h): a root of an integer polynomial inside an isolating box, or the
             // real part, imaginary part or squared modulus of one; `leaf` is its entry in the table
};

// A rotation's class by the angle it applies: Clifford at a multiple of π/2, T at an odd multiple of π/4, R
// otherwise, the safe branch where the angle is not decided.
enum class Rotation : std::uint8_t { clifford, t, r };
// A rotation's class, and whether it was decided: R where the angle is proved no multiple of π/4, or where that is not
// decided (the safe branch's R).
struct RotationClass {
  Rotation rotation = Rotation::r;
  bool decided = false;
  // For a Clifford or T angle: the k with the angle exactly k·π/4, as the class was proved (so that no second proof,
  // a sum flattened into its terms, is needed to read the multiple).
  std::optional<Integer> quarters;
  std::optional<Rational> pi_multiple;
};

struct XId {
  std::uint32_t value = 0;
  friend bool operator==(XId, XId) = default;
  friend auto operator<=>(XId, XId) = default;
};

// A yes/no answer that may be unknown.
enum class Truth : std::uint8_t { no, yes, unknown };

enum class DecimalRounding : std::uint8_t { nearest, down, up };

// Digits certified by ExactExprs at the requested precision and direction. For example, sqrt(2) to ten digits
// rounded down is "1.414213562". Absence is carried by optional, never by an uncertified numeric string.
class RoundedDecimal {
public:
  [[nodiscard]] const std::string &text() const { return text_; }
  [[nodiscard]] int digits() const { return digits_; }
  [[nodiscard]] DecimalRounding direction() const { return direction_; }

private:
  friend class ExactExprs;
  RoundedDecimal(std::string text, int digits, DecimalRounding direction)
      : text_(std::move(text)), digits_(digits), direction_(direction) {}
  std::string text_;
  int digits_;
  DecimalRounding direction_;
};

// A cost's or an α's growth in the parameters: bounded by a constant; polylog in N (a polynomial in the registers'
// widths and in the log-type parameters); proved to grow faster than any polylog in N (superpolylog: a positive form
// over a size polynomial in N or exponential in a parameter); or none of these decided. Ordered so that the worst of
// the parts is a sum's or a product's where the parts are positive.
enum class Growth : std::uint8_t { constant, polylog, superpolylog, uncertified };

// The program's names at one target size: the parameters' values, the consts' (exact decimals, closed expressions),
// and the tables' entries (formulas: in the parameters for an index table, literals for a scalar one), each table over
// the extents of its shape, its entries in the order of its indices, the last axis fastest.
struct Names {
  struct Table {
    std::vector<Integer> extents;
    std::vector<ExprId> entries;
    friend bool operator==(const Table &, const Table &) = default;
  };
  std::map<std::string, Integer, std::less<>> params;
  std::map<std::string, XId, std::less<>> consts;
  std::map<std::string, Table, std::less<>> tables;
  std::map<std::uint32_t, XId> found; // a found bound's value at this size, by its id (XOp::found)
  // A point that is visited once and not again: one value of an index a loop runs over, beside the size's own
  // parameters (a circuit step read at each code of a register). at() keeps nothing it makes there beyond the call:
  // what it keeps for a point holds the point's names, a table's entries among them, so a point for each of k values
  // of an index would hold k copies of them. A caller that reads several values at the point keeps what they share
  // itself, for as long as it visits the point (PointValues, at()'s last argument).
  bool passing = false;
};
// The values at() made at one passing point, kept by the caller that visits it: by node.
using PointValues = std::unordered_map<std::uint32_t, XId>;

// How a value's powers are made: numbers within the bits budget (the denotation's exact values, two equal ones one
// number: what lowering writes), or kept open past the decider's finest enclosure (ExactExprs::pow_open), for a reader
// that decides values but never writes them: the per-value loader's magnitudes and angles, and selection's and
// certification's values at a size (Select/Pricing.cpp). Their decisions read a power by its exponent, so their work
// does not grow with a size's value (2^(n − 1) at n = 2^24 would be a number of 2^24 bits).
enum class Powers : std::uint8_t { numbers, open };

class ExactExprs {
public:
  ExactExprs(Context &ctx, Formulas &formulas);
  ~ExactExprs();
  ExactExprs(const ExactExprs &) = delete;
  ExactExprs &operator=(const ExactExprs &) = delete;

  // ---- Building (ExactExpr.cpp): each expression once; rationals and the forms with an exact value folded.
  XId number(const Rational &value);
  XId size(PolyId p);
  // A scalar formula as exact operations where it has them, a finite geometric sum closed; else (a free variable, a
  // lookup, a bracket, a const) the opaque scalar leaf (ExactScalarForm.cpp).
  XId scalar(ExprId f);
  // A scalar formula as ONE opaque scalar leaf whatever its form (a literal stays its number): its value at a point is
  // the denoter's (at()), and the questions asked of it by its form (zero, sign, growth, a bound) are not decided. For
  // a value read only at points, a weight at a code: scalar() would build its exact operations, which for a product of
  // k sums is the polynomial they multiply out to (k² work), where the value at a point costs the formula once.
  XId opaque_scalar(ExprId f);
  XId pi();
  XId imag() { return root(*Rational::fraction(Integer(1), Integer(4))); }
  // exp(2π·i·r): 1 and −1 at r = 0 and 1/2 are numbers.
  XId root(const Rational &r);
  // A sum's long number and its open powers of numbers that may be no longer are one number (written_power): a value
  // kept open less the same value written out is 0, as the two are over one another 1 (quotient).
  XId add(std::span<const XId> terms);
  XId mul(std::span<const XId> factors);
  // mul, for values kept open (a size's alpha, as pow_open is to pow): the product's numbers are not multiplied out
  // where that would make a long number. A number written twice or more is its power as pow_open makes it, of its
  // least base (2^512 twice is 2^1024), and the open powers of one integer, with the powers of it in the product's
  // other numbers, are one power (2^1023 beside 2^K is 2^(K + 1023); 2^K beside (1/2)^K is 1). So a value multiplied
  // by itself again and again is one power whose exponent grows by a bit each time, where its digits would double.
  // mul itself folds its numbers whatever their length: what reads a product as a number (a construction's entries,
  // lowering, a floor) and what cancels a value against the same value written out need the number.
  XId mul_open(std::span<const XId> factors);
  XId mul_open(XId a, XId b) { return mul_open(std::span<const XId>({a, b})); }
  XId max(std::span<const XId> items);
  XId add(XId a, XId b) { return add(std::span<const XId>({a, b})); }
  XId mul(XId a, XId b) { return mul(std::span<const XId>({a, b})); }
  XId max(XId a, XId b) { return max(std::span<const XId>({a, b})); }
  XId sub(XId a, XId b) { return add(a, mul(number(Rational(-1)), b)); }
  // a + b, or a − b where `subtract`, as written: the sum not flattened into its operands' sums, no like terms
  // collected and −b not distributed (but a ± a, and a 0 operand, fold), so that a transform's butterflies are a node
  // each: the Walsh–Hadamard transform of n values is n·log₂ n of them, where flat sums are n² terms (circuit::
  // walshAngles). Equal in value to add(a, b) or sub(a, b). Nor is the node flattened by a later sum, or distributed
  // over by a number (a shared sum, Node::leaf = kSharedSum): scaling a transform's angle by 1/2 or negating it is one
  // node, not its n leaves; only the decider's expansion (formally_equal) reads it through, where equal values need it.
  XId butterfly(XId a, XId b, bool subtract);
  XId neg(XId a) { return mul(number(Rational(-1)), a); }
  XId quotient(XId a, XId b);
  XId abs(XId a);
  XId sqrt(XId a);
  // A product's powers of one base as one power (ExactPowers.cpp): b^s·b^t = b^(s + t) where b is decided nonzero or
  // every exponent is positive (x·x^(−1) stays, x maybe 0), a rational exponent's whole part a power of the base.
  // `factors` loses the factors merged, and what they make is returned (to multiply in). An expression's product holds
  // a base once, so a factor written twice, or to an integer power, merges too (Repeats::merged: b·b·b is b^3); a
  // number's open power is a number to it, merged with its base's open powers alone (3^1000·3^1000 is 3^2000, 2·2^n
  // and 2^(−K)·2^n stay); a formal monomial is a multiset of its factors, whose repeats stay (Repeats::kept).
  enum class Repeats : std::uint8_t { merged, kept };
  std::vector<XId> merge_powers_of_one_base(std::vector<XId> &factors, Repeats repeats);
  XId pow(XId base, XId exponent);
  // pow, but a rational base's integer power kept open (the node pow keeps past the bits budget) where its number would
  // hold more bits than the decider's finest enclosure reads: a circuit's angle needs the value, never its digits (a
  // geometric state's r^(2^i) and a bit product's s^(2^b) are numbers of 2^N bits otherwise, Θ(2^N) work for N gates).
  XId pow_open(XId base, XId exponent);
  // The bits pow_open writes a number's power out to: a longer one is kept open.
  [[nodiscard]] std::uint64_t open_power_bits() const;
  XId acos(XId a);
  // a mod m of integers: folded for numbers, a mod 1 = 0; else kept, in [0, m) where m ≥ 1 is decided, its growth class
  // at most the modulus's (ExactForms.cpp).
  XId mod(XId a, XId m);
  // arctan of a real value, in (−π/2, π/2): 0 at 0, a rational multiple of π at ±1; well conditioned at any magnitude
  // where arccos is not (a small angle: 2·arctan(s) for the arccos of 1/√(1 + s²) near 1).
  XId atan(XId a);
  // cos and sin of a real value (ExactTrig.cpp): at a rational multiple of π, both ±cos(tπ) with t in [0, 1/2],
  // folded where that is a rational or a rational times √2 or √3 (the multiples of π/4 and π/6).
  XId cos(XId a);
  XId sin(XId a);
  XId exp(XId a);
  XId log(XId a);
  // t·log b, log b^t's form, where b is at least 0 and t real by their forms; nullopt otherwise. log of a power node
  // takes it, and the Denoter asks it before it builds a power (ExactScalar.cpp), so that log 3^N never builds 3^N.
  std::optional<XId> log_power(XId base, XId exponent);
  XId conj(XId a); // memoized by node: a shared sum's conjugate is read once, not once for each angle that reads it
  XId arg(XId a);
  XId width(XId m);
  // a closed m's by its 2-adic reading (two_adic): tz(2^N) at N = 2^25 is N, its power open
  XId tz(XId m);
  XId popcount(XId m);
  // A rotation's cost in T or in R as a count: folded to 1 or 0 where the angle is closed (rotation()).
  XId tcount(XId angle);
  XId rcount(XId angle);
  // [e ≥ 1] of an integer e: folded where e has a value (a closed e compared with 1, a power past the bits budget
  // too); its growth a constant, whatever e's (a lemma's indicator of "some gates": the adder of 2^W − b only where
  // b > 0).
  XId positive(XId e);
  // positive(e) as the domain decides it by e's range (range_by_form, whose ends hold at every point of the domain): 1
  // where e ≥ 1 everywhere, 0 where e < 1 everywhere, else positive(e). A lemma's indicator of what every size of a
  // request has reads 1 there: a lookup's destination of n bits is 1 at n ≥ 1, and positive(n) at n ≥ 0, where n = 0
  // leaves it no bit.
  XId positive_on_domain(XId e);
  // A function of integers the host computes (a lemma that counts a circuit's gates at the constants of one size):
  // registered once by name, its growth class declared (polylog unless it says), then called as an expression. At
  // arguments that are numbers a call folds to its value (a call of the same arguments again is its value, kept). The
  // function charges its work to the context's meter as it does it (Context::spend_ops), so that the meter stops a
  // runaway, and returns nothing once it refuses: the call then returns the meter's refusal (past a budget, which it
  // names with the setting that raises it), as `at` does through it, so that a count at a size is never a call left
  // open for want of work. A function that returns nothing with the meter in force not refused declines those
  // arguments: the call stays open, an expression with no value that no decision reads (unknown). A function that
  // finds a fault of its host (a failed check of its own, never a budget) returns that error: the call returns it.
  // Neither a refusal nor a fault is kept by the call or an evaluation through it, so the same arguments ask the
  // function again. The first registration of a name stands: the host registers the same function for a name every
  // time.
  using Function =
      std::function<std::expected<std::optional<Integer>, Error>(std::span<const Integer>, const Context &)>;
  using ArgumentText = std::string (*)(std::span<const std::string>);
  std::uint32_t function(std::string name, Function f, Growth growth = Growth::polylog,
                         ArgumentText argument_text = nullptr);
  std::expected<XId, Error> call(std::uint32_t function, std::span<const XId> args);
  // The first fault of a host function met where the caller can only answer "undecided" (a decision that rebuilds a
  // call: with_exact_zeros), kept so that the compiler reports it (Compile/Pipeline.cpp); none so far.
  [[nodiscard]] const std::optional<Error> &host_fault() const { return host_fault_; }
  // A real value of integers the host defines by its enclosures, where no closed form gives it (the Z_N transform's
  // estimator's success probability, a sum of about 2K terms: math/lib/ExactFourier.cpp): registered as
  // `function` is, its call at numbers a closed real value kept as written (its text the name and arguments), every
  // decision about it its balls' (the enclosure at the decider's precisions; nullopt where it has none: an
  // indeterminate ball, as a value no form decides).
  using Enclose = std::function<std::optional<RealBall>(std::span<const Integer>, long bits)>;
  std::uint32_t defined(std::string name, Enclose enclose);
  // A defined function's call at numbers: its enclosure at `bits`; nullopt for any other node.
  [[nodiscard]] std::optional<RealBall> defined_ball(XId c, long bits) const;
  // The function or defined value registered by `name` (fourier_success, built in: ExactFourier.h), as a call's text
  // names it (parse reads it back); nullopt for none.
  [[nodiscard]] std::optional<std::uint32_t> registered(std::string_view name) const;
  // A multiplexed rotation's Walsh angles W[m] = (1/n)·Σ_j (−1)^popcount(j & m)·θ_j of n = 2^k real angles, for each m
  // of `at`: walsh_angle(L, m), L = angle_list(θ_0, …, θ_{n−1}) one node for the list (a report's text states it once,
  // as `#k`), each W[m] a value its readers decide from its balls, the Walsh transform of the θ's balls
  // (WalshTransform.h) worked out once for each list and precision and charged then (ExactWalshAngles.cpp); with
  // each, whether its balls at the decider's precisions all hold a multiple of π/4 (its class not decided by them).
  std::vector<std::pair<XId, bool>> walsh_angles(std::span<const XId> angles, std::span<const std::uint64_t> at);

  // ---- At a target size (ExactExpr.cpp): the parameters' and consts' values substituted, each size and scalar
  // formula evaluated (ExactEval.h), so the result is closed. A table's entries and binders are read as the denotation
  // reads them.
  // A node's value at a point is made once for this object's life: the readers of one size (each candidate's α, each
  // bound) share it, whatever Names object they hold, where the parameters, consts and tables are equal and the powers
  // are made the same way. A node that reads a found bound (Names::found changes as lowering finds them) is made
  // each time, and nothing made once the meter has refused a charge, inside a development check, or at a passing
  // point (Names::passing), is kept; at a passing point the caller's `visit`, where it gives one, takes this object's
  // place (the same point and the same powers for as long as the caller holds it).
  std::expected<XId, Error> at(XId c, const Names &names, Powers powers = Powers::numbers,
                               PointValues *visit = nullptr);
  // The points at() holds values for.
  [[nodiscard]] std::size_t pointsKept() const { return valuesAt_.size(); }
  // A size polynomial of parameters and Laurent powers at the point as exact operations, its powers kept open where
  // their value is past the bits budget (ExactSizeAt.cpp); at() reads a size by it past that budget.
  std::expected<XId, Error> size_at(PolyId p, const Assignment &params, Powers powers = Powers::numbers);
  // c with its parameter-free scalars (the consts: one value for the whole compilation) replaced by their values at
  // `names`, the parameters left: growth() for this compilation's consts reads it (a bound c·4^n with c = |b| a const
  // grows where b ≠ 0, which no form says).
  std::expected<XId, Error> with_consts(XId c, const Names &names);
  // c's growth at the consts of `names` (with_consts), or by its form where there are none or they do not substitute
  // (a refusal): the verdicts' and α polylog's one reading. The error of a host function's fault met substituting them.
  [[nodiscard]] std::expected<Growth, Error> growth_at_consts(XId c, const Names *names,
                                                              const std::set<std::string, std::less<>> &logParams);
  // A value at the point that must be a number (a count, or a part of one): at()'s closed expression's rational, or
  // why it has none: at()'s error (a meter's refusal, a host function's fault); the meter's refusal where the meter in
  // force has refused (the open form a reading it stopped left); a power past the bits budget, kept open, a value past
  // that budget (resource bits); else error.internal (a host function that declined its arguments).
  std::expected<Rational, Error> rational_at(XId c, const Names &names, Powers powers = Powers::numbers);
  // A count's value at the point: rational_at's, an integer (error.internal when it is not one).
  std::expected<Integer, Error> count(XId c, const Names &names, Powers powers = Powers::numbers);

  // The bound of piece `id`'s values found by lowering (XOp::found): open, its value Names::found's at a size.
  XId found(std::uint32_t id);
  // Whether c reads a found bound.
  [[nodiscard]] bool reads_found(XId c) const;
  // The limit of a rational power that remains open inside c, if any. Open powers use the precision cap of pow_open.
  [[nodiscard]] std::optional<BudgetRemedy> open_power_limit(XId c, Powers powers) const;

  // A closed rational value c ≠ 0 as 2^valuation·u, u a 2-adic unit (odd numerator and denominator), and u mod 2^w,
  // from its form (numbers, sums, products, quotients and integer powers) by modular arithmetic, so that no number past
  // w bits is built: 2^N·i at N = 2^25 reads its 2^(2^25) as 2^v, v = 2^25 (the phase diagonal's angles and tz).
  // nullopt where c is 0 or reads another operation, or where a sum's terms cancel past
  // the bits budget (ExactTwoAdic.cpp).
  struct TwoAdic {
    Integer valuation;
    Integer unit; // u mod 2^w, odd for w ≥ 1
  };
  std::optional<TwoAdic> two_adic(XId c, std::uint64_t w);
  // A closed integer m ≥ 0 read as Σ c·2^e (integers, powers of a power of 2 to integer exponents, products, sums), its
  // ones as runs [low, high), the lowest first, by carries and borrows over the terms, never bit by bit: 2^N − 1 at
  // N = 2^32 is [0, N), its power never built. nullopt where its form is not read so, or it is negative
  // (ExactTwoAdic.cpp).
  struct Run {
    Integer low;
    Integer high;
  };
  std::optional<std::vector<Run>> ones(XId m);
  // Whether a closed m is 2^b, by its ones: b where it is, nullopt where it is not (several ones, or none); unknown
  // (the outer nullopt) where its form is not read so. 2^N at N = 2^32 is N, its power never built.
  std::optional<std::optional<Integer>> two_power(XId m);
  // A closed integer c modulo an integer m > 0 by its form (integers, sums, products, powers to integer exponents by
  // modular exponentiation), never built: 4^N mod 3 at N = 2^32 is 1. nullopt where its form is not read so
  // (ExactTwoAdic.cpp).
  std::optional<Integer> residue(XId c, const Integer &m);
  // ⌈log₂ m⌉ of a closed real m > 0 whose ball's log₂ lies strictly between two integers (m no power of 2): 3^N at
  // N = 2^32 by its ball, never built. nullopt otherwise (ExactTwoAdic.cpp).
  std::optional<Integer> ceil_log2(XId m);

  // ---- Questions about closed expressions (ExactDecide.cpp).
  [[nodiscard]] bool closed(XId c) const;
  // Copy a closed expression into this arena, visiting each shared node once. A host function must already be
  // registered here with the same meaning.
  std::expected<XId, Error> adopt(const ExactExprs &source, XId value);
  // Whether c reads no parameter: no size and no value found by lowering below it, and every scalar a value of consts
  // and numbers only (the same at every target size, its consts fixed by the compilation).
  [[nodiscard]] bool parameter_free(XId c) const;
  // A table's entries: a lookup of it is a fixed value (fixed_formula) where every entry is a fixed formula; a lookup
  // of a table not declared so is not fixed (an entry may read a parameter: w = (1.0, 2.0^n)).
  void declare_table(std::string name, std::span<const ExprId> entries);
  // Whether c reads a parameter: a size, or a scalar that is no value of consts and numbers (a found bound aside).
  [[nodiscard]] bool reads_parameter(XId c) const;
  [[nodiscard]] std::optional<Rational> rational(XId c) const; // when it folded to one
  // q where c is q·π by its form (π, 0, a number times π), q rational: an angle a file writes exactly (`pi*3/8`).
  [[nodiscard]] std::optional<Rational> multiple_of_pi(XId c) const;
  Truth is_zero(XId c);
  Truth is_real(XId c);
  Truth equals(XId a, XId b);
  // a < b, for real values.
  Truth less(XId a, XId b);
  // Bounds of a real value at every point of the domain: lo ≤ c ≤ hi, an absent end unbounded or not proved.
  struct Range {
    std::optional<Rational> lo;
    std::optional<Rational> hi;
  };
  // A closed real value's ball: a rational's at the decider's first precision; else, where the value is real by its
  // form, the real part of its first finite ball of the decider's precisions. nullopt where it is not real by its form
  // or no such ball is finite. A ball's ends are exact (RealBall::ends, Dyadic::lower_end): comparisons of two values
  // whose balls are apart need nothing else (selection's dominance).
  std::optional<RealBall> real_ball(XId c);
  // The same at `bits`: the real part of the value's enclosure at that precision, nullopt where it is not finite.
  std::optional<RealBall> real_ball(XId c, long bits);
  // The order of two closed values real by their forms, by their balls at the decider's first precision (memoized by
  // value): less or greater where the balls are disjoint, exactly; none where they overlap, or where a value is not
  // real by its form or has no real ball there. Nothing is built or memoized for the pair, so an ordered search over n
  // values asks it about log n times a value at the cost of comparing two balls.
  std::optional<std::strong_ordering> order_by_balls(XId a, XId b);
  // The order of two values by their forms, that is by how each is written, never by what it is worth
  // (FormOrder.cpp): 1 + sqrt(N) is before 1 + sqrt(p) because N is before p. In turn: their operations, as XOp lists
  // them; their numbers (a number's value, a root of unity's); what a leaf names (two sizes in the canonical order of
  // polynomials, Context::compare; two scalar formulas by their own forms, Formula.h's order_by_forms; two algebraic
  // numbers by their minimal polynomials and then as roots of one; two calls by their functions' names; two found
  // bounds by their numbers, the order they were first asked for; a shared sum after one that is not); how many
  // arguments they have; then their arguments
  // as the values keep them, at the first place they differ. Two values are equal in it only when they have one form.
  // A value is one node wherever it is read, so equal arguments are seen at once and the order follows one path down
  // the two forms: its work is the nodes on that path and the arguments beside them, not the size of the values, and
  // nothing is written out. No text budget enters it, and no leaf's place in its table (a size's, a formula's, an
  // algebraic number's). A sum, a product or a maximum keeps its arguments in the order they were first made
  // (ExactExpr.cpp's nary), so the order of two of those reads that order: it is the same in every build of one
  // compilation, and is no order of the values' worth. It is the order to break a tie by where any fixed choice does.
  [[nodiscard]] std::strong_ordering order_by_forms(XId a, XId b) const;
  // Whether a ball of a closed value that the caller knows real proves it positive: a real part whose lower end is
  // positive and an imaginary part that holds 0 (not one of exactly 0: a real value's form may pass through complex
  // numbers), at the precision approx reads first (a reader of approx has made that ball already), then at the finer
  // ones. It does not prove the value real.
  bool encloses_positive_real(XId c);
  // a / b's ball, the quotient of their balls (no quotient made, so that two values of any size, 8^n beside 8^n + c,
  // have a ratio near 1): at the first of the decider's precisions where it is finite, its ends exact (RealBall::ends);
  // nullopt where either is not real by its form or no quotient's ball is finite.
  std::optional<RealBall> ratio_ball(XId a, XId b);
  // A closed real value's nearest double, correctly rounded (ties to even): its enclosure refined until both ends
  // round alike, or the one midpoint between two adjacent doubles inside it compared with the value exactly; a
  // rational rounded exactly; a value decided real (by its form, or a complex form of one) by its ball's real part.
  // nullopt where it is not decided real, its ball is not finite, its double would be infinite, or that comparison is
  // undecided (an angle in a file is this double, never one a reader computes from text). A zero is
  // +0.0.
  std::optional<double> nearest(XId c);
  // A closed real value's floor, exact: its enclosure refined until its ends have one floor, or the one integer inside
  // it compared with the value exactly; nullopt where it is not real by its form, no ball is finite, or that
  // comparison is undecided (an angle's turn: Circuit/QasmAngle.cpp, any size of turn).
  std::optional<Integer> floor_of(XId c);
  // Whether a closed real angle c is exactly r·π with r rational, and r. Decided for c a rational combination of π and
  // of arccos(a), arctan(t) and arg(z), with a and t real and z any value qqbar holds (through nested and shared sums
  // and number factors): c = πk₀ + u·Σ nⱼφⱼ, the nⱼ coprime integers; w = e^(i·Σ nⱼφⱼ), exact by integer powers alone,
  // is a root of unity e^(iπs) exactly when c is in πQ (c = πr gives w = e^(iπ(r − k₀)/u); w = e^(iπs) gives
  // Σ nⱼφⱼ = πs + 2πj, j an integer), which FLINT decides; c's ball then gives j, and r = k₀ + u(s + 2j). `holds` is no
  // where c is proved no rational multiple of π, unknown for another value, past the work limit, or where no ball holds
  // one j. It lets a file write such an angle as a multiple of π although no precision decides its sign or its turn
  // (arccos(1/3) − π/4 − ½·arccos(4√2/9) is 0, and so is −5π/192 + ⅛·arctan(t) at t = tan(5π/24), a nested radical).
  // Used by rotation classification when simpler proofs leave the class undecided.
  struct PiMultiple {
    Truth holds = Truth::unknown;
    Rational multiple; // r, where holds is yes
  };
  PiMultiple pi_multiple_of(XId c);
  // m where c is exactly 2πm (pi_multiple_of); nullopt otherwise or where undecided.
  std::optional<Integer> whole_turns(XId c);
  using Round = DecimalRounding;
  // Both ends of each part's enclosure round alike (nearest ties to even), or exact comparison decides the one
  // rounding boundary between them; a rational is rounded exactly. Precision doubles until decided or the meter
  // refuses the work. nullopt on a cut, for an open value, or for directed rounding of a nonreal value. Powers stay
  // symbolic: refinement follows cancellation depth, never an exponent's magnitude alone.
  std::optional<RoundedDecimal> rounded_decimal(XId c, int digits, Round way = Round::nearest);
  // Round down c = scale·√λ, λ the largest root of a real-rooted polynomial and scale > 0 (1 for √λ itself).
  // The polynomial's coefficients, lowest degree first, are given symbolically at the supplied names.
  std::optional<RoundedDecimal> rounded_decimal_sqrt_largest_root(XId c, std::span<const PolyId> coefficients,
                                                                  XId scale, const Names &names, int digits);
  // The nearest decimal of scale·c. Scale the enclosure before constructing an exact product in the arena.
  std::optional<RoundedDecimal> rounded_decimal_scaled(XId c, const Integer &scale, int digits);
  // Report text, as "5.790087099" or "1.5 + 2*I", or "unknown" if rounded_decimal is absent.
  std::string decimal(XId c, int digits);
  // The same with a stated rounding direction; down is at most c, up is at least c.
  std::string decimal(XId c, int digits, Round way);
  // The midpoint of c's ball, each part rounded to the nearest double: an output (a value to show, or a test's numeric
  // check against a computation in doubles), never a decision, an order or a bound (a ball that holds 0 may have a
  // positive midpoint about a negative value; complex_ball is the enclosure).
  std::complex<double> approx(XId c);
  // c's ball at the precision approx reads, as balls of its real and imaginary parts; nullopt where it is not finite.
  std::optional<std::pair<RealBall, RealBall>> complex_ball(XId c);
  // Whether c's enclosure is finite: no convention's operand under it is left undecided (its ball indeterminate then,
  // as for arg of a value no form tells from 0).
  [[nodiscard]] bool evaluable(XId c);
  // The enclosures worked out so far, a node at a precision each time it is worked out rather than read back: their
  // work counted where a refused meter no longer counts it.
  [[nodiscard]] std::uint64_t enclosures_made();
  // The class of a rotation by a closed real angle.
  RotationClass rotation(XId angle);

  // A real angle in its rotation period (−2π, 2π] or its phase period [0, 2π).
  struct ReducedAngle {
    XId value;
    std::optional<Rational> pi_multiple;
    bool negative = false;
    std::optional<double> nearest;
  };
  std::expected<ReducedAngle, std::string> reduce_angle(XId angle, bool rotation, bool unreduced = false);

  // t and the sign of a when a is ±c·√d₁·…·√dₖ with c and each dᵢ rational: t = a², rational.
  [[nodiscard]] std::optional<std::pair<Rational, int>> rational_square(XId a) const;

  // Equivalent shared sums with rationally scaled arctangent arguments in one form (e.g. atan(3/(6+3√5))).
  XId normalize_angle_terms(XId angle);
  // Coefficients of the leaves of a rational linear combination (e.g. 2π − 2·acos(1/3)).
  std::optional<std::map<std::uint32_t, Rational>> rational_combination(XId angle);

  // ---- Text (ExactExprText.cpp): the parameters and sizes in marble_math's text form, w(m), tz(m), popcount(m),
  // max(…), sqrt(…), arccos(…), pi, I; for the reports and the tests (an OpenQASM file writes each angle as its value,
  // nearest(), never this text). A text is a tree: past the text budget, counted on the graph, text()
  // prints the marker of Budget.h (unprinted) (a DAG of n nodes can print 2^n).
  [[nodiscard]] std::string text(XId c) const;
  // Several closed values' texts with their shared subexpressions written once (a report's angles: every
  // printed angle's exact form, the graph once rather than each tree): a node that two nodes or roots read, other than
  // a number, π, a root of unity, a size or a scalar, is `#k`, defined after the nodes it reads, so the text grows like
  // the graph, not the tree. Past the text budget in the graph's nodes, each root's text() (Budget.h's marker).
  struct SharedText {
    std::vector<std::pair<std::string, std::string>> definitions; // `#k` and its text, each before its first use
    std::vector<std::string> roots;                               // each root's text, in the order given
    // the shared text's size as TextSize counts it: the text budget it needs for every root to print in it
    SaturatingCount size{0};
  };
  [[nodiscard]] SharedText shared_text(std::span<const XId> roots) const;
  // A closed value's real and imaginary parts, real expressions built by its form (ExactParts.cpp): a root of unity
  // e^(2πir) as cos and sin of 2πr, sums, products, quotients, conj, exp, log, square roots and integer powers part by
  // part; nullopt for one it does not read, or where a sign it needs is not decided.
  [[nodiscard]] std::optional<std::pair<XId, XId>> parts(XId z);
  // c with every |z|, arg z and max written by z's parts and every complex form of a real value as its real part: an
  // equal value in real operations, which the decider and the enclosures settle where c's own form leaves a sign or a
  // zero open (arg(2 + e^(2πi/3)) is arccos(√3/2), π/6; Qasm.cpp). A node whose part's sign
  // or order is not decided is kept as written. Each node once, a step each on the meter; its refusal returned.
  [[nodiscard]] std::expected<XId, Error> real_form(XId c);
  // The text's size; past `limit` the tree is a count past it, the sum so far, and the walk stopped (the dag then
  // counts the nodes it visited).
  [[nodiscard]] TextSize text_size(XId c, std::uint64_t limit = UINT64_MAX) const;
  // Reads a closed expression's text (ExactParse.cpp), as text() writes it, through the builders: text(x) reads back
  // as x. error.parse with the offset.
  std::expected<XId, Error> parse(std::string_view text);
  // Its growth (ExactGrowth.cpp), with `logParams` the parameters in an exponent of the program's dimension N (Qubits
  // n's n), so that a polynomial in them is polylog in N; a parameter declared a size (declare_size_params) grows like
  // a size, and any other is not certified either way.
  [[nodiscard]] Growth growth(XId c, const std::set<std::string, std::less<>> &logParams) const;
  // The parameters N is at most polynomial in, or does not read (in no exponent of the program's dimension): growth
  // reads one of them as a size, polynomial in N where it grows. Another parameter outside logParams may be log-scale
  // though logParams does not prove it (Range (2^p − 1): α = p called superpolylog),
  // so it proves no growth. Declared once for the program; none before.
  void declare_size_params(std::set<std::string, std::less<>> params) { size_params_ = std::move(params); }
  // Whether c is at least 0 by its form (ExactByForm.cpp; ExactSignWalk.h, the walk the decider's nonnegative_by_form
  // shares): numbers, π, |x|, widths and counts, a size nondecreasing by its form and at least 0 at the domain's minima
  // (a shape's is at least 1; a size node holds any index polynomial, −2^(2n + 1) among them), and roots, sums,
  // products, quotients, maxima and real powers (a number's or a size's) of such values: no part cancels another.
  [[nodiscard]] bool positive_form(XId c) const;

  struct Node {
    XOp op = XOp::number;
    std::vector<XId> args;
    Rational number;        // a number's value; a root's r
    std::uint32_t leaf = 0; // a size's PolyId, a scalar's ExprId; a sum's kSharedSum where butterfly made it
    [[nodiscard]] auto fields() const { return std::tie(op, args, number, leaf); }
    friend bool operator==(const Node &a, const Node &b) { return a.fields() == b.fields(); }
  };
  static constexpr std::uint32_t kSharedSum = 1;
  [[nodiscard]] bool shared_sum(XId c) const {
    return nodes_[c.value].op == XOp::add && nodes_[c.value].leaf == kSharedSum;
  }
  [[nodiscard]] const Node &node(XId c) const { return nodes_[c.value]; }
  // The nodes the compilation made, a development check's aside (ApartTable.h): the report's expressions.
  [[nodiscard]] std::size_t size() const { return nodes_.own().size(); }
  [[nodiscard]] Context &context() const { return ctx_; }
  [[nodiscard]] Formulas &formulas() const { return formulas_; }

  struct Decider; // ExactDecide.cpp: the enclosures' memo

  // ExactAlgebraic.h: the table of algebraic numbers (FLINT's qqbar) that XOp::algebraic nodes name, and the exact
  // facts it decides. A degree is the stencil's, never a size's.
  struct Algebraic;
  [[nodiscard]] Algebraic &algebraic() { return *algebraic_; }
  [[nodiscard]] const Algebraic &algebraic() const { return *algebraic_; }

private:
  Truth equalsOnce(XId a, XId b);
  // Whether two products of nonzero numbers and of numbers' integer powers, one or more of them a power, are one
  // value, by their form (ExactPowerProducts.cpp); nullopt for another shape, or where the decision's allowance ends
  // first. Their quotient is a product of integers' powers, and over a coprime basis of those integers (refined by
  // gcds, as the radicals' basis is: no number is factored) it is 1 exactly where each basis element's exponents add to
  // 0. So 2^1023·2^(K − 1023) is 4^(K/2) whatever K is, by a sum of exponents, where the digits of their difference, K
  // of them, would be asked for.
  [[nodiscard]] std::optional<bool> power_products_equal(XId a, XId b) const;
  // ExactFormal.cpp: whether a and b expand to one polynomial over the rationals in formal indeterminates (each node of
  // no arithmetic, √r·√r = r): equal values; false says nothing.
  [[nodiscard]] bool formally_equal(XId a, XId b);
  // The divisors a fraction of c takes in that this decision has not asked yet, the innermost first: through its
  // sums, products, quotients and whole powers, each quotient's divisor that is no rational number and each base of a
  // power −1, and the divisors inside those.
  [[nodiscard]] std::vector<XId> formal_divisors(XId c);
  // Whether c, as a fraction of two expansions over the divisors this decision has asked (a quotient by one decided
  // not 0 cross-multiplied, by one decided 0 the 0 it is, by one undecided an indeterminate), has a numerator that
  // expands to 0: the value is 0; false says nothing.
  [[nodiscard]] bool formally_zero_as_fraction(XId c);
  Truth lessOnce(XId a, XId b);
  XId make(Node node);
  // pow and pow_open: a rational base's number built only within `bits`, past them the power kept open.
  XId power(XId base, XId exponent, std::uint64_t bits);
  // The forms that read their operand's own structure, which nests as deeply as values do, are steps on one explicit
  // stack (TraversalFrame.h): abs, sqrt and power call one another, log, log_power and log_of_powers do, and angle_of
  // reads factors and bases. The public functions run them (ExactForms.cpp).
  Traversal<XId> abs_step(XId a);
  Traversal<XId> sqrt_step(XId a);
  Traversal<XId> power_step(XId base, XId exponent, std::uint64_t bits);
  Traversal<XId> log_step(XId a);
  Traversal<std::optional<XId>> log_power_step(XId base, XId exponent);
  Traversal<std::optional<XId>> log_of_powers_step(XId a);
  // log_of_powers' reading of f (an inverse where `inverse`), its terms added to `terms`: whether a power was read;
  // nullopt where a factor is no power it takes.
  Traversal<std::optional<bool>> log_terms_step(XId f, bool inverse, std::vector<XId> &terms);
  struct Registered;
  // function and defined: the first registration of a name stands.
  std::uint32_t registered(Registered entry);
  // Charges the arithmetic ExactExprs does on rationals as it folds them, by the numbers' sizes (Cost.h), where it is
  // done: charging a node only for its number would leave a sum or a product of long rationals unmetered.
  void charge(SaturatingCount ops) const;
  // charge, and whether the operation it is for may be carried out: not where the meter refused the charge and the
  // operation is longer than a step. A refused charge is not debited, so an operation done all the same is done
  // for nothing, and again for each caller that asks under a fresh allowance (selection's candidates, one long
  // product each). The operation then has no value and its caller reads the refusal. An operation within a step is
  // done either way: what follows a refusal still gets its small numbers.
  [[nodiscard]] bool charge_taken(SaturatingCount ops) const;
  // split_square of n, charged by its trial divisions and its square test.
  struct Split {
    Integer square;
    Integer free;
  };
  [[nodiscard]] Split split(const Integer &n) const;
  // The operation over its items flattened, its numbers folded and, for a product, its powers of one base merged and
  // its roots folded. A product of a number and a sum it does not share is left whole, `*scaledSum` set (when given),
  // for mul to distribute, so that nothing nary builds calls back into add.
  enum class Numbers : std::uint8_t { folded, opened }; // a product's: mul's, mul_open's
  XId nary(XOp op, std::span<const XId> items, bool *scaledSum = nullptr, Numbers numbers = Numbers::folded);
  // A product's roots of unity multiplied into one, and its square roots of rationals into one (ExactExpr.cpp).
  void fold_roots(std::vector<XId> &factors);
  // mul_open's reading of a product's numbers and open powers of numbers (ExactPowers.cpp), before its powers merge.
  void open_number_powers(std::vector<XId> &factors);
  // A number's positive integer power kept open (pow_open's node) as the number it is, beside a written number of
  // `beside` bits in a sum or a quotient: where the power may be at most a bit longer than that number (its least
  // bits, by its base's, are within `beside` + 1: a number that cancels against a power is within a bit of its
  // length), so that its digits are at most twice those already written and a value beside the same value written out
  // is one number. nullopt for another node, a power surely longer, and one past the bits budget.
  [[nodiscard]] std::optional<Rational> written_power(XId c, std::uint64_t beside);
  // The same for a sum of numbers and of such powers, each alone or times a number, and for one such term: its value.
  [[nodiscard]] std::optional<Rational> written_beside(XId c, std::uint64_t beside);
  // exp(2πi·r), r taken in [0, 1), as whether it is negated and at most one root of a turn in (0, 1/2), made without
  // a product: root's and fold_roots' one reading. A half turn is −1 alone; past it, −1 and the root of r − 1/2
  // (r = 3/4: negated, root(1/4)).
  struct UnitRoot {
    bool negated = false;
    std::optional<XId> root;
  };
  UnitRoot unit_root(const Rational &r);
  // quotient's: a and b with the factors they share, if decided nonzero, taken out; none where they share none.
  std::optional<std::pair<XId, XId>> cancel_common(XId a, XId b);
  // is_zero as the domain decides it (ExactDecide.cpp): an open value is 0 nowhere where its range excludes 0, a square
  // root where its radicand's does. The cancellations' question (x·(1/x), x / x, a factor both sides of a quotient
  // share), asked of a factor met on both sides; not is_zero's, which every comparison of two values asks.
  Truth is_zero_on_domain(XId c);
  // n's operation rebuilt on the operands `args` through its builder, so that what folds folds; `self` for a leaf; a
  // power made as `powers` says (at()'s mode) (ExactAt.cpp); the error of a host's function that found a fault (call).
  std::expected<XId, Error> rebuilt(const Node &n, std::span<const XId> args, XId self,
                                    Powers powers = Powers::numbers);
  // −a where a is negative by its form: a negative number, a product led by one, or a quotient of such (ExactTrig.cpp).
  std::optional<XId> negated_by_form(XId a);
  // ExactRadicals.cpp: whether c, made of rationals, sums, products, quotients by rationals, natural powers and square
  // roots of nonnegative rationals, is 0, by its form over a coprime basis of its radicands; nullopt for another value,
  // or a form past the budget's nodes in terms or its bits in a coefficient.
  [[nodiscard]] std::optional<bool> radical_zero(XId c);
  // ExactTower.cpp: the same for nested roots (√(3 + 2√2)), in a tower of quadratic extensions each adjoined after
  // deciding the radicand no square in the field, so that 0 is an element's zero coordinates; nullopt past the tower's
  // degree (Budget::value_size) or the meter, for a root of an undecided sign, or another kind of value.
  [[nodiscard]] std::optional<bool> tower_zero(XId c) const;
  [[nodiscard]] std::optional<bool> towerAnswer(XId c) const;
  // ExactSmall.cpp: the sign of a closed real value reading open powers r^k of one rational r (pow_open: past the
  // enclosures' bits), by its expansion in t = min(r, 1/r): terms c·t^e with small closed coefficients and a bounded
  // rest, the leading cluster deciding, the exponents compared and never expanded (polylog in them); 0 where its terms
  // cancel exactly; nullopt where it reads another open power, an operation the expansion does not take, or no cluster
  // decides. A recipe of its own (detail::decided_within).
  std::optional<int> small_sign(XId c);
  // c where a = c·b by their forms, c rational (ExactForms.cpp).
  std::optional<Rational> ratio(XId a, XId b);
  // The terms c·log q of e, c and q > 0 rational (ExactForms.cpp).
  [[nodiscard]] std::optional<std::vector<std::pair<Rational, Rational>>> logs_of(XId e) const;
  // The terms c*log(a), c rational; the caller decides the arguments' signs and whether it can use their values.
  [[nodiscard]] std::optional<std::vector<std::pair<XId, Rational>>> log_terms(XId e) const;
  // The same value with its exact zeros written 0 for a decimal boundary, through its existing operations: a sum of
  // logarithms certified 0, and an operand of an operation of no arithmetic (√, |·|, max, a power, …) that is 0 by its
  // expansion. Selection's zero decisions keep their own contract. nullopt if this comparison's meter refuses the work,
  // or where a host function it calls again finds a fault (then kept as host_fault()).
  std::optional<XId> with_exact_zeros(XId c);
  // Whether a sum of rational multiples of rationals' logs is 0: Π q^(D·c) = 1 (ExactDecide.cpp).
  std::optional<bool> log_zero(XId c);
  // Π q^c where e is Σ c·log q for rationals c and q > 0 (ExactForms.cpp).
  std::optional<XId> powers_of_logs(XId e);
  // A size as the sum of its terms, a number times each monomial's size (ExactForms.cpp).
  XId size_terms(PolyId p);
  // A nonzero value's angle mod 2π, turn·π + rest with rest real by its form, by its factors (ExactForms.cpp: arg);
  // an algebraic factor's turn only `near` the real axis. nullopt where a factor's is not known or a factor may be 0.
  struct Angle {
    Rational turn;
    XId rest;
  };
  std::optional<Angle> angle_of(XId f, bool near);
  Traversal<std::optional<Angle>> angle_step(XId f, bool near);
  // Whether a size polynomial (its negation, where `negated`) is proved superpolylog: every coefficient positive, and a
  // monomial reading a parameter declared a size (declare_size_params), or a prime's power to an exponent with a
  // parameter at a positive coefficient.
  [[nodiscard]] bool superpolylog_size(PolyId p, bool negated = false) const;
  // Whether p is monotone in each parameter by its form, nondecreasing for `sign` 1 and nonincreasing for −1 (every
  // non-constant term's coefficient of that sign, each factor a parameter or a prime's power to a nondecreasing
  // exponent), its parameters set in `at` to their domain minima.
  [[nodiscard]] bool monotone(PolyId p, int sign, Assignment &at) const;
  // p's least value on the domain where it is nondecreasing by its form (`sign` 1), its greatest where nonincreasing
  // (−1): its value at the minima, a prime's power there past an enclosure's precision taken below its value (a bound
  // beyond the end: 3^N at N ≥ 2^20 is at least 3^512), so that no number grows with a parameter's value.
  [[nodiscard]] std::optional<Rational> extreme_size(PolyId p, int sign) const;
  // c's range on the domain by its form, each end a bound at every point of it, or none: a number [v, v]; a size its
  // extreme_size ends; sums and products of ranges (a product's factors each of one sign, or a number); a natural power
  // by its base's ends raised (an even power of a base across 0, real by a known end, at least 0; a base with no known
  // end, which may be complex, gives none); 1 below a power of a base at least 1 to an exponent at least 0; |x| and
  // maxima by their operands'. Each node once (rangeMemo_; an
  // expression is a DAG), an answer that read a value a scope refused not kept (form_memo's rule).
  [[nodiscard]] Range range_by_form(XId c) const;
  // A size polynomial's range (range_by_form's for a size): its number where it is one; its least or greatest value
  // where monotone; else, where `decided`, 0 where the domain's decider signs it.
  [[nodiscard]] Range size_range(PolyId p, bool decided) const;
  // Whether x is built of numbers and sizes by sums and products alone (1 + N, 2·N·M), read from its nodes' kinds
  // (nothing is made), and x as one size polynomial then; each node once (`known`, `made`).
  [[nodiscard]] bool sizes_alone(XId x, std::unordered_map<std::uint32_t, bool> &known) const;
  [[nodiscard]] std::optional<PolyId>
  size_polynomial(XId x, std::unordered_map<std::uint32_t, std::optional<PolyId>> &made) const;
  // A term of a sum taken apart, with its sign: its factors built of numbers and sizes alone, and its other factors in
  // id order.
  struct SumTerm {
    XId term;
    int sign;
    std::vector<XId> sizes;
    std::vector<XId> others;
  };
  [[nodiscard]] SumTerm sum_term(XId term, int sign, std::unordered_map<std::uint32_t, bool> &ofSizes) const;
  // The range of a sum of terms: their ranges added; and, for an end those leave open, terms that are size polynomials
  // times the same other factors read as one term, whose range is its own (the ranges of N + 1 and of −N, added, say
  // nothing of their sum 1; (N + 1)·log 3 − N·log 3 is log 3). Joined only where such terms are open at opposite ends
  // (only those can cancel), the joined polynomial's range by its number or its monotone form alone: no decision is
  // asked for it, and no expression is made.
  // `rangeOf` gives the range of a term and of each of its other factors.
  [[nodiscard]] Range sum_range(std::vector<SumTerm> terms, FunctionRef<Range(XId)> rangeOf) const;
  // The range of a − b, by sum_range over a's terms and b's negated: no difference is built.
  [[nodiscard]] Range difference_range(XId a, XId b) const;
  // m at least 1 at every point of the domain, by its form (range_by_form): a modulus whose remainder is in [0, m).
  [[nodiscard]] bool at_least_one(XId m) const;
  // Whether a sum of widths (growth_of_widths) holds a negative number.
  [[nodiscard]] bool below_zero(XId e) const;
  // Whether a size polynomial is at least 0 by its form: some term, nondecreasing, and at least 0 at the minima.
  [[nodiscard]] bool positive_size(PolyId p) const;
  // Whether c is bounded below by a positive constant by its form, eventually (growth's products: a factor of class
  // constant may still go to 0): a positive number, π, a nondecreasing size above 0 at the minima or growing,
  // products and roots of such, and sums at least 0 with such a part.
  [[nodiscard]] bool bounded_below(XId c) const;
  // Whether |c| is at least a positive constant wherever c is not 0, by its form (numbers, integer sizes, products and
  // roots of such, a sum of parts at least 0 with one positive everywhere or each such): what an upper bound needs of a
  // denominator, a log's argument or a negative power's base, where bounded_below's "eventually" holds only as each
  // parameter grows (n + (1/2)^p is (1/2)^p along n = 0).
  [[nodiscard]] bool bounded_away(XId c) const;
  // Whether a polynomial is proved to grow with a parameter: every term but the constant a positive coefficient times
  // parameters and powers whose exponents grow, one term at least (n - 5 div(n, 5), n mod 5, does not).
  [[nodiscard]] bool grows_in_a_parameter(PolyId e) const;
  // Whether an exponent grows at least linearly in a parameter: such a size, a maximum with one item that does, or a
  // positive sum or product with one part that does.
  [[nodiscard]] bool grows_linearly(XId e) const;
  // Whether a scalar formula reads no parameter and no variable, nor a table whose entries might: a value no target
  // size changes.
  [[nodiscard]] bool fixed_formula(ExprId f) const;
  // growth(), each node once (a DAG walked as a tree is exponential in its sharing), and its negation's.
  // The form predicates' answers by node (bounded_below, bounded_away, grows_linearly, below_zero), each a function of
  // the node and the domain alone, so a DAG is walked once however many growth rules ask. An answer that read a least
  // value a scope refused is not kept: it is the scope's, not the node's, as Journaled.h keeps no refusal.
  enum class FormPredicate : std::uint8_t { bounded_below, bounded_away, grows_linearly, below_zero };
  [[nodiscard]] bool form_predicate(FormPredicate which, XId root) const;
  // A size polynomial's two bounds (size_bound): the class of its magnitude (an upper bound on |p|, or superpolylog
  // where superpolylog_size proves it), and whether log₂|p| is at most polylog.
  struct SizeBound {
    Growth magnitude = Growth::constant;
    bool bits = true;
  };
  struct GrowthMemo {
    std::map<std::uint32_t, Growth> of;
    std::map<std::uint32_t, Growth> negated;
    std::map<std::uint32_t, bool> logOf;                   // log_of's
    std::map<std::uint32_t, SizeBound> sizes;              // size_bound's, by polynomial
    std::map<std::uint32_t, std::optional<Growth>> widths; // growth_of_widths'
  };
  [[nodiscard]] Growth growth_at(XId c, const std::set<std::string, std::less<>> &logParams, GrowthMemo &memo) const;
  // Whether log₂|e| is at most polylog: e's class at most polylog; a closed size (no free variable, each bound one
  // bound in it) whose bits size_bound proves; a power of such a base to an exponent at most polylog (at least 0 by its
  // form, or a base bounded below or fixed); a quotient of such by a value at least 1 or bounded below; a remainder
  // by such a modulus at least 1; a sum, product, max, |·|, √ or mod of such.
  [[nodiscard]] bool log_of(XId e, const std::set<std::string, std::less<>> &logParams, GrowthMemo &memo) const;
  // A size's bounds by its terms' factors: |Σ| at most k times the largest term, |Π| the factors' product, log₂ of
  // them at most log₂ k plus the largest, and the sum. A parameter: polylog where log-scale (logParams), its bits
  // always (N^k: k·log₂ N). A bound variable: no class, its bits by its binder's extent, which that binder's own case
  // bounds (log_of reads only closed sizes). A power b^e of a prime or a parameter b: a constant for a number e (a
  // prime's power is a number; a parameter's has a number exponent only below 0, at most 1), its bits |e|·log₂ b. An
  // operation: by its arguments'.
  // A formula's mod not folded by its residue is a − m·(a div m) and its xor a + b − 2·(a & b) (Unfold.cpp), so the
  // bits and magnitude of a count reading them are bounded, not uncertified (a modular adder's k mod M, a shift by
  // n div 2). Each size once: a chain of remainders reads its quotients again.
  [[nodiscard]] SizeBound size_bound(PolyId p, const std::set<std::string, std::less<>> &logParams,
                                     GrowthMemo &memo) const;
  // The class of −c by its form, which |c| has where c's own is not certified (|−σ²N² − r| grows as σ²N² + r): a sum's
  // parts' negations, a product with one negative number among its factors as the product with that number's
  // negation, a size with every coefficient negative as its negation; any other value's class where it bounds a
  // magnitude (constant or polylog), else not certified.
  [[nodiscard]] Growth negated_growth(XId c, GrowthMemo &memo) const;
  // An exponent of numbers, widths w(m) and number multiples of them, summed: the worst growth of its sizes m (c to it
  // grows as a product of the m to constant powers); nullopt for any other exponent.
  [[nodiscard]] std::optional<Growth> growth_of_widths(XId e, GrowthMemo &memo) const;
  // ExactScalarForm.cpp: scalar()'s translation, as steps on one explicit stack (formulas nest as deeply as
  // kMaxFormulaDepth); an Index or a Value linear in the innermost binder's variable as its slope and intercept (closed
  // parts); and a geometric sum's closed form. A formula with no operand to translate is a leaf, made without a step
  // (scalar_leaf); scalar_of asks for a formula's form as scalar() does (kept, a leaf's, or its step's).
  std::optional<XId> scalar_leaf(ExprId f);
  auto scalar_of(ExprId f);
  Traversal<XId> scalar_form_step(ExprId f);
  Traversal<std::optional<std::pair<XId, XId>>> linear_in_bound_step(ExprId e);
  Traversal<std::optional<XId>> geometric_sum_step(const Formula &s);
  // c's text at the precedence `level`; a node `names` holds as its name, but for c itself where `own`.
  [[nodiscard]] std::string text_at(XId c, int level, const std::map<std::uint32_t, std::string> *names = nullptr,
                                    bool own = false) const;
  [[nodiscard]] SaturatingCount text_own(XId c) const; // c's own text, without its arguments'
  [[nodiscard]] SaturatingCount text_tree(XId c, std::map<std::uint32_t, SaturatingCount> &memo,
                                          std::uint64_t limit) const;
  Decider &decider();
  RotationClass rotation_by_enclosure(XId angle);
  std::optional<XId> collect_angle_terms(XId angle);

  Context &ctx_;
  Formulas &formulas_;
  detail::Journaled<std::map<std::uint32_t, XId>> conjugates_; // conj's answers, a check's forgotten (ApartTable.h)
  // The nodes by hash, a development check's kept apart (ApartTable.h): a node stays where it is made, so a reference
  // survives building.
  detail::ApartTable<Node> nodes_{"exact expressions"};
  // at()'s values, by point: the names (their found bounds left out) and the way powers are made, then by node.
  struct ValuesAt {
    Names names;
    Powers powers;
    std::unordered_map<std::uint32_t, XId> values;
  };
  std::deque<ValuesAt> valuesAt_;
  std::unordered_map<std::string, std::vector<std::size_t>> valuesAtByParams_; // its points, by parameters' text
  detail::ApartTable<char> closed_{"exact expressions"}; // by the node's id: no size or scalar leaf below
  std::unique_ptr<Decider> decider_;
  std::unique_ptr<Algebraic> algebraic_;
  mutable std::shared_ptr<void> tower_; // the tower of square roots, kept across decisions (ExactTower.cpp)
  mutable std::map<std::uint32_t, std::optional<bool>> towerMemo_; // tower_zero's answers, a refusal too
  struct Registered {
    std::string name;
    Function f; // an integer function's (function), else empty
    Growth growth;
    Enclose enclose; // a defined real value's (defined), else empty
    ArgumentText argument_text = nullptr;
  };
  std::vector<Registered> functions_;
  std::set<std::string, std::less<>> fixed_tables_; // declare_table's, the tables of fixed entries
  std::set<std::string, std::less<>> size_params_;  // declare_size_params'
  mutable std::map<std::pair<FormPredicate, std::uint32_t>, bool> formMemo_; // form_memo's
  mutable std::uint64_t refusedLeast_ = 0;                                   // extreme_size's answers a scope refused
  mutable std::map<std::uint32_t, Range> rangeMemo_;                         // range_by_form's, by node
  std::map<std::pair<std::uint32_t, std::vector<Integer>>, Integer> calls_;  // each call folded, by its arguments
  std::optional<Error> host_fault_;                                          // host_fault()
  std::map<std::uint32_t, XId> realForms_; // real_form's, kept across calls: angles share their graph
  std::map<std::uint32_t, XId> normalizedAngleTerms_;
  std::map<std::uint32_t, XId> collectedAngles_;
  std::map<std::uint32_t, RotationClass> rotationClasses_;
  std::map<std::uint32_t, XId> scalarForms_; // scalar()'s, by formula
};

} // namespace marble::math
