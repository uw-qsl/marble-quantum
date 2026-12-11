#pragma once

// The exact denotation of a formula tree at a point: an index formula's integer (or a tuple of them), a scalar
// formula's closed exact expression (ExactExpr.h), which carries the language's conventions. Every name is given a
// value: the parameters, the free variables, the consts and the tables. These are the values lowering writes into a
// circuit and the compiler's own checks compare with; the front end's evaluator stays the tests' oracle.
//
// A sum or a product is its closed form at the point where it has one (Denoter::closedBinderStep, ExactBinders.h), its
// work polylog in its extents' values: a body that reads none of the binder's variables, a sum of a polynomial body by
// its canonical form (Denoter::closedSumStep: Faulhaber's sums close it, so k nested sums over Range 2 of a₀ + … +
// a_{k−1} cost work polynomial in k, not their 2^k points), and a body of one variable read in pieces of its range, on
// each of which its form is proved. The points no closed form takes are visited, each value charged to the
// compilation's meter. Every reading runs on one explicit stack (TraversalFrame.h): no nesting of formulas or table
// entries exhausts the native stack.

#include <cstdlib> // before unordered_dense.h, which calls abort where exceptions are off
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"
#include "marble/math/Integer.h"
#include "marble/math/OpenInteger.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {

// An index value: an integer, or a tuple of them (a variable over several axes, a tuple formula).
using IndexValue = std::vector<Integer>;

class Denoter {
public:
  // Charged to the meter of exprs' Context. `names` must outlive the Denoter.
  Denoter(ExactExprs &exprs, const Names &names, Powers powers = Powers::numbers)
      : exprs_(exprs), names_(names), powers_(powers) {}

  // The free variables' values, by name: each a tuple, one integer for a variable over one axis.
  using Variables = std::map<std::string, IndexValue, std::less<>>;

  // An index formula's value. error.misuse for a name that has no value; the meter's refusal past its work.
  std::expected<IndexValue, Error> index(ExprId e, const Variables &variables);
  // A scalar formula's value (an index formula's, embedded), a closed expression.
  std::expected<XId, Error> scalar(ExprId e, const Variables &variables);
  // scalar's value where every sum and product it reads has its closed form (closedBinderStep); nullopt where one would
  // have its points visited, none of which is: a size's isum and iprod are read so, and by the evaluator where they
  // decline (ExactAt.cpp).
  std::expected<std::optional<XId>, Error> closedScalar(ExprId e, const Variables &variables);
  // An index table's entry at `at`, 0 where `at` is not a value of its shape: what a size's lookup reads
  // (Context::evaluate's TableLookup).
  std::expected<Rational, Error> lookup(std::string_view table, std::span<const Integer> at);

private:
  struct Frame {
    const Variables *variables = nullptr;
    std::vector<IndexValue> bound; // the binders' values, innermost last
  };
  // The evaluation runs on one explicit stack (TraversalFrame.h), so that no nesting of formulas, binders or table
  // entries exhausts the native stack: each operation below that reads another formula is a step (a coroutine), which
  // asks another step for its answer with co_await, and the binder engine's steps (BinderForms) share the stack. A
  // request (ExactEvalRequests.h) is how a step asks for a node's value: a leaf's (a literal, a parameter, a
  // variable) is known at once, with no frame; any other node's is its step's.
  template <class Value> using Step = Traversal<std::expected<Value, Error>>;

  // An index formula's value at the point, the ONE implementation of an index's arithmetic: each component its
  // digits, or kept open where a power in it is longer than a power is written out to here (pow_open's bits where
  // the Denoter keeps powers open, a number's bits otherwise). Sums, products, powers, shifts up, quotients, residues
  // and comparisons are of those values (OpenIntegers), decided from their forms, so that no reader writes a long
  // power another keeps open. An operation that reads bits (a bit operation, a shift down, a parity, a subscript, an
  // exponent) asks for digits before its operand is made (integer, index), and under it every power and shift is
  // made as its digits directly, as a number is: none is opened and then written out.
  using OpenIndex = std::vector<OpenInteger>;
  // `readsDigits`: the step answers a reader of digits (integer, index), counted in digitsAsked_ by a DigitsAsked its
  // frame holds, from its first statement to its frame's end, however that ends.
  Step<OpenIndex> openIndexStep(ExprId e, Frame &frame, bool readsDigits);
  // A leaf's open value (a variable, an integer, a parameter), read without a frame; nullopt for any other node.
  [[nodiscard]] std::optional<std::expected<OpenIndex, Error>> leafIndex(ExprId e, const Frame &frame) const;
  // The one integer of an index value; misuse for a tuple.
  static std::expected<OpenInteger, Error> oneInteger(std::expected<OpenIndex, Error> value);
  // The digits of a value made for a reader of digits: nothing is kept open under one.
  static std::expected<Integer, Error> digitsOf(const OpenInteger &value);
  // Requests (ExactEvalRequests.h): openIndex's value, its one integer (openInteger), and the same for a reader of
  // digits (index, integer: the Denoter answers a reader of digits while the step runs).
  auto openIndex(ExprId e, Frame &frame);
  auto openInteger(ExprId e, Frame &frame);
  auto index(ExprId e, Frame &frame);
  auto integer(ExprId e, Frame &frame);
  // The digits of an operand already read: its own where it is written, read again for a reader of digits where
  // it was kept open. An operand is read once: a nest of quotients costs its depth, not 2^depth.
  auto digitsOrRead(const OpenInteger &value, ExprId e, Frame &frame);
  // integer's request, its answer `known` where it is in hand.
  auto integerUnlessKnown(ExprId e, Frame &frame, std::optional<std::expected<Integer, Error>> known);
  // Whether a value kept open is proved more than any count of points or steps (2^64), by its enclosure: 2^n at
  // n = 2^20 is; a difference of long powers that cancel is not, and is read by its digits.
  bool pastEveryCount(const OpenInteger &value);
  // Whether a power of `bits` bits is ExactExprs' to make (power) and not written as digits here: one longer than
  // pow_open writes out, unless digits are asked for.
  [[nodiscard]] bool keptOpen(SaturatingCount bits) const;
  // e mod m for an index formula e and m != 0, in [0, |m|): through sums, products, negations and powers by their
  // residues (a power by modular exponentiation, its work in the exponent's bits: 2^(2^30) mod 3 builds no number of
  // 2^30 bits), any other node by its value (ExactResidue.cpp).
  Step<Integer> residueStep(ExprId e, const Integer &m, Frame &frame);
  // phase(e, m) = exp(2πi·e/m) for index formulas e and m, symbolic before digits: its turns e/m up to whole turns by
  // e's residue where m is a number, and by e's 2-adic reading where m is a power of 2 past the bits budget, so that
  // neither is built as a number of its own size (phase(3^n·2^n·i, 2^(n + 5)) at n = 2^100 turns by
  // (3^n·i mod 32)/32); where those turns need more bits than the budget and 0 ≤ e < m, e/m kept open
  // (phase(2^n·i + 1, 2^(n + 3)) turns by i/8 + 2^(−n−3)); 1 where m is 0; past these, e/m by their values
  // (ExactScalar.cpp).
  Step<XId> indexPhaseStep(ExprId e, ExprId m, Frame &frame);
  Step<XId> scalarStep(ExprId e, Frame &frame);
  // A leaf's value as a scalar (a number, i, π, a const, an index leaf as a value), without a frame; nullopt for any
  // other node.
  std::optional<std::expected<XId, Error>> leafScalar(ExprId e, const Frame &frame);
  // scalarStep's request.
  auto scalar(ExprId e, Frame &frame);
  // An index formula used as a value: its open value's expression (openInteger), so that a power past the bits
  // budget stays open instead of being refused as a number (2^(2^N·i) at N = 24 would have 2^24 bits). A request.
  auto indexAsValue(ExprId e, Frame &frame);
  // A power formula's base and exponent as values, unbuilt: an index exponent as its integer, else its value;
  // nullopt for another formula, or an index's power to a negative exponent (whose value is the index's).
  // Its power is built by `power`, or its log taken as t·log b without it (ExactExprs::log_power).
  struct PowerParts {
    XId base;
    XId exponent;
  };
  Step<std::optional<PowerParts>> powerPartsStep(ExprId e, Frame &frame);
  Step<XId> bracketStep(const Formula &f, Frame &frame);
  // ExactEvalNumbers.cpp, the integer operations of numbers: floor(Re x) of a closed value, exact,
  // refused where it is not decided; a div m of numbers, floor(Re(a / m)); a lookup's subscripts as integers, nullopt
  // where one is no integer (the lookup is 0); a mod m of numbers, a - m (a div m); a comparison of numbers, by their
  // real parts.
  Step<Integer> dividedStep(ExprId a, ExprId m, Frame &frame);
  Step<std::optional<IndexValue>> subscriptsStep(std::span<const ExprId> args, Frame &frame);
  Step<XId> remainderStep(ExprId a, ExprId m, Frame &frame);
  Step<bool> comparedStep(FormulaOp op, ExprId a, ExprId b, Frame &frame);
  [[nodiscard]] std::expected<IndexValue, Error> variable(const Formula &f, const Frame &frame) const;
  [[nodiscard]] std::expected<Integer, Error> param(std::string_view name) const;
  // The value of the sum e at the point, where e reads no binder around it, is built of the ring's operations on
  // literals, parameters and variables and of sums over extents of literals and parameters (Faulhaber's sums close
  // it), and its points are more than its formula's nodes (the cheaper way): its canonical form, every parameter and
  // free variable given its value. nullopt for any other sum (a bracket, a residue, a lookup: its canonical form would
  // keep an atom the evaluation does not take), whose points are then visited. A refusal of the canonical form's work
  // is returned.
  // Its value as an exact expression, its powers kept open as the Denoter's Powers say (ExactExprs::size_at).
  Step<std::optional<XId>> closedSumStep(ExprId e, Frame &frame);
  // The sum or product e in closed form at the point, its work polylog in its extents' values (ExactBinders.cpp): a
  // body that reads none of the binder's variables (E·v, v^E), closedSum, then a body of one variable read in pieces.
  // nullopt where none applies: its points are then visited (pointsStep).
  Step<std::optional<XId>> closedBinderStep(ExprId e, Frame &frame);
  friend class BinderForms; // ExactBinders.h: closedBinderStep's reading of a body in pieces
  // The product e's residue modulo m ≥ 2 where one of its factors is a multiple of m at some point of its range: 0;
  // its body's form on the range s·k + t, s = ±1, so that its factors are consecutive integers (ExactBinders.cpp).
  // nullopt otherwise: the product's digits are made, as before (ExactResidue.cpp).
  Step<std::optional<Integer>> productResidueStep(ExprId e, const Integer &m, Frame &frame);
  // The extents of a binder whose points are visited, each point in order, the last axis fastest (nextPoint): read,
  // and their points checked against the work left before any is visited; nullopt where its shape is empty (no point).
  Step<std::optional<IndexValue>> pointsStep(const Formula &binder, Frame &frame);
  // The point after `at` in a shape of `extents`; false after the last (a shape of no axis, Unit, has one point).
  static bool nextPoint(IndexValue &at, const IndexValue &extents);
  // The entry of a table at `at`, or nullptr when `at` is not a value of its shape (the lookup is then 0).
  [[nodiscard]] std::expected<const ExprId *, Error> entry(std::string_view table, const IndexValue &at) const;

  // A table's entry being read on the way to the value asked for: entered where a lookup reads it, left when its value
  // is made (the end of the frame that reads it, however it ends). An entry read again while it is read is a table
  // whose entry reads itself, which the C++ interface allows (the compiler's verifier refuses such a table) and which
  // has no value: its read is refused (readsItself), not visited again for ever.
  struct ReadEntry {
    const ExprId *slot;
    bool scalar; // read by a scalar lookup ({}), else by an index one ([])
  };
  class EntryRead {
  public:
    EntryRead(Denoter &denoter, ReadEntry read);
    EntryRead(const EntryRead &) = delete;
    EntryRead &operator=(const EntryRead &) = delete;
    ~EntryRead();

  private:
    Denoter &denoter_;
  };
  // The refusal of a read of `read` while it is being read, naming the entries from it to its read again; none where
  // it is not being read.
  [[nodiscard]] std::optional<Error> readsItself(const ReadEntry &read) const;
  // `read`'s table and subscripts, as a lookup writes them: t[0, 1], s{2}.
  [[nodiscard]] std::string entryText(const ReadEntry &read) const;

  // base^k as the Denoter's Powers make it
  XId power(XId base, XId exponent) {
    return powers_ == Powers::open ? exprs_.pow_open(base, exponent) : exprs_.pow(base, exponent);
  }

  ExactExprs &exprs_;
  const Names &names_;
  Powers powers_;
  // the readers of digits now being answered (integer, index: counted while their steps' frames live), nested
  unsigned digitsAsked_ = 0;
  bool closedOnly_ = false; // closedScalar's reading: a binder no closed form takes declines it (pointsStep)
  bool declined_ = false;   // and one did
  // the table entries being read (EntryRead), the outermost first, and the same by slot
  std::vector<ReadEntry> entriesRead_;
  ankerl::unordered_dense::set<const ExprId *> entriesBeingRead_;
  // While it lives, closedScalar's reading (closedOnly_); then as it was before, however it ends.
  class ClosedOnly {
  public:
    explicit ClosedOnly(bool &closed) : closed_(closed), outer_(closed) { closed_ = true; }
    ClosedOnly(const ClosedOnly &) = delete;
    ClosedOnly &operator=(const ClosedOnly &) = delete;
    ~ClosedOnly() { closed_ = outer_; }

  private:
    bool &closed_;
    bool outer_;
  };

  // While it lives, the Denoter answers a reader of digits (a bit operation, a subscript, an exponent), where `asked`.
  class DigitsAsked {
  public:
    DigitsAsked(unsigned &readers, bool asked) : readers_(readers), asked_(asked) { readers_ += asked_ ? 1 : 0; }
    DigitsAsked(const DigitsAsked &) = delete;
    DigitsAsked &operator=(const DigitsAsked &) = delete;
    ~DigitsAsked() { readers_ -= asked_ ? 1 : 0; }

  private:
    unsigned &readers_;
    bool asked_;
  };
  // While it lives, values are read as they are, whatever reader of digits waits above: a scalar's value under a bit
  // operation (((2^n + 1/2) div (2^m + 1/2)) & 1 reads its quotient's operands as values, its floor as the digit).
  class ValuesRead {
  public:
    explicit ValuesRead(unsigned &readers) : readers_(readers), asked_(readers) { readers_ = 0; }
    ValuesRead(const ValuesRead &) = delete;
    ValuesRead &operator=(const ValuesRead &) = delete;
    ~ValuesRead() { readers_ = asked_; }

  private:
    unsigned &readers_;
    unsigned asked_;
  };
};

} // namespace marble::math
