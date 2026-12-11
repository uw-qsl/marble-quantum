#pragma once

// The one symbolic step list: what a construction's circuit, written in CircuitWords.h's verbs, is interpreted into,
// and what a node with parts is built from. It replaces RegisterSequence and steps_on_whole_registers (the leaf step
// lists) and K9's CircuitStep (the node step list): one list whose operands are EXACT VALUES.
//
// - A step is a kind (an entry of a table of functions: how it is priced, written, inverted, checked) and its
//   operands: qubits as spans of registers with exact starts and widths, exact values, a condition, nested blocks, a
//   part. A leaf's operands are formulas in the sizes; a node's happen to be numbers. Nothing is evaluated at a size
//   while the list is built or priced.
// - Priced ONCE, exactly and symbolically, into a select::Inventory (formulas in the sizes) by the kinds' lemmas; what
//   no lemma prices exactly is a STOP naming the header and the construct, never a bound.
// - Written at each target size: every value is evaluated where written (countAt), the kinds call their gadgets.
// - A part (a child's circuit, a class's selected circuit) is a child frame: the resumable writer stops at it with the
//   wires it runs on, so a node's coroutine writer co_awaits it and a leaf's writer calls it.
//
// Verbs become steps through ONE table of verb forms (StepVerbs.cpp): for each node of the circuit term, the forms of
// its verb are asked; exactly one must accept. A family's emission is a form (a general shape of a verb, never a
// family's name) and, where its gadget has no kind yet, a kind.

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "Construct/ChildCircuit.h"
#include "Construct/Construction.h"
#include "Construct/Dense.h"
#include "Construct/StatePreparationTerms.h"
#include "Construct/StateTerm.h"
#include "Normalize/Declarations/DeclarationTerms.h"
#include "Select/Inventory.h"
#include "Select/SearchOutcome.h"
#include "marble/Circuit/Builder.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct::declaration {
class FoundValue;
} // namespace marble::construct::declaration

namespace marble::construct::steps {

// ---------------------------------------------------------------------------------------------------------------
// Operands
// ---------------------------------------------------------------------------------------------------------------

// An exact value: a number or a formula in the sizes (and in the indices bound by enclosing steps). Evaluated only
// where written.
using Value = math::XId;

// A register the steps act on: the entry's input (its columns), its output (its rows), or a fresh register.
struct Slot {
  std::uint16_t id = 0;
  [[nodiscard]] static constexpr Slot input() { return {0}; }
  [[nodiscard]] static constexpr Slot output() { return {1}; }
  // Fresh registers are numbered from 2 in the order the list opens them.
  [[nodiscard]] static constexpr Slot fresh(std::uint16_t opened) { return {static_cast<std::uint16_t>(2 + opened)}; }
  // An enclosing family's index register, the k-th name of StepList::families(), resolved where written.
  [[nodiscard]] static constexpr Slot family(std::uint16_t k) { return {static_cast<std::uint16_t>(0x8000U + k)}; }
  [[nodiscard]] constexpr bool isFamily() const { return id >= 0x8000U; }
  friend bool operator==(Slot, Slot) = default;
};

// `width` qubits of one register from `start`, lowest first.
struct Span {
  Slot slot;
  Value start;
  Value width;
  friend bool operator==(const Span &, const Span &) = default;
};

// A list of qubits: spans joined, the first lowest (joined({...})). Most operands are one span.
struct Wires {
  llvm::SmallVector<Span, 1> spans;
  friend bool operator==(const Wires &, const Wires &) = default;
};

// An index bound by an enclosing repeat or for_each_value_of: an exact variable that values in the body may read.
// Priced symbolically (a summation lemma sums a group whose value reads it); written once per value.
struct Binder {
  std::uint32_t id = 0;
  Value variable;
  friend bool operator==(const Binder &, const Binder &) = default;
};

// One test on qubits' values. A condition is tests joined by all (&&) or by any (||); a test may be negated.
struct Test {
  enum class Kind : std::uint8_t {
    one,          // the one qubit of `wires` is 1
    equals,       // value of wires == values[0]                  (K9: whenCode)
    oneOf,        // value of wires is one of values              (K9: whenOneOf, through one flag)
    atLeast,      // value of wires >= values[0]
    atLeastWires, // value of wires >= value of other
    inRange,      // values[0] <= value of wires < values[1]
  };
  Kind kind = Kind::one;
  Wires wires;
  llvm::SmallVector<Value, 2> values;
  std::optional<Wires> other;
  bool negated = false;
  friend bool operator==(const Test &, const Test &) = default;
};

struct Condition {
  llvm::SmallVector<Test, 1> tests;
  bool any = false; // the tests joined by || (else by &&)
  friend bool operator==(const Condition &, const Condition &) = default;
};

// A Boolean test of one coordinate (a diagonal's row), read where the list is built: comparisons of an axis
// of the coordinate with an exact bound, joined by all (&&) or any (||), each node possibly negated; or the parity of
// named bits of the axes; or a test the comparisons decide on every value of the coordinate (`decided`, nothing else
// set). OperandReader::coordinateTest reads it; a family's kind writes it.
struct CoordinateTest {
  std::optional<bool> decided;
  struct Comparison {
    std::uint32_t axis = 0; // of the coordinate's axes, the first 0
    Value bound;
    bool atLeast = true; // holds where (the axis's value >= bound) == atLeast
    friend bool operator==(const Comparison &, const Comparison &) = default;
  };
  struct Node {
    enum class Kind : std::uint8_t { comparison, all, any };
    Kind kind = Kind::comparison;
    bool negated = false;
    std::uint32_t comparison = 0; // Kind::comparison: its index in `comparisons`
    llvm::SmallVector<std::uint32_t, 2> children;
    friend bool operator==(const Node &, const Node &) = default;
  };
  // Bits of an axis that enter a parity: the one at `position`, those of `mask` (a negative mask: every bit from its
  // length on too), or all.
  struct ParityBits {
    std::uint32_t axis = 0;
    std::optional<math::Integer> position;
    std::optional<math::Integer> mask;
    friend bool operator==(const ParityBits &, const ParityBits &) = default;
  };
  // The coordinate's register (lowest first) and its shape.
  Wires wires;
  ShapeType shape;
  std::vector<Comparison> comparisons;
  std::vector<Node> nodes;
  std::uint32_t root = 0;
  // A parity test (no comparisons): holds where the parity of the bits is odd (holdsWhenOdd) or even.
  std::vector<ParityBits> parity;
  bool holdsWhenOdd = false;
  friend bool operator==(const CoordinateTest &, const CoordinateTest &) = default;
};

// ---------------------------------------------------------------------------------------------------------------
// Steps and the list
// ---------------------------------------------------------------------------------------------------------------

struct StepKind;
class StepList;

// A run of steps in order: indices into StepList::steps().
using BlockId = std::uint32_t;

// What a step pays for in the passes of the price (the inventory's groups are appended pass by pass, step by step
// within a pass; this keeps the group orders of both old leaf lists, and K9's canonical node order).
enum class PricePass : std::uint8_t {
  storage,   // fresh registers and their widths (ancillas)
  gates,     // each step's lemma: padding, comparator, a pair of computes counted once, adders, states, gadgets
  grouped,   // states grouped by extent where the list has a part (the old whole-register rule)
  exchanges, // swaps and global phases, in step order
  parts,     // a part's inventory merged (intolerant without outer controls, phased), its claim
};

struct Step {
  const StepKind *kind = nullptr;
  // Qubit operands, in the kind's order.
  llvm::SmallVector<Wires, 2> wires;
  // Exact operands, in the kind's order (a constant, a modulus, an angle, a count, a table's values).
  llvm::SmallVector<Value, 2> values;
  // The condition of a controlled step or of a compute.
  std::optional<Condition> condition;
  // Nested blocks: a controlled step's body; a repeat's body; for_each_value_of's body and its `otherwise`.
  llvm::SmallVector<BlockId, 1> blocks;
  // The index a repeat or for_each_value_of binds in its blocks.
  std::optional<Binder> binder;
  // A part's index in StepList::parts().
  std::optional<std::uint32_t> part;
  // The fresh register a storage step opens or closes.
  std::optional<Slot> slot;
  // A kind's immutable payload compared by value through the kind (a state's table and its angles).
  std::shared_ptr<const void> payload;
  // Written backwards, by the kind's own inverse (the plain adder's 2^w - k, the modular adder's -k, a state's
  // adjoint).
  bool inverse = false;
  // The two halves of a compute_use_uncompute pair: the first prices both (counted once per pair), the second nothing.
  bool pairedWithLater = false;
  bool pairedWithEarlier = false;
  // Whether the controls in force apply (false: uncontrolled(c), or a part written without outer controls).
  bool keepOuterControls = true;
  // A planted fault the kind honours where written (comparator_off_by_one in add, ...).
  std::optional<CompilerFault> fault;
  // Where in the header the verb was written (for stops and internal errors).
  std::source_location source;
  // The record text this step contributes, set by the form that read its operands (a found matrix's or a list's
  // data-dependent text: "LCU per bit", "a box, A ≥ ‖B_p‖", "{n} terms"); derive() joins the fragments.
  std::string description;
  // What joins this step's fragment to the fragment before it (" = ", "; ", "" for a suffix such as " (per value)");
  // the first fragment's joiner is not written.
  std::string joiner = ", ";
  // The form that read the operands proves the list's subnormalization is the largest singular value of its matrix
  // (the list's block is the matrix over α); derive() ORs it into DerivedFacts::sigma1.
  bool sigma1 = false;

  [[nodiscard]] bool operator==(const Step &other) const;
};

// The controls a step is written under, decided ONCE, by one rule that the writer's walk and
// the pricer's walk both apply (Controls::of at each step, Controls::within at each block): `count`, the tests of the
// controlled steps around it in the list; `outerOff`, the controls of the circuit around the list (a square sum's
// branch, an enclosing node's) are off. `uncontrolled(c)` turns every control off for c and for everything inside it
// (count 0, outerOff; a controlled step inside adds its own tests again). Kinds read the controls they are given
// (PriceContext::controls, WriteContext::controls), never Step::keepOuterControls.
struct Controls {
  unsigned count = 0;
  bool outerOff = false;
  // The controls `step` is written under, in a block written under these.
  [[nodiscard]] Controls of(const Step &step) const {
    return step.keepOuterControls ? *this : Controls{.count = 0, .outerOff = true};
  }
  // The controls inside a block whose step adds `tests` controls (a controlled step: one per literal; addedControls).
  [[nodiscard]] Controls within(unsigned tests) const { return Controls{.count = count + tests, .outerOff = outerOff}; }
  friend bool operator==(const Controls &, const Controls &) = default;
};

// What a fresh register is.
struct SlotInfo {
  Value width;
  // Closed by postselect_zero (else returned to 0 by the steps: a temporary).
  bool postselected = true;
  // An entry of with_fresh_qubits' list form: where its width is 0 at a target nothing is declared (its postselect
  // writes nothing). The single-register form declares its register even when empty.
  bool listEntry = false;
  // Postselected where its with_fresh_qubits scope ends (the scope end step) if the steps leave it open: a list entry,
  // or a register a form opened with StepBuilder::open. A single-register scope's register the body does not close
  // stays held to the end (RankOne's register swapped with the output).
  bool closedByScope = false;
  // Where the register lives, decided once (a fresh register moved
  // onto the output IS the output): its qubits [from, from + count) ARE the output's [at, at + count) from where it is
  // opened. Set where a move writes it onto output qubits past the input's (StepBuilder::movedInPlace), or for a whole
  // register moved onto output qubits no step touched (StepBuilder::takeAsOutput: `whole`, every qubit from 0). The
  // writer opens those qubits there (none allocated for them, the move swaps none of them, never postselected); the
  // pricer keeps the register's other qubits only and prices no swap for these.
  struct OnOutput {
    Value from;
    Value count;
    Value at;
    bool whole = false;
    friend bool operator==(const OnOutput &, const OnOutput &) = default;
  };
  std::optional<OnOutput> onOutput;
  friend bool operator==(const SlotInfo &, const SlotInfo &) = default;
};

// The list: steps in an arena of blocks, the fresh registers, the parts, the data register's width. Immutable once
// built; read once for the price and again at each written target. Equal by value (the repeatability check).
class StepList {
public:
  [[nodiscard]] llvm::ArrayRef<Step> steps() const { return steps_; }
  [[nodiscard]] llvm::ArrayRef<BlockId> block(BlockId id) const { return blocks_[id]; }
  [[nodiscard]] BlockId root() const { return root_; }
  [[nodiscard]] llvm::ArrayRef<SlotInfo> fresh() const { return fresh_; }
  [[nodiscard]] llvm::ArrayRef<ChildCircuit> parts() const { return parts_; }
  // The enclosing families whose index registers the list reads (Slot::family(k) names the k-th).
  [[nodiscard]] llvm::ArrayRef<std::string> families() const { return families_; }
  // Steps the framework opens for the whole list (shared registers), written before the root and after it.
  [[nodiscard]] llvm::ArrayRef<BlockId> opening() const { return opening_; }
  [[nodiscard]] llvm::ArrayRef<BlockId> closing() const { return closing_; }
  // The exact parameter's name of a binder (bound in the names where written; one the program does not declare).
  [[nodiscard]] std::string_view binderName(std::uint32_t id) const { return binderNames_[id]; }
  // The found values the steps read.
  [[nodiscard]] llvm::ArrayRef<std::shared_ptr<const declaration::FoundValue>> found() const { return found_; }
  // Widths of the entry's input and output (exact).
  [[nodiscard]] Value inputWidth() const { return inputWidth_; }
  [[nodiscard]] Value outputWidth() const { return outputWidth_; }
  // Whether any step writes the output register (else the writer moves the input onto it: transfer).
  [[nodiscard]] bool touchesOutput() const { return touchesOutput_; }
  // The header's name, for stops and for the derived description.
  [[nodiscard]] std::string_view header() const { return header_; }
  // Where in the root block the input moves onto the output when no step touches the output: after the last step
  // that acts on qubits (before trailing global phases).
  [[nodiscard]] std::size_t transferAt() const { return transferAt_; }

  // Equal by value; a found value is equal to another holding the same object (FoundValue's equality).
  friend bool operator==(const StepList &, const StepList &);

private:
  friend class StepBuilder;
  std::vector<Step> steps_;
  std::vector<llvm::SmallVector<BlockId, 4>> blocks_;
  BlockId root_ = 0;
  std::vector<SlotInfo> fresh_;
  std::vector<ChildCircuit> parts_;
  std::vector<std::string> families_;
  // Steps the framework opened for the whole list (shared registers): written first, closed last.
  std::vector<BlockId> opening_;
  std::vector<BlockId> closing_;
  std::vector<std::string> binderNames_;
  std::vector<std::shared_ptr<const declaration::FoundValue>> found_;
  Value inputWidth_;
  Value outputWidth_;
  bool touchesOutput_ = false;
  std::size_t transferAt_ = 0;
  std::string header_;
};

// ---------------------------------------------------------------------------------------------------------------
// Pricing (once, symbolic) and writing (per size)
// ---------------------------------------------------------------------------------------------------------------

struct StepPrice {
  select::Inventory inventory;
  select::CountClaim claim;
  // A step declined the candidate (PriceContext::decline): it is not offered, as a refused when(); the inventory is
  // empty. `unfinished` keeps the note that a larger budget might offer it.
  std::optional<std::string> declined;
  std::optional<select::NotFinished> unfinished;
};

// The values read at one setting of the binders in scope, with the way their powers are made.
struct PointVisit {
  std::vector<std::pair<std::uint32_t, math::Integer>> bound;
  math::Powers powers = math::Powers::numbers;
  math::PointValues values;
  // The memo for a read at `at` with `made` powers: this visit's where they are its own, else emptied for them.
  [[nodiscard]] math::PointValues *at(llvm::ArrayRef<std::pair<std::uint32_t, math::Integer>> now, math::Powers made) {
    if (powers != made || !std::ranges::equal(bound, now)) {
      bound.assign(now.begin(), now.end());
      powers = made;
      values.clear();
    }
    return &values;
  }
};

// What a kind's price function reads and appends to.
struct PriceContext {
  math::ExactExprs &exact;
  normalize::Queries &queries;
  const StepList &list;
  // The exact widths of the registers (input, output, then each fresh register).
  llvm::SmallVector<Value, 4> widths;
  select::Inventory inventory;
  // Qubits kept beside the data register (each fresh register's width, the padding flags), summed at the end.
  llvm::SmallVector<Value, 4> ancillas;
  // Each step's own temporaries (an adder's carries, a comparator's ladder): the peak is their largest.
  llvm::SmallVector<Value, 4> workspace;
  // States grouped by extent (PricePass::grouped), in first-seen order.
  llvm::SmallVector<std::pair<std::uint32_t, std::int64_t>, 4> groupedExtents;
  // The values read at the binder values being visited (exactValue): what two values of one visit share (a stored
  // value's modulus and its argument) is made once. Emptied when the binder values or the way powers are made change.
  PointVisit visit;
  // The controls the step being priced is written under (Controls; set only by priceStep and
  // the block walks, price_block / price_block_in_order). A kind gives its gates `controls.count` controls and makes
  // them cancel the outer ones where `controls.outerOff` (markUncontrolled).
  Controls controls;
  // Steps are priced where they are written: true in a stretch, where a block whose steps run one after
  // another (price_block_in_order) gives each step a stretch of its own; false in a repeat's body, whose groups the
  // repeat's lemma sums over its items (there a block is priced flat, its steps' groups beside each other).
  bool inOrder = false;
  // A node's stretches leave its parts out (PriceMode::node: selection composes them).
  bool partsComposedBySelection = false;
  select::CountClaim claim = select::ExactCount{};
  // The values known where the list was matched (the program's tables and consts: MatchContext::fixed); a value read
  // at price is evaluated with them and the bound binders (a table's lookup at a binder).
  const math::Names *fixed = nullptr;
  // The step that appended each group of `inventory` (the innermost, where a kind with blocks priced its body): a
  // repeat gives a group that reads its binder to the summation lemmas with this step.
  llvm::SmallVector<const Step *, 8> groupSteps;

  [[nodiscard]] Value width(const Wires &wires);
  // A stop: no exact lemma prices this step. Names the header and the construct; never priced as a bound.
  mlir::LogicalResult stop(const Step &step, std::string_view construct);
  // The candidate is not offered (a refusal at match, as a refused when(); notFinished keeps the note that a larger
  // budget might offer it). price() then returns failure with declined() set.
  mlir::LogicalResult decline(std::string_view reason, bool notFinished);
  // The same with the budget's note (a table past its size, a register past its width): the price keeps it.
  mlir::LogicalResult decline(select::NotFinished note);
  // A kind's claim: the list's is the weakest of its steps' (an exact count, exact where a condition holds, a bound).
  // A bound only where the construction's count is one (Diagonalization's).
  void weaken(const select::CountClaim &stepClaim);
  std::optional<std::string> declined;
  bool declinedNotFinished = false;
  std::optional<select::NotFinished> unfinished;
};

// Price the list, at match (a leaf) or at selection (a node: every value a number), with the same lemmas. A step's
// decline is a price with `declined` set (never a failure); a stop is a failure.
// ONE RULE for every list: the price is what its writer writes, in the order it writes it.
// - What the list keeps beside the data (each fresh register's width, the padding flags, the qubits a kind names in any
//   pass: a flag below a bound, a one-qubit LCU's ancilla) is summed: a kept qubit is never given back, so where it is
//   opened does not change the count.
// - Every root step is a stretch of its own (priceStretch: its passes in order), its temporaries live only while it
//   runs (a comparator's ladder is not live beside the next step's gates); a step whose block is written once in order
//   (a controlled step, unrolled items) prices each of its block's steps as a stretch of its own too
//   (price_block_in_order), and a kind whose gates come in stages states them (appendStages: a test's comparisons,
//   then the CNOT into its flag). The stretches run one after another: select::phased (each group counted once, the
//   peak the largest stretch's; a phased stretch, a part with stages, gives its phases).
// - A repeat's body is priced once for all its items (its groups summed by the repeat's lemma): its steps beside each
//   other.
// - A part is a stretch of its own (a node's part step an empty stretch: selection composes the part); a width a kind
//   states (the Fourier transform's 2^n codes as n qubits) holds for the steps after it.
[[nodiscard]] mlir::FailureOr<StepPrice> price(const StepList &list, math::ExactExprs &exact,
                                               normalize::Queries &queries);
// A leaf merges its part's inventory (pass parts); a node's parts are composed by selection, so its own inventory
// leaves them out.
enum class PriceMode : std::uint8_t { leaf, node };
[[nodiscard]] mlir::FailureOr<StepPrice> price(const StepList &list, math::ExactExprs &exact,
                                               normalize::Queries &queries, PriceMode mode,
                                               const math::Names *fixed = nullptr);

// A part step as a node's readers see it: the part, its wires, the conditions of the steps it runs under (outermost
// first) and how many controls they put in force.
struct PartUse {
  std::uint32_t part;
  llvm::SmallVector<Wires, 3> wires;
  llvm::SmallVector<Condition, 2> conditions;
  unsigned controls = 0;
  bool keepOuterControls = true;
};
[[nodiscard]] std::vector<PartUse> partUses(const StepList &list);

// An exact value (an angle) evaluated with the binders of the writer in scope, or at price with the given binders.
// Powers::open is how the loaders evaluated the values they write (their angles differ in the last bits otherwise).
// `what` names the value where it cannot be evaluated within the budget ("a stored value": one a register's code
// selects), in the note that the circuit is not written at the size.
[[nodiscard]] mlir::FailureOr<math::XId> exactValue(struct WriteContext &ctx, Value value,
                                                    math::Powers powers = math::Powers::numbers,
                                                    std::string_view what = "a value");
[[nodiscard]] mlir::FailureOr<math::XId> exactValue(PriceContext &ctx, Value value,
                                                    llvm::ArrayRef<std::pair<std::uint32_t, math::Integer>> bound,
                                                    math::Powers powers = math::Powers::numbers);

// What a kind's writer reads: the target, the registers' qubits, values evaluated at the target.
struct WriteContext {
  WriteContext(LowerContext &target, const StepList &steps) : lower(target), list(steps) {}
  LowerContext &lower;
  const StepList &list;
  // The controls the step being written is under (Controls; set only by the writer's walk,
  // StepWriter::next, by the same rule as the pricer's).
  Controls controls;
  // Each register's qubits at the target (input, output, then fresh registers while open).
  llvm::SmallVector<llvm::SmallVector<circuit::Qubit, 0>, 4> registers;
  llvm::SmallVector<mlir::Value, 4> storage;
  // Values of the binders in scope.
  llvm::SmallVector<std::pair<std::uint32_t, math::Integer>, 2> bound;
  // Set by a kind while it reads a stored value at each code of a register (many points): the values read at a code
  // are kept with the circuit being written (LowerContext::readAtCodes), not with the target's.
  bool visitingCodes = false;
  // What a kind keeps from one of its steps to a later one of this write, by its key (a family's tables at the
  // target, made where its state is prepared and read again where it is unprepared). It ends with the write, so a
  // write that stops early leaves nothing for the next.
  std::vector<std::pair<const void *, std::shared_ptr<const void>>> kept;

  // Every register opened while written, in allocation order: a fresh register's storage (its slot) or storage a
  // kind holds; and where each enclosing with_fresh_qubits scope starts in it (the scope begin and end steps).
  struct Opened {
    mlir::Value storage;
    std::optional<Slot> slot;
  };
  llvm::SmallVector<Opened, 4> opened;
  llvm::SmallVector<std::size_t, 2> scopes;
  // Storage a kind allocated where written (a modular adder's flag, a lookup's addend): postselected where the
  // enclosing with_fresh_qubits scope ends, in allocation order with that scope's registers; at the list's end (after
  // the input's transfer) where no scope encloses it.
  void hold(mlir::Value held);

  // The value at the target (memoized while the binders in scope keep their values), the binders bound.
  [[nodiscard]] mlir::FailureOr<math::Integer> count(Value value);
  // A binder takes a value (a repeat's next iteration) or leaves scope; the memo of counts is cleared.
  void rebind(std::uint32_t binder, math::Integer value);
  void unbind(std::uint32_t binder);
  // An exact value at the target that need not be an integer (an angle), the binders in `bound` bound.
  [[nodiscard]] mlir::FailureOr<math::XId> value(Value exactValue);
  // The qubits of the wires at the target.
  [[nodiscard]] mlir::FailureOr<llvm::SmallVector<circuit::Qubit>> qubits(const Wires &wires);
  [[nodiscard]] circuit::CircuitBuilder &builder();
  mlir::LogicalResult internalError(const Step &step, std::string_view message);

private:
  llvm::SmallDenseMap<std::uint32_t, math::Integer, 8> counts_;
};

// A part to write: the resumable writer stops here; the caller writes the part (a child frame) and resumes.
struct PartAt {
  std::uint32_t part;
  llvm::SmallVector<circuit::Qubit> input;
  llvm::SmallVector<circuit::Qubit> output;
  // Qubits after the output that the part finds at |0> (K9's third span).
  llvm::SmallVector<circuit::Qubit> zero;
  bool keepOuterControls = true;
};

// Writes the list at one target, step by step, stopping at each part. A node's coroutine co_awaits the part's frame
// between next() calls (the controls in force stay open across the stop); a leaf calls writeAll.
class StepWriter {
public:
  StepWriter(const StepList &list, LowerContext &lower, llvm::ArrayRef<circuit::Qubit> input,
             llvm::ArrayRef<circuit::Qubit> output);
  ~StepWriter();
  StepWriter(const StepWriter &) = delete;
  StepWriter &operator=(const StepWriter &) = delete;
  // Writes up to the next part (returned) or to the end (nothing; the output moved and the registers closed).
  [[nodiscard]] mlir::FailureOr<std::optional<PartAt>> next();

private:
  struct State;
  std::unique_ptr<State> state_;
};

// Writes the whole list, each part by its ChildCircuit::write (with or without the outer controls).
[[nodiscard]] mlir::LogicalResult writeAll(const StepList &list, LowerContext &lower,
                                           llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output);

// ---------------------------------------------------------------------------------------------------------------
// Kinds: one per verb's lowering target (a gadget)
// ---------------------------------------------------------------------------------------------------------------

struct StepKind {
  // A plain name ("add constant", "compare", "uniform state"): stops and internal errors name it.
  std::string_view name;
  // The passes the kind pays in (a bit per PricePass).
  std::uint8_t passes = 0;
  // Appends the step's exact price for one pass. Must not evaluate at a size; a value it cannot price exactly is
  // ctx.stop(...).
  mlir::LogicalResult (*price)(PriceContext &ctx, const Step &step, PricePass pass) = nullptr;
  // Writes the step at the target (calls its gadget with the evaluated operands), honouring step.inverse and
  // step.fault.
  mlir::LogicalResult (*write)(WriteContext &ctx, const Step &step) = nullptr;
  // The step backwards, where that is not the same kind with `inverse` flipped (null: flip `inverse`; a kind that
  // has no inverse refuses inverse(c) at build).
  std::optional<Step> (*inverse)(const Step &step) = nullptr;
  // Whether two payloads are equal (null: no payload).
  bool (*samePayload)(const void *, const void *) = nullptr;
  // Whether the qubits it touches are the output register (for transfer) is read from its wires; a kind that writes
  // registers it does not name in wires says so here.
  bool touchesAllRegisters = false;
  // A kind whose blocks the writer runs (controlled, repeat, eachValue): opens what its blocks run under (a control
  // scope, a code's AND chain, a flag computed before) and returns it; the writer keeps it open while the blocks are
  // written (across a stop at a part) and then calls leave (the flag uncomputed, the AND chain undone). Null for a
  // kind that writes its blocks itself (a gadget: a multiplexed rotation).
  std::unique_ptr<struct BlockScope> (*enter)(WriteContext &ctx, const Step &step) = nullptr;
  // How many times blocks[0] runs (the binder takes first, first + 1, ...); null: once.
  mlir::FailureOr<math::Integer> (*iterations)(WriteContext &ctx, const Step &step) = nullptr;
  // Which of step.wires the step writes (a bit per index; the others it only reads): the inverse orders steps by what
  // they write and read (rule 5). Default: all.
  std::uint8_t writtenWires = 0xFF;
  // Where the step cannot be written at a target, or its found bound cannot be found: the reason (the plan's
  // refusal / foundRefusal); its found bound at a target. Null: none.
  std::optional<std::string> (*refusal)(const Step &, math::ExactExprs &, normalize::Queries &,
                                        const math::Names &) = nullptr;
  std::optional<std::string> (*foundRefusal)(const Step &, math::ExactExprs &, normalize::Queries &,
                                             const math::Names &) = nullptr;
  mlir::LogicalResult (*foundBound)(const Step &, LowerContext &, math::Names &) = nullptr;
  // Its price reads ctx.controls.count (the controls the enclosing steps of the list put in force) and gives its gates
  // those controls (a part: select::controlled); a kind that does not is a stop under a controlled step. A step written
  // without the outer controls (uncontrolled(c)), or inside one, is priced with the controls it is given (Controls).
  bool underControls = false;
  // What the step proves about the matrix (a fixed diagonal's exact norm, ...), collected by derive().
  void (*facts)(const Step &, struct DerivedFacts &) = nullptr;
  // Where the step has no price at a target (a premise of its operands that fails there): StepPlan::missingPrice
  // asks every step, in step order, and gives the first.
  std::optional<MissingPrice> (*missingPrice)(const Step &, math::ExactExprs &, const math::Names &) = nullptr;
};

// What a kind with blocks keeps open while they are written.
struct BlockScope {
  virtual ~BlockScope() = default;
  virtual mlir::LogicalResult leave(WriteContext &) { return mlir::success(); }
};

// The core kinds (StepList.cpp). Operand layouts:
//   allocate        slot; values[0] = width                         storage
//   postselectZero  slot (a fresh register's storage), or wires[0]  (writes builder.postselect)
//   padding         wires[0] = a register, payload = its shape; or   gates (paddingLemma / paddingFlags; tolerant where
//                   wires[0] = one component of a coordinate,         written uncontrolled(postselect(...)))
//                   values[0] = its extent (q.in(Range(K)), K that component's own extent by value)
//   copy            wires[0] = from, wires[1] = to                   gates (x under each bit; a pair: 2 w CNOTs)
//   addConstant     wires[0] = q, values[0] = k                      gates (adderLemma; inverse 2^w - k, plain adder)
//   compute         condition (atLeastWires), wires[0] = flag        gates (registerComparatorLemma / compareAtLeast)
//   uniformState    wires[0] = q, values[0] = count                  gates (uniformGroups; circuit::uniform)
//   state           wires[0] = q, payload = StatePreparation (uniform on a shape, or a table with its angles)
//                                                                    gates, or grouped by extent where the list has a
//                                                                    part (uniformGroups; construct::prepare)
//   swap            wires[0], wires[1] (same width)                  exchanges (builder.swap qubit by qubit)
//   moveOnto        wires[0] = from (cut to onto's width; a shorter source is extended by the form with a fresh
//                   register), wires[1] = onto, values[k] = how many qubits of span k of `from` are already the output
//                   qubits they land on (StepBuilder::movedInPlace)    exchanges (`transfer`; the swaps priced
//                   span by span: an input span at its own offset none, a fresh span one a qubit except those its
//                   value places, a shifted input span one a qubit exactly, any other a bound)
//   phase           values[0] = the angle (exact)                    exchanges (phaseLemma / writePhase)
//                   under qubit tests (set by StepBuilder::emit for a controlled step's body): wires[0] = the last
//                   test's qubit, condition = that test: ONE P on it, the earlier tests and every other control in
//                   force its controls (a group `phase` with controls.count - 1 controls; between two cancelling X's
//                   where the test is negated); controlled_by(q, phase(a)) is P(a) on q. Uncontrolled: a global phase.
//   part            part; wires[0] = in, wires[1] = out, [wires[2] = zero]; keepOuterControls     parts
//   controlled      condition of qubit literals (q, !q, joined by &&); blocks[0] = body
//                   (ONE builder Controlled scope with every literal; other conditions are their own
//                   forms and kinds: q == j and q.is_one_of(js) K9's whenCode / whenOneOf, q >= v a comparator
//                   into a flag, a conjunction of register tests the shared AND chain on a fresh target)
//   repeat          binder; values[0] = count, values[1] = first; blocks[0] = body
//                   (the body priced once with the binder symbolic: a group that reads neither the binder in its
//                   count nor in its angle is taken count times, one that does goes to the summation lemmas, none
//                   takes it: a stop; written once per value first, first + 1, ..., the binder bound in every value
//                   the body's kinds evaluate; inverse: the body's steps inverted, the values downwards)
//   eachValue       wires[0] = q; binder; blocks[0] = body [, blocks[1] = otherwise]
//   rotateY         wires[0] = one qubit, values[0] = the angle       gates (GateGroup ry with the angle; builder.ry)
//   belowBound      wires[0] = q, values[0] = K: postselect(q.in(Range(0, K))), all of q compared with K (where q is
//                   not a coordinate's component of extent K: that is the component's padding)
//                   gates (comparatorLemma, the flag counted where 2^|q| > K; flagAtLeast, nothing where K = 2^|q|)
//   relabel         wires[0] = the qubits a term reads from here on (StepBuilder::relabel)   no gates, no price
//   scopeBegin      nothing (a with_fresh_qubits scope starts: what is opened from here is its)   no price
//   scopeEnd        wires = one whole register per slot the scope closes (closedByScope and still open), in the
//                   order opened: postselects them and the storage held in the scope (WriteContext::hold), all in
//                   allocation order                                 no price; the input's transfer goes before
//                   trailing scope ends
extern const StepKind allocate, postselectZero, padding, copy, addConstant, compute, uniformState, state, swap,
    moveOnto, phase, part, controlled, repeat, eachValue, rotateY, belowBound, relabel, scopeBegin, scopeEnd;
// The forms several constructions share (one form and one kind each):
//   xGate, yGate, zGate, hGate, sGate   wires[0] = q: the gate on each qubit of q    gates (one group of the gate a
//                   qubit, under the controls in force: underControls; y is S X S† with the S's uncontrolled, the
//                   builder has no Y; s backwards is S†)
//   rotateZ         wires[0] = one qubit, values[0] = the angle       gates (GateGroup ry with the angle; builder.rz)
//   compareConstant wires[0] = q, wires[1] = flag (one qubit), values[0] = k   gates (comparatorLemma, both halves of a
//                   compute pair by the first; circuit::compareAtLeast(q, k, flag); its own inverse)
//   unitaryCompletion wires[0] = q (its last qubit the added one), values[0] = alpha, payload = UnitaryCompletion
//                   gates (coreLemma, the zero matrix one x; writeCore, the zero matrix x on the last qubit; under
//                   the controls in force as select::controlled; no inverse). A list whose one found matrix is a
//                   completion derives its description ("σ₁" / "A ≥ σ₁") and sigma1 from it, as from one part.
// A step written without the outer controls (uncontrolled(c)) prices these kinds' groups as cancelling (no control in
// force reaches them) and with none of the list's own controls.
extern const StepKind xGate, yGate, zGate, hGate, sGate, rotateZ, compareConstant, unitaryCompletion;

// A matrix held as its unitary completion at the bound it was solved at (a found value: FoundValue::of(...)); none:
// the zero matrix, whose completion is X on the added qubit.
struct UnitaryCompletion {
  std::optional<DenseCore> core;
  friend bool operator==(const UnitaryCompletion &, const UnitaryCompletion &) = default;
};

// A part of the node selection composes, as the found value of a Matrix: circuit_of(matrix, q) is the part step of
// that index on q, and the node's own writer writes the part there, so the list holds no circuit for it.
struct NodePart {
  std::uint32_t index = 0;
  friend bool operator==(const NodePart &, const NodePart &) = default;
};

// Prices a nested block for one pass, with `controls` more controls in force and `copies` copies of each group.
mlir::LogicalResult price_block(PriceContext &ctx, BlockId block, PricePass pass, unsigned controls, Value copies);
// A kind's gate groups appended under the controls in force at its step, each taking them as select::controlled gives
// (none where the step is written uncontrolled). For a kind that stands under controlled_by (StepKind::underControls):
// the core's state kinds use it, a group's own kinds may.
void appendUnderControls(PriceContext &ctx, const Step &step, std::vector<select::GateGroup> groups);
// A block whose steps are written one after another (a kind that writes its block once, in order), priced as
// written, with `controls` more controls in force: in a stretch (PriceContext::inOrder), at the gates pass each step
// through every pass but storage into a stretch of its own (its temporaries its own), the stretches appended as stages
// (appendStages), and nothing at the later passes; the storage pass, and every pass outside a stretch, as price_block.
mlir::LogicalResult price_block_in_order(PriceContext &ctx, BlockId block, PricePass pass, unsigned controls);
// Stages a leaf kind writes one after another (a test's comparisons and ANDs, then the CNOT into its flag),
// priced without the controls in force: in a stretch, phases of the inventory, which take the controls in force as a
// phase a kind appends whole does (priceStep), so the peak is the largest stage's; outside one (a repeat's body),
// their groups under the controls in force beside the rest, their temporaries the step's own.
void appendStages(PriceContext &ctx, std::vector<select::Inventory> stages);

// A summation lemma: the exact sum over a binder's values of a group whose value (an angle) reads the binder, for an
// angle of a stated general form (fraction_of_turn(c 2^k, m), a power of a fixed ratio, ...). Returns nothing where
// the form is not its own; the repeat's price stops when no lemma takes a binder-reading group.
struct SummationLemma {
  std::string_view name;
  // The repeat's body step whose group reads the binder is given too, so the lemma reads the angle's parameters
  // from the step's operands (slope and modulus, base and step) rather than from a marker in the angle.
  std::optional<std::vector<select::GateGroup>> (*sum)(PriceContext &ctx, const Step &body,
                                                       const select::GateGroup &group, const Binder &binder,
                                                       Value count, Value first) = nullptr;
};
[[nodiscard]] llvm::ArrayRef<SummationLemma> summationLemmas();
// Whether an exact value reads the binder (its exact parameter, also inside a scalar formula): read once per node.
[[nodiscard]] bool readsBinder(const math::ExactExprs &exact, Value value, const Binder &binder);

// ---------------------------------------------------------------------------------------------------------------
// From verbs to steps
// ---------------------------------------------------------------------------------------------------------------

using Term = marble::declaration::detail::NodeId;
using Verb = marble::declaration::detail::Operation;

// Reads a verb's operands as exact values. Two readers: on registers (a header whose when() reads EntryRegisters:
// RegisterMatch::exact_value) and symbolic (a Pattern header: DeclarationReading's values). The builder holds one.
class OperandReader {
  // A form reads operands through the builder (StepBuilder::value / StepBuilder::wires: slices, fresh registers,
  // widths, binders and relabellings first, then these); these see whole registers and plain values only, so they are
  // the builder's alone (a form that calls them does not compile).
  friend class StepBuilder;
  // A Formula or Index term's exact value (a binder's variable inside its body).
  [[nodiscard]] virtual std::optional<Value> value(Term term) = 0;
  // A Qubits / Qubit term's wires (row.qubits() -> the output, column.qubits() -> the input, a fresh register, a
  // slice, joined(...)).
  [[nodiscard]] virtual std::optional<Wires> wires(Term term) = 0;

public:
  virtual ~OperandReader() = default;
  // A Matrix term's admitted circuits, best first (circuit_of; each a part; several: one list per circuit, the
  // header's subnormalization re-read for each with subnormalization_of(matrix) bound to it).
  [[nodiscard]] virtual std::vector<ChildCircuit> circuitsOf(Term matrix) = 0;
  // A prepare_state node's amplitudes on q as a state: uniform(range) (a range's shape with zeros at its padding
  // codes), or a listed table of exact values by code with its rotation angles (computed once, at build).
  [[nodiscard]] virtual std::optional<StatePreparation> state(Term prepareState, const Wires &q) = 0;
  // A Range term's shape and its extents (the padding a postselect(q.in(range)) excludes).
  [[nodiscard]] virtual std::optional<ShapeType> shape(Term range) = 0;

  // Readers a form may need; a reader that cannot answer gives nothing (the form stops).
  // A condition (is_real, ...) decided where the list is built.
  [[nodiscard]] virtual std::optional<bool> decided(Term) { return std::nullopt; }
  // A coordinate (row, column, an enclosing family's index) as its whole register, lowest first; each axis's extent
  // (the last axis lowest).
  [[nodiscard]] virtual std::optional<Wires> coordinateWires(Term) { return std::nullopt; }
  [[nodiscard]] virtual std::optional<llvm::SmallVector<Value, 2>> coordinateExtents(Term) { return std::nullopt; }
  // The coordinates of a coordinates_read_by term, most significant first, the row last.
  [[nodiscard]] virtual std::optional<std::vector<Term>> coordinatesFound(Term) { return std::nullopt; }
  // A steps_of term's arguments: the extent, then each partition's cut and its integer weights below and from it.
  [[nodiscard]] virtual std::optional<std::vector<Value>> stepArguments(Term) { return std::nullopt; }
  // A matrix found with known entries, read by a form rather than placed as a part.
  [[nodiscard]] virtual const declaration::FoundValue *found(Term) { return nullptr; }
  // StepBuilder::bind tells the reader that a binder term reads as its exact parameter in the values it reads
  // (a * 2^j with j a repeat's index).
  virtual void bind(Term /*binder*/, Value /*variable*/) {}
  // A condition on one coordinate (no qubit in it) as a Boolean test of comparisons or a parity; nothing
  // where it is no such test.
  [[nodiscard]] virtual std::optional<CoordinateTest> coordinateTest(Term) { return std::nullopt; }
  // A range's number of values, exact (a number where the list is built for a range a match found).
  [[nodiscard]] virtual std::optional<Value> extent(Term) { return std::nullopt; }
  // An enclosing family's index (family_index): the family's name, its register's width and the component's
  // place in it (lowest first); nothing where the term names none.
  struct FamilyComponent {
    std::string family;
    Value registerWidth;
    Value start;
    Value width;
  };
  [[nodiscard]] virtual std::optional<FamilyComponent> familyComponent(Term) { return std::nullopt; }
  // From now on the binder reads as this exact value (a repeat unrolled where the list is built); false
  // where the reader cannot.
  virtual bool readAt(Term, Value) { return false; }
};

// The same readers as free functions (the forms of loaded-values call these).
[[nodiscard]] inline std::optional<bool> decided(OperandReader &reader, Term condition) {
  return reader.decided(condition);
}
[[nodiscard]] inline std::optional<Wires> coordinateWires(OperandReader &reader, Term coordinate) {
  return reader.coordinateWires(coordinate);
}
[[nodiscard]] inline std::optional<llvm::SmallVector<Value, 2>> coordinateExtents(OperandReader &reader,
                                                                                  Term coordinate) {
  return reader.coordinateExtents(coordinate);
}
[[nodiscard]] inline std::optional<std::vector<Term>> coordinatesFound(OperandReader &reader, Term list) {
  return reader.coordinatesFound(list);
}
[[nodiscard]] inline std::optional<std::vector<Value>> stepArguments(OperandReader &reader, Term steps) {
  return reader.stepArguments(steps);
}

// What a verb form appends to: the current block of the list being built.
class StepBuilder {
public:
  StepBuilder(OperandReader &reader, const marble::declaration::detail::Arena &terms, math::ExactExprs &exact,
              std::string_view header, Value inputWidth, Value outputWidth);

  [[nodiscard]] OperandReader &reader() { return reader_; }
  // A found value a Matrix term holds (nothing: none), readable where a form decides whether it accepts a node, so
  // that forms on found matrices are disjoint by the type they hold (found(m)->as<T>()).
  [[nodiscard]] const declaration::FoundValue *found(Term matrix) const { return reader_.found(matrix); }
  [[nodiscard]] math::ExactExprs &exact() { return exact_; }
  // The term's operands and node.
  [[nodiscard]] llvm::ArrayRef<Term> operands(Term verb) const;
  [[nodiscard]] Verb verbOf(Term term) const;
  [[nodiscard]] std::int64_t literalOf(Term term) const;
  [[nodiscard]] marble::declaration::detail::Sort sortOf(Term term) const;
  [[nodiscard]] std::source_location sourceOf(Term term) const;
  [[nodiscard]] Value inputWidth() const { return list_.inputWidth_; }
  [[nodiscard]] Value outputWidth() const { return list_.outputWidth_; }

  // A Qubits / Qubit term's wires: slices (lowest, from, slice, bit), joined(...) and fresh registers are read here,
  // row.qubits() / column.qubits() by the reader.
  [[nodiscard]] std::optional<Wires> wires(Term term);
  // Where the qubits `q` (resolved from the term `qubits`, a slice of a coordinate's qubits) are exactly one
  // component of that coordinate and `bound` is that component's extent, both by value: the extent as the reader
  // gives it. `q.in(Range(bound))` is then that component's padding.
  [[nodiscard]] std::optional<Value> paddedComponent(Term qubits, const Wires &q, Value bound);
  // An Index / Formula term's exact value: q.width() is read here, the rest by the reader.
  [[nodiscard]] std::optional<Value> value(Term term);
  // value_at(table, at) as operands: each entry's exact value, and the index's (a binder's variable in a repeat).
  struct TableAt {
    std::vector<Value> entries;
    Value at;
  };
  [[nodiscard]] std::optional<TableAt> tableAt(Term valueAt);
  // Appends a step to the current block.
  void emit(Step step);
  // Opens a fresh register of the width (an allocate step) and returns its wires; closed by close(), else
  // postselected where the enclosing with_fresh_qubits scope ends, in the order opened (SlotInfo::closedByScope).
  Wires open(Value width, std::source_location source);
  // The same for a with_fresh_qubits register term: later reads of the term give these wires.
  Wires openFor(Term fresh, Value width, std::source_location source);
  // The same for an entry of with_fresh_qubits' list form: an entry whose width is decided 0 opens nothing (its reads
  // are no qubits; a swap or postselect_zero of it writes nothing); one whose width is 0 only at some targets declares
  // nothing there (SlotInfo::listEntry).
  Wires openListEntry(Term fresh, Value width, std::source_location source);
  void close(Slot slot, std::source_location source);
  // A with_fresh_qubits scope: begin before its registers are opened (returns where its registers start), end after
  // its body (a scope end step closing what the scope opened and the steps left open, see SlotInfo::closedByScope).
  std::size_t beginScope(std::source_location source);
  void endScope(std::size_t first, std::source_location source);
  // A fresh register moved whole onto output qubits no step touched IS those qubits: true
  // where `from` is one whole fresh register, `onto` one span of the output as wide, no step wrote the output and no
  // register taken before overlaps it: the register is then allocated on those qubits (SlotInfo::onOutput) and the
  // move writes nothing. False: the form writes its swaps.
  [[nodiscard]] bool takeAsOutput(const Wires &from, const Wires &onto);
  // A move of `from` onto `onto`: for each span of `from`, how many of its qubits are
  // already the ones they land on (the move's values; the move swaps the rest): an input or output span at its own
  // place on the output, all that lands; a fresh register's qubits landing on output qubits past the input's, those,
  // which ARE then those output qubits from where the register is opened (SlotInfo::onOutput). A register is placed so
  // at the list's root only (a controlled or inverted move keeps its swaps), onto one span of the output no step wrote
  // or read before, where no earlier move placed it.
  [[nodiscard]] llvm::SmallVector<Value, 2> movedInPlace(const Wires &from, const Wires &onto);
  // The term's qubits are relabelled with no gates (a shift inside assign's image moves which qubits hold the value):
  // appends a relabel step, and from it on `wires(qubits)` and every term built on it (a slice, a bit, joined(...))
  // read `now` (the same qubits in another order, possibly joined with a register the form opened just before), in
  // this block and every block interpreted after it. Backwards (inverse, the uncompute of compute_use_uncompute) the
  // term reads again what it read before the forward block. Returns `now`.
  Wires relabel(Term qubits, Wires now, std::source_location source);
  [[nodiscard]] bool isWholeFreshRegister(const Span &span) const;
  // Interprets a sub-circuit into the current block (the forms of its verb), or into a new block returned.
  mlir::LogicalResult interpret(Term circuit);
  mlir::FailureOr<BlockId> interpretBlock(Term circuit);
  // Interprets the sub-circuit backwards: each step's kind inverse, in reverse order (a repeat over items on disjoint
  // qubits keeps its order: rule 5); `paired` marks the steps as the second half of a compute_use_uncompute.
  mlir::LogicalResult interpretInverse(Term circuit, bool paired);
  // What a step (with its nested blocks) writes and reads, for the inverse's order.
  struct Touched {
    llvm::SmallVector<const Wires *, 4> writes;
    llvm::SmallVector<const Wires *, 4> reads;
  };
  // compute, use, then the compute backwards (each pair priced once by its first half).
  mlir::LogicalResult interpretCompute(Term compute, Term use);
  // The circuit's steps without the controls in force around them (uncontrolled(c)).
  mlir::LogicalResult interpretWithoutOuterControls(Term circuit);
  // A binder for a repeat / for_each_value_of body: one per element (an axis of a coordinate, the j-th coordinate of
  // a list); binderOf reads it back for the reader.
  Binder bind(Term binderTerm, std::uint32_t element = 0);
  [[nodiscard]] std::optional<Binder> binderOf(Term binderTerm, std::uint32_t element = 0) const;
  // The binder's exact parameter's name (the symbolic reader reads the binder as it).
  [[nodiscard]] std::string_view binderName(const Binder &binder) const { return list_.binderNames_[binder.id]; }
  // The header's descriptor says `.fallback`.
  [[nodiscard]] bool fallback() const { return fallback_; }
  void setFallback(bool value) { fallback_ = value; }
  // An enclosing family's index register, by the family's name.
  Wires familyRegister(std::string_view name, Value width);
  // A found value a step reads (its payload): StepPlan's refusal / foundRefusal / foundBound / missingPrice also ask
  // every found value the list noted.
  void noteFound(std::shared_ptr<const declaration::FoundValue> found);
  // Qubits the steps of the innermost with_fresh_qubits scope share (a test's scratch): one register of the
  // widest width asked, allocated just before the scope's registers and postselected just before the first of them
  // is (or at the scope's end); nothing outside a scope. begin/endFreshScope bracket a with_fresh_qubits body.
  std::optional<Wires> scopeScratch(Value width, std::source_location source);
  void beginFreshScope();
  void endFreshScope(std::source_location source);
  // A new block filled by `fill` (forms interpreting into it); the block, or a failure of `fill`.
  mlir::FailureOr<BlockId> block(llvm::function_ref<mlir::LogicalResult()> fill);
  std::uint32_t addPart(ChildCircuit part);
  // A part with several admitted circuits: one list per circuit (at most one such part in a list).
  std::uint32_t addParts(std::vector<ChildCircuit> circuits);
  // Stops: no form or no lemma takes the construct (names the header, the verb and the source line).
  mlir::LogicalResult stop(Term verb, std::string_view construct);

  // The list (one per alternative: alternatives(...) at the top gives several).
  [[nodiscard]] mlir::FailureOr<std::vector<StepList>> finish(Term circuit) &&;
  // The same for a list whose steps the caller emitted itself (a node's driver: no circuit term to interpret).
  [[nodiscard]] mlir::FailureOr<std::vector<StepList>>
  finish(std::source_location where = std::source_location::current()) &&;

private:
  // A block's steps with their nested blocks, read before the block is dropped (the inverse re-emits them).
  struct Forward;
  [[nodiscard]] Forward snapshot(BlockId block) const;
  mlir::LogicalResult emitInverted(Term circuit, const Forward &forward, bool paired, bool nested);
  Traversal<mlir::LogicalResult> emitInvertedStep(Term circuit, const Forward *forward, BlockId block, bool paired,
                                                  bool nested);
  [[nodiscard]] llvm::SmallVector<std::size_t, 4> dependencyOrder(llvm::ArrayRef<Touched> steps);

  OperandReader &reader_;
  const marble::declaration::detail::Arena &terms_;
  math::ExactExprs &exact_;
  StepList list_;
  llvm::SmallVector<BlockId, 4> open_;
  std::uint32_t nextBinder_ = 0;
  llvm::SmallDenseMap<std::size_t, Wires, 4> fresh_;
  std::map<std::pair<std::size_t, std::uint32_t>, Binder> binders_;
  bool fallback_ = false;
  // Fresh registers closed by postselect_zero, and whether a step emitted since the last check acts on one (a stop).
  llvm::SmallVector<Slot, 4> closed_;
  bool actsOnClosed_ = false;
  // A step wrote the output register's qubits (not through a register taken as the output); the output spans taken.
  bool writesOutput_ = false;
  llvm::SmallVector<Span, 2> taken_;
  // Terms relabelled (StepBuilder::relabel), by position: what they read now.
  std::map<std::size_t, Wires> relabelled_;
  // wires and value, one level of the term each: a child is read by awaiting its step (an explicit stack).
  [[nodiscard]] Traversal<std::optional<Wires>> wiresStep(Term term);
  [[nodiscard]] Traversal<std::optional<Value>> valueStep(Term term);
  // `width` qubits of the wires from `start` (none where a span's place is not decided).
  [[nodiscard]] std::optional<Wires> slice(const Wires &wires, Value start, Value width);
  // The qubits of component k of the coordinate `held` names (q.component(k), q a coordinate's qubits).
  [[nodiscard]] Traversal<std::optional<Wires>> componentWiresStep(Term held, Term component);
  // Component k of a coordinate whose register is `whole` and whose components have these extents.
  [[nodiscard]] std::optional<Wires> componentOf(const Wires &whole, llvm::ArrayRef<Value> extents, std::size_t k);
  Wires openSlot(Value width, std::source_location source);
  std::optional<std::uint32_t> forkPart_;
  std::vector<ChildCircuit> forkCircuits_;
  // The open with_fresh_qubits scopes: where their registers are allocated, the fresh registers opened
  // before them, and their shared scratch (its slot, the widest width asked, whether its postselect is written).
  struct FreshScope {
    BlockId block = 0;
    std::size_t position = 0;
    std::size_t freshBefore = 0;
    std::optional<Slot> scratch;
    llvm::SmallVector<Value, 2> widths;
    bool scratchClosed = false;
    std::source_location source;
  };
  llvm::SmallVector<FreshScope, 2> scopes_;
};

// A header's circuit as step lists. `alternatives(...)` at its root is one alternative per circuit listed, each built
// by `build` (a builder of its own) and carrying the subnormalization written beside it, if the header wrote one;
// any other circuit is one alternative with none (the header's subnormalization() then). An alternative has one list
// per circuit of a found part with several (StepBuilder::addParts). alternatives(...) below the root is a stop.
struct Alternative {
  std::vector<StepList> lists;
  std::optional<Term> subnormalization;
};
[[nodiscard]] mlir::FailureOr<std::vector<Alternative>>
alternativesOf(Term circuit, const marble::declaration::detail::Arena &terms,
               llvm::function_ref<mlir::FailureOr<std::vector<StepList>>(Term)> build);

// One general shape of a verb and how it becomes steps. Forms of the same verb must take disjoint shapes.
struct VerbForm {
  // A plain name of the shape ("for_each_value_of with a rotation of one qubit outside q": a general shape).
  std::string_view name;
  // Whether this form takes the node (reads only the term: its operands' verbs and literals).
  bool (*accepts)(const StepBuilder &builder, Term node) = nullptr;
  // Appends the node's steps.
  mlir::LogicalResult (*emit)(StepBuilder &builder, Term node) = nullptr;
  Verb verb;
  // A general form (the core's generic controlled_by, repeat, for_each_value_of) is asked only where no other form
  // of the verb accepts the node: the specific forms first (exactly one may accept), then the general ones (exactly
  // one may accept). Two accepting in one tier is a stop that names both.
  bool general = false;
};

// The one table of forms (StepVerbs.cpp), in Operation order; one line per form.
[[nodiscard]] llvm::ArrayRef<VerbForm> verbForms();

// ---------------------------------------------------------------------------------------------------------------
// Derived by the framework, never in Prepared (D5)
// ---------------------------------------------------------------------------------------------------------------

struct DerivedFacts {
  // The first that applies: the steps' description fragments in step order (outer steps before their blocks), each
  // joined to the one before by its step's joiner (", " unless the form says otherwise); one part: the part's
  // description (its family, or its detail for a diagonal, family⟨detail⟩ otherwise); state preparations alone:
  // "kind(prepared) ⊗ kind(unprepared)" ("table" / "uniform"); else the header's name.
  std::string description;
  // The subnormalization is the largest singular value (a rank-one list: unprepare on the input, prepare onto the
  // output).
  bool sigma1 = false;
  std::optional<FixedStateFactors> fixedStates;
  // The one part is a loader of last resort.
  bool fallback = false;
  // The subnormalization is the largest magnitude of a fixed diagonal (set by a kind's facts hook).
  bool provesFixedDiagonalNorm = false;
  // The product states the certificate takes the matrix against (set by a kind's facts hook).
  std::vector<StateTerm> states;
};
[[nodiscard]] DerivedFacts derive(const StepList &list);
// Whether the list finds the bounds lowering finds (StepPlan::foundBound): a found value a form noted, a kind with a
// foundBound hook, or a part. A subnormalization that reads one (ExactExprs::reads_found) needs it: without it alpha
// stays open at every size (the adapter reports that as its own fault).
[[nodiscard]] bool findsFoundBounds(const StepList &list);

// The list as a register circuit plan of the adapter (priceRegisterCircuit / writeRegisterCircuit; a part's
// refusals and found bounds).
// A premise on the sizes under which a construction is priced (accept_at_sizes_where): size == bound, or size >= bound.
struct SizePremise {
  Value size;
  Value bound;
  bool atLeast = false;
  std::string sizeText;
  friend bool operator==(const SizePremise &, const SizePremise &) = default;
};

struct StepPlan {
  StepList list;
  // The premises on the sizes, in the order written; where one fails at a target there is no price there.
  std::vector<SizePremise> sizes;
  friend bool operator==(const StepPlan &, const StepPlan &) = default;
  // The first premise that fails at the target ("the construction requires N = 2 (here 3)"), else the first step's
  // or found value's own missing price.
  [[nodiscard]] std::optional<MissingPrice> missingPrice(math::ExactExprs &exact, const math::Names &names) const;
  [[nodiscard]] std::optional<std::string> refusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                   const math::Names &names) const;
  [[nodiscard]] std::optional<std::string> foundRefusal(math::ExactExprs &exact, normalize::Queries &queries,
                                                        const math::Names &names) const;
  [[nodiscard]] mlir::LogicalResult foundBound(LowerContext &lower, math::Names &found) const;
};

} // namespace marble::construct::steps
