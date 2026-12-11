#pragma once

// The plans of an anchored family's two routes (Anchored.h): a Pauli word per monomial, applied by one pass of unary
// iteration per run of its factors that read the same indices (AnchoredWords.cpp), or the fused window's dense core
// between a gather and a scatter of the window's qubits (AnchoredDense.cpp). The construction uses these plans for
// its subnormalization (AnchoredConstruction.h), its count (AnchoredLemma.cpp), and its circuit (AnchoredLower.cpp).

#include <map>
#include <variant>

#include "Construct/Anchored.h"
#include "Construct/AnchoredGates.h"
#include "Construct/AnchoredWeight.h"
#include "Construct/Dense.h"

namespace marble::construct {

// Brings a digit's register in place to the shift its anchor reads: register ← register ± shift mod its extent, so
// between the sweeps the index registers hold (v + shift) mod extent. The uniform PREP state is invariant under every
// such bijection, so for it the last shifts are never undone; a weighted one is not, so they are undone before it is
// (IndexedPauliProducts::restore).
struct ShiftEvent {
  std::size_t slot = 0;
  Shift shift;
  bool subtract = false;
  // The events of a leaf whose preparation is weighted, undone after them (IndexedPauliProducts::restore): there, where
  // the outer control is off (another summand's branch), a step written outside it must be undone outside it and one
  // written under it under it, so an event and the one that undoes it are written alike (writtenForm).
  bool undoneAlike = false;
  friend bool operator==(const ShiftEvent &, const ShiftEvent &) = default;
};

// A table that shifts a register by ±c (or 0) as a function of the bits of its index, in the form a register of 2^w
// values takes cheaply: the shift happens where fixed bits of the index have fixed values (a cube), and its sign is one
// bit of the index. Then the register is complemented where the sign is negative, c added under the cube, and
// complemented again (x − c = ¬(¬x + c) mod 2^w): one controlled adder, whatever the table's length.
struct TableForm {
  std::vector<std::pair<unsigned, bool>> cube; // index bit, its value
  std::optional<unsigned> sign;                // the index bit that gives the sign; none: every shift is +c
  bool negativeWhen = false;                   // the value of that bit where the shift is −c
  std::int64_t amount = 0;                     // c > 0
};
// The form of the table's entries (one per value of the index, a power of 2 of them), or none.
std::optional<TableForm> tableForm(const std::vector<std::int64_t> &entries);
// The form a table's event is written in, or none: the one decision the writer and the lemma read. In its form (where
// the register has 2^w values) the event is written under its index's fixed bits alone; without, by one iteration over
// its index under the controls in force. An event that must be undone alike (ShiftEvent::undoneAlike) takes its form
// only if the event that undoes it, its negation, has one too, so that both are written outside the controls in force
// (one complement-adder-complement each, inverse permutations) or both under them.
std::optional<TableForm> writtenForm(const ShiftEvent &e);
// A table's shifts as the event applies them: the plan's (Shift::amounts), negated where it subtracts. The lemma and
// the circuit read these and nothing else.
std::vector<std::int64_t> shiftAmounts(const ShiftEvent &e);

// Whether some state of the registers serves the anchor: it reads no index at two shifts, and its own tables do not
// read each other round a cycle (each would be added while the other's register holds its own value).
bool anchorHoldable(const Anchor &a);

// The shifts the registers are in, and the events that take them to those an anchor reads. A table's shift is only
// ever added where its index holds its own value, and taken out where it does again, so the tables a register's shift
// reads never lead back to it.
class ShiftTracker {
public:
  // Every register back to its index's own value (a table's register before the table's index, which it reads): the
  // events that undo the shifts the registers hold.
  void releaseAll(std::vector<ShiftEvent> &events);
  // Brings every register the anchor reads to its digit's shift, from whatever state the registers are in: a register
  // released before it is shifted again, a table added or taken out only while its index's register holds its own
  // value. false, with nothing changed, only for an anchor that is not anchorHoldable; an error where the registers do
  // not settle within the turns the anchor's tables allow (the tracker's own fault).
  std::expected<bool, math::Error> to(const Anchor &a, std::vector<ShiftEvent> &events);
  // The shifts the registers of `slots` hold for a pass that reads them as they are (FusedPlan::held), the slots in
  // `levels` (the ends of consecutive runs of `slots`, whose order inside a run is free) put in an order for them:
  // inside a level, a slot after the index of the table its register holds (the tables lead to no cycle). Each
  // register's own shift is held, except a table's read at an index that is not an earlier slot (outside the pass, or
  // in a deeper level), which the pass's nodes cannot undo: that register is brought back to its index's own value
  // first (`events`, the table's index before it where that is shifted).
  std::vector<Shift> hold(std::vector<std::size_t> &slots, const std::vector<std::size_t> &levels,
                          std::vector<ShiftEvent> &events);
  // The shift `slot`'s register holds.
  [[nodiscard]] Shift state(std::size_t slot) const;

private:
  void release(std::size_t slot, std::vector<ShiftEvent> &events);

  std::map<std::size_t, Shift> state_;
};

// One sweep (circuit::Sweep) of a factor with an earlier-qubit sign (physicists: a Jordan–Wigner string): its gates,
// and those of the factors with no such sign it carries, at offsets (closed, in the parameters, never negative) above
// the anchor, in order, under the sign's accumulators.
struct SweepPlan {
  struct Op {
    math::PolyId offset;
    circuit::Mono gate = circuit::Mono::I;
    friend bool operator==(const Op &, const Op &) = default;
  };
  Anchor anchor;
  std::vector<Op> core;
  circuit::Mono before = circuit::Mono::I; // the earlier-qubit sign below the anchor: no plan writes one above it
  std::vector<ShiftEvent> shifts;          // before the sweep
  friend bool operator==(const SweepPlan &, const SweepPlan &) = default;
};

// One pass of unary iteration that applies a run of a word's factors at every index tuple v: it iterates over the
// registers of `slots` as they are, each holding its index shifted by `held`, so a node knows the digits of the slots
// above it; there each gate goes on the qubit its anchor names, base + stride·(the mixed-radix value of its digits
// (v + shift) mod extent), a number at lowering. Π extent − 1 ANDs, whatever the number of anchors, and no shift
// between them. A digit whose shift is the one its register holds is the register's value itself; any other is computed
// from v, which needs every table its shift or its register's reads to be read at an earlier slot of the pass
// (AnchoredWords.cpp and ShiftTracker::hold plan only such).
struct FusedPlan {
  struct Op {
    Anchor anchor;
    circuit::Mono gate = circuit::Mono::I;
    // its qubit depends on the first `depth` slots: it runs at that depth of the nested iteration, once per value of
    // them, before the deeper slots' nodes of its node or (`after`) after them
    std::size_t depth = 0;
    bool after = false;
    friend bool operator==(const Op &, const Op &) = default;
  };
  std::vector<std::size_t> slots; // the indices iterated, the first highest
  std::vector<Shift> held;        // the shift each slot's register holds during the pass
  std::vector<Op> ops;            // in the order the circuit applies them
  std::vector<ShiftEvent> shifts; // before the pass
  // the registers read as they are (ShiftTracker::hold), or shifted to the digits its ops all share (ShiftTracker::to)
  bool inPlace = true;
  // read as they are: the ends of the runs of `slots` whose order inside is free (each op's depth ends one), which
  // ShiftTracker::hold orders
  std::vector<std::size_t> levels;
  friend bool operator==(const FusedPlan &, const FusedPlan &) = default;
};

using StepPlan = std::variant<SweepPlan, FusedPlan>;

// coef·(the steps in the order the circuit applies them), summed over the indices.
struct WordPlan {
  math::XId coef;
  std::vector<StepPlan> steps;
  friend bool operator==(const WordPlan &, const WordPlan &) = default;
};
// The words route: each monomial's word, and where the group has a weight, the events that bring the index registers
// back to their own values after the last word, before the weighted preparation is undone (it reads those values).
struct IndexedPauliProducts {
  std::vector<WordPlan> words;
  std::vector<ShiftEvent> restore;
};

// The fused window: its anchors (bit m of the core's index the m-th) and the dense core of the sum.
struct DenseWindow {
  std::vector<Anchor> anchors;
  DenseCore core;
  // κ of the window's matrix (2^c × 2^c, bit m of an index the m-th anchor), 2c + 1 numbers: what the certificate's
  // product state is taken against (StateTerm.h)
  std::vector<math::Rational> kappa;
  // the 2c sweeps' shifts: the gather of anchor 0 … c − 1, then the scatter of c − 1 … 0
  std::vector<std::vector<ShiftEvent>> shifts;
  friend bool operator==(const DenseWindow &, const DenseWindow &) = default;
};

struct IndexedOperatorOperands {
  math::XId width;                   // its qubits (the reading's Qubits k: registerWidth)
  std::vector<math::PolyId> extents; // the family's indices
  std::vector<WordPlan> words;       // the words route
  std::vector<ShiftEvent> restore;   // the words route's registers brought back before a weighted preparation undone
  std::optional<IndexWeight> weight; // the weight every monomial has, a function of the indices
  std::optional<DenseWindow> dense;  // the dense route
  friend bool operator==(const IndexedOperatorOperands &, const IndexedOperatorOperands &) = default;
};

// The words route's description: one family group (its monomials sum over the same indices and have one weight, or
// none), each monomial a product of one-qubit monomial gates (X, Y, Z, S, a scalar) and earlier-qubit signs as factors
// of their own (Tails). It handles qubit positions that are not consecutive (a gate's qubit, or a sign's anchor, at a
// stride) and a weight that reads an index (prepared as the state of √|w| over the indices, AnchoredWeight.h). It does
// not handle a sign inside a factor (a sign whose anchor is above a gate of its factor: its operator depends on which
// side of the gates it multiplies, which the monomial does not keep). Example: Σ_k (k + 1)·X(2k)·Z(2k + 1), one group
// of weight k + 1, two gates at stride 2.
// A factor, or adjacent factors on one qubit: its gates on its anchor's qubit in order, their product (kept as the
// factors come, one multiplication each), and its earlier-qubit sign below it (`before`).
struct WordPiece {
  Anchor anchor;
  std::vector<circuit::Mono> gates;
  circuit::Mono before = circuit::Mono::I;
  Gate2 product{};
};

// One monomial as a Pauli word: its coefficient (the scalars and the gates' phases in), and its pieces in the order
// the circuit applies them (the rightmost factor first), every gate a one-qubit monomial gate in its normal form
// (MonomialGates), every anchor one some state of the registers serves (anchorHoldable).
struct PauliWord {
  normalize::TermId comp; // the monomial's comprehension, for the questions about its closed formulas
  math::XId coef;
  std::vector<WordPiece> pieces;
};

class PauliWordsOfOneGroup {
public:
  static constexpr HandledComplications handles{Complication::qubitPositionsAreNotConsecutive,
                                                Complication::weightReadsIndex};

  // every monomial's word, in the group's order: its anchors with their strides
  [[nodiscard]] const std::vector<PauliWord> &words() const { return words_; }
  // the weight every monomial has (the group's), the one it handles; none for a group of no weight
  [[nodiscard]] const std::optional<Weight> &weight() const { return weight_; }

private:
  template <class Contract>
  friend std::optional<Contract> describeIfHandled(math::ExactExprs &x, const FamilyGroup &group);
  // The group's words, or none where a factor is no one-qubit monomial operator, a scalar or a sign of its own (a
  // window of several qubits, an attached sign, another operator), every monomial is a multiple of the identity (the
  // constant diagonal's), or an anchor no state of the registers serves (AnchoredWords.cpp).
  static std::optional<PauliWordsOfOneGroup> of(math::ExactExprs &x, const FamilyGroup &group);
  PauliWordsOfOneGroup(std::vector<PauliWord> words, std::optional<Weight> weight)
      : words_(std::move(words)), weight_(std::move(weight)) {}

  std::vector<PauliWord> words_;
  std::optional<Weight> weight_;
};

// The words route of the checked words: each earlier-qubit sign's sweep with the pieces beside it that it carries, the
// runs of the others that read the same indices one pass each, the registers' shifts between them; with a weight, the
// last shifts undone. nullopt only where the run search's work is refused by the meter (a resource, not a form: the
// words were established by their contract). failure() after a diagnostic.
mlir::FailureOr<std::optional<IndexedPauliProducts>> wordsOf(MatchContext &cx, const normalize::Env &env,
                                                             const PauliWordsOfOneGroup &term);
// The dense route of `g`: every factor a Local on a window of qubits, all the monomials' anchors pairwise distinct for
// every index (decided), the sum's matrix real and rational, and its dense core. nullopt where not. failure() after a
// diagnostic.
mlir::FailureOr<std::optional<DenseWindow>> denseOfGroup(MatchContext &cx, const normalize::Env &env,
                                                         const FamilyGroup &g);

// The circuit of a leaf (AnchoredLower.cpp), on the system register `in`.
// translations that give the fused window the least norm, ranked by an estimate; none where the group is best as is.
mlir::FailureOr<std::optional<FamilyGroup>> symmetrized(MatchContext &cx, const FamilyGroup &g);

} // namespace marble::construct
