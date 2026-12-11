#pragma once

// A realization's gates as a lemma counts them: groups of gates of one kind, each with its own controls, an angle
// where it rotates, and a multiplicity, all expressions in the parameters; plus the qubits it holds. Its costs (α
// aside) follow both as it stands and in its controlled forms: under a combinator's branch every gate takes one more
// control, and the pricing rules cost that gate by gate. So a leaf's lemma is written once and priced under any
// number of controls.

#include <algorithm>
#include <compare>
#include <expected>
#include <list>
#include <map>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include "Support/KeptWords.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/OpenInteger.h"

namespace marble::select {

enum class GateKind : std::uint8_t {
  x,           // X, CNOT, CCX…: free with at most one control
  z,           // Z, CZ: as X
  h,           // free alone, 2 T with one control
  s,           // S or S†: free alone, a controlled phase at ±π/2 with one control (three rotations at ±π/4: 3 T)
  t,           // T or T†: 1 T alone, a controlled phase at ±π/4 with one control (3 R)
  swap,        // free alone, 1 AND with one control
  ry,          // Ry or Rz at an angle: one rotation alone, two at ±θ/2 with one control
  phase,       // P at an angle: one rotation alone, three at θ/2, −θ/2, θ/2 with one control
  gphase,      // a global phase: free alone, a phase on the control with one
  andGate,     // a temporary AND and its uncompute: 4 T; one more AND for each control in force
  computeAnd,  // only the computation of the temporary AND
  uncomputeAnd // only the uncompute of the temporary AND
};

// The ANDs of a root folded with the controls in force, gates only where some are: `conjunction`, the controls' AND
// into one temporary by a ladder (k − 1 ANDs and temporaries under k controls, none under one: that control itself);
// `child`, the AND of that conjunction and a literal (one AND and temporary under k ≥ 1; under none no gate, the node
// its literal). Their temporaries are all live at once (a tree's nodes: Tally::live, summed). `around`, a fold computed
// and uncomputed around one gadget with the gadget's first AND on it (circuit::addConstantUnder): k ANDs and
// temporaries under k ≥ 1, held only while that gadget runs, so a peak takes the most one holds, not their sum (the
// adds of separate terms merged into one inventory run one after another).
enum class Fold : std::uint8_t { none, conjunction, child, around };

enum class GatePresence : std::uint8_t { always, withOutsideControls, withoutOutsideControls, never };

// `count` gates of one kind, each with `controls` controls of its own and `inForce` more from the combinators around
// it; `angle` for ry, phase and gphase. An AND's own controls are its inputs, so `controls` is 0 for it. `angle` is
// absent where a rotation's angle is not one expression (a fallback's values at a target size, each its own), and
// each rotation is then counted as an R, a bound. It is also absent where the angle is known to be no multiple of π/4
// without being built (an LCU's branch rotations at a target, Combinators.h's genericBranch); each rotation is then
// exactly an R.
struct GateGroup {
  GateKind kind = GateKind::x;
  unsigned controls = 0;
  unsigned inForce = 0;
  std::optional<math::XId> angle;
  math::XId count;
  // A combinator's controls skip its gates (CircuitBuilder::Uncontrolled): they multiply to the identity by themselves
  // (a multiplexed rotation's CNOTs), or their own controls hold the combinator's (the classes' gates under a folded
  // root: Fold). Its `inForce` still counts: the controls the leaf puts in force itself (the flag an anchored family's
  // shift runs under).
  bool cancels = false;
  // An AND of a decision tree's root folded with the controls in force (Fold), priced by how many are in force (none
  // of them a control of its own); its temporaries are live beside the inventory's own (Tally::live).
  Fold fold = Fold::none;
  // A stand-in for a stretch of a circuit in a phase (FourierLemma.cpp's): its ladders and its controls' temporaries
  // count in the peak as its gates' would, but its gates count in nothing else (T, R, ANDs, gates).
  bool holdsOnly = false;
  // A padding flag on its piece's input, written before anything of the piece writes that input (a constant
  // diagonal's). A square sum's branch control need not reach it, since every member of the sum is 0 on padding (its
  // encodes lemma) and, where the flag is written, holds the input or a member's rows there. Tolerance passes through
  // ⊗, a scale, Σ, ⊕, a square sum and a product's right factor, but not a product's left factor, the blocks, or a sum
  // that is not square. Such a group reads its input and writes only the fresh flag, never a pooled clean qubit, so
  // the pool an LCU's branches share stays |0⟩ where a branch is off (Lower.cpp's sharedPool).
  bool tolerant = false;
  // No angle and unknown class: the rotations of a leaf whose counts are a bound at every size (Leaf::countClaim a
  // CountBound, or a fallback's values at a target size, each its own). Each is counted as an R, but the circuit may
  // write it as a Clifford or a T, so the bound's cost also counts the most Cliffords a rotation takes (Count.h's
  // kZRotationMostCliffords about Z, kRotationMostCliffords about another axis). An angle-less rotation known to be an
  // R is not unclassified (an LCU's branch rotations off every multiple of π/4, genericBranch; an exact leaf's, whose T
  // and R are the circuit's).
  bool unclassified = false;
  // Where set, the group is one form of a gadget that folds the controls in force over it into one qubit where they
  // number at least `from` (inForce + extra, as Fold counts them; its fold a Fold::conjunction), such as the constant
  // adder under controls (circuit::addConstantUnder: the adder under the controls, or the controlled adder under the
  // fold). The group is written only in its form: `folded`, where they number at least `from`, taking none of them (the
  // fold holds them); else where they are fewer, under them as any group. Never with `cancels`, which keeps a branch's
  // controls out of inForce.
  struct Form {
    unsigned from = 1;
    bool folded = false;
    friend auto operator<=>(const Form &, const Form &) = default;
  };
  std::optional<Form> whereControlled;
  // A reduction can select a different gate stream when the surrounding controls are absent.
  GatePresence occurs = GatePresence::always;
  // A conditional instruction may keep one freshly allocated wire per occurrence until output.
  bool keepsQubit = false;
  friend bool operator==(const GateGroup &, const GateGroup &) = default;
};

template <class Phases, class Groups = std::vector<GateGroup>> struct InventoryWithPhases {
  Groups groups;
  math::XId width;       // the data register's width: the largest of the shapes it reads and writes
  math::XId ancillas;    // the qubits it allocates and keeps: flags, scaling qubits, fresh registers
  math::XId temporaries; // the peak of its live temporaries
  // A leaf's parts that run one after another, each with its own groups and temporaries (the fused sum's bases, then
  // its middle). Where not empty, the peak is the largest phase's rather than one formula over all the groups, which
  // would take every phase's temporaries as live beside every gate. Built by phased(), whose flat fields bound each
  // phase's (all their groups, the largest temporaries and `beside`), so an inventory that flattens it (a
  // realization's, which keeps a leaf's groups and registers and no phase: Realization.h's inventoryOf) still bounds
  // its peak.
  Phases phases{};
  // Temporaries live beside the AND targets that hold no ladder of their own (a gadget's product register, its flag):
  // added whole to the peak whatever controls are in force, whereas the rest of the peak scales with the ladders
  // (peakOf, withPeak). Set on a phase for the stretch of circuit whose peak it is (Construct/FourierLemma.cpp: an
  // adder modulo K under a control, its flag beside its carries).
  std::optional<math::XId> beside;
  // Field by field: two equal phases of one inventory hold as much at once, so its peak reads one of them.
  friend bool operator==(const InventoryWithPhases &, const InventoryWithPhases &) = default;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords =
      kKeptWords<Groups> + (kKeptWords<math::XId> * 3) + kKeptWords<Phases> + kKeptWords<std::optional<math::XId>>;
};

// Phases are stored in preorder. Each phase counts the following entries below it.
// Copies and destruction therefore visit a flat sequence even for nested phases.
using InventoryPhase = InventoryWithPhases<std::size_t>;
using Inventory = InventoryWithPhases<std::list<InventoryPhase>>;
void appendPhase(Inventory &inventory, Inventory phase);
std::vector<Inventory> takePhases(Inventory &inventory);
InventoryPhase &phaseAt(Inventory &inventory, std::size_t index);

// Whether every rotation with an explicit angle has a proved class. A proved π multiple also classifies
// its half under a control, and twice a multiple of π/4 cannot lie outside that grid.
bool rotationClassesAreProved(math::ExactExprs &x, const Inventory &inventory);

// The costs, α aside, of a realization or a leaf whose every gate takes `extra` more controls.
struct GateCost {
  math::XId t;
  math::XId r;
  math::XId ands;
  math::XId qubits;
  math::XId
      gates; // the gates its circuit writes, Cliffords and each AND's uncompute too (Budget::circuit_gates reads them)
  std::optional<math::XId> conditionalAncillas;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = (kKeptWords<math::XId> * 5) + kKeptWords<std::optional<math::XId>>;
};
// `branches` of the `extra` are square sums' branch controls, which its tolerant groups do not take (peakOf, tallyAt
// alike); an inventory built by the combinators has none: inventoryOf leaves them out of the groups' inForce.
GateCost costOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches = 0);
// Its gates' costs alone, its qubits 0: what a realization composes from its parts' (Realization.h's costOf).
GateCost gatesOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches = 0);
// The Clifford gates of its Clifford+T expansion under `extra` more controls (Count.h's rows: each AND's and its
// uncompute's among them), as an expression: made only for a cost model that counts them (Select/CostModel.h), so
// the other models build no extra expression.
math::XId cliffordsOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches = 0);
// One inventory's peak of live temporaries under `extra` more controls on each gate: its temporaries, each an AND's
// target with its ladder under the controls in force, and the most one gate's controls hold beside them. costOf's
// qubits are width + ancillas + this; a realization's, its parts' peaks' maximum (qubitsOf, Combinators.cpp), since
// its parts run one after another.
math::XId peakOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches = 0);

// The same costs' values at one target size, from the same rules (Inventory.cpp's walk), for selection's dominance
// (Pricing.cpp). Valuing the counts directly avoids building and folding an expression per candidate, which is costly
// on realizations of hundreds of groups (a compression's leaf, one rotation group per angle). A tally holds the gates'
// counts under `extra` more controls on each, before the ANDs' 4 T and their Cliffords; registers hold the data
// register's width, the ancillas kept, and the temporaries' peak. A count is its digits, or where it reads a power too
// long to write out (27^(3n) gates at n = 2^100) the expression that keeps the power open (math::OpenInteger): a
// candidate's counts are composed from its parts' at any size, the same way.
struct Tally {
  math::OpenInteger peak; // the most temporaries live at once (peakOf's value), of a part or the largest of its parts'
  math::OpenInteger t;
  math::OpenInteger r;
  math::OpenInteger ands;
  math::OpenInteger gates;
  math::OpenInteger cliffords; // the Clifford+T expansion's Cliffords (Count.h), the ANDs' apart; valued from what the
                               // other counts read, so it values no extra expression
  // the most temporaries one gate's controls, or one gadget's fold (Fold::around), hold: a maximum, sound because
  // inside the folded form none of the gadget's own gates takes a control in force beside the fold (its carries' ANDs
  // have none held, its CNOTs one control of their own), so the fold's are the only temporaries its gates add
  math::Integer implied{0};
  math::Integer laddered{0}; // the most controls in force over an AND
  // the temporaries a conjunction's or a child's ANDs hold (Fold::conjunction, Fold::child: a tree's nodes, all live
  // at once), beside the others: a sum
  math::OpenInteger live;
  math::OpenInteger conditionalAncillas;
  bool exactRotations = true;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords =
      (kKeptWords<math::OpenInteger> * 8) + (kKeptWords<math::Integer> * 2) + kKeptWords<bool>;
};
struct Registers {
  math::OpenInteger width;
  math::OpenInteger ancillas;
  math::OpenInteger temporaries;
  math::OpenInteger beside;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = 4 * kKeptWords<math::OpenInteger>;
};
struct GateCounts {
  math::OpenInteger t;
  math::OpenInteger r;
  math::OpenInteger ands;
  math::OpenInteger qubits;
  math::OpenInteger gates;
  math::OpenInteger cliffords; // the Clifford+T expansion's, each AND's and its uncompute's among them
  math::OpenInteger ancillas;  // all held ancillas in this control setting
};
// Each count's and each angle's value at one target, computed once there.
struct CountMemo {
  std::map<math::XId, math::Rational> values;       // an expression's value at the target, where it is a number
  std::map<math::XId, math::XId> opened;            // and where it reads a power kept open: its closed expression
  std::map<math::XId, math::RotationClass> classes; // an angle's class or provisional R bound
  std::map<math::XId, math::XId> halves;            // an angle's half
};
// The tally at one target. Cliffords are counted only with `cliffords` (a cost model that counts them), so rotations'
// half-angles are valued only then.
std::expected<Tally, math::Error> tallyAt(math::ExactExprs &x, const Inventory &inventory, unsigned extra,
                                          unsigned branches, const math::Names &names, CountMemo &memo, bool cliffords);
std::expected<Registers, math::Error> registersAt(math::ExactExprs &x, const Inventory &inventory,
                                                  const math::Names &names, CountMemo &memo);
// A count's value at the target.
std::expected<math::OpenInteger, math::Error> valueAt(math::ExactExprs &x, math::XId count, const math::Names &names,
                                                      CountMemo &memo);
// The three below do the counts' arithmetic with `counts` (math::OpenIntegers), which keeps the cause where a count
// kept open could not be made (the meter refused the work): the caller reads counts.failure() after them.
// The gates of two parts, one after the other or side by side: counts added, the peaks the larger.
void add(math::OpenIntegers &counts, Tally &into, const Tally &other);
// The same of many parts at once: each count one sum of them all (a part at a time rebuilds a sum of open counts for
// each: quadratic in the parts).
void add(math::OpenIntegers &counts, Tally &into, std::span<const Tally> others);
// One inventory's tally with its peak (peakOf's value at the target): tallyAt's, its temporaries from `registers`.
Tally withPeak(math::OpenIntegers &counts, Tally tally, const Registers &registers);
// costOf's at one target: T with the ANDs' 4 T each, the Cliffords with theirs, the qubits the registers and the
// tally's peak.
GateCounts countsOf(math::OpenIntegers &counts, const Tally &tally, const Registers &registers);

// An inventory's registers as expressions in the parameters (Registers holds their values at one target): its fields
// beside its gate groups. A realization's are composed from its parts' and its own (Realization.h's registersOf),
// reading no gate group.
struct RegisterExpressions {
  math::XId width;
  math::XId ancillas;
  math::XId temporaries;
  std::optional<math::XId> beside;
  // The words its fields take where it is kept (Support/KeptWords.h); a field added above is counted here.
  static constexpr std::uint64_t kWords = (kKeptWords<math::XId> * 3) + kKeptWords<std::optional<math::XId>>;
};
RegisterExpressions registersOf(const Inventory &inventory);
// The registers of parts run one after another: the data register the wider, the ancillas side by side, the
// temporaries' peak the larger, `beside` the larger.
RegisterExpressions sequenced(math::ExactExprs &x, const RegisterExpressions &first, const RegisterExpressions &second);

// Gate groups joined one after another (parts run in turn): a group added as it is keeps its own place; a group merged
// joins the first group alike in kind, controls, angle and cancelling (their counts added), or comes last. Each group's
// place is found by one lookup, so joining n groups to many costs n lookups, not a pass over the many.
class MergedGroups {
public:
  MergedGroups() = default;
  explicit MergedGroups(std::vector<GateGroup> groups);
  void add(const GateGroup &group);
  void merge(math::ExactExprs &x, const GateGroup &group);
  // f on every group, then each group's place keyed again (f may make two groups alike; the first stays the place).
  template <class F> void change(const F &f) {
    std::ranges::for_each(groups_, f);
    reindex();
  }
  [[nodiscard]] std::vector<GateGroup> release() && { return std::move(groups_); }

private:
  using Key = std::tuple<GateKind, unsigned, unsigned, std::optional<math::XId>, bool, Fold, bool, bool, bool,
                         std::optional<GateGroup::Form>, GatePresence, bool>;
  static Key keyOf(const GateGroup &g);
  void reindex();
  std::vector<GateGroup> groups_;
  std::map<Key, std::size_t> at_;
};

// The inventory of `phases` run one after another, beside `beyond` (gates no phase holds, priced with them): its groups
// `beyond`'s and the phases', its temporaries and `beside` the phases' largest.
Inventory phased(math::ExactExprs &x, std::vector<Inventory> phases, std::vector<GateGroup> beyond, math::XId width,
                 math::XId ancillas);
// Adds a group to an inventory. A phased inventory's peak is its phases', so a group added after them is also a phase
// of its own; otherwise its ladder would count in no peak (a leaf's global phase after its stretches).
void append(math::ExactExprs &x, Inventory &inventory, GateGroup group);
// What a combinator does to the gate groups of a part it runs: the controls it adds to a group still tolerant and to
// any other (a group that cancels takes none: its gates multiply to the identity uncontrolled), and whether it leaves
// every group intolerant (a flag no longer on its sum's input: a product's left factor, the blocks). A square sum's
// branch adds one control to each intolerant group and none to a tolerant one. Changes compose: a part under two
// combinators takes the inner's, then the outer's on what the inner left.
struct ControlsAdded {
  unsigned onTolerant = 0;
  unsigned onIntolerant = 0;
  bool makesIntolerant = false;
  // This change made after `inner` (the change of a combinator nearer the group).
  [[nodiscard]] ControlsAdded after(const ControlsAdded &inner) const;
  [[nodiscard]] GateGroup applied(GateGroup group) const;
  [[nodiscard]] bool addsNothing() const { return onTolerant == 0 && onIntolerant == 0 && !makesIntolerant; }
};
// `inner`'s gates with `extra` more controls each, as a combinator's branch holds them; with `branch` (a square sum's
// branch) its tolerant groups take none (ControlsAdded{branch ? 0 : extra, extra}).
Inventory controlled(const Inventory &inner, unsigned extra, bool branch = false);
// `inner` with no tolerant group: where a flag is no longer on its sum's input (a product's left factor, the blocks;
// ControlsAdded{.makesIntolerant = true}).
Inventory intolerant(Inventory inner);

// A conservative description of the external controls a tally can observe.
struct ControlReadings {
  bool extra = false;
  bool branches = false;
};
ControlReadings inventoryControlReadings(const Inventory &inventory);
// `inner` with each angle-less rotation unclassified (GateGroup::unclassified): a bound's leaf's.
Inventory unclassified(Inventory inner);

} // namespace marble::select
