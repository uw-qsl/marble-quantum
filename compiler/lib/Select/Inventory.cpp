#include "Inventory.h"

#include <algorithm>
#include <array>
#include <map>
#include <tuple>

#include <ankerl/unordered_dense.h>

#include "llvm/ADT/Hashing.h"

#include "marble/Circuit/Count.h"

#include "marble/math/TraversalFrame.h"

namespace marble::select {
namespace {

using PhaseView = InventoryWithPhases<std::size_t, llvm::ArrayRef<GateGroup>>;

template <class Parts> PhaseView viewOf(const InventoryWithPhases<Parts> &part, std::size_t descendants) {
  return {.groups = part.groups,
          .width = part.width,
          .ancillas = part.ancillas,
          .temporaries = part.temporaries,
          .phases = descendants,
          .beside = part.beside};
}

// The child consumes its own descendants from the same preorder traversal before the next sibling starts.
PhaseView nextPhase(PhaseView &parent, std::list<InventoryPhase>::const_iterator &next) {
  const InventoryPhase &child = *next++;
  parent.phases -= 1 + child.phases;
  return viewOf(child, child.phases);
}

// The phases of one part, each distinct one read once. A peak is the largest phase's, and a phase repeated (a gadget
// run once for each of many alike components) holds no more at once than one copy of it, so the work of a peak is that
// of the distinct phases, not of every repeat. Two phases are the same where they and the phases below them are equal,
// field by field (a stretch of the preorder list); the hash reads a phase's own sizes and its groups' counts.
class DistinctPhases {
public:
  using Place = std::list<InventoryPhase>::const_iterator;
  // Whether an equal phase was given before; `phase` is remembered where not.
  bool repeats(Place phase) {
    llvm::hash_code hash = llvm::hash_combine(phase->width.value, phase->ancillas.value, phase->temporaries.value,
                                              phase->phases, phase->groups.size());
    for (const GateGroup &group : phase->groups) {
      hash = llvm::hash_combine(hash, group.kind, group.controls, group.count.value);
    }
    llvm::SmallVector<Place, 1> &alike = seen_[hash];
    const auto same = [&](Place earlier) {
      return std::equal(phase, std::next(phase, static_cast<std::ptrdiff_t>(1 + phase->phases)), earlier);
    };
    if (llvm::any_of(alike, same)) {
      return true;
    }
    alike.push_back(phase);
    return false;
  }

private:
  ankerl::unordered_dense::map<std::size_t, llvm::SmallVector<Place, 1>> seen_;
};

math::Rational frac(std::int64_t p, std::int64_t q) {
  return *math::Rational::fraction(math::Integer(p), math::Integer(q));
}

// A rotation's Cliffords by Count.h's conventions. About an axis other than Z (the ry kind: Ry and Rz), its normal
// form's bound (rotationCliffords) for a Clifford or a T rotation; about Z, its residue (1 for an S, else 0); an R's
// come from its synthesis (a cost model's). With no angle, the most it can take (a bound) or none (a generic angle).
constexpr std::int64_t kCliffordRotation = circuit::rotationCliffords<std::int64_t>(0);
constexpr std::int64_t kTRotation = circuit::rotationCliffords<std::int64_t>(1);
constexpr bool aboutZ(GateKind kind) { return kind != GateKind::ry; }
std::int64_t unclassifiedCliffords(const GateGroup &g) {
  return !g.unclassified ? 0
                         : static_cast<std::int64_t>(aboutZ(g.kind) ? circuit::kZRotationMostCliffords
                                                                    : circuit::kRotationMostCliffords);
}
// An AND's T and the Cliffords of an AND pair. A separately stated direction adjusts the pair's Cliffords.
constexpr auto kAndT = static_cast<std::int64_t>(circuit::kAndT);
constexpr auto kUnandCliffords = static_cast<std::int64_t>(circuit::kUnandCliffords);
constexpr auto kAndPairCliffords = static_cast<std::int64_t>(circuit::kAndCliffords) + kUnandCliffords;

// The pricing rules, applied group by group to a tally: `andGates(g, k)` k·|g| ANDs, `gate(g, k)` k·|g| gates
// written, `fixedCost(g, k, rotation)` k·|g| T (or R), `clifford(g, k)` k·|g| Cliffords of the gates' Clifford+T
// expansion (Count.h's; the ANDs' are counted with them), `rotate(g, k, angle)` k·|g| rotations at `angle` (each
// counted R where there is none) with their normal form's Cliffords, `hold(implied, k, g)` k where |g| ≥ 1 into the
// most a gate's controls or one gadget's fold (Fold::around) hold (implied) or the most in force over an AND
// (laddered), `live(g, k)` k·|g| temporaries of a conjunction's or a child's ANDs (Fold::conjunction, Fold::child), all
// live at once. Its two tallies are costOf's expression and tallyAt's value at one target, so both price by the same
// rules.
template <class Tally>
void walk(math::ExactExprs &x, llvm::ArrayRef<GateGroup> groups, unsigned extra, unsigned branches, Tally &tally) {
  for (const GateGroup &g : groups) {
    if (g.occurs == GatePresence::never || (g.occurs == GatePresence::withOutsideControls && extra == 0) ||
        (g.occurs == GatePresence::withoutOutsideControls && extra != 0)) {
      continue;
    }
    if (g.whereControlled.has_value() && g.whereControlled->folded != (g.inForce + extra >= g.whereControlled->from)) {
      continue; // the gadget's other form
    }
    if (g.keepsQubit) {
      tally.keep(g);
    }
    // the controls combinators added (each costs an AND's ladder), less square sums' branches where a flag tolerates
    // them; none for a gadget's folded form, whose fold holds them
    const unsigned held = g.whereControlled.has_value() && g.whereControlled->folded ? 0
                          : g.cancels ? g.inForce
                                      : g.inForce + extra - (g.tolerant ? std::min(branches, extra) : 0);
    const unsigned c = g.controls + held;
    const auto half = [&] { return g.angle.transform([&](math::XId a) { return tally.half(a); }); };
    if (g.holdsOnly) { // a stretch's stand-in: what its gates hold, no gate
      if (g.kind == GateKind::andGate || g.kind == GateKind::computeAnd || g.kind == GateKind::uncomputeAnd) {
        tally.hold(true, held, g);
        tally.hold(false, held, g);
      } else if (g.kind == GateKind::swap && c >= 1) {
        tally.hold(true, c, g);
      } else if (c >= 2) {
        tally.hold(true, c - 1, g);
      }
      continue;
    }
    if (g.fold != Fold::none) { // a root folded with the controls in force: their ladder, or one AND of it
      const unsigned in = g.inForce + extra;
      const unsigned ands = g.fold == Fold::conjunction ? (in >= 2 ? in - 1 : 0)
                            : g.fold == Fold::around    ? in
                                                        : (in >= 1 ? 1 : 0);
      if (ands > 0) {
        tally.andGates(g, ands);
        tally.gate(g, 2 * static_cast<std::int64_t>(ands));
        if (g.fold == Fold::around) {
          tally.hold(true, ands, g); // the most one gadget's fold holds
        } else {
          tally.live(g, ands);
        }
      }
      continue;
    }
    if (g.kind == GateKind::andGate || g.kind == GateKind::computeAnd || g.kind == GateKind::uncomputeAnd) {
      const std::int64_t computed = held == 0 ? 1 : static_cast<std::int64_t>(held) + 1; // the AND and its ladder
      if (g.kind != GateKind::uncomputeAnd) {
        tally.andGates(g, computed);
      }
      if (g.kind == GateKind::computeAnd) {
        tally.clifford(g, -computed * kUnandCliffords);
      } else if (g.kind == GateKind::uncomputeAnd) {
        tally.clifford(g, computed * kUnandCliffords);
      }
      tally.gate(g, g.kind == GateKind::andGate ? 2 * computed : computed);
      tally.hold(true, held, g);
      tally.hold(false, held, g);
      continue;
    }
    tally.gate(g, 1); // one gate, its controls its own (the ANDs that bring them to one are counted, not written)
    if (c >= 2) {     // c − 1 ANDs bring the controls to one
      tally.andGates(g, c - 1);
      tally.hold(true, c - 1, g);
    }
    switch (g.kind) {
    case GateKind::x:
    case GateKind::z:
      if (c >= 1) {
        tally.clifford(g, 1); // a CNOT or CZ; alone a Pauli
      }
      break;
    case GateKind::h:
      if (c >= 1) {
        tally.fixedCost(g, 2, false);
      }
      tally.clifford(g, c >= 1 ? circuit::kControlledHCliffords : 1);
      break;
    case GateKind::s:
      if (c >= 1) {
        tally.fixedCost(g, 3, false); // three phases at ±π/4, each a T (Count.h: about Z, no Clifford)
        tally.clifford(g, circuit::kControlledRotationCliffords + (3 * circuit::zRotationCliffords(1)));
      } else {
        tally.clifford(g, 1);
      }
      break;
    case GateKind::t:
      tally.fixedCost(g, c >= 1 ? 3 : 1, c >= 1); // alone 1 T; controlled, three at ±π/8
      // alone the phase at ±π/4 lowering writes, its T and no Clifford; controlled, its two CNOTs (three R)
      tally.clifford(g, c >= 1 ? circuit::kControlledRotationCliffords : circuit::zRotationCliffords(1));
      break;
    case GateKind::swap:
      tally.clifford(g, circuit::kSwapCliffords);
      if (c >= 1) { // a Fredkin's AND, its temporary live beside the ladder's c − 1
        tally.andGates(g, 1);
        tally.hold(true, c, g);
      }
      break;
    case GateKind::ry:
      if (c >= 1) {
        tally.clifford(g, circuit::kControlledRotationCliffords);
      }
      c == 0 ? tally.rotate(g, 1, g.angle) : tally.rotate(g, 2, half());
      break;
    case GateKind::phase:
      if (c >= 1) {
        tally.clifford(g, circuit::kControlledRotationCliffords);
      }
      c == 0 ? tally.rotate(g, 1, g.angle) : tally.rotate(g, 3, half());
      break;
    case GateKind::gphase:
      if (c >= 1) {
        tally.rotate(g, 1, g.angle); // a phase on the control
      }
      break;
    case GateKind::andGate:
    case GateKind::computeAnd:
    case GateKind::uncomputeAnd:
      break;
    }
  }
  (void)x;
}

// The expression: T, R, the ANDs and the gates written; or, with `cliffords`, the ANDs and the Cliffords (cliffordsOf),
// which the other costs' expressions never build.
struct Symbolic {
  math::ExactExprs &x;
  std::vector<math::XId> t, r, ands, written;
  llvm::SmallVector<math::XId, 0> conditionalAncillas;
  void keep(const GateGroup &g) { conditionalAncillas.push_back(g.count); }
  bool cliffords = false;
  std::vector<math::XId> c{};
  // The most temporaries a single gate's controls, or one gadget's fold (Fold::around), hold while it runs, and the
  // most controls in force over an AND (each live AND holds as many ladder temporaries). A maximum suffices for a fold:
  // inside the folded form no gate of the gadget takes a control in force beside it. A group counts only where its
  // count is at least 1 at the target size, so gates a size has none of hold nothing there and the peak is not
  // overstated.
  std::vector<math::XId> implied{x.number(math::Rational(0))};
  std::vector<math::XId> laddered{x.number(math::Rational(0))};
  std::vector<math::XId> held{x.number(math::Rational(0))}; // a conjunction's and children's temporaries, all live

  [[nodiscard]] math::XId n(std::int64_t v) const { return x.number(math::Rational(v)); }
  [[nodiscard]] math::XId times(const GateGroup &g, std::int64_t k, math::XId e) const {
    return x.mul(std::vector<math::XId>{n(k), g.count, e});
  }
  [[nodiscard]] math::XId half(math::XId a) const { return x.mul(x.number(frac(1, 2)), a); }
  void andGates(const GateGroup &g, std::int64_t k) { ands.push_back(times(g, k, n(1))); }
  void gate(const GateGroup &g, std::int64_t k) {
    if (!cliffords) {
      written.push_back(k == 1 ? g.count : times(g, k, n(1)));
    }
  }
  void fixedCost(const GateGroup &g, std::int64_t k, bool rotation) {
    if (!cliffords) {
      (rotation ? r : t).push_back(times(g, k, n(1)));
    }
  }
  void clifford(const GateGroup &g, std::int64_t k) {
    if (cliffords) {
      c.push_back(times(g, k, n(1)));
    }
  }
  // 1 where a rotation by `a` is a Clifford, else 0
  [[nodiscard]] math::XId cliffordClass(math::XId a) const {
    return x.add(std::vector<math::XId>{n(1), x.neg(x.tcount(a)), x.neg(x.rcount(a))});
  }
  void rotate(const GateGroup &g, std::int64_t k, std::optional<math::XId> angle) {
    if (cliffords) { // Count.h's: about Z an S's one (a Clifford whose half is none), else the normal form's bound
      if (!angle.has_value()) {
        c.push_back(times(g, k, n(unclassifiedCliffords(g))));
      } else if (aboutZ(g.kind)) {
        // a Clifford whose half is none, as one product: no term below zero where the two classes were decided apart
        c.push_back(times(g, k, x.mul(cliffordClass(*angle), x.sub(n(1), cliffordClass(half(*angle))))));
      } else {
        c.push_back(times(
            g, k, x.add(x.mul(n(kCliffordRotation), cliffordClass(*angle)), x.mul(n(kTRotation), x.tcount(*angle)))));
      }
      return;
    }
    if (!angle.has_value()) {
      r.push_back(times(g, k, n(1)));
      return;
    }
    t.push_back(times(g, k, x.tcount(*angle)));
    r.push_back(times(g, k, x.rcount(*angle)));
  }
  void hold(bool imply, unsigned k, const GateGroup &g) {
    if (k > 0 && !cliffords) {
      (imply ? implied : laddered).push_back(x.mul(n(k), x.positive(g.count)));
    }
  }
  void live(const GateGroup &g, unsigned k) {
    if (!cliffords) {
      held.push_back(times(g, k, n(1)));
    }
  }
};

} // namespace

GateCost gatesOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches) {
  Symbolic s{.x = x, .t = {}, .r = {}, .ands = {}, .written = {}};
  walk(x, inventory.groups, extra, branches, s);
  const math::XId allAnds = x.add(s.ands);
  s.t.push_back(x.mul(s.n(kAndT), allAnds));
  return GateCost{.t = x.add(s.t),
                  .r = x.add(s.r),
                  .ands = allAnds,
                  .qubits = x.number(math::Rational(0)),
                  .gates = x.add(s.written),
                  .conditionalAncillas =
                      s.conditionalAncillas.empty() ? std::nullopt : std::optional(x.add(s.conditionalAncillas))};
}

math::XId cliffordsOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches) {
  Symbolic s{.x = x, .t = {}, .r = {}, .ands = {}, .written = {}, .cliffords = true};
  walk(x, inventory.groups, extra, branches, s);
  return x.add(x.add(s.c), x.mul(s.n(kAndPairCliffords), x.add(s.ands)));
}

bool rotationClassesAreProved(math::ExactExprs &x, const Inventory &inventory) {
  math::Context &context = x.context();
  // The inventory is complete. Its count proof may use the remaining work and leave the upper bound if cut.
  const math::MeterScope proof(context, math::ScopeKind::optional_read, context.work_left());
  return !proof.refusal() && std::ranges::all_of(inventory.groups, [&](const GateGroup &group) {
    return !group.unclassified && (!group.angle || (x.rotation(*group.angle).decided && !proof.refusal()));
  });
}

GateCost costOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches) {
  GateCost out = gatesOf(x, inventory, extra, branches);
  // The live temporaries, each an AND's target with its ladder's under the controls in force, and the most one gate's
  // controls hold beside them (peakOf): one inventory's, its parts as one; a realization's peak is its parts' largest
  // (qubitsOf), since they run one after another.
  const math::XId temporaries = peakOf(x, inventory, extra, branches);
  out.qubits = x.add(std::vector<math::XId>{inventory.width, inventory.ancillas, temporaries});
  if (out.conditionalAncillas) {
    out.qubits = x.add(out.qubits, *out.conditionalAncillas);
  }
  return out;
}

namespace {

// An expression's exact value at the target, each node valued once per target: a number, or where it reads a power
// too long to write out (ExactExprs::pow_open), its closed expression with that power kept open. A sum or product is
// valued from its operands: a realization's inventory adds the counts of groups its parts share (MergedGroups::merge),
// so each combination's counts are new sums of counts already valued, numbers added as numbers and a value kept open as
// an expression. Any other node takes the general evaluation (ExactExprs::at). The failure kept (counts.failure()) is
// the first met, the cause: a later one is read past a placeholder 0, or after the meter has refused.
struct Valuer {
  Valuer(math::ExactExprs &exprs, const math::Names &point, CountMemo &known)
      : x(exprs), names(point), memo(known), counts(exprs) {}

  math::ExactExprs &x;
  const math::Names &names;
  CountMemo &memo;
  math::OpenIntegers counts; // the counts' arithmetic at the target, and the first failure

  // A value at the target: the number, or the closed expression of a value kept open.
  struct Value {
    math::Rational number;
    math::XId open{};
  };
  // A value made before, as it was kept.
  [[nodiscard]] std::optional<Value> madeBefore(math::XId e) const {
    if (const auto found = memo.values.find(e); found != memo.values.end()) {
      return Value{.number = found->second};
    }
    if (const auto found = memo.opened.find(e); found != memo.opened.end()) {
      return Value{.number = math::Rational(0), .open = found->second};
    }
    return std::nullopt;
  }
  // Keeps a value, where no failure was met: a value built on a failed part's placeholder 0 is no value, and
  // memoized it would price later candidates below their costs.
  Value kept(math::XId e, Value value) {
    if (!counts.failure().has_value()) {
      if (value.open == math::XId{}) {
        memo.values.emplace(e, value.number);
      } else {
        memo.opened.emplace(e, value.open);
      }
    }
    return value;
  }
  // The value a closed expression is: its number where it folded to one, else itself, kept open. No expression (the
  // meter refused its work) is a failure.
  Value closedValue(math::XId closed) {
    if (closed == math::XId{}) {
      static_cast<void>(counts.of(closed)); // keeps the refusal
      return Value{.number = math::Rational(0)};
    }
    if (std::optional<math::Rational> number = x.rational(closed)) {
      return Value{.number = *std::move(number)};
    }
    return Value{.number = math::Rational(0), .open = closed};
  }
  Value value(math::XId root) {
    if (const std::optional<Value> known = madeBefore(root)) {
      return *known;
    }
    if (const math::XOp op = x.node(root).op; op != math::XOp::add && op != math::XOp::mul) {
      return valued(root); // no sum or product to walk
    }
    // sums and products of counts nested at any depth, on the shared frames; a part valued before is read, not visited
    using Frame = TraversalFrame<math::XId, Value>;
    return Frame::run(root, [&](math::XId e) -> Frame {
      const math::ExactExprs::Node &node = x.node(e);
      if (node.op != math::XOp::add && node.op != math::XOp::mul) {
        co_return valued(e);
      }
      const bool sum = node.op == math::XOp::add; // read before evaluating makes nodes
      math::Rational v(sum ? 0 : 1);
      std::vector<math::XId> open;                   // the operands kept open
      const std::vector<math::XId> args = node.args; // a copy: evaluating makes nodes
      for (const math::XId a : args) {
        const std::optional<Value> known = madeBefore(a);
        const Value part = known.has_value() ? *known : co_await a;
        if (part.open != math::XId{}) {
          open.push_back(part.open);
        } else {
          v = sum ? v + part.number : v * part.number;
        }
      }
      if (open.empty()) {
        co_return kept(e, Value{.number = std::move(v)});
      }
      // with an operand kept open: the numbers' sum or product beside it, as an expression. A product's open
      // operands keep their powers open (mul_open), and its number multiplies each term of what they make.
      const math::XId number = x.number(v);
      if (sum) {
        open.push_back(number);
        co_return kept(e, closedValue(x.add(open)));
      }
      const std::array factors{number, open.size() == 1 ? open.front() : x.mul_open(open)};
      const std::array terms{x.mul(factors)};
      co_return kept(e, closedValue(x.add(terms)));
    });
  }
  // A node that is no sum or product, by the general evaluation (ExactExprs::at): its number; or, closed with a power
  // past the precision at which powers are kept open and no bound found by lowering, the expression.
  Value valued(math::XId e) {
    std::expected<math::XId, math::Error> at = x.at(e, names, math::Powers::open);
    if (!at.has_value()) {
      counts.fail(std::move(at).error());
      return Value{.number = math::Rational(0)};
    }
    if (std::optional<math::Rational> number = x.rational(*at)) {
      return kept(e, Value{.number = *std::move(number)});
    }
    if (!x.context().meter_refused() && x.closed(*at) && !x.reads_found(*at) &&
        x.open_power_limit(*at, math::Powers::open).has_value()) {
      return kept(e, Value{.number = math::Rational(0), .open = *at});
    }
    // no number and no value kept open: why, as the evaluation to a number says it (the refusal in force, or a fault)
    const std::expected<math::Rational, math::Error> why = x.rational_at(e, names, math::Powers::open);
    counts.fail(why.has_value() ? math::Error{.code = math::ErrorCode::internal,
                                              .message = "a value at the point that has no number"}
                                : why.error());
    return Value{.number = math::Rational(0)};
  }
  math::OpenInteger operator()(math::XId e) {
    const Value v = value(e);
    if (v.open != math::XId{}) {
      return counts.of(v.open);
    }
    if (!v.number.is_integer()) {
      counts.fail(
          math::Error{.code = math::ErrorCode::internal, .message = "a count that is not an integer at the point"});
      return {};
    }
    return {v.number.numerator()};
  }
  // A count that is always a small number (a rotation's class: 0 or 1): its digits.
  math::Integer written(math::XId e) {
    const math::OpenInteger v = (*this)(e);
    if (v.written() == nullptr) {
      counts.fail(math::Error{.code = math::ErrorCode::internal, .message = "a rotation's class that is no number"});
      return math::Integer(0);
    }
    return *v.written();
  }
};

// The rows' counts at the target, the Cliffords with `cliffords` (a cost model that counts them: their half-angles'
// classes valued only then).
struct Numeric {
  math::ExactExprs &x;
  Valuer &at;
  bool cliffords;
  Tally out;

  [[nodiscard]] math::XId half(math::XId a) const {
    if (const auto found = at.memo.halves.find(a); found != at.memo.halves.end()) {
      return found->second;
    }
    const auto value = x.mul(x.number(frac(1, 2)), a);
    if (value != math::XId{} && !x.context().meter_refused()) {
      at.memo.halves.emplace(a, value);
    }
    return value;
  }
  // k times the group's count; and a count with that many more
  [[nodiscard]] math::OpenInteger times(std::int64_t k, const math::OpenInteger &count) const {
    return at.counts.product(math::OpenInteger(math::Integer(k)), count);
  }
  [[nodiscard]] math::OpenInteger times(std::int64_t k, const GateGroup &g) const { return times(k, at(g.count)); }
  void more(math::OpenInteger &into, const math::OpenInteger &count) const { into = at.counts.sum(into, count); }
  void andGates(const GateGroup &g, std::int64_t k) { more(out.ands, times(k, g)); }
  void gate(const GateGroup &g, std::int64_t k) { more(out.gates, times(k, g)); }
  void fixedCost(const GateGroup &g, std::int64_t k, bool rotation) { more(rotation ? out.r : out.t, times(k, g)); }
  void clifford(const GateGroup &g, std::int64_t k) {
    if (cliffords) {
      more(out.cliffords, times(k, g));
    }
  }
  math::RotationClass classOf(math::XId a) {
    if (const auto known = at.memo.classes.find(a); known != at.memo.classes.end()) {
      return known->second;
    }
    const auto t = x.tcount(a);
    const bool closed = x.closed(a);
    auto proof = closed ? x.rotation(a) : math::RotationClass{};
    const auto r = closed ? x.number(math::Rational(proof.rotation == math::Rotation::r ? 1 : 0)) : x.rcount(a);
    const math::Integer pricedT = at.written(t);
    const math::Integer pricedR = at.written(r);
    if (!closed && pricedR != math::Integer(0)) {
      const auto value = x.at(a, at.names, math::Powers::open);
      if (!value) {
        at.counts.fail(value.error());
      } else if (x.closed(*value)) {
        proof = x.rotation(*value);
      }
    }
    const auto rotation = closed && proof.decided       ? proof.rotation
                          : pricedR != math::Integer(0) ? math::Rotation::r
                          : pricedT != math::Integer(0) ? math::Rotation::t
                                                        : math::Rotation::clifford;
    // The symbolic count can assume R while a decision is unfinished. Only an
    // actual R proof can make that count exact.
    const bool decided = rotation != math::Rotation::r || (proof.decided && proof.rotation == rotation);
    const math::RotationClass classification{.rotation = rotation, .decided = decided};
    if (!at.counts.failure() && !x.context().meter_refused()) {
      at.memo.classes.emplace(a, classification);
    }
    return classification;
  }
  void rotate(const GateGroup &g, std::int64_t k, std::optional<math::XId> angle) {
    const math::OpenInteger many = times(k, g);
    if (!angle.has_value()) {
      more(out.r, many);
      if (cliffords) {
        more(out.cliffords, times(unclassifiedCliffords(g), many));
      }
      return;
    }
    const auto classification = classOf(*angle);
    if (!many.is_zero() && !classification.decided) {
      out.exactRotations = false;
    }
    const std::int64_t t = classification.rotation == math::Rotation::t ? 1 : 0;
    const std::int64_t r = classification.rotation == math::Rotation::r ? 1 : 0;
    more(out.t, times(t, many));
    more(out.r, times(r, many));
    if (!cliffords) {
      return;
    }
    const std::int64_t clifford = 1 - t - r;
    if (aboutZ(g.kind)) { // an S: a Clifford whose half is none (Count.h's zRotationCliffords), as one product
      const auto halfClass = classOf(half(*angle));
      if (!many.is_zero() && clifford != 0) {
        out.exactRotations = out.exactRotations && halfClass.decided;
        more(out.cliffords, times(halfClass.rotation == math::Rotation::clifford ? 0 : 1, many));
      }
    } else {
      more(out.cliffords, times((kCliffordRotation * clifford) + (kTRotation * t), many));
    }
  }
  void hold(bool imply, unsigned k, const GateGroup &g) {
    // where the group has a gate at the size: not proved to have none (a count kept open that no enclosure places
    // holds, the safe branch: a peak is never understated)
    if (k > 0 && at.counts.less(at(g.count), math::OpenInteger(math::Integer(1))) != math::Truth::yes) {
      math::Integer &into = imply ? out.implied : out.laddered;
      into = std::max(into, math::Integer(static_cast<std::int64_t>(k)));
    }
  }
  void live(const GateGroup &g, unsigned k) { more(out.live, times(static_cast<std::int64_t>(k), g)); }
  void keep(const GateGroup &g) { more(out.conditionalAncillas, at(g.count)); }
};

} // namespace

namespace {
std::expected<Registers, math::Error> phaseRegisters(math::ExactExprs &x, PhaseView inventory, const math::Names &names,
                                                     CountMemo &memo) {
  Valuer at(x, names, memo);
  Registers out{.width = at(inventory.width),
                .ancillas = at(inventory.ancillas),
                // a phased inventory's peak is its tally's (tallyAt)
                .temporaries = inventory.phases == 0 ? at(inventory.temporaries) : math::OpenInteger(),
                .beside = inventory.beside.has_value() ? at(*inventory.beside) : math::OpenInteger()};
  if (at.counts.failure().has_value()) {
    return std::unexpected(*at.counts.failure());
  }
  return out;
}

} // namespace

namespace {

// A part's own tally: its groups', its phases aside.
std::expected<Tally, math::Error> ownTally(math::ExactExprs &x, const PhaseView &part, unsigned extra,
                                           unsigned branches, const math::Names &names, CountMemo &memo,
                                           bool cliffords) {
  Valuer at(x, names, memo);
  Numeric n{.x = x, .at = at, .cliffords = cliffords, .out = {}};
  walk(x, part.groups, extra, branches, n);
  if (at.counts.failure().has_value()) {
    return std::unexpected(*at.counts.failure());
  }
  return std::move(n.out);
}

} // namespace

std::expected<Tally, math::Error> tallyAt(math::ExactExprs &x, const Inventory &inventory, unsigned extra,
                                          unsigned branches, const math::Names &names, CountMemo &memo,
                                          bool cliffords) {
  if (inventory.phases.empty()) { // no phases to walk
    return ownTally(x, viewOf(inventory, 0), extra, branches, names, memo, cliffords);
  }
  using Frame = TraversalFrame<PhaseView, std::expected<Tally, math::Error>>;
  auto next = inventory.phases.begin();
  math::OpenIntegers counts(x);
  return Frame::run(viewOf(inventory, inventory.phases.size()), [&](PhaseView part) -> Frame {
    MARBLE_CO_TRY(own, (ownTally(x, part, extra, branches, names, memo, cliffords)));
    Tally out = own;
    if (part.phases != 0) { // its peak the largest phase's, whole: withPeak adds nothing to it (registersAt)
      out.implied = math::Integer(0);
      out.laddered = math::Integer(0);
      out.live = math::OpenInteger();
      DistinctPhases distinct;
      while (part.phases != 0) {
        const DistinctPhases::Place first = next;
        const PhaseView phase = nextPhase(part, next);
        if (distinct.repeats(first)) { // read with its first copy, the phases below it too
          std::advance(next, static_cast<std::ptrdiff_t>(phase.phases));
          continue;
        }
        MARBLE_CO_TRY(tally, (co_await phase));
        MARBLE_CO_TRY(held, (phaseRegisters(x, phase, names, memo)));
        out.peak = counts.larger(out.peak, withPeak(counts, tally, held).peak);
      }
      if (counts.failure().has_value()) {
        co_return std::unexpected(*counts.failure());
      }
    }
    co_return out;
  });
}

std::expected<Registers, math::Error> registersAt(math::ExactExprs &x, const Inventory &inventory,
                                                  const math::Names &names, CountMemo &memo) {
  return phaseRegisters(x, viewOf(inventory, inventory.phases.size()), names, memo);
}

std::expected<math::OpenInteger, math::Error> valueAt(math::ExactExprs &x, math::XId count, const math::Names &names,
                                                      CountMemo &memo) {
  Valuer at(x, names, memo);
  math::OpenInteger v = at(count);
  if (at.counts.failure().has_value()) {
    return std::unexpected(*at.counts.failure());
  }
  return v;
}

void add(math::OpenIntegers &counts, Tally &into, const Tally &other) { add(counts, into, std::span(&other, 1)); }

void add(math::OpenIntegers &counts, Tally &into, std::span<const Tally> others) {
  if (others.empty()) {
    return;
  }
  for (math::OpenInteger Tally::*const count :
       {&Tally::t, &Tally::r, &Tally::ands, &Tally::gates, &Tally::cliffords, &Tally::conditionalAncillas}) {
    std::vector<math::OpenInteger> terms{into.*count};
    terms.reserve(others.size() + 1);
    for (const Tally &other : others) {
      terms.push_back(other.*count);
    }
    into.*count = counts.sum(terms);
  }
  for (const Tally &other : others) {
    into.peak = counts.larger(into.peak, other.peak);
    into.implied = std::max(into.implied, other.implied);
    into.laddered = std::max(into.laddered, other.laddered);
    into.live = counts.larger(into.live, other.live);
    into.exactRotations = into.exactRotations && other.exactRotations;
  }
}

Tally withPeak(math::OpenIntegers &counts, Tally tally, const Registers &registers) {
  const math::OpenInteger ladders(math::Integer(1) + tally.laddered);
  const math::OpenInteger held = counts.sum(counts.sum(counts.product(registers.temporaries, ladders), tally.live),
                                            counts.sum(math::OpenInteger(tally.implied), registers.beside));
  tally.peak = counts.larger(tally.peak, held);
  return tally;
}

GateCounts countsOf(math::OpenIntegers &counts, const Tally &tally, const Registers &registers) {
  const auto ands = [&](std::int64_t each) {
    return counts.product(math::OpenInteger(math::Integer(each)), tally.ands);
  };
  auto ancillas = counts.sum(registers.ancillas, tally.conditionalAncillas);
  return GateCounts{.t = counts.sum(tally.t, ands(kAndT)),
                    .r = tally.r,
                    .ands = tally.ands,
                    .qubits = counts.sum(counts.sum(registers.width, ancillas), tally.peak),
                    .gates = tally.gates,
                    .cliffords = counts.sum(tally.cliffords, ands(kAndPairCliffords)),
                    .ancillas = std::move(ancillas)};
}

namespace {

// A part's own peak: its groups', where it has no phases.
math::XId ownPeak(math::ExactExprs &x, const PhaseView &part, unsigned extra, unsigned branches) {
  Symbolic s{.x = x, .t = {}, .r = {}, .ands = {}, .written = {}};
  walk(x, part.groups, extra, branches, s);
  return x.add(std::vector<math::XId>{x.mul(part.temporaries, x.add(s.n(1), x.max(s.laddered))), x.add(s.held),
                                      x.max(s.implied), part.beside.value_or(s.n(0))});
}

} // namespace

math::XId peakOf(math::ExactExprs &x, const Inventory &inventory, unsigned extra, unsigned branches) {
  if (inventory.phases.empty()) { // no phases to walk
    return ownPeak(x, viewOf(inventory, 0), extra, branches);
  }
  using Frame = TraversalFrame<PhaseView, math::XId>;
  auto next = inventory.phases.begin();
  return Frame::run(viewOf(inventory, inventory.phases.size()), [&](PhaseView part) -> Frame {
    if (part.phases == 0) {
      co_return ownPeak(x, part, extra, branches);
    }
    std::vector<math::XId> peaks; // one after another: the largest phase's
    DistinctPhases distinct;
    while (part.phases != 0) {
      const DistinctPhases::Place first = next;
      const PhaseView phase = nextPhase(part, next);
      if (distinct.repeats(first)) { // read with its first copy, the phases below it too
        std::advance(next, static_cast<std::ptrdiff_t>(phase.phases));
        continue;
      }
      peaks.push_back(co_await phase);
    }
    co_return x.max(peaks);
  });
}

RegisterExpressions registersOf(const Inventory &inventory) {
  return {.width = inventory.width,
          .ancillas = inventory.ancillas,
          .temporaries = inventory.temporaries,
          .beside = inventory.beside};
}

RegisterExpressions sequenced(math::ExactExprs &x, const RegisterExpressions &first,
                              const RegisterExpressions &second) {
  RegisterExpressions out{.width = x.max(first.width, second.width),
                          .ancillas = x.add(first.ancillas, second.ancillas),
                          .temporaries = x.max(first.temporaries, second.temporaries)};
  if (first.beside || second.beside) {
    const math::XId zero = x.number(math::Rational(0));
    out.beside = x.max(first.beside.value_or(zero), second.beside.value_or(zero));
  }
  return out;
}

MergedGroups::MergedGroups(std::vector<GateGroup> groups) : groups_(std::move(groups)) { reindex(); }

MergedGroups::Key MergedGroups::keyOf(const GateGroup &g) {
  return Key{g.kind,      g.controls, g.inForce,      g.angle,           g.cancels, g.fold,
             g.holdsOnly, g.tolerant, g.unclassified, g.whereControlled, g.occurs,  g.keepsQubit};
}

void MergedGroups::reindex() {
  at_.clear();
  for (std::size_t k = 0; k < groups_.size(); ++k) {
    at_.try_emplace(keyOf(groups_[k]), k);
  }
}

void MergedGroups::add(const GateGroup &group) {
  at_.try_emplace(keyOf(group), groups_.size());
  groups_.push_back(group);
}

// costOf prices a group as its count times what its kind, controls, angle and cancelling fix, so merging changes no
// cost, and an inventory holds as many groups as kinds of gate rather than as many as the leaves under it (which can
// be exponential in the depth).
void MergedGroups::merge(math::ExactExprs &x, const GateGroup &group) {
  const auto [found, made] = at_.try_emplace(keyOf(group), groups_.size());
  if (made) {
    groups_.push_back(group);
  } else {
    groups_[found->second].count = x.add(groups_[found->second].count, group.count);
  }
}

void appendPhase(Inventory &inventory, Inventory phase) {
  inventory.phases.push_back({.groups = std::move(phase.groups),
                              .width = phase.width,
                              .ancillas = phase.ancillas,
                              .temporaries = phase.temporaries,
                              .phases = phase.phases.size(),
                              .beside = phase.beside});
  inventory.phases.splice(inventory.phases.end(), phase.phases);
}

InventoryPhase &phaseAt(Inventory &inventory, std::size_t index) {
  auto phase = inventory.phases.begin();
  for (std::size_t i = 0; i < index; ++i) {
    std::advance(phase, 1 + phase->phases);
  }
  return *phase;
}

std::vector<Inventory> takePhases(Inventory &inventory) {
  std::vector<Inventory> parts;
  auto &remaining = inventory.phases;
  while (!remaining.empty()) {
    const auto first = remaining.begin();
    const auto children = std::next(first);
    const auto after = std::next(children, static_cast<std::ptrdiff_t>(first->phases));
    Inventory part{.groups = std::move(first->groups),
                   .width = first->width,
                   .ancillas = first->ancillas,
                   .temporaries = first->temporaries,
                   .beside = first->beside};
    part.phases.splice(part.phases.end(), remaining, children, after);
    remaining.erase(first);
    parts.push_back(std::move(part));
  }
  return parts;
}

Inventory phased(math::ExactExprs &x, std::vector<Inventory> phases, std::vector<GateGroup> beyond, math::XId width,
                 math::XId ancillas) {
  Inventory out{.groups = beyond, .width = width, .ancillas = ancillas, .temporaries = x.number(math::Rational(0))};
  for (const Inventory &phase : phases) {
    out.groups.insert(out.groups.end(), phase.groups.begin(), phase.groups.end());
    out.temporaries = x.max(out.temporaries, phase.temporaries);
    if (phase.beside) {
      out.beside = out.beside ? x.max(*out.beside, *phase.beside) : *phase.beside;
    }
  }
  // the gates no phase holds form a phase of their own for the peak, with their own temporaries (a transform's swaps,
  // Fredkins under a control), so the peak counts them; their T and R are counted once, as out's groups
  if (!beyond.empty()) {
    phases.push_back(Inventory{
        .groups = std::move(beyond), .width = width, .ancillas = ancillas, .temporaries = x.number(math::Rational(0))});
  }
  for (Inventory &phase : phases) {
    appendPhase(out, std::move(phase));
  }
  return out;
}

void append(math::ExactExprs &x, Inventory &inventory, GateGroup group) {
  if (!inventory.phases.empty()) {
    appendPhase(inventory, Inventory{.groups = {group},
                                     .width = inventory.width,
                                     .ancillas = inventory.ancillas,
                                     .temporaries = x.number(math::Rational(0))});
  }
  inventory.groups.push_back(group);
}

namespace {

// f on every group of the inventory, its phases' too.
template <class F> void eachGroup(Inventory &inventory, const F &f) {
  for (GateGroup &g : inventory.groups) {
    f(g);
  }
  for (InventoryPhase &phase : inventory.phases) {
    llvm::for_each(phase.groups, f);
  }
}

} // namespace

ControlsAdded ControlsAdded::after(const ControlsAdded &inner) const {
  return {.onTolerant = inner.onTolerant + (inner.makesIntolerant ? onIntolerant : onTolerant),
          .onIntolerant = inner.onIntolerant + onIntolerant,
          .makesIntolerant = inner.makesIntolerant || makesIntolerant};
}

GateGroup ControlsAdded::applied(GateGroup group) const {
  if (onIntolerant > 0) {
    if (group.occurs == GatePresence::withOutsideControls) {
      group.occurs = GatePresence::always;
    } else if (group.occurs == GatePresence::withoutOutsideControls) {
      group.occurs = GatePresence::never;
    }
  }
  group.inForce += group.cancels ? 0 : group.tolerant ? onTolerant : onIntolerant;
  group.tolerant = group.tolerant && !makesIntolerant;
  return group;
}

Inventory controlled(const Inventory &inner, unsigned extra, bool branch) {
  const ControlsAdded change{.onTolerant = branch ? 0 : extra, .onIntolerant = extra};
  Inventory out = inner;
  eachGroup(out, [&](GateGroup &g) { g = change.applied(g); });
  return out;
}

ControlReadings inventoryControlReadings(const Inventory &inventory) {
  ControlReadings reads;
  const auto inspect = [&](llvm::ArrayRef<GateGroup> groups) {
    for (const auto &group : groups) {
      if (group.occurs == GatePresence::never) {
        continue;
      }
      reads.extra |= group.occurs != GatePresence::always || !group.cancels || group.whereControlled.has_value() ||
                     group.fold != Fold::none;
      reads.branches |= !group.cancels && (group.holdsOnly || group.fold == Fold::none) && group.tolerant &&
                        (!group.whereControlled || !group.whereControlled->folded);
    }
  };
  inspect(inventory.groups);
  for (const auto &phase : inventory.phases) {
    inspect(phase.groups);
  }
  return reads;
}

Inventory intolerant(Inventory inner) {
  const ControlsAdded change{.makesIntolerant = true};
  eachGroup(inner, [&](GateGroup &g) { g = change.applied(g); });
  return inner;
}

Inventory unclassified(Inventory inner) {
  eachGroup(inner, [](GateGroup &g) {
    const bool rotation = g.kind == GateKind::ry || g.kind == GateKind::phase || g.kind == GateKind::gphase;
    g.unclassified = g.unclassified || (rotation && !g.angle.has_value());
  });
  return inner;
}

} // namespace marble::select
