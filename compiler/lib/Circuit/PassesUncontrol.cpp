// Uncontrolling conjugations: a gate G and its inverse under a control c, with every gate M between them under c or
// commuting with G, drop c, as c(G)·M·c(G⁻¹) = G·M·G⁻¹. Sweeps of the circuit repeat until none drops a control.

#include <unordered_map>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include "PassGates.h"
#include "PassLiteralEpochs.h"
#include "marble/Circuit/Passes.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::circuit {
namespace {

using passes::diagonal;
using passes::Gate;
using passes::inverse;
using passes::isGate;
using passes::Key;
using passes::KeyHash;
using passes::keyOf;
using passes::Kind;
using passes::LiteralEpochMap;
using passes::LiteralEpochMaps;
using passes::ordinary;
using passes::QubitKey;
using passes::qubitsOf;
using passes::read;
using passes::setControls;

// A literal (a qubit's value), recorded with that qubit's epoch: it holds only while the qubit has not been written
// since, so an AND's target stops implying an input once a later gate flips it.
using ControlKey = std::pair<mlir::Value, unsigned>; // the register, and 2·bit + value
ControlKey keyOf(const Control &c) { return {c.qubit.reg, (2 * c.qubit.bit) + (c.value ? 1U : 0U)}; }

// A carry shares the persistent map of its inputs' implications (PassLiteralEpochs.h: a union or an intersection of
// two maps reads only where they differ). The stored epoch is checked when a literal is read, so writing a qubit
// never requires visiting the carries that inherited it.
struct Implied {
  bool all = false; // a qubit known to be zero wherever it is tested for one
  LiteralEpochMap literals;
};

class Uncontrol {
public:
  Uncontrol(math::ExactExprs &x, UncontrolWork &work) : x_(x), work_(work), maps_(work.literalVisits) {}

  // One sweep of the circuit: the pairs it drops a control from.
  std::uint64_t sweep(CircuitOp circuit) {
    std::uint64_t dropped = 0;
    for (mlir::Operation &op : circuit.getBody().front()) {
      if (auto alloc = mlir::dyn_cast<AllocOp>(op)) {
        for (const Qubit &q : qubitsOf(alloc.getReg())) {
          implied_[keyOf(q)] = Implied{.all = true};
        }
      } else if (auto freed = mlir::dyn_cast<FreeOp>(op)) {
        for (const Qubit &q : qubitsOf(freed.getReg())) {
          killOn(keyOf(q), true);
          implied_.erase(keyOf(q));
          written(q);
        }
      } else if (mlir::isa<OutputOp>(op)) {
        break; // the end of the gates (a postselection is a projection at the end, wherever it is written)
      } else if (isGate(&op)) {
        dropped += visit(read(&op));
      }
    }
    return dropped;
  }

private:
  struct Candidate {
    Gate gate;
    Control control;
    bool alive = true;
  };
  // The candidates on one qubit under one control.
  struct Group {
    Control control;
    std::vector<std::size_t> candidates;
  };
  using GroupsByControl = llvm::MapVector<ControlKey, Group>;
  // The groups on one qubit, by whether their candidates write the qubit or only read it (as a control, or by a
  // diagonal gate): a gate that only reads the qubit leaves the readers alive, and visits the writers alone, so that
  // the readers a qubit gathers (every gate it controls) are not read again by each gate on it.
  struct GroupsOnQubit {
    GroupsByControl writing;
    GroupsByControl reading;
  };

  [[nodiscard]] std::uint64_t epoch(const Qubit &q) const {
    const auto found = epochs_.find(keyOf(q));
    return found == epochs_.end() ? 0 : found->second;
  }
  void written(const Qubit &q) { ++epochs_[keyOf(q)]; }
  [[nodiscard]] bool holds(const ControlKey &c, std::uint64_t at) const {
    return at == epoch(Qubit{.reg = c.first, .bit = c.second / 2});
  }

  std::size_t literalId(const Control &control) {
    const auto key = keyOf(control);
    const auto [at, inserted] = literalIds_.try_emplace(key, literals_.size());
    if (inserted) {
      literals_.push_back(key);
    }
    return at->second;
  }

  // What holds wherever every control holds: the union of the positive controls' implications (each literal at its
  // later epoch), and the controls themselves. A carry extends its inputs' maps, sharing the inherited entries even
  // where an old epoch will later invalidate one.
  [[nodiscard]] Implied closure(llvm::ArrayRef<Control> controls) {
    const auto known = [&](const Control &c) {
      const auto found = c.value ? implied_.find(keyOf(c.qubit)) : implied_.end();
      return found == implied_.end() ? nullptr : &found->second;
    };
    if (llvm::any_of(controls, [&](const Control &c) {
          const Implied *inherited = known(c);
          return inherited != nullptr && inherited->all;
        })) {
      return Implied{.all = true};
    }
    Implied out;
    for (const Control &c : controls) {
      if (const Implied *inherited = known(c)) {
        out.literals = maps_.united(out.literals, inherited->literals);
      }
    }
    for (const Control &c : controls) {
      out.literals = maps_.withEntry(out.literals, literalId(c), epoch(c.qubit));
    }
    return out;
  }

  // What holds after a write wherever it held both before and in the writing gate's closure.
  Implied meet(const Implied &a, const Implied &b) {
    if (a.all) {
      return b;
    }
    if (b.all) {
      return a;
    }
    return Implied{.literals = maps_.agreed(a.literals, b.literals)};
  }

  bool under(const Implied &closure, const Control &c) {
    if (closure.all) {
      return true;
    }
    ++work_.literalVisits;
    const auto key = keyOf(c);
    if (const auto id = literalIds_.find(key); id != literalIds_.end()) {
      if (const std::optional<std::uint64_t> at = closure.literals.epochOf(id->second)) {
        return holds(key, *at);
      }
    }
    return false;
  }

  // No literal known for the qubit: dropping a control here changes no implication tracked by the pass. A literal
  // stops holding once its qubit is written, and never holds again: the maps read each stale part once.
  [[nodiscard]] bool untracked(const Qubit &q) {
    const auto found = implied_.find(keyOf(q));
    if (found == implied_.end()) {
      return true;
    }
    const auto current = [&](std::uint64_t literal, std::uint64_t at) { return holds(literals_[literal], at); };
    return !found->second.all && !maps_.anyCurrent(found->second.literals, current);
  }

  void kill(std::size_t k) { candidates_[k].alive = false; }
  // Kills the candidates of each group `broken` names, and drops those groups.
  void killWhere(GroupsByControl &groups, llvm::function_ref<bool(const Group &)> broken) {
    groups.remove_if([&](const std::pair<ControlKey, Group> &entry) {
      if (!broken(entry.second)) {
        return false;
      }
      for (const std::size_t k : entry.second.candidates) {
        kill(k);
      }
      return true;
    });
  }
  // Kills the candidates on q: every one, or (`reading` false) only those that write q.
  void killOn(const QubitKey &q, bool reading) {
    const auto found = groups_.find(q);
    if (found == groups_.end()) {
      return;
    }
    const auto every = [](const Group &) { return true; };
    killWhere(found->second.writing, every);
    if (reading) {
      killWhere(found->second.reading, every);
    }
  }

  // Kills each candidate on a qubit of g where g neither runs under its control nor commutes with it there. On the
  // control's own qubit only a change of its value breaks the pair: a gate that writes it kills the readers there.
  void check(const Gate &g, const Implied &closure) {
    const auto visitQubit = [&](const Qubit &q, bool writes) {
      const auto found = groups_.find(keyOf(q));
      if (found == groups_.end()) {
        return;
      }
      killWhere(found->second.writing,
                [&](const Group &group) { return group.control.qubit != q && !under(closure, group.control); });
      if (writes) {
        killWhere(found->second.reading,
                  [&](const Group &group) { return group.control.qubit == q || !under(closure, group.control); });
      }
    };
    for (const Qubit &q : g.targets) {
      visitQubit(q, !diagonal(g.kind));
    }
    for (const Control &c : g.controls) {
      visitQubit(c.qubit, false);
    }
  }

  void open(const Gate &g) {
    for (const Control &c : g.controls) {
      const std::size_t k = candidates_.size();
      candidates_.push_back(Candidate{.gate = g, .control = c, .alive = true});
      stacks_[keyOf(g.kind, g, c)].push_back(k);
      const auto join = [&](const Qubit &q, bool writes) {
        GroupsOnQubit &on = groups_[keyOf(q)];
        GroupsByControl &groups = writes ? on.writing : on.reading;
        groups.try_emplace(keyOf(c), Group{.control = c, .candidates = {}}).first->second.candidates.push_back(k);
      };
      for (const Qubit &q : g.targets) {
        join(q, !diagonal(g.kind));
      }
      for (const Control &other : g.controls) {
        join(other.qubit, false); // c's own qubit too, where its group watches for a change of c's value
      }
    }
  }

  bool inverseAngles(const Gate &a, const Gate &b) {
    if (!a.angle.has_value()) {
      return true;
    }
    const math::XId sum = x_.add(*a.angle, *b.angle);
    if (const std::optional<math::RealBall> range = x_.real_ball(sum); range && range->sign()) { // its ball misses 0
      return false;
    }
    return x_.rotation(sum).quarters == math::Integer(0);
  }

  // The earlier gate of g's pair under one of g's controls, and that control, if any.
  std::optional<std::pair<std::size_t, Control>> pairOf(const Gate &g) {
    for (const Control &c : g.controls) {
      const auto stack = stacks_.find(keyOf(inverse(g.kind), g, c));
      if (stack == stacks_.end()) {
        continue;
      }
      while (!stack->second.empty() && !candidates_[stack->second.back()].alive) {
        stack->second.pop_back();
      }
      if (!stack->second.empty() && inverseAngles(candidates_[stack->second.back()].gate, g)) {
        const std::size_t first = stack->second.back();
        stack->second.pop_back();
        return std::pair(first, c);
      }
    }
    return std::nullopt;
  }

  std::uint64_t visit(Gate g) {
    const Implied closure = this->closure(g.controls);
    check(g, closure);
    std::uint64_t dropped = 0;
    const bool movable =
        ordinary(g.kind) && std::ranges::all_of(g.targets, [&](const Qubit &q) { return untracked(q); });
    if (movable) {
      if (const std::optional<std::pair<std::size_t, Control>> pair = pairOf(g)) {
        const Control c = pair->second; // a copy: g's controls change below
        const auto without = [&](const Gate &gate) {
          llvm::SmallVector<Control, 4> out;
          std::ranges::copy_if(gate.controls, std::back_inserter(out), [&](const Control &d) { return d != c; });
          return out;
        };
        Gate earlier = read(candidates_[pair->first].gate.op); // its op as it stands: a sweep changes a gate once
        setControls(earlier, without(earlier));
        setControls(g, without(g));
        // a candidate that writes these qubits may have counted the pair as under c, so it is dropped until the next
        // sweep checks it again; one that only reads g's controls still commutes with g
        for (const Qubit &q : g.targets) {
          killOn(keyOf(q), true);
        }
        for (const Control &d : g.controls) {
          killOn(keyOf(d.qubit), false);
        }
        ++dropped;
      } else {
        open(g);
      }
    }
    // the targets' literals after g (none tracked for a movable gate's, so a dropped control changes none), then their
    // epochs: what other qubits implied about them holds no more
    for (const Qubit &q : g.targets) {
      if (diagonal(g.kind)) {
        continue;
      }
      if (g.kind == Kind::andGate) {
        implied_[keyOf(q)] = closure;
      } else if (g.kind == Kind::unand) {
        implied_[keyOf(q)] = Implied{.all = true};
      } else if (g.kind == Kind::swap) {
        implied_.erase(keyOf(g.targets[0])); // known no more: rarely tracked, and dropped conservatively
        implied_.erase(keyOf(g.targets[1]));
      } else if (const auto found = implied_.find(keyOf(q)); found != implied_.end()) {
        found->second = meet(found->second, closure);
      }
    }
    for (const Qubit &q : g.targets) {
      if (!diagonal(g.kind)) {
        written(q);
      }
    }
    return dropped;
  }

  math::ExactExprs &x_;
  UncontrolWork &work_;
  LiteralEpochMaps maps_; // one sweep's: its marks of stale entries hold for that sweep's epochs
  llvm::DenseMap<ControlKey, std::size_t> literalIds_;
  llvm::SmallVector<ControlKey, 0> literals_;
  llvm::DenseMap<QubitKey, Implied> implied_;
  llvm::DenseMap<QubitKey, std::uint64_t> epochs_;
  std::vector<Candidate> candidates_;
  llvm::DenseMap<QubitKey, GroupsOnQubit> groups_;
  std::unordered_map<Key, std::vector<std::size_t>, KeyHash> stacks_;
};

} // namespace

std::uint64_t uncontrolConjugations(CircuitOp circuit) {
  UncontrolWork work;
  return uncontrolConjugationsWithWork(circuit, work);
}

std::uint64_t uncontrolConjugationsWithWork(CircuitOp circuit, UncontrolWork &work) {
  math::ExactExprs &x = MarbleDialect::of(circuit.getContext()).exact();
  std::uint64_t total = 0;
  for (;;) {
    const std::uint64_t dropped = Uncontrol(x, work).sweep(circuit);
    if (dropped == 0) {
      return total;
    }
    total += dropped;
  }
}

} // namespace marble::circuit
