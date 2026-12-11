// The circuit of a diagonal on few codes. Only r's gates take the controls in force: the counting, the tree and the
// class XORs are all undone before the end, so together they are the identity and need no control.

#include <cassert>

#include "Construct/SparseDiagonal.h"

namespace marble::construct {
namespace {

using circuit::Control;
using circuit::Qubit;
using Node = SparseDiagonal::Node;

// A node's control: a literal's, or its step's (a folded step's under no controls in force is its literal).
Control controlOf(const Node &n, llvm::ArrayRef<Qubit> reg, const std::vector<Control> &steps) {
  return n.literal ? Control{.qubit = reg[n.bit], .value = n.value} : steps[n.step];
}

// The counting prelude's adders on the working qubits (the register's, then the carries), and their uncompute.
void count(circuit::CircuitBuilder &b, const SparseDiagonal &d, std::vector<Qubit> &work) {
  const auto ctl = [&](unsigned i) { return Control{.qubit = work[i], .value = true}; };
  for (const SparseDiagonal::Adder &a : d.adders) {
    const Qubit t{.reg = b.temporary(1), .bit = 0};
    if (a.full) {
      b.x(work[a.a], {ctl(a.c)});
      b.x(work[a.b], {ctl(a.c)});
      b.andGate(t, ctl(a.a), ctl(a.b));
      b.x(t, {ctl(a.c)});
      b.x(work[a.c], {ctl(a.a)});
      b.x(work[a.c], {ctl(a.b)});
    } else {
      b.andGate(t, ctl(a.a), ctl(a.b));
      b.x(work[a.b], {ctl(a.a)});
    }
    work.push_back(t);
  }
}
void uncount(circuit::CircuitBuilder &b, const SparseDiagonal &d, const std::vector<Qubit> &work) {
  const auto ctl = [&](unsigned i) { return Control{.qubit = work[i], .value = true}; };
  for (std::size_t k = d.adders.size(); k-- > 0;) {
    const SparseDiagonal::Adder &a = d.adders[k];
    const Qubit t = work[d.width + k];
    if (a.full) {
      b.x(work[a.c], {ctl(a.b)});
      b.x(work[a.c], {ctl(a.a)});
      b.x(t, {ctl(a.c)});
      b.unand(t, ctl(a.a), ctl(a.b));
      b.x(work[a.b], {ctl(a.c)});
      b.x(work[a.a], {ctl(a.c)});
    } else {
      b.x(work[a.b], {ctl(a.a)});
      b.unand(t, ctl(a.a), ctl(a.b));
    }
    b.free(t.reg);
  }
}

} // namespace

void writeSparseDiagonal(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> data, const SparseDiagonal &d) {
  assert(data.size() == d.width && "the sparse diagonal's register is the one its carries are numbered past");
  const mlir::Value scaling = b.alloc(1);
  const Qubit r{.reg = scaling, .bit = 0};
  b.x(r);
  // the controls in force, for a folded root: their conjunction, by a ladder of ANDs (none for one control)
  const std::vector<Control> outer(b.inForce().begin(), b.inForce().end());
  std::vector<Qubit> ladder;
  std::vector<Qubit> work(data.begin(), data.end()); // the register's bits, then the carries
  std::vector<Control> steps;                        // each step's node
  std::vector<std::optional<Qubit>> written;         // each step's own qubit (none: a literal, or a node in place)
  std::vector<Qubit> classes(d.classes.size());      // a class of several codes: its qubit
  {
    const circuit::CircuitBuilder::Uncontrolled none(b);
    count(b, d, work);
    std::optional<Control> conjunction;
    if (d.folded && !outer.empty()) {
      conjunction = outer.front();
      for (std::size_t k = 1; k < outer.size(); ++k) {
        const Qubit t{.reg = b.temporary(1), .bit = 0};
        b.andGate(t, *conjunction, outer[k]);
        ladder.push_back(t);
        conjunction = Control{.qubit = t, .value = true};
      }
    }
    std::vector<Qubit> features; // the tree's register
    features.reserve(d.features.size());
    for (const unsigned i : d.features) {
      features.push_back(work[i]);
    }
    const llvm::ArrayRef<Qubit> reg =
        d.features.empty() ? llvm::ArrayRef<Qubit>(work) : llvm::ArrayRef<Qubit>(features);
    for (const SparseDiagonal::Step &s : d.steps) {
      if (SparseDiagonal::folds(s) && !conjunction) {
        steps.push_back(controlOf(s.b, reg, steps));
        written.emplace_back(std::nullopt);
        continue;
      }
      if (d.inPlace(s)) {
        b.x(steps[s.a.step].qubit, {controlOf(s.b, reg, steps)});
        steps.push_back(steps[s.a.step]);
        written.emplace_back(std::nullopt);
        continue;
      }
      const Qubit q{.reg = b.temporary(1), .bit = 0};
      if (SparseDiagonal::folds(s)) {
        b.andGate(q, *conjunction, controlOf(s.b, reg, steps));
      } else if (s.xorOf) {
        b.x(q, {controlOf(s.a, reg, steps)});
        b.x(q, {controlOf(s.b, reg, steps)});
      } else {
        b.andGate(q, controlOf(s.a, reg, steps), controlOf(s.b, reg, steps));
      }
      steps.push_back(Control{.qubit = q, .value = true});
      written.emplace_back(q);
    }
    for (std::size_t k = 0; k < d.classes.size(); ++k) {
      if (d.classes[k].leaves.size() > 1) {
        classes[k] = Qubit{.reg = b.temporary(1), .bit = 0};
        for (const Node &leaf : d.classes[k].leaves) {
          b.x(classes[k], {controlOf(leaf, reg, steps)});
        }
      }
    }
    for (std::size_t k = 0; k < d.classes.size(); ++k) {
      const SparseDiagonal::Class &c = d.classes[k];
      const Control on =
          c.leaves.size() > 1 ? Control{.qubit = classes[k], .value = true} : controlOf(c.leaves.front(), reg, steps);
      // folded, the class's qubit holds the controls; else they are in force over its gates
      std::optional<circuit::CircuitBuilder::Controlled> under;
      if (!d.folded) {
        under.emplace(b, outer);
      }
      if (c.angle) {
        b.ry(r, *c.angle, {on});
      } else {
        b.x(r, {on});
      }
      if (c.phase) {
        b.gphase(*c.phase, {on});
      }
    }
    for (std::size_t k = d.classes.size(); k-- > 0;) {
      if (d.classes[k].leaves.size() > 1) {
        for (const Node &leaf : d.classes[k].leaves) {
          b.x(classes[k], {controlOf(leaf, reg, steps)});
        }
        b.free(classes[k].reg);
      }
    }
    for (std::size_t k = d.steps.size(); k-- > 0;) {
      const SparseDiagonal::Step &s = d.steps[k];
      if (d.inPlace(s)) {
        b.x(steps[k].qubit, {controlOf(s.b, reg, steps)});
        continue;
      }
      if (!written[k]) {
        continue;
      }
      const Qubit q = *written[k];
      if (SparseDiagonal::folds(s)) {
        b.unand(q, *conjunction, controlOf(s.b, reg, steps));
      } else if (s.xorOf) {
        b.x(q, {controlOf(s.b, reg, steps)});
        b.x(q, {controlOf(s.a, reg, steps)});
      } else {
        b.unand(q, controlOf(s.a, reg, steps), controlOf(s.b, reg, steps));
      }
      b.free(q.reg);
    }
    for (std::size_t k = ladder.size(); k-- > 0;) {
      const Control below = k == 0 ? outer.front() : Control{.qubit = ladder[k - 1], .value = true};
      b.unand(ladder[k], below, outer[k + 1]);
      b.free(ladder[k].reg);
    }
    uncount(b, d, work);
  }
  b.postselect(scaling);
}

} // namespace marble::construct
