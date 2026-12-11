#pragma once

// An anchored family's lemma (AnchoredLemma.cpp, AnchoredShiftLemma.cpp): the gates each stage of its circuit writes
// (AnchoredLower.cpp) as groups in the parameters. Every gate runs under controls of its own (the iterations' flags,
// `cancels`): the controls in force are folded into one root qubit, so they price only the X's that set it.

#include "Construct/IndexedOperatorRegisters.h"

namespace marble::construct {

class AnchoredLemma {
public:
  AnchoredLemma(math::ExactExprs &x, normalize::Queries &queries, const IndexedOperatorOperands &data)
      : queries_(queries), x_(x), data_(data), zero_(n(0)), one_(n(1)), two_(n(2)) {}

  // The stages, each a stretch of its own (a step list's kinds price them one by one).
  // The indices prepared uniformly (or unprepared: the same gates).
  select::Inventory prepare();
  [[nodiscard]] select::Inventory signPass() const;
  select::Inventory shifts(const std::vector<ShiftEvent> &events);
  void windowPasses(std::vector<select::Inventory> &phases, bool inverse);
  // The words under the choice register, apart from the choice's state and the root's copy: the monomials' tree
  // (more than one word), then each word's steps and its phase.
  void wordsIteration(std::vector<select::Inventory> &phases);

private:
  void wordSteps(std::vector<select::Inventory> &phases);
  [[nodiscard]] math::XId n(std::int64_t v) const { return x_.number(math::Rational(v)); }
  [[nodiscard]] math::XId extent(std::size_t slot) const { return x_.size(data_.extents[slot]); }
  // Π e_v: the index tuples PREP spreads over, α's factor for either route
  [[nodiscard]] math::XId indices() const {
    std::vector<math::XId> e;
    e.reserve(data_.extents.size());
    for (std::size_t v = 0; v < data_.extents.size(); ++v) {
      e.push_back(extent(v));
    }
    return e.empty() ? one_ : x_.mul(e);
  }
  // Σ w(e_v): the qubits of the indices' registers
  [[nodiscard]] math::XId indexQubits() const {
    std::vector<math::XId> widths{zero_};
    widths.reserve(data_.extents.size() + 1);
    for (std::size_t v = 0; v < data_.extents.size(); ++v) {
      widths.push_back(x_.width(extent(v)));
    }
    return x_.add(widths);
  }
  [[nodiscard]] math::XId positions(const Anchor &a) const {
    std::vector<math::XId> e;
    e.reserve(a.digits.size());
    for (const AnchorDigit &d : a.digits) {
      e.push_back(extent(d.slot));
    }
    return e.empty() ? one_ : x_.mul(e);
  }
  // The gates of a unary iteration over `leaves` flags (circuit::iterate): each of its leaves − 1 nodes writes one AND,
  // its uncompute, and two CNOTs that move the control between the node's two children (Cliffords, counted only in the
  // gates). `times` is an indicator, for a route that is one of several.
  void iteration(select::Inventory &into, math::XId leaves, math::XId times) const {
    const math::XId nodes = x_.mul(times, x_.sub(leaves, one_));
    into.groups.push_back(own(select::GateKind::andGate, 0, nodes));
    into.groups.push_back(own(select::GateKind::x, 1, x_.mul(two_, nodes)));
  }
  [[nodiscard]] math::XId treeTemporaries(const Anchor &a) const {
    std::vector<math::XId> w{zero_};
    for (const AnchorDigit &d : a.digits) {
      w.push_back(x_.width(extent(d.slot)));
    }
    return x_.add(w);
  }
  [[nodiscard]] select::Inventory phase() const {
    return select::Inventory{.width = zero_, .ancillas = zero_, .temporaries = zero_};
  }
  // A gate of its own controls only (the ambient controls skip it), `forced` more controls of the leaf's own.
  [[nodiscard]] static select::GateGroup own(select::GateKind kind, unsigned controls, math::XId count,
                                             unsigned forced = 0, std::optional<math::XId> angle = {}) {
    return select::GateGroup{
        .kind = kind, .controls = controls, .inForce = forced, .angle = angle, .count = count, .cancels = true};
  }
  // A gate group a gadget's lemma wrote, now run under the leaf's own `forced` controls.
  static void shield(std::vector<select::GateGroup> groups, unsigned forced, select::Inventory &into) {
    for (select::GateGroup &g : groups) {
      g.cancels = true;
      g.inForce = forced;
      into.groups.push_back(g);
    }
  }
  // A gate of the circuit::Mono kind with a control: the gates apply() writes, `times` over.
  void monoGates(circuit::Mono g, math::XId times, select::Inventory &into) const;
  select::Inventory sweep(const SweepPlan &s);
  select::Inventory fused(const FusedPlan &p);
  [[nodiscard]] std::vector<select::GateGroup> weightedState() const;
  void adder(math::XId amount, math::XId modulus, unsigned forced, select::Inventory &into, math::XId &peak,
             math::XId times);
  void tableShift(const ShiftEvent &e, select::Inventory &out, math::XId &peak);

  normalize::Queries &queries_;
  math::ExactExprs &x_;
  const IndexedOperatorOperands &data_;
  math::XId zero_, one_, two_;
};

} // namespace marble::construct
