// An anchored family's lemma (AnchoredLemma.h): the sweeps, the preparation and the two routes, phase after phase.

#include "marble/Support/Check.h"
#include <bit>

#include "Construct/AnchoredLemma.h"
#include "Construct/Arithmetic.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"

namespace marble::construct {

using circuit::Mono;
using math::XId;
using select::GateGroup;
using select::GateKind;
using select::Inventory;

void AnchoredLemma::monoGates(Mono g, XId times, Inventory &into) const {
  switch (g) {
  case Mono::I:
    return;
  case Mono::X:
    into.groups.push_back(own(GateKind::x, 1, times));
    return;
  case Mono::Z:
    into.groups.push_back(own(GateKind::z, 1, times));
    return;
  case Mono::S:
  case Mono::Sd:
    into.groups.push_back(own(GateKind::s, 1, times));
    return;
  case Mono::Y:
    into.groups.push_back(own(GateKind::x, 1, times));
    into.groups.push_back(own(GateKind::s, 0, x_.mul(two_, times)));
    return;
  }
}

// One sweep: its shifts, a unary iteration over the anchor's positions with the gates at each, and the toggles of the
// earlier-qubit sign below the anchor.
Inventory AnchoredLemma::sweep(const SweepPlan &s) {
  Inventory out = shifts(s.shifts);
  const XId p = positions(s.anchor);
  iteration(out, p, one_);
  for (const SweepPlan::Op &op : s.core) {
    monoGates(op.gate, p, out);
  }
  XId temporaries = treeTemporaries(s.anchor);
  if (s.before != Mono::I) {
    out.groups.push_back(own(GateKind::x, 1, n(2)));            // acc = ctl, aft reset
    out.groups.push_back(own(GateKind::x, 1, x_.mul(two_, p))); // both toggled at each leaf
    monoGates(s.before, data_.width, out);
    temporaries = x_.add(temporaries, two_);
  }
  out.temporaries = x_.max(out.temporaries, temporaries);
  return out;
}

// One pass: its shifts, a unary iteration over its slots' tuples, whatever the anchors, and each gate once per tuple of
// the slots its qubit depends on.
Inventory AnchoredLemma::fused(const FusedPlan &p) {
  Inventory out = shifts(p.shifts);
  std::vector<XId> extents;
  std::vector<XId> widths{zero_};
  for (const std::size_t s : p.slots) {
    extents.push_back(extent(s));
    widths.push_back(x_.width(extent(s)));
  }
  const auto tuples = [&](std::size_t depth) {
    return depth == 0 ? one_
                      : x_.mul(std::vector<XId>(extents.begin(), extents.begin() + static_cast<std::ptrdiff_t>(depth)));
  };
  iteration(out, tuples(extents.size()), one_);
  for (const FusedPlan::Op &op : p.ops) {
    monoGates(op.gate, tuples(op.depth), out);
  }
  out.temporaries = x_.max(out.temporaries, x_.add(widths));
  return out;
}

// The state Σ_idx √|w(idx)| |idx⟩ on the indices' registers (together W = Σ w(e_v) qubits): a table state, whose levels
// are multiplexed rotations, 2^W − 1 of them (generic angles: each R) and a CNOT after each level but the first.
std::vector<GateGroup> AnchoredLemma::weightedState() const {
  const XId values = x_.pow(two_, indexQubits());
  return {GateGroup{.kind = GateKind::ry, .count = x_.sub(values, one_)},
          GateGroup{.kind = GateKind::x, .controls = 1, .count = x_.max(zero_, x_.sub(values, two_)), .cancels = true}};
}

// The weight's sign: one iteration over the indices, a phase π on each leaf where it is negative.
Inventory AnchoredLemma::signPass() const {
  Inventory sign = phase();
  iteration(sign, indices(), one_);
  sign.groups.push_back(own(GateKind::gphase, 1, data_.weight->negatives, 0, x_.pi()));
  sign.temporaries = indexQubits();
  return sign;
}

Inventory AnchoredLemma::prepare() {
  Inventory out = phase();
  if (data_.weight) {
    shield(weightedState(), 0, out);
    return out;
  }
  for (std::size_t v = 0; v < data_.extents.size(); ++v) {
    shield(uniformGroups(x_, extent(v), one_), 0, out);
  }
  return out;
}

void AnchoredLemma::wordsIteration(std::vector<Inventory> &phases) {
  const std::size_t monomials = data_.words.size();
  if (monomials > 1) {
    const XId m = n(static_cast<std::int64_t>(monomials));
    Inventory tree = phase();
    iteration(tree, m, one_);
    tree.temporaries = x_.width(m);
    phases.push_back(std::move(tree));
  }
  wordSteps(phases);
}

void AnchoredLemma::wordSteps(std::vector<Inventory> &phases) {
  const std::size_t monomials = data_.words.size();
  for (const WordPlan &w : data_.words) {
    for (const StepPlan &s : w.steps) {
      const auto *one = std::get_if<SweepPlan>(&s);
      Inventory step = one != nullptr ? sweep(*one) : fused(std::get<FusedPlan>(s));
      // under the monomial's tree, whose temporaries stay live
      if (monomials > 1) {
        step.temporaries = x_.add(step.temporaries, x_.width(n(static_cast<std::int64_t>(monomials))));
      }
      phases.push_back(std::move(step));
    }
    if (const std::optional<XId> turn = phaseOf(x_, x_.arg(w.coef))) {
      Inventory p = phase();
      p.groups.push_back(own(GateKind::gphase, 1, one_, 0, turn));
      phases.push_back(std::move(p));
    }
  }
}

void AnchoredLemma::windowPasses(std::vector<Inventory> &phases, bool inverse) {
  const auto &window = *data_.dense;
  const auto count = window.anchors.size();
  const auto first = inverse ? count : 0;
  for (std::size_t k = first; k < first + count; ++k) {
    const auto &anchor = window.anchors[inverse ? (2 * count) - 1 - k : k];
    Inventory pass = shifts(window.shifts[k]);
    const XId positionsVisited = positions(anchor);
    iteration(pass, positionsVisited, one_);
    pass.groups.push_back(own(GateKind::swap, 1, positionsVisited));
    pass.temporaries = x_.max(pass.temporaries, treeTemporaries(anchor));
    phases.push_back(std::move(pass));
  }
}

} // namespace marble::construct
