#pragma once

// A diagonal on few codes, the middle of a fused sum: D/A on a w-qubit register, D nonzero on K codes, through a
// scaling qubit r postselected on |0⟩. X on r makes every code's amplitude 0. A decision tree over the bits computes
// each code's indicator: a node is its parent's AND with one bit's value, a node's second child is its parent XOR its
// first (two CNOTs), and the first level is the bit's literal itself. The codes of one value are XOR-ed into one
// qubit, exact because their indicators are disjoint, and under it r is rotated from |1⟩ to v/A (an X where v = A,
// plus a phase arg v on the qubit where v is complex); then the indicators are uncomputed. The tree, the XORs and their
// uncomputes multiply to the identity, so they take none of the controls in force (Inventory's cancels); only r's
// gates do. The lemma is exact: its gates and qubits are the circuit's.

#include <optional>
#include <vector>

#include "Construct/Construction.h"

namespace marble::construct {

struct SparseDiagonal {
  // A node of the tree: a literal of the register (bit, value), a temporary set by a step, or (`enable`) the folded
  // root, the conjunction of the controls in force.
  struct Node {
    bool literal = false;
    unsigned bit = 0;     // a literal's
    bool value = false;   // a literal's
    std::size_t step = 0; // a temporary's: the step that sets it
    bool enable = false;
    friend bool operator==(const Node &, const Node &) = default;
  };
  // A temporary set to `a` ∧ `b` (an AND), or to `a` ⊕ `b` (`b` its sibling: one CNOT onto `a`'s qubit where `a` is a
  // step's, which nothing reads after; else two onto a fresh qubit).
  struct Step {
    bool xorOf = false;
    Node a;
    Node b;
    friend bool operator==(const Step &, const Step &) = default;
  };
  // The codes of one value: their leaves, the rotation that takes r from |1⟩ to |v|/A (none where |v| = A: an X), and
  // arg v where v is not decided real.
  struct Class {
    std::vector<Node> leaves;
    std::optional<math::XId> angle;
    std::optional<math::XId> phase;
    friend bool operator==(const Class &, const Class &) = default;
  };
  // The counting prelude, used where the diagonal is a function of the popcounts of the register's orbits (an orbit
  // is one bit position across the components of one extent, so the value is symmetric in those components): each
  // orbit is counted by full and half adders, and the tree then runs over the counts' bits. Working qubits: the
  // register's bits 0 to w − 1, then each adder's carry, a temporary, in order. A full adder on (a, b, c) writes
  // a ⊕= c, b ⊕= c, then carry ← (a ∧ b) ⊕ c, c ⊕= a, c ⊕= b: c the sum, the carry the majority, one AND. A half
  // adder on (a, b) writes carry ← a ∧ b, b ⊕= a.
  struct Adder {
    bool full = false;
    unsigned a = 0;
    unsigned b = 0;
    unsigned c = 0; // a full adder's
    friend bool operator==(const Adder &, const Adder &) = default;
  };
  unsigned width = 0; // the register's qubits: the working qubits' first, and the carries' numbering from it
  std::vector<Adder> adders;
  std::vector<unsigned> features; // the tree's register, its bit j the working qubit features[j]; none: the register
  // The root folded with the controls in force: their conjunction is ANDed into one temporary (k − 1 ANDs under k
  // controls, none under one, which is that control itself), and a step on the root is an AND of it and the step's
  // literal (one under k ≥ 1; none under none, the node being its literal), so each node holds the controls and the
  // classes' gates take none. Chosen where the root's children (one or two) are fewer than the classes' gates, each of
  // which would otherwise take the controls: then no number of controls makes folding cost more ANDs
  // (k − 1 + children < k · gates).
  bool folded = false;
  std::vector<Step> steps;
  std::vector<Class> classes;

  friend bool operator==(const SparseDiagonal &, const SparseDiagonal &) = default;

  [[nodiscard]] static bool folds(const Step &s) { return s.a.enable; }
  // Whether an XOR may write onto its node's own qubit, which needs the node to be an unfolded step's (a folded one's
  // is a literal under no controls in force). It is safe because nothing reads the node after its split (its two
  // children are built from it, then their subtrees from them), and the uncompute restores it before its first
  // child's.
  [[nodiscard]] bool inPlace(const Step &s) const {
    return s.xorOf && !s.a.literal && !s.a.enable && !folds(steps[s.a.step]);
  }
};

// The forms of the diagonal of `values` (each a code and its value, codes distinct, values nonzero) on the register of
// `extents` (the last component lowest), at the bound A ≥ max |v|. The plain form's tree runs over the register. The
// counted form (the prelude above) is offered as well where the values factor through the orbits' popcounts on every
// input (2^w within `nodes`, padding included) and its tree takes fewer ANDs, at the cost of its carries; selection
// keeps whichever no other dominates. Each is folded as above. None where a value's equality with another's, or
// |v| = A, is not decided.
std::vector<SparseDiagonal> sparseDiagonal(math::ExactExprs &x, const std::vector<math::Integer> &extents,
                                           const std::vector<std::pair<std::uint64_t, math::XId>> &values,
                                           math::XId bound, bool complex, std::uint64_t nodes);
// Its lemma, in two phases: one X under the controls in force; then the adders', the tree's ANDs and CNOTs and the
// classes' XORs cancelling, the folded root's conjunction and children (GateGroup::fold), each class's gate under its
// qubit (and, not folded, the controls); the carries', the tree's and the classes' temporaries, all live at the
// classes' gates (the scaling qubit the caller's to count, as the loader's).
select::Inventory sparseDiagonalLemma(math::ExactExprs &x, const SparseDiagonal &d);
// The circuit on `reg` (bit k its k-th qubit, d.width of them), the scaling qubit allocated and postselected
// (SparseDiagonalWrite.cpp).
void writeSparseDiagonal(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> reg, const SparseDiagonal &d);

} // namespace marble::construct
