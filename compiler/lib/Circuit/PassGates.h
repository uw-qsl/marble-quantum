#pragma once

// The circuit passes' uniform view of a gate. Every gate op shares one layout (its targets, then its controls, each a
// register and a bit, and an optional angle), so the passes read any gate generically and change its controls in
// place.

#include <cstdint>
#include <optional>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"

#include "marble/Dialect/Circuit/CircuitOps.h"

namespace marble::circuit::passes {

using QubitKey = std::pair<mlir::Value, unsigned>;
inline QubitKey keyOf(Qubit q) { return {q.reg, q.bit}; }

enum class Kind : std::uint8_t { x, z, h, s, sdg, t, tdg, swap, ry, rz, phase, gphase, andGate, unand };

bool isGate(mlir::Operation *op);
// Diagonal on its targets: it changes no basis value, so it commutes with any gate that only reads those qubits.
bool diagonal(Kind k);
// A unitary gate whose controls may be dropped or shared: not the AND and its uncompute, whose controls are their
// inputs, nor the global phase, which has no target.
bool ordinary(Kind k);
// X, Z, H, SWAP are their own inverses; S and S†, T and T† each other's; a rotation's is at the negated angle.
Kind inverse(Kind k);

struct Gate {
  mlir::Operation *op = nullptr;
  Kind kind = Kind::x;
  llvm::SmallVector<Qubit, 2> targets;
  llvm::SmallVector<Control, 4> controls;
  std::optional<math::XId> angle;
};
Gate read(mlir::Operation *op);
bool sameTargets(const Gate &before, const Gate &after);

// Keeps first occurrence order. Contradictory predicates have no satisfying assignment.
template <class Literal, class QubitKeyOf, class PolarityOf>
std::optional<llvm::SmallVector<Literal, 4>> controlConjunction(llvm::ArrayRef<Literal> first,
                                                                llvm::ArrayRef<Literal> second, QubitKeyOf &&keyOf,
                                                                PolarityOf &&polarityOf) {
  const auto count = first.size() + second.size();
  llvm::SmallVector<Literal, 4> controls;
  if (count < 2) {
    llvm::append_range(controls, first);
    llvm::append_range(controls, second);
    return controls;
  }
  using Key = std::remove_cvref_t<std::invoke_result_t<QubitKeyOf &, const Literal &>>;
  llvm::SmallDenseMap<Key, bool, 8> valuesByQubit;
  for (const auto list : {first, second}) {
    for (const auto &literal : list) {
      const auto value = polarityOf(literal);
      const auto [previous, inserted] = valuesByQubit.try_emplace(keyOf(literal), value);
      if (inserted) {
        controls.push_back(literal);
      } else if (previous->second != value) {
        return std::nullopt;
      }
    }
  }
  return controls;
}

template <class Control, class KeyOf>
bool sameControlSet(llvm::ArrayRef<Control> a, llvm::ArrayRef<Control> b, KeyOf &&keyOf) {
  if (a == b) {
    return true;
  }
  using ControlKey = std::remove_cvref_t<std::invoke_result_t<KeyOf &, const Control &>>;
  llvm::SmallDenseSet<ControlKey, 4> left;
  llvm::SmallDenseSet<ControlKey, 4> right;
  for (const Control &control : a) {
    left.insert(keyOf(control));
  }
  for (const Control &control : b) {
    right.insert(keyOf(control));
  }
  return left == right;
}

// A label identifies the register and required value. The bit may be an exact position in a symbolic repeat.
struct ControlPosition {
  std::size_t label;
  math::XId bit;
  friend bool operator==(ControlPosition, ControlPosition) = default;
};
math::XId sameControlSet(math::ExactExprs &x, llvm::ArrayRef<ControlPosition> before,
                         llvm::ArrayRef<ControlPosition> after);

enum class AdjacentAction : std::uint8_t { keep, cancel, mergePhase };
struct AdjacentReduction {
  AdjacentAction action = AdjacentAction::keep;
  math::XId angle;
};

// Operands must already agree. A phase has period 2π and a rotation has period 4π.
AdjacentReduction reduceAdjacent(math::ExactExprs &x, Kind before, std::optional<math::XId> beforeAngle, Kind after,
                                 std::optional<math::XId> afterAngle);
void setControls(Gate &g, llvm::ArrayRef<Control> controls);
std::vector<Qubit> qubitsOf(mlir::Value reg);

// A gate's key: its kind, targets and controls (`skip` set apart), in a canonical order, so two gates with one key and
// inverse kinds are inverses up to their angles.
using Key = std::vector<std::uintptr_t>;
Key keyOf(Kind kind, const Gate &g, std::optional<Control> skip);
struct KeyHash {
  std::size_t operator()(const Key &k) const { return llvm::hash_combine_range(k.begin(), k.end()); }
};

} // namespace marble::circuit::passes
