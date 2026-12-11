#pragma once

// The steps of a map ⟦c·[x = B(y)]⟧. B, the function from a column's value to its row's, is read as a sequence of
// steps that the syntax alone inverts, each with closed operands (reading no variable): y ⊕ k, y + k, y − k, k − y,
// (y + k) mod M, y·2^k, and y·u for an odd literal u. A sum under a mod may be spelled any way: it is read by its
// distributed summands with the closed terms summed into k, and (k − y) mod M is read as M − 1 − y followed by
// (· + k + 1) mod M. A shift adds k fresh low qubits and no gate. A product by an odd u is in place mod 2^W, so
// c·y for c = ±2^s·u is ·u, a shift, then 0 − y, and (u·y + k) mod 2^m is (y·u) mod 2^m then (· + k) mod 2^m.
// The mirror ⟦[A(x) = y]⟧ reads B = A⁻¹ off A's syntax (⊕k ↔ ⊕k, +k ↔ −k, k − y ↔ k − y,
// (+k) mod M ↔ (+(M − k)) mod M); a shift or a product has no inverse here.
//
// A step may add a register instead of a constant: y + R, y − R, y + R + k (two steps), and (y ± R) mod M for a plain
// register in [0, M), M a power of 2 or not, where R is the value of a column component the map keeps or of a family's
// index. A function of such a register (a table's entry T[z], or a table-free formula of it alone such as z·z) over a
// parameter-free extent adds or subtracts its values, each reduced mod M under a modulus. A row component that a pin
// equates with a column's is read as that column's, forward and in a mirror (MapMatch.cpp). A track may also start at
// a closed constant k (the steps ⊕k on fresh |0⟩ qubits), a row component may have several tracks that read one value,
// and a column component may be pinned to a constant.
//
// The width W is chosen so that nothing wraps by accident. With [lo, hi] B's range over the stored columns, W is the
// least width with W ≥ w(m_col), w(m_row); 2^W > hi and 2^W ≥ m_row − lo; every constant below 2^W, every modulus at
// most 2^W, and every xor operand and every shift's operand and result below 2^W (a shift's result may pass 2^W where
// a later − brings B back: 2·(y + 1) − 2). Then + and − are exact mod 2^W, xor and mod read their operands exactly,
// and a value outside [0, m_row) lands at or past m_row, where the row's flag catches it.

#include <optional>
#include <string>
#include <vector>

#include "Construct/Construction.h"
#include "Construct/LookupMapPlan.h"

namespace marble::construct {

enum class StepKind : std::uint8_t {
  exclusive, // y ⊕ k
  add,       // y + k, k ≥ 0; y + R with a register
  subtract,  // y − k, k ≥ 0
  reflect,   // k − y
  modular,   // (y + k) mod M, y and k in [0, M); (y ± R) mod M with a register
  shift,     // y·2^k
  multiply,  // y·k mod 2^m, k odd (one-to-one there), y in [0, 2^m); in the ring, mod 2^W (MapWidth sets its modulus)
};

// A register a step adds or subtracts: a column component the map keeps, or the index of a family around the piece,
// read as it is or through a function of it (an entry of a one-axis index table with a parameter-free domain, or t·t).
struct Operand {
  bool family = false;              // the index of a family; else a column component
  std::size_t component = 0;        // of the column (0-based), or of the family's shape
  std::string name;                 // the family's
  std::optional<math::ExprId> read; // the value added, a function of `term` (T[z], z·z); nullopt: the value itself
  math::ExprId term;                // the variable the register is read at (the component or the index)
  bool negative = false;            // y − R
};

struct Step {
  StepKind kind;
  math::ExprId k;
  std::optional<math::ExprId> modulus; // modular
  math::ExprId operand;                // the value the step reads, a formula over the column's variable
  math::ExprId result;                 // the value it writes
  std::optional<Operand> reg;          // exclusive, add, modular: the register added (k is then 0)
};

// The path naming component `at` (0-based) of a variable over `axes` axes.
inline std::vector<std::uint32_t> pathOf(std::size_t at, std::size_t axes) {
  return axes == 1 ? std::vector<std::uint32_t>{} : std::vector<std::uint32_t>{static_cast<std::uint32_t>(at + 1)};
}

// B as steps from `variable` (the column's, one component) to `image`; nullopt where image is no such read. A register
// the steps add is read, not checked: the caller finds out whether its component is kept.
mlir::FailureOr<std::optional<std::vector<Step>>> stepsOf(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env, math::ExprId image,
                                                          math::ExprId variable);
// A's steps inverted and rebuilt over `variable`; nullopt where one has no inverse here.
mlir::FailureOr<std::optional<std::vector<Step>>> inverseOf(MatchContext &cx, const std::vector<Step> &steps,
                                                            math::ExprId variable);
// The steps ⊕k from a fresh register, the track of a closed constant k: ⊕k read from the operand 0.
mlir::FailureOr<std::vector<Step>> constantSteps(MatchContext &cx, math::ExprId k);

// Defined in MapWidth.cpp. Whether A, the mirror's steps over the row's variable, is one-to-one there, which B = A⁻¹
// needs. Every step is a bijection of the integers except (x + k) mod M, which is one only on [0, M), so its operand's
// range is decided to lie there. Without the check, x mod 4 over a range of 20 would pass, its syntactic inverse being
// the identity.
mlir::FailureOr<bool> injective(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                const std::vector<Step> &steps);

// Where expr lies in [0, extent) for every stored value: range analysis places it (nullopt: it does not).
mlir::FailureOr<bool> placed(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                             math::ExprId expr, math::PolyId extent);

// The addend of a register step at a target size, per value u of the register's component (a plain component has no
// function: its own bits): the value as the adder takes it, mod 2^bits, or in [0, M) for the modular register adder.
struct PricedOperand {
  Operand operand;
  math::XId extent; // m of the register's component, a constant
  math::XId width;  // w(m)
  math::XId bits;   // the adder's width: m under a modulus 2^m, w(M) under any other M, else W
  std::optional<lookup_map::ConstructionPlan> lookup;
  bool modular = false; // the modular register adder (mod M, no power of 2 by its form)
};

// A step priced for a target size: its constant reduced as its gadget takes it (mod 2^W for the adder), as an
// expression in the parameters.
struct PricedStep {
  StepKind kind;
  math::XId k;
  math::XId modulus; // modular; else 0
  std::optional<PricedOperand> reg;
};

// One track of a row component, priced: B's steps, W, and the row's flag, an indicator.
struct PricedTrack {
  math::XId width;
  std::vector<PricedStep> steps;
  math::XId rowFlag;
};

// The side conditions (each xor operand at least 0, each modular operand and constant in [0, M), each constant's sign
// decided, a register's table and extent known) and the track's W, at least `floor`, and the row's flag; nullopt where
// one fails or a range is unknown. `columnExtent` is the extent of the column the track starts at (1 for a constant).
mlir::FailureOr<std::optional<PricedTrack>> pricedTrack(MatchContext &cx, const normalize::Term &comp,
                                                        const normalize::Env &env, const std::vector<Step> &steps,
                                                        math::ExprId variable, math::PolyId rowExtent,
                                                        math::PolyId columnExtent, math::XId floor);

} // namespace marble::construct
