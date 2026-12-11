#pragma once

// What the constructions that write a piece's values at a target size share (the fallbacks): the piece's variables
// and shapes, the families around it that its formula reads, a code's values as the variables a formula reads, and the
// multiplexed loader of the table circuit (Ry at 2·arccos(v/A), so a real value's sign is the angle's; for a complex
// value Ry at 2·arccos(|v|/A) and Rz at −2·arg v; π at padding) with its lemma.

#include <optional>
#include <string>
#include <vector>

#include "Construct/Construction.h"
#include "marble/math/ExactEval.h"

namespace marble::construct {

// The size and work checks are independent: this check counts the padded values a construction computes.
bool permitsTable(const MatchContext &cx, std::uint64_t codes, std::string_view table);

// The families of `env` that e reads (the nearest of each name, not shadowed by the piece's own variables), outermost
// first, and their registers' width as an expression.
struct FamilyReads {
  std::vector<std::size_t> families;
  math::XId width;
};
mlir::FailureOr<FamilyReads> familiesRead(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                          math::ExprId e);

// A register's part that holds one variable's value: its name and its extents at the target size.
struct Slot {
  std::string name;
  std::vector<math::Integer> extents;
};
// The variables at a code of the slots' registers, concatenated with the last slot lowest; nullopt at a padding code.
std::optional<math::Denoter::Variables> decode(std::uint64_t code, llvm::ArrayRef<Slot> slots);
// Exact point evaluations, as for an exact binder, plus the stored-code walk.
[[nodiscard]] math::SaturatingCount fixedTableReadOps(llvm::ArrayRef<math::Integer> extents, std::uint64_t codes,
                                                      std::size_t components);
// The loader's angles over a register of `width` qubits: at each code, Ry's 2·arccos(v/A) (of |v|/A where complex) and
// Rz's −2·arg v, π and 0 at padding.
struct LoaderAngles {
  std::vector<math::XId> thetas;
  std::vector<math::XId> phases;
  friend bool operator==(const LoaderAngles &, const LoaderAngles &) = default;
};
std::expected<LoaderAngles, math::Error>
loaderAngles(math::ExactExprs &x, unsigned width, llvm::ArrayRef<Slot> slots, math::XId bound, bool complex,
             llvm::function_ref<std::expected<math::XId, math::Error>(math::Denoter::Variables &)> value);
// As above, when the values by code have already been evaluated. Padding codes have no value.
std::expected<LoaderAngles, math::Error>
loaderAngles(math::ExactExprs &x, llvm::ArrayRef<std::optional<math::XId>> values, math::XId bound, bool complex);
// The rotations of a multiplexed rotation at `thetas`, each Walsh angle classified, and a CNOT after each (the loader's
// exact lemma where its values are fixed: the table class, the fused sum's middle).
void walshRotations(math::ExactExprs &x, llvm::ArrayRef<math::XId> thetas, select::Inventory &inventory);
// The same rotation groups when a circuit plan already holds the transformed angles.
void countWalshRotations(math::ExactExprs &x, llvm::ArrayRef<math::XId> angles, select::Inventory &inventory);
// Check the minimum work before reading a loader's inputs. Code visits, Walsh transforms and exact arithmetic
// charge the meter as they run.
[[nodiscard]] std::optional<std::string> angleRefusal(const math::Context &ctx, unsigned qubits, bool complex,
                                                      math::SaturatingCount valueWork = math::SaturatingCount(0));
// Check that the same estimate can fit the entire compilation budget before using a loader to find α.
[[nodiscard]] std::optional<std::string> angleRefusalInBudget(const math::Budget &budget, unsigned qubits,
                                                              bool complex);
// The loader on `reg` (its codes the index), `value(variables)` the value at a stored code, `bound` A at the target.
mlir::LogicalResult load(LowerContext &lx, llvm::ArrayRef<circuit::Qubit> reg, llvm::ArrayRef<Slot> slots,
                         math::XId bound, bool complex,
                         llvm::function_ref<std::expected<math::XId, math::Error>(math::Denoter::Variables &)> value);

} // namespace marble::construct
