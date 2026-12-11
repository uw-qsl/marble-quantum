#pragma once

// How an OpenQASM 3 file writes an angle so that every reader gives it the same value. The angle is reduced exactly
// into its period's range, a rotation's (period 4π) into (−2π, 2π] and a phase's (period 2π) into [0, 2π). A rational
// multiple of π is written exactly, π first so no integer division occurs (`pi*3/8`; an integer past 2^53 gets a
// decimal point); any other angle as the correctly rounded double of its exact value, in the shortest form that reads
// back as that double. A negative rotation is written as its absolute value between two Paulis, and a rotation by 2π
// as −I. The text has no integer division, `^`, `**`, function call or `const`, so a reader that follows OpenQASM 3's
// rules and one that evaluates the text in doubles agree.

#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "marble/Circuit/Qasm.h"
#include "marble/math/ExactExpr.h"
#include "llvm/ADT/DenseMap.h"

namespace marble::circuit {

struct WrittenAngle {
  std::string text;                         // the literal: "pi*3/8", "pi", "0.7853981633974484"
  math::XId exact;                          // the reduced angle, exact (its value is the circuit's)
  bool negative = false;                    // a rotation by −|θ|: written |θ| between two Paulis
  bool fullTurn = false;                    // a rotation by 2π: −I, no rotation written
  std::optional<math::Rational> piMultiple; // θ/π where it is rational
  std::optional<double> nearest;            // the double written, where θ/π is not rational
};

// Writes θ as a rotation (`rotation`, period 4π) or a phase. What cannot be decided exactly (the turn, a sign, the
// nearest double) is an error naming the angle, never a guess.
std::expected<WrittenAngle, std::string> writeAngle(math::ExactExprs &x, math::XId theta, bool rotation);

// Angle decisions and the writer's traversal work, prepared during lowering and reused for both files.
class PreparedAngles {
public:
  std::expected<const WrittenAngle *, std::string> read(math::ExactExprs &x, math::XId angle, bool rotation);
  void setInstructionVisits(std::uint64_t visits) { instructionVisits_ = visits; }
  [[nodiscard]] std::uint64_t instructionVisits() const { return instructionVisits_; }

private:
  std::uint64_t instructionVisits_ = 0;
  llvm::DenseMap<std::uint64_t, WrittenAngle> written_;
};

std::expected<Counts, std::string> countWritten(CircuitOp circuit, PreparedAngles &angles);
std::expected<Qasm, std::string> emitQasm(CircuitOp circuit, PreparedAngles &angles);

// The literal's value as a reader in doubles computes it (a decimal's double, π's multiple as fl(fl(fl(π)·p)/q)), and
// as printed, exactly (the decimal's own value, π's multiple exactly); both are used for δ.
math::XId readInDoubles(math::ExactExprs &x, const std::optional<math::Rational> &multiple,
                        std::optional<double> nearest);
math::XId readAsPrinted(math::ExactExprs &x, std::string_view text, const std::optional<math::Rational> &multiple);

// A decimal literal's own value, exactly: digits, a point, an exponent ("0.75", "1e-3", "2.5E+4").
math::Rational decimalValue(std::string_view text);

} // namespace marble::circuit
