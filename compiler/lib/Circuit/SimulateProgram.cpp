// Compiling a circuit for the simulator, once for all its columns (SimulateProgram.h).

#include "SimulateProgram.h"
#include "QasmAngle.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/TypeSwitch.h"

namespace marble::circuit::simulation {
namespace {

class Compiler {
public:
  explicit Compiler(math::ExactExprs &exact) : exact_(exact) {}

  std::expected<Program, std::string> compile(CircuitOp circuit) {
    Program out;
    for (mlir::Operation &op : circuit.getBody().front()) {
      if (auto in = mlir::dyn_cast<InputOp>(op)) {
        if (auto placed = place(in.getReg()); !placed) {
          return std::unexpected(placed.error());
        }
        out.input = where_[in.getReg()];
      } else if (auto alloc = mlir::dyn_cast<AllocOp>(op)) {
        if (auto placed = place(alloc.getReg()); !placed) {
          return std::unexpected(placed.error());
        }
      } else if (auto freed = mlir::dyn_cast<FreeOp>(op)) {
        Step step{.kind = Step::Kind::free};
        for (const unsigned p : where_[freed.getReg()]) {
          step.freed.set(p);
        }
        used_ &= ~step.freed;
        where_.erase(freed.getReg());
        out.steps.push_back(step);
      } else if (auto output = mlir::dyn_cast<OutputOp>(op)) {
        for (unsigned k = 0; k < output.getRegs().size(); ++k) {
          out.output.push_back(where_[output.getRegs()[k]][static_cast<std::size_t>(output.getBits()[k])]);
        }
      } else if (!mlir::isa<PostselectOp>(op)) {
        out.steps.push_back(step(&op));
      }
    }
    if (!error_.empty()) {
      return std::unexpected(error_);
    }
    out.positions = positions_;
    return out;
  }

private:
  std::expected<void, std::string> place(mlir::Value reg) { // a register's qubits, at the lowest free positions
    const unsigned width = mlir::cast<RegisterType>(reg.getType()).getWidth();
    std::vector<unsigned> at;
    for (unsigned k = 0; at.size() < width; ++k) {
      if (k >= kMaxQubits) {
        return std::unexpected(std::format("more than {} qubits live at once", kMaxQubits));
      }
      if (!used_.test(k)) {
        at.push_back(k);
        used_.set(k);
        positions_ = std::max(positions_, k + 1);
      }
    }
    where_[reg] = std::move(at);
    return {};
  }
  unsigned position(Qubit q) { return where_[q.reg][q.bit]; }
  // An angle's value as the file writes it (writeAngle; a rotation's period 4π, a phase's 2π): what a reader computes
  // from the literal, with the file's sign and reduction, so the simulation runs the circuit the file states. An angle
  // the file cannot write (its turn, sign or nearest double undecided) is the compile's error, never an enclosure's
  // midpoint: an arg ball across the cut has the midpoint 0 for a value that is −|z|.
  double angle(std::optional<AngleAttr> attr, bool rotation) {
    if (!attr) {
      error_ = "a rotation with no angle";
      return 0.0;
    }
    const std::expected<WrittenAngle, std::string> written = writeAngle(exact_, attr->getId(), rotation);
    if (!written.has_value()) {
      error_ = written.error();
      return 0.0;
    }
    if (written->fullTurn) {
      return 2 * std::numbers::pi;
    }
    const std::optional<math::Rational> read =
        exact_.rational(readInDoubles(exact_, written->piMultiple, written->nearest));
    const double magnitude = read ? read->to_double() : 0.0;
    return written->negative ? -magnitude : magnitude;
  }

  template <class Gate> Step gated(Gate g, Step::Kind kind) {
    Step out{.kind = kind, .a = position(target(g, 0))};
    for (const Control &c : controls(g)) {
      out.controlMask.set(position(c.qubit));
      out.controlValue.set(position(c.qubit), c.value);
    }
    return out;
  }
  template <class Gate> Step unitary(Gate g, Amplitude a, Amplitude b, Amplitude c, Amplitude d) {
    Step out = gated(g, Step::Kind::unitary);
    out.m = {a, b, c, d};
    return out;
  }

  Step step(mlir::Operation *op) {
    Step out;
    llvm::TypeSwitch<mlir::Operation *>(op)
        .Case<XOp>([&](XOp g) { out = unitary(g, 0, 1, 1, 0); })
        .Case<ZOp>([&](ZOp g) { out = unitary(g, 1, 0, 0, -1); })
        .Case<HOp>([&](HOp g) {
          const double h = 1 / std::numbers::sqrt2;
          out = unitary(g, h, h, h, -h);
        })
        .Case<SOp, SdgOp, TOp, TdgOp, PhaseOp>([&](auto g) {
          double theta = 0;
          if constexpr (std::is_same_v<decltype(g), PhaseOp>) {
            theta = angle(g.getAngle(), false);
          } else {
            theta = std::is_same_v<decltype(g), SOp>     ? std::numbers::pi / 2
                    : std::is_same_v<decltype(g), SdgOp> ? -std::numbers::pi / 2
                    : std::is_same_v<decltype(g), TOp>   ? std::numbers::pi / 4
                                                         : -std::numbers::pi / 4;
          }
          out = unitary(g, 1, 0, 0, std::polar(1.0, theta));
        })
        .Case<RyOp>([&](RyOp g) {
          const double t = angle(g.getAngle(), true) / 2;
          out = unitary(g, std::cos(t), -std::sin(t), std::sin(t), std::cos(t));
        })
        .Case<RzOp>([&](RzOp g) {
          const double t = angle(g.getAngle(), true) / 2;
          out = unitary(g, std::polar(1.0, -t), 0, 0, std::polar(1.0, t));
        })
        .Case<GPhaseOp>([&](GPhaseOp g) {
          out = Step{.kind = Step::Kind::gphase, .m = {std::polar(1.0, angle(g.getAngle(), false))}};
          for (const Control &c : controls(g)) {
            out.controlMask.set(position(c.qubit));
            out.controlValue.set(position(c.qubit), c.value);
          }
        })
        .Case<SwapOp>([&](SwapOp g) {
          out = gated(g, Step::Kind::swap);
          out.b = position(target(g, 1));
        })
        .Case<AndOp>([&](AndOp g) { out = gated(g, Step::Kind::andGate); })
        .Case<UnandOp>([&](UnandOp g) { out = gated(g, Step::Kind::unand); });
    return out;
  }

  math::ExactExprs &exact_;
  std::string error_;
  Key used_;
  unsigned positions_ = 0; // one more than the highest position placed
  llvm::DenseMap<mlir::Value, std::vector<unsigned>> where_;
};

} // namespace

std::expected<Program, std::string> compile(CircuitOp circuit, math::ExactExprs &exact) {
  return Compiler(exact).compile(circuit);
}

} // namespace marble::circuit::simulation
