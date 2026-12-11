#include "marble/Circuit/Count.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/TypeSwitch.h"

#include "GateCosts.h"
#include "marble/Dialect/Marble/MarbleDialect.h"

namespace marble::circuit {

namespace {

class Counter {
public:
  explicit Counter(math::ExactExprs &exact) : costs_(exact) {}

  // A priced operation holds its control folds and any Fredkin AND while it runs.
  void gate(mlir::Operation *op, std::size_t controls) {
    ++costs_.counts.gates;
    if (controls >= 2) {
      costs_.ands(controls - 1, true);
    }
    llvm::TypeSwitch<mlir::Operation *>(op)
        .Case<XOp>([&](XOp) { costs_.add(GateCode::x, controls); })
        .Case<ZOp>([&](ZOp) { costs_.add(GateCode::z, controls); })
        .Case<HOp>([&](HOp) { costs_.add(GateCode::h, controls); })
        .Case<SOp>([&](SOp) { costs_.add(GateCode::s, controls); })
        .Case<SdgOp>([&](SdgOp) { costs_.add(GateCode::sdg, controls); })
        .Case<TOp>([&](TOp) { costs_.add(GateCode::t, controls); })
        .Case<TdgOp>([&](TdgOp) { costs_.add(GateCode::tdg, controls); })
        .Case<SwapOp>([&](SwapOp) {
          costs_.add(GateCode::swap, controls);
          if (controls != 0) {
            costs_.ands(1, true);
          }
        })
        .Case<RyOp, RzOp>([&](auto g) { costs_.add(GateCode::ry, controls, g.getAngle()->getId()); })
        .Case<PhaseOp>([&](PhaseOp g) { costs_.add(GateCode::phase, controls, g.getAngle()->getId()); })
        .Case<GPhaseOp>([&](GPhaseOp g) {
          if (controls != 0) {
            costs_.add(GateCode::globalPhase, controls, g.getAngle()->getId());
          }
        });
    peak(impliedTemporaries(op));
  }
  // The qubit peak: the temporaries allocated, plus the `extra` that one gate holds while it runs.
  void peak(std::uint64_t extra) { peak_ = std::max(peak_, live_ + extra); }
  // Depth by as-early-as-possible scheduling: an operation lands one layer past the latest of the qubits it touches.
  void layer(mlir::Operation &op) {
    const auto regs = op.getOperands();
    const auto bits = op.getAttrOfType<mlir::DenseI64ArrayAttr>("bits").asArrayRef();
    std::uint64_t at = 0;
    for (std::size_t k = 0; k < regs.size() && k < bits.size(); ++k) {
      at = std::max(at, layers_[{regs[k].getAsOpaquePointer(), bits[k]}]);
    }
    if (regs.empty()) {
      return; // a global phase with no control: no qubit
    }
    ++at;
    for (std::size_t k = 0; k < regs.size() && k < bits.size(); ++k) {
      layers_[{regs[k].getAsOpaquePointer(), bits[k]}] = at;
    }
    costs_.counts.depth = std::max(costs_.counts.depth, at);
  }

  Counts run(CircuitOp circuit) {
    for (mlir::Operation &op : circuit.getBody().front()) {
      if (auto in = mlir::dyn_cast<InputOp>(op)) {
        costs_.counts.qubits += mlir::cast<RegisterType>(in.getType()).getWidth();
      } else if (auto alloc = mlir::dyn_cast<AllocOp>(op)) {
        const unsigned width = mlir::cast<RegisterType>(alloc.getType()).getWidth();
        if (alloc.getTemporary()) {
          live_ += width;
          peak(0);
        } else {
          costs_.counts.qubits += width;
        }
      } else if (auto freed = mlir::dyn_cast<FreeOp>(op)) {
        live_ -= mlir::cast<RegisterType>(freed.getReg().getType()).getWidth();
      } else if (mlir::isa<AndOp, UnandOp>(op)) { // its two controls are its inputs, not controls on a gate
        ++costs_.counts.gates;
        if (mlir::isa<AndOp>(op)) {
          costs_.ands(1, false);
        } else {
          costs_.counts.cliffords += kUnandCliffords;
        }
        layer(op);
      } else if (mlir::isa<OutputOp, PostselectOp>(op)) {
        continue; // no gate
      } else {
        llvm::TypeSwitch<mlir::Operation *>(&op) // a gate: its own controls after its targets
            .Case<XOp, ZOp, HOp, SOp, SdgOp, TOp, TdgOp, SwapOp, RyOp, RzOp, PhaseOp, GPhaseOp>([&](auto g) {
              gate(&op, g.getControlValues().size());
              layer(op);
            });
      }
    }
    costs_.counts.qubits += peak_;
    return costs_.counts;
  }

private:
  GateCosts costs_;
  std::uint64_t live_ = 0;
  std::uint64_t peak_ = 0;
  llvm::DenseMap<std::pair<void *, std::int64_t>, std::uint64_t> layers_; // each qubit's last layer
};

} // namespace

std::size_t impliedTemporaries(mlir::Operation *op) {
  const auto count = [&](auto g) -> std::size_t {
    const std::size_t c = g.getControlValues().size();
    return (c >= 2 ? c - 1 : 0) + (mlir::isa<SwapOp>(op) && c >= 1 ? 1 : 0);
  };
  return llvm::TypeSwitch<mlir::Operation *, std::size_t>(op)
      .Case<XOp, ZOp, HOp, SOp, SdgOp, TOp, TdgOp, SwapOp, RyOp, RzOp, PhaseOp, GPhaseOp>(count)
      .Default([](mlir::Operation *) -> std::size_t { return 0; });
}

Counts count(CircuitOp circuit) { return Counter(MarbleDialect::of(circuit.getContext()).exact()).run(circuit); }

} // namespace marble::circuit
