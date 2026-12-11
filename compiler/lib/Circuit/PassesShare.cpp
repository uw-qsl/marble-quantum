// Control sharing: gates under one set S of two or more controls, S's values the same at each, share one AND ladder of
// S instead of each paying |S| − 1 ANDs. Also the driver that runs the passes in order.

#include <map>

#include "mlir/IR/Builders.h"

#include "PassGates.h"
#include "PassValues.h"
#include "marble/Circuit/Passes.h"

namespace marble::circuit {
namespace {

using passes::Gate;
using passes::isGate;
using passes::Key;
using passes::keyOf;
using passes::Kind;
using passes::ordinary;
using passes::qubitsOf;
using passes::read;
using passes::setControls;
using passes::Values;

// Gates under one set of controls whose values at each gate are those at the first, so that one AND of them, computed
// before the first gate, serves every gate in the span.
struct Span {
  llvm::SmallVector<Control, 4> controls;
  std::vector<passes::Form> values;
  std::vector<mlir::Operation *> gates;
};

// target ← x ∧ y (the AND), or its uncompute.
template <class Op> void writeAnd(mlir::OpBuilder &b, mlir::Location loc, Qubit target, Control x, Control y) {
  Op::create(b, loc, mlir::ValueRange{target.reg, x.qubit.reg, y.qubit.reg},
             b.getDenseI64ArrayAttr({target.bit, x.qubit.bit, y.qubit.bit}),
             b.getDenseBoolArrayAttr({x.value, y.value}), AngleAttr());
}

void share(const Span &span) {
  mlir::Operation *first = span.gates.front();
  mlir::MLIRContext *ctx = first->getContext();
  const mlir::Location loc = first->getLoc();
  mlir::OpBuilder b(ctx);
  // the ladder: t_0 = c_0 ∧ c_1, t_k = t_{k−1} ∧ c_{k+1}
  b.setInsertionPoint(first);
  std::vector<mlir::Value> ladder;
  const auto rung = [&](std::size_t k) {
    return k == 0 ? span.controls[0] : Control{.qubit = Qubit{.reg = ladder[k - 1], .bit = 0}, .value = true};
  };
  for (std::size_t k = 0; k + 1 < span.controls.size(); ++k) {
    const mlir::Value reg = AllocOp::create(b, loc, RegisterType::get(ctx, 1), true);
    const Control in = rung(k); // before the ladder grows
    ladder.push_back(reg);
    writeAnd<AndOp>(b, loc, Qubit{.reg = reg, .bit = 0}, in, span.controls[k + 1]);
  }
  for (mlir::Operation *op : span.gates) {
    Gate g = read(op);
    setControls(g, {rung(ladder.size())});
  }
  b.setInsertionPointAfter(span.gates.back());
  for (std::size_t k = ladder.size(); k-- > 0;) {
    writeAnd<UnandOp>(b, loc, Qubit{.reg = ladder[k], .bit = 0}, rung(k), span.controls[k + 1]);
    FreeOp::create(b, loc, ladder[k]);
  }
}

} // namespace

std::uint64_t shareControls(CircuitOp circuit) {
  std::vector<Span> spans;
  std::map<Key, std::size_t> open; // a control set's latest span
  Values values;
  for (mlir::Operation &op : circuit.getBody().front()) {
    if (mlir::isa<AllocOp, FreeOp>(op)) {
      auto alloc = mlir::dyn_cast<AllocOp>(op);
      for (const Qubit &q : qubitsOf(alloc ? alloc.getReg() : mlir::cast<FreeOp>(op).getReg())) {
        values.renew(q);
      }
      continue;
    }
    if (mlir::isa<OutputOp>(op)) {
      break;
    }
    if (!isGate(&op)) {
      continue;
    }
    const Gate g = read(&op);
    values.see(g);
    if (ordinary(g.kind) && g.controls.size() >= 2) {
      const auto same = [&](const Span &span) {
        for (std::size_t k = 0; k < span.controls.size(); ++k) {
          if (values.form(span.controls[k].qubit) != span.values[k]) {
            return false;
          }
        }
        return true;
      };
      const auto valuesOf = [&](llvm::ArrayRef<Control> controls) {
        std::vector<passes::Form> out;
        for (const Control &c : controls) {
          out.push_back(values.form(c.qubit));
        }
        return out;
      };
      Key key = keyOf(Kind::x, Gate{.op = nullptr, .kind = Kind::x, .targets = {}, .controls = g.controls}, {});
      const auto found = open.find(key);
      if (found != open.end() && same(spans[found->second])) {
        spans[found->second].gates.push_back(&op);
      } else { // no span open, or its controls' values changed since its first gate: its AND would be stale here
        open.insert_or_assign(std::move(key), spans.size());
        spans.push_back(Span{.controls = g.controls, .values = valuesOf(g.controls), .gates = {&op}});
      }
    }
    values.apply(g);
  }
  std::uint64_t shared = 0;
  for (const Span &span : spans) {
    if (span.gates.size() >= 2) {
      share(span);
      ++shared;
    }
  }
  return shared;
}

PassCounts runPasses(CircuitOp circuit) {
  PassCounts out;
  out.uncontrolled = uncontrolConjugations(circuit);
  out.shared = shareControls(circuit);
  return out;
}

} // namespace marble::circuit
