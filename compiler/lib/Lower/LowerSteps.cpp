// Writing a blocks node from a block family's header (Select/CircuitSteps.h): the term register prepared, the
// header's steps in order, unprepared and postselected. Each part is a child frame of the lowering traversal.

#include "Lower/LowerBlocks.h"
#include "marble/Support/Check.h"

#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include <format>
#include <limits>

namespace marble::lower {
namespace {

using circuit::Control;
using circuit::Qubit;
using select::CircuitStep;

// The data register's qubits, the lowest first, and its spans at the size being written.
class DataQubits {
public:
  DataQubits(construct::LowerContext &lx, llvm::ArrayRef<Qubit> natural) : lx_(lx), natural_(natural) {}

  // The span's qubits; failure() after a diagnostic where it does not fit the register.
  [[nodiscard]] mlir::FailureOr<std::vector<Qubit>> span(const select::QubitSpan &qubits) const {
    if (qubits.width == math::XId{}) {
      return std::vector<Qubit>{};
    }
    MARBLE_CHECK(start, at(qubits.start));
    MARBLE_CHECK(width, at(qubits.width));
    if (*start + *width > natural_.size()) {
      return lx_.reportInternalError(
          "writing a blocks node's steps",
          std::format("A span of {} qubits from {} must fit the data register of {}", *width, *start, natural_.size()));
    }
    return std::vector<Qubit>(natural_.begin() + static_cast<std::ptrdiff_t>(*start),
                              natural_.begin() + static_cast<std::ptrdiff_t>(*start + *width));
  }

private:
  [[nodiscard]] mlir::FailureOr<std::size_t> at(math::XId value) const {
    const std::expected<math::Integer, math::Error> count = lx_.exact.count(value, lx_.names);
    if (!count) {
      return lx_.declineOrReportFault("writing a blocks node's steps", "cannot size a span", count.error());
    }
    const std::optional<std::uint64_t> natural = count->as_natural_at_most(std::numeric_limits<unsigned>::max());
    if (!natural) {
      return lx_.reportInternalError("writing a blocks node's steps",
                                     std::format("A span bound of {} must fit 2^32 - 1 qubits", count->text()));
    }
    return static_cast<std::size_t>(*natural);
  }

  construct::LowerContext &lx_;
  llvm::ArrayRef<Qubit> natural_;
};

struct StepWriter {
  construct::LowerContext &lx;
  const select::Realization &p;
  llvm::ArrayRef<Qubit> level;
  llvm::ArrayRef<Qubit> term;
  std::optional<Qubit> flag;
  const DataQubits &data;
  LowerPart into;
};

// The steps under `chosen`, the control the enclosing step holds (none at the top): a swap, a discard and a part run
// under it in force, an adder takes it as its control.
Traversal<mlir::LogicalResult> writeSteps(const StepWriter &w, const std::vector<CircuitStep> &steps,
                                          std::optional<Control> chosen) {
  circuit::CircuitBuilder &b = w.lx.builder;
  const auto inForce = [&] {
    return chosen ? std::optional<circuit::CircuitBuilder::Controlled>(std::in_place, b, llvm::ArrayRef(*chosen))
                  : std::nullopt;
  };
  for (const CircuitStep &step : steps) {
    switch (step.kind) {
    case CircuitStep::Kind::whenCode: {
      if (!select::stepWrites(step, w.p.blocks.levelWidth)) {
        break;
      }
      MARBLE_CO_CHECK(literals, termLiterals(b, w.term, step.codes.front()));
      const circuit::AllControlsHeld selected(b, *literals);
      const Control code = *selected.control(); // NOLINT(bugprone-unchecked-optional-access): one literal at least
      MARBLE_CO_CHECK_OK(co_await [&] { return writeSteps(w, step.body, code); });
      break;
    }
    case CircuitStep::Kind::whenOneOf: { // the flag set to [T ∈ codes], the body under it, the flag cleared
      if (!w.flag) {
        b.reject(math::internal_error("A step under one of several codes needs the node's flag").error());
        co_return mlir::failure();
      }
      const auto setFlag = [&] {
        for (const unsigned code : step.codes) {
          circuit::equals(b, w.term, math::Integer(static_cast<std::int64_t>(code)), *w.flag);
        }
      };
      setFlag();
      const mlir::LogicalResult done =
          co_await [&] { return writeSteps(w, step.body, Control{.qubit = *w.flag, .value = true}); };
      setFlag();
      MARBLE_CO_CHECK_OK(done);
      break;
    }
    case CircuitStep::Kind::swap: { // qubit by qubit, under the controls in force
      MARBLE_CO_CHECK(first, w.data.span(step.first));
      MARBLE_CO_CHECK(second, w.data.span(step.second));
      const auto held = inForce();
      for (std::size_t q = 0; q < first->size() && q < second->size(); ++q) {
        b.swap((*first)[q], (*second)[q]);
      }
      break;
    }
    case CircuitStep::Kind::add:
      if (!chosen) {
        b.reject(math::internal_error("A level adder needs the control of the step it runs under").error());
        co_return mlir::failure();
      }
      circuit::addConstantControlled(b, w.level, step.shift, *chosen);
      break;
    case CircuitStep::Kind::part: {
      MARBLE_CO_CHECK(partIn, w.data.span(step.first));
      MARBLE_CO_CHECK(partOut, w.data.span(step.second));
      MARBLE_CO_CHECK(partClean, w.data.span(step.third));
      partOut->insert(partOut->end(), partClean->begin(), partClean->end());
      mlir::LogicalResult done = mlir::success();
      {
        const auto held = inForce();
        done = co_await [&] { return w.into(*w.p.parts[step.part], *partIn, *partOut, *partClean); };
      }
      MARBLE_CO_CHECK_OK(done);
      break;
    }
    case CircuitStep::Kind::discard: { // onto fresh qubits, postselected, so that the qubits read |0⟩ after
      if (step.first.width == math::XId{}) {
        break;
      }
      MARBLE_CO_CHECK(span, w.data.span(step.first));
      const std::vector<Qubit> &left = *span;
      const auto held = inForce();
      const mlir::Value spare = b.alloc(static_cast<unsigned>(left.size()));
      const std::vector<Qubit> fresh = circuit::CircuitBuilder::qubits(spare);
      for (std::size_t q = 0; q < left.size(); ++q) {
        b.swap(left[q], fresh[q]);
      }
      b.postselect(spare);
      break;
    }
    }
  }
  co_return mlir::success();
}

bool hasFlag(const std::vector<CircuitStep> &steps) {
  bool flag = false;
  select::forEachStep(
      steps, [&](const CircuitStep &step, unsigned) { flag = flag || step.kind == CircuitStep::Kind::whenOneOf; });
  return flag;
}

} // namespace

Traversal<mlir::LogicalResult> lowerSteps(construct::LowerContext &lx, const select::Realization &p,
                                          llvm::ArrayRef<Qubit> in, llvm::ArrayRef<Qubit> out, std::vector<Qubit> clean,
                                          LowerPart into) {
  const select::Blocks &d = p.blocks;
  circuit::CircuitBuilder &b = lx.builder;
  const std::vector<Qubit> level(in.end() - d.levelWidth, in.end());
  const llvm::ArrayRef<Qubit> bodyIn = in.drop_back(d.levelWidth);
  const std::expected<math::Integer, math::Error> dataWidth = lx.exact.count(p.register_, lx.names);
  if (!dataWidth) {
    co_return lx.declineOrReportFault("writing a blocks node's steps", "cannot size the data register",
                                      dataWidth.error());
  }
  const std::optional<std::uint64_t> width = dataWidth->as_natural_at_most(std::numeric_limits<unsigned>::max());
  if (!width) {
    co_return lx.reportInternalError("writing a blocks node's steps",
                                     std::format("A data register of {} qubits must fit 2^32 - 1", dataWidth->text()));
  }
  std::vector<Qubit> natural = construct::registerOf(b, bodyIn, clean, static_cast<unsigned>(*width));
  const DataQubits data(lx, natural);
  const mlir::Value reg = b.alloc(d.termWidth);
  const std::vector<Qubit> term = circuit::CircuitBuilder::qubits(reg);
  std::optional<mlir::Value> flagReg;
  std::optional<Qubit> flag;
  if (hasFlag(d.steps)) {
    flagReg = b.alloc(1);
    flag = Qubit{.reg = *flagReg, .bit = 0};
  }
  MARBLE_CO_CHECK_OK(prepareTerms(b, level, term, d.prepare, false));
  const StepWriter writer{.lx = lx, .p = p, .level = level, .term = term, .flag = flag, .data = data, .into = into};
  MARBLE_CO_CHECK_OK(co_await [&] { return writeSteps(writer, d.steps, std::nullopt); });
  MARBLE_CO_CHECK_OK(prepareTerms(b, level, term, d.unprepare, true));
  b.postselect(reg);
  if (flagReg) {
    b.postselect(*flagReg);
  }
  natural.insert(natural.end(), level.begin(), level.end());
  construct::transfer(b, natural, out);
  co_return mlir::success();
}

} // namespace marble::lower
