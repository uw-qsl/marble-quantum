// Writes an anchored family's circuit stage by stage, on the registers its step list opened (AnchoredPlan.h; its lemma
// is AnchoredLemma.cpp). The controls in force are folded into one root qubit, so every stage runs under controls of
// its own: the indices' preparation, the words' passes and sweeps or, on the dense route, the gather of the window's
// qubits and the scatter back. The shifts the words leave in the index registers are undone before a weighted
// preparation is (IndexedOperatorOperands::restore), and never before the uniform one, which is the same under them.

#include "marble/Support/Check.h"
#include <bit>
#include <format>

#include "Construct/IndexedOperatorRegisters.h"
#include "Construct/Registers.h"

namespace marble::construct {

using circuit::Control;
using circuit::Qubit;
using math::Integer;

mlir::FailureOr<std::uint64_t> IndexedOperatorRegisters::count(const math::PolyId p) {
  return indexAt(lx_, x_.size(p), "an anchored family");
}

std::vector<circuit::Digit> IndexedOperatorRegisters::digits(const Anchor &a) const {
  std::vector<circuit::Digit> out;
  out.reserve(a.digits.size());
  for (const AnchorDigit &d : a.digits) {
    out.push_back(circuit::Digit{.reg = index_[d.slot], .extent = extents_[d.slot]});
  }
  return out;
}

mlir::LogicalResult IndexedOperatorRegisters::prepare(bool inverse, const WeightTables *weights) {
  if (weights != nullptr) {
    std::vector<Qubit> joint;
    for (const std::vector<Qubit> &reg : index_) {
      joint.insert(joint.end(), reg.begin(), reg.end());
    }
    // a table state of √|w| in code order: its amplitudes are nonnegative, the weight's sign is the select's
    if (std::expected<void, std::string> done = circuit::tableState(b_, joint, weights->amplitudes, inverse, true);
        !done) {
      return mlir::emitError(lx_.queries.terms().here()) << "cannot prepare an anchored family: " << done.error();
    }
    return mlir::success();
  }
  for (std::size_t v = 0; v < index_.size(); ++v) {
    circuit::uniform(b_, index_[v], Integer(static_cast<std::int64_t>(extents_[v])), inverse);
  }
  return mlir::success();
}

mlir::LogicalResult IndexedOperatorRegisters::sweepStep(const SweepPlan &s, Control ctl) {
  MARBLE_CHECK_OK(shifts(s.shifts));
  MARBLE_CHECK(base, count(s.anchor.base));
  circuit::Sweep sweep{.anchor = digits(s.anchor),
                       .base = *base,
                       .core = {},
                       .before = s.before,
                       .stride = static_cast<std::uint64_t>(s.anchor.stride)};
  for (const SweepPlan::Op &op : s.core) {
    MARBLE_CHECK(offset, count(op.offset));
    sweep.core.push_back(circuit::SweepOp{.offset = *offset, .gate = op.gate});
  }
  circuit::sweep(b_, system_, ctl, sweep);
  return mlir::success();
}

// Word m under the control: its steps in order (each after its shifts of the index registers), then its phase.
mlir::LogicalResult IndexedOperatorRegisters::word(std::size_t m, Control ctl) {
  for (const StepPlan &s : data_.words[m].steps) {
    const auto *one = std::get_if<SweepPlan>(&s);
    MARBLE_CHECK_OK(one != nullptr ? sweepStep(*one, ctl) : fusedStep(std::get<FusedPlan>(s), ctl));
  }
  if (const std::optional<math::XId> turn = phaseOf(x_, x_.arg(data_.words[m].coef))) {
    MARBLE_CHECK(angle, valueAt(lx_, *turn, "an anchored family's phase"));
    b_.gphase(*angle, {ctl});
  }
  return mlir::success();
}

mlir::LogicalResult IndexedOperatorRegisters::apply_words(llvm::ArrayRef<Qubit> choice, std::optional<Qubit> tree) {
  if (!tree) {
    return word(0, Control{.qubit = root_, .value = true});
  }
  mlir::LogicalResult result = mlir::success();
  circuit::iterate(
      b_, {circuit::Digit{.reg = std::vector<Qubit>(choice.begin(), choice.end()), .extent = data_.words.size()}},
      Control{.qubit = *tree, .value = true}, [&](std::uint64_t m, Control flag) {
        if (mlir::succeeded(result)) {
          result = word(m, flag);
        }
      });
  return result;
}

// the passes from `from` to `to` of the dense route: a swap of the window's qubit with the work register's, at the
// positions the anchor visits
mlir::LogicalResult IndexedOperatorRegisters::passes(std::size_t from, std::size_t to) {
  const DenseWindow &d = *data_.dense;
  const std::size_t c = d.anchors.size();
  for (std::size_t k = from; k < to; ++k) {
    const std::size_t m = k < c ? k : (2 * c) - 1 - k;
    MARBLE_CHECK_OK(shifts(d.shifts[k]));
    const std::vector<circuit::Digit> ds = digits(d.anchors[m]);
    MARBLE_CHECK(base, count(d.anchors[m].base));
    std::uint64_t positions = 1;
    for (const circuit::Digit &digit : ds) {
      positions *= digit.extent;
    }
    const auto stride = static_cast<std::uint64_t>(d.anchors[m].stride);
    if (*base + (stride * (positions - 1)) + 1 > system_.size()) { // the reader decided every position inside
      return lx_.reportInternalError(
          "lowering an anchored family",
          std::format("A window from qubit {} with stride {} over {} positions must stay on the {} system qubits",
                      *base, stride, positions, system_.size()));
    }
    circuit::iterate(b_, ds, Control{.qubit = root_, .value = true},
                     [&](std::uint64_t p, Control flag) { b_.swap(system_[*base + (p * stride)], work_[m], {flag}); });
  }
  return mlir::success();
}

mlir::LogicalResult IndexedOperatorRegisters::adopt(std::vector<std::vector<Qubit>> index, std::optional<Qubit> root,
                                                    std::vector<Qubit> work) {
  if (index.size() != data_.extents.size()) {
    return lx_.reportInternalError(
        "lowering an anchored family",
        std::format("{} index registers were opened for {} indices", index.size(), data_.extents.size()));
  }
  extents_.clear();
  extents_.reserve(data_.extents.size());
  for (std::size_t v = 0; v < data_.extents.size(); ++v) {
    MARBLE_CHECK(extent, count(data_.extents[v]));
    const auto width = static_cast<unsigned>(math::register_width(Integer(static_cast<std::int64_t>(*extent))));
    if (index[v].size() != width) {
      return lx_.reportInternalError(
          "lowering an anchored family",
          std::format("The register of an index of {} values has {} qubits, not {}", *extent, index[v].size(), width));
    }
    extents_.push_back(*extent);
  }
  index_ = std::move(index);
  if (root) {
    root_ = *root;
  }
  work_ = std::move(work);
  return mlir::success();
}

} // namespace marble::construct
