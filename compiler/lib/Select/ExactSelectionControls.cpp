#include "ExactSelection.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::select::exact_selection {
namespace {

ControlReadings ownReadings(const Realization &realization) {
  if (realization.leaf) {
    return inventoryControlReadings(realization.leaf->inventory);
  }
  // Pricing reads these inventories with branch tolerance disabled. A block
  // also reads its entire inventory without tolerance when it prices its peak.
  return {.extra = realization.op == Op::add || realization.op == Op::blocks ||
                   inventoryControlReadings(realization.own).extra};
}

bool forwardsBranches(Op op, MatrixType type, std::size_t side) {
  return partBranches(op, type, side, 0) != partBranches(op, type, side, 1);
}

ControlReadings offerReadings(const Realization &offer, llvm::DenseMap<const Realization *, ControlReadings> &known) {
  struct Frame {
    const Realization *realization;
    std::size_t nextPart = 0;
  };
  llvm::SmallVector<Frame> pending{{.realization = &offer}};
  while (!pending.empty()) {
    auto &[realization, nextPart] = pending.back();
    if (known.contains(realization)) {
      pending.pop_back();
      continue;
    }
    if (nextPart < realization->parts.size()) {
      const auto *child = realization->parts[nextPart++].get();
      if (!known.contains(child)) {
        pending.push_back({.realization = child});
      }
      continue;
    }
    auto reads = ownReadings(*realization);
    for (const auto [side, part] : llvm::enumerate(realization->parts)) {
      const auto child = known.lookup(part.get());
      reads.extra |= child.extra;
      reads.branches |= child.branches && forwardsBranches(realization->op, realization->type, side);
    }
    known.try_emplace(realization, reads);
    pending.pop_back();
  }
  return known.lookup(&offer);
}

} // namespace

std::expected<SelectionReadings, math::Error> readSelection(const Plan &plan, Combine &combine,
                                                            const saturate::Seeded &seeded) {
  SelectionReadings result{.joins = {}, .controls = {}};
  llvm::SmallVector<RealizationRef, 0> shapes;
  for (const Stage &stage : plan.stages) {
    auto shape = std::make_shared<Realization>(ExactCount{});
    shape->type = stage.type;
    shapes.push_back(std::move(shape));
  }
  llvm::DenseMap<const Realization *, ControlReadings> offerReads;
  struct Reader {
    StageId stage;
    bool passesBranches;
  };
  llvm::SmallVector<llvm::SmallVector<Reader, 2>, 0> readers(plan.stages.size());
  llvm::SmallVector<StageId> pending;
  for (const auto [id, stage] : llvm::enumerate(plan.stages)) {
    ControlReadings own;
    if (stage.op == Op::leaf) {
      result.joins.push_back(shapes[id]);
    } else {
      llvm::SmallVector<RealizationRef, 2> parts;
      for (const StageId child : stage.operands) {
        parts.push_back(shapes[child]);
      }
      auto joined = assemble(combine, seeded, stage, parts);
      if (mlir::failed(joined)) {
        if (const auto &stop = combine.exact.context().meter_refusal()) {
          return std::unexpected(*stop);
        }
        return math::internal_error("An exact selection join could not be prepared");
      }
      own = ownReadings(**joined);
      result.joins.push_back(*std::move(joined));
    }
    for (const auto offers : {llvm::ArrayRef(stage.offers), llvm::ArrayRef(stage.written)}) {
      for (const auto &offer : offers) {
        const auto reads = offerReadings(*offer, offerReads);
        own.extra |= reads.extra;
        own.branches |= reads.branches;
      }
    }
    for (const auto [side, child] : llvm::enumerate(stage.operands)) {
      // A zero-operand sum may read its surviving operand without adding a branch.
      const bool passesBranches = stage.op == Op::add || forwardsBranches(stage.op, stage.type, side);
      readers[child].push_back({.stage = id, .passesBranches = passesBranches});
    }
    result.controls.push_back(own);
    if (own.extra || own.branches) {
      pending.push_back(id);
    }
  }
  // Each stage can gain each dependency once, including around cycles.
  while (!pending.empty()) {
    const auto child = pending.pop_back_val();
    const auto reads = result.controls[child];
    for (const auto &reader : readers[child]) {
      auto &parent = result.controls[reader.stage];
      const bool extra = parent.extra || reads.extra;
      const bool branches = parent.branches || (reader.passesBranches && reads.branches);
      if (parent.extra != extra || parent.branches != branches) {
        parent = {.extra = extra, .branches = branches};
        pending.push_back(reader.stage);
      }
    }
  }
  return result;
}

std::optional<Plan> withoutProvedZeroSummands(const Plan &plan, TargetPricing &prices) {
  if (!plan.componentStepLimits.empty() ||
      llvm::none_of(plan.stages, [](const Stage &stage) { return stage.op == Op::add; })) {
    return std::nullopt;
  }

  struct AvailablePrices {
    bool zero = false;
    bool nonzero = false;
    [[nodiscard]] bool any() const { return zero || nonzero; }
    [[nodiscard]] bool onlyZero() const { return zero && !nonzero; }
    [[nodiscard]] bool onlyNonzero() const { return nonzero && !zero; }
  };
  llvm::SmallVector<AvailablePrices, 0> available;
  llvm::SmallVector<StageId, 0> surviving;
  bool changed = false;
  for (const auto [id, stage] : llvm::enumerate(plan.stages)) {
    AvailablePrices here;
    StageId input = id;
    if (stage.op == Op::leaf) {
      for (const auto sources : {llvm::ArrayRef(stage.offers), llvm::ArrayRef(stage.written)}) {
        for (const auto &source : sources) {
          if (const auto zero = prices.offerZero(*source)) {
            here.zero |= *zero != math::Truth::no;
            here.nonzero |= *zero != math::Truth::yes;
          }
        }
      }
      for (const auto child : stage.operands) {
        here.zero |= available[child].zero;
        here.nonzero |= available[child].nonzero;
      }
    } else {
      const auto left = available[stage.operands.front()];
      const auto right = available[stage.operands.back()];
      if (stage.op == Op::add) {
        here = {.zero = left.zero && right.zero,
                .nonzero = (left.nonzero && right.any()) || (right.nonzero && left.zero)};
        // If one side supplies only zero alpha and the other always has
        // nonzero alpha, the sum's bypass returns the other side at the incoming controls.
        if (left.onlyZero() && right.onlyNonzero()) {
          input = surviving[stage.operands.back()];
        } else if (right.onlyZero() && left.onlyNonzero()) {
          input = surviving[stage.operands.front()];
        }
      } else if (stage.operands.size() == 1) {
        here = left;
        if (stage.op == Op::scale || stage.op == Op::sum) {
          const auto factor = prices.factorAt(stage);
          const auto zero =
              factor && !prices.exact().reads_found(*factor) ? prices.exact().is_zero(*factor) : math::Truth::unknown;
          here.zero |= left.nonzero && zero != math::Truth::no;
          here.nonzero &= zero != math::Truth::yes;
        }
      } else {
        here = {.zero = (left.zero && right.any()) || (right.zero && left.nonzero),
                .nonzero = left.nonzero && right.nonzero};
      }
    }
    available.push_back(here);
    surviving.push_back(input);
    changed |= input != id;
  }
  if (!changed) {
    return std::nullopt;
  }
  Plan result = plan;
  result.root = surviving[plan.root];
  for (Stage &stage : result.stages) {
    bool redirected = false;
    for (auto &operand : stage.operands) {
      redirected |= operand != surviving[operand];
      operand = surviving[operand];
    }
    if (redirected && stage.op == Op::leaf) {
      llvm::SmallDenseSet<StageId> seen;
      llvm::erase_if(stage.operands, [&](StageId operand) { return !seen.insert(operand).second; });
    }
  }
  return result;
}

} // namespace marble::select::exact_selection
