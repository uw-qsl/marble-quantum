#include "ExactSelection.h"

#include <numeric>

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

namespace marble::select::exact_selection {
namespace {

StageId append(Plan &plan, Stage stage) {
  const StageId id = plan.stages.size();
  plan.stages.push_back(std::move(stage));
  return id;
}

// Terms carry source locations and class ownership. Only the operation's inputs and data name a join.
using JoinKey = std::tuple<std::uint8_t, MatrixType, StageId, StageId, std::uint32_t, llvm::StringRef, ShapeType,
                           std::optional<std::size_t>>;
using JoinStages = llvm::DenseMap<JoinKey, StageId>;

StageId internJoin(Plan &plan, JoinStages &joins, const normalize::Terms &terms, Stage stage) {
  const bool scale = stage.op == Op::scale;
  const bool family = stage.op == Op::sum || stage.op == Op::dsum;
  const auto *term = scale || family ? &terms.at(stage.term) : nullptr;
  const JoinKey key{static_cast<std::uint8_t>(stage.op),
                    stage.type,
                    stage.operands.front(),
                    stage.operands.back(),
                    scale ? term->formula.value() : 0,
                    family ? llvm::StringRef(term->var) : llvm::StringRef{},
                    family ? term->shape : ShapeType{},
                    stage.component};
  const auto [found, inserted] = joins.try_emplace(key, plan.stages.size());
  if (!inserted) {
    return found->second;
  }
  return append(plan, std::move(stage));
}

StageId combineBinary(Plan &plan, JoinStages &joins, const normalize::Terms &terms, saturate::ClassId cls, Op op,
                      llvm::ArrayRef<StageId> operands, std::optional<std::size_t> component) {
  struct Range {
    std::size_t begin;
    std::size_t end;
    bool ready = false;
  };
  llvm::SmallVector<Range> pending{{.begin = 0, .end = operands.size()}};
  llvm::SmallVector<StageId> completed;
  while (!pending.empty()) {
    const auto [begin, end, ready] = pending.pop_back_val();
    if (end - begin == 1) {
      completed.push_back(operands[begin]);
    } else if (!ready) {
      // Use the same balanced sums and left prefixes as ordinary selection.
      const std::size_t middle = op == Op::add ? std::midpoint(begin, end) : end - 1;
      pending.push_back({.begin = begin, .end = end, .ready = true});
      pending.push_back({.begin = middle, .end = end});
      pending.push_back({.begin = begin, .end = middle});
    } else {
      const auto right = completed.pop_back_val();
      const auto left = completed.pop_back_val();
      const auto type = joinType(plan.stages[left].type, plan.stages[right].type, op);
      completed.push_back(internJoin(
          plan, joins, terms, {.cls = cls, .type = type, .op = op, .operands = {left, right}, .component = component}));
    }
  }
  return completed.front();
}

} // namespace

bool takesComponentStep(const Stage &parent, const Stage &operand) {
  return operand.op == Op::leaf && parent.component && parent.component == operand.component;
}

MatrixType joinType(MatrixType left, MatrixType right, Op op) {
  if (op == Op::kron) {
    return MatrixType::get(left.getContext(), concat(left.getRows(), right.getRows()),
                           concat(left.getCols(), right.getCols()));
  }
  if (op == Op::matmul) {
    return MatrixType::get(left.getContext(), left.getRows(), right.getCols());
  }
  return left;
}

std::optional<Op> ordinary(const saturate::Seeded &seeded, const saturate::ENode &node) {
  switch (node.kind) {
  case normalize::Kind::comp:
    return std::nullopt;
  case normalize::Kind::scale: {
    const auto factor = seeded.terms->at(node.term).formula;
    const auto &formulas = seeded.queries->formulas();
    if (math::reads_free(formulas, factor) || math::free_bound(formulas, factor) != 0) {
      return std::nullopt; // A scale over a family index was recorded as a construction offer.
    }
    return Op::scale;
  }
  case normalize::Kind::sum:
    return Op::sum;
  case normalize::Kind::dsum:
    return Op::dsum;
  case normalize::Kind::matmul:
    return Op::matmul;
  case normalize::Kind::kron:
    return Op::kron;
  case normalize::Kind::add:
    return Op::add;
  }
  return std::nullopt;
}

bool hasSelectionCycle(const Selector &selector, const saturate::Seeded &seeded,
                       llvm::ArrayRef<saturate::ClassId> component) {
  if (component.size() > 1) {
    return true;
  }
  const auto cls = component.front();
  const auto &graph = selector.graph();
  return llvm::any_of(graph.nodes(cls), [&](const auto id) {
    const auto &node = graph.node(id);
    return ordinary(seeded, node) &&
           llvm::any_of(node.children, [&](const auto child) { return selector.canonical(child) == cls.value; });
  });
}

mlir::FailureOr<Plan> buildPlan(const Selector &selector, const saturate::Seeded &seeded) {
  const auto &graph = selector.graph();
  Plan plan{.stages = {}, .root = 0};
  llvm::DenseMap<std::uint32_t, StageId> classes;
  JoinStages joins;
  const auto appendNode = [&](Stage &whole, const saturate::ENode &node, Op op) {
    llvm::SmallVector<StageId, 2> operands;
    for (const auto child : node.children) {
      operands.push_back(classes.find(selector.canonical(child))->second);
    }
    const auto &term = seeded.terms->at(node.term);
    const auto result = op == Op::scale || op == Op::sum || op == Op::dsum
                            ? internJoin(plan, joins, *seeded.terms,
                                         {.cls = whole.cls,
                                          .type = term.type,
                                          .op = op,
                                          .term = node.term,
                                          .operands = std::move(operands),
                                          .component = whole.component})
                            : combineBinary(plan, joins, *seeded.terms, whole.cls, op, operands, whole.component);
    whole.operands.push_back(result);
  };
  const auto root = selector.canonical(selector.root());
  llvm::SmallVector<std::uint32_t> pending{root};
  llvm::DenseSet<std::uint32_t> reachable{root};
  while (!pending.empty()) {
    const saturate::ClassId cls{pending.pop_back_val()};
    for (const auto id : graph.nodes(cls)) {
      const auto &node = graph.node(id);
      if (ordinary(seeded, node)) {
        for (const auto child : node.children) {
          const auto canonical = selector.canonical(child);
          if (reachable.insert(canonical).second) {
            pending.push_back(canonical);
          }
        }
      }
    }
  }

  for (const auto &component : graph.components()) {
    if (llvm::none_of(component, [&](auto cls) { return reachable.contains(cls.value); })) {
      continue;
    }
    const auto cyclic = hasSelectionCycle(selector, seeded, component);
    const auto componentId = cyclic ? std::optional(plan.componentStepLimits.size()) : std::nullopt;
    if (cyclic) {
      plan.componentStepLimits.push_back(cycleStepLimit(component.size()));
    }
    if (cyclic) {
      for (const auto cls : component) {
        if (reachable.contains(cls.value)) {
          const auto nodes = graph.nodes(cls);
          const auto type = seeded.terms->at(graph.node(nodes.front()).term).type;
          classes.try_emplace(cls.value, append(plan, {.cls = cls, .type = type, .component = componentId}));
        }
      }
    }
    for (const auto cls : component) {
      if (!reachable.contains(cls.value)) {
        continue;
      }
      const auto nodes = graph.nodes(cls);
      const auto type = seeded.terms->at(graph.node(nodes.front()).term).type;
      Stage whole{.cls = cls, .type = type, .component = componentId};
      llvm::DenseSet<const Realization *> offered;
      for (const auto &realization : selector.offers(cls)) {
        if (offered.insert(realization.get()).second) {
          whole.offers.push_back(realization);
        }
      }
      for (const auto id : nodes) {
        const auto &node = graph.node(id);
        const auto op = ordinary(seeded, node);
        if (!op || node.children.empty()) {
          continue;
        }
        appendNode(whole, node, *op);
      }
      if (cyclic) {
        plan.stages[classes.find(cls.value)->second] = std::move(whole);
      } else {
        classes.try_emplace(cls.value, append(plan, std::move(whole)));
      }
    }
  }
  const auto stage = classes.find(root);
  if (stage == classes.end()) {
    return reportInternalError(seeded.terms->here(), "planning exact selection",
                               math::internal_error("The result has no selection class").error());
  }
  plan.root = stage->second;
  if (!plan.componentStepLimits.empty()) {
    for (const auto &[termClass, realization] : selector.writtenDerivations()) {
      const auto found = classes.find(termClass.second);
      if (found != classes.end() && (found->second == plan.root || plan.stages[found->second].component)) {
        plan.stages[found->second].written.push_back(realization);
      }
    }
  }
  return plan;
}

mlir::FailureOr<RealizationRef> assemble(Combine &combine, const saturate::Seeded &seeded, const Stage &stage,
                                         llvm::ArrayRef<RealizationRef> operands) {
  switch (stage.op) {
  case Op::matmul:
    return matmul(combine, stage.cls, stage.type, operands[0], operands[1]);
  case Op::kron:
    return kron(combine, stage.cls, stage.type, {operands[0], operands[1]});
  case Op::add:
    return lcuWithBothOperands(combine, stage.cls, stage.type, operands[0], operands[1]);
  case Op::scale:
    return scale(combine, stage.cls, stage.type, seeded.terms->at(stage.term).formula, operands.front());
  case Op::sum:
  case Op::dsum: {
    const auto &term = seeded.terms->at(stage.term);
    return family(combine, stage.cls, stage.type, stage.op == Op::sum, term.var, term.shape, operands.front());
  }
  case Op::blocks:
  case Op::coupled:
  case Op::leaf:
    break;
  }
  return reportInternalError(seeded.terms->here(), "assembling exact selection",
                             math::internal_error("Expected an ordinary operation").error());
}

Controls controlsOf(const Stage &stage, std::size_t operand, Controls context) {
  return {.extra = partControls(stage.op, context.extra),
          .branches = partBranches(stage.op, stage.type, operand, context.branches)};
}

} // namespace marble::select::exact_selection
