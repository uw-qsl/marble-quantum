// A matrix value is reached when any of its uses is reached. A scale's use of its matrix also requires a nonzero
// factor. A value can be defined outside a sum that uses it, so searching for a witness may also need an iteration
// of that sum. Give those extra binders distinct names so the witness search can choose values for them.
//
// The guards of an operation's matrix, as a site in a region sees them, are found once per (region, operation) and
// shared along the uses: a path is a node of the shared paths (ObligationsGuardTable.cpp), each use adding its guards
// inside the path outside it. A join of several uses reads only what they do not share.

#include "ObligationsAnalyzer.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <format>
#include <memory>

#include "marble/math/Canonical.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::obligations {

mlir::FailureOr<std::vector<math::ExprId>> Analyzer::scaleCondition(ScaleOp scale) {
  const math::ExprId factor = scale.getFactor().getId();
  MARBLE_CHECK(brackets, bracketsOf(factor));
  if (!brackets->empty()) {
    return brackets;
  }
  using Op = math::FormulaOp;
  const bool unknown = anyFormula(*formulas_, factor, [&](const math::Formula &f) {
    return (f.op == Op::constant && !options_.consts.contains(f.name)) || (f.op == Op::scalar_lookup && !options_.data);
  });
  math::ExprId nonzeroWhen = factor;
  if (unknown) {
    // An unknown factor can be nonzero. A branch equal to zero rules out that branch for every data value.
    const math::Formula &f = math::node(*formulas_, factor);
    if (f.op != Op::conditional) {
      return brackets;
    }
    const math::ExprId condition = f.args[0];
    const math::ExprId thenBranch = f.args[1];
    const math::ExprId elseBranch = f.args[2];
    const auto thenValue = data(thenBranch);
    const auto elseValue = data(elseBranch);
    // An unconstrained symbol for each index suffices for an identity such as q - q = 0.
    const bool thenIsZero = thenValue && math::canonical_zero(*ctx_, *formulas_, *thenValue).value_or(false);
    const bool elseIsZero = elseValue && math::canonical_zero(*ctx_, *formulas_, *elseValue).value_or(false);
    if (thenIsZero && elseIsZero) {
      nonzeroWhen = thenBranch;
    } else if (thenIsZero) {
      MARBLE_CHECK(otherwise, negated(condition));
      nonzeroWhen = *otherwise;
    } else if (elseIsZero) {
      nonzeroWhen = condition;
    } else {
      return brackets;
    }
  }
  MARBLE_CHECK(zero, refuse(made(math::Formula{.op = Op::integer})));
  MARBLE_CHECK(nonzero, refuse(made(math::Formula{.op = Op::ne, .args = {nonzeroWhen, *zero}})));
  unwritten_.insert(nonzero->value());
  return std::vector<math::ExprId>{*nonzero};
}

// A scope outside a scale's binder needs a fresh variable for that binder. Names from separate sums can coincide,
// as can a sum's variable and a row or column of the hoisted comprehension. The binder operation identifies it: its
// fresh variable is the same at every site, and each site whose guards read it takes it into its scope
// (placeScaleGuards).
mlir::FailureOr<math::ExprId> Analyzer::guardAt(mlir::Region *scope, ScaleOp scale, math::ExprId guard,
                                                llvm::SmallVectorImpl<mlir::Operation *> &renamed) {
  if (scale->getParentRegion()->isAncestor(scope) || !math::reads_free(*formulas_, guard)) {
    return guard;
  }
  const std::vector<std::string> reads = math::free_variables(*formulas_, guard);
  llvm::SmallVector<math::Substitution, 2> substitutions;
  for (mlir::Region *region = scale->getParentRegion(); !region->isAncestor(scope);
       region = region->getParentRegion()) {
    mlir::Operation *binder = region->getParentOp();
    auto sum = mlir::dyn_cast<SumOp>(binder);
    auto directSum = mlir::dyn_cast<DsumOp>(binder);
    if (!sum && !directSum) {
      continue;
    }
    const llvm::StringRef writtenName = sum ? sum.getVar() : directSum.getVar();
    if (!llvm::is_contained(reads, writtenName)) {
      continue;
    }
    auto found = binderAliases_.find(binder);
    if (found == binderAliases_.end()) {
      const std::size_t number = binderNumbers_.lookup(binder);
      std::string name = std::format("scale_binder_{}", number);
      for (std::size_t attempt = 1; written_.contains(name); ++attempt) {
        name = std::format("scale_binder_{}_{}", number, attempt);
      }
      const ShapeType shape = sum ? sum.getShape() : directSum.getShape();
      MARBLE_CHECK(sizes, extents(shape));
      MARBLE_CHECK(alias, refuse(made(math::Formula{.op = math::FormulaOp::variable, .name = name})));
      shown_.insert_or_assign(name, std::format("{}#{}", writtenName.str(), number));
      found = binderAliases_
                  .try_emplace(binder, BinderAlias{.variable = *alias,
                                                   .declared = {.name = std::move(name), .extents = *std::move(sizes)}})
                  .first;
    }
    renamed.push_back(binder);
    substitutions.push_back({.name = writtenName.str(), .image = found->second.variable});
  }
  if (substitutions.empty()) {
    return guard;
  }
  MARBLE_CHECK(placed, refuse(math::substitute(*formulas_, guard, substitutions, dialect_->getBudget())));
  if (unwritten_.contains(guard.value())) {
    unwritten_.insert(placed->value());
  }
  return placed;
}

const SharedPath *Analyzer::commonPath(const SharedPath *a, const SharedPath *b) {
  const auto depth = [](const SharedPath *path) { return path != nullptr ? path->depth : 0; };
  for (; depth(a) > depth(b); a = a->within) {
    ++pathSteps_;
  }
  for (; depth(b) > depth(a); b = b->within) {
    ++pathSteps_;
  }
  for (; a != b; a = a->within, b = b->within) {
    pathSteps_ += 2;
  }
  return a;
}

// Take the guards every use shares, and join the remaining guards as an or of ands. The uses' paths share a longest
// common path, whose guards every use holds; only the guards below it are read, so the work is linear in what the uses
// do not share, however deep the shared part nests.
mlir::FailureOr<const SharedPath *> Analyzer::joinedGuards(llvm::ArrayRef<const SharedPath *> uses) {
  const SharedPath *shared = uses.front();
  for (const SharedPath *use : uses.drop_front()) {
    shared = commonPath(shared, use);
  }
  // each use's guards below the shared path, outermost first, and how many uses hold each (once per use)
  std::vector<std::vector<math::ExprId>> below;
  below.reserve(uses.size());
  llvm::DenseMap<std::uint32_t, std::size_t> holders;
  for (const SharedPath *use : uses) {
    std::vector<math::ExprId> &own = below.emplace_back();
    for (const SharedPath *at = use; at != shared; at = at->within) {
      own.push_back(at->guard);
    }
    std::ranges::reverse(own);
    llvm::SmallDenseSet<std::uint32_t, 8> held;
    for (const math::ExprId guard : own) {
      if (held.insert(guard.value()).second) {
        ++holders[guard.value()];
      }
    }
    pathSteps_ += own.size();
  }
  const auto isCommon = [&](math::ExprId guard) {
    return (shared != nullptr && shared->guards.contains(guard.value())) ||
           holders.lookup(guard.value()) == uses.size();
  };
  const SharedPath *common = shared;
  for (const math::ExprId guard : below.front()) {
    if (isCommon(guard)) {
      common = extended(common, guard);
    }
  }
  using Op = math::FormulaOp;
  std::optional<math::ExprId> either;
  bool unwrittenJoin = false;
  for (const std::vector<math::ExprId> &own : below) {
    std::optional<math::ExprId> all;
    for (const math::ExprId guard : own) {
      if (isCommon(guard)) {
        continue;
      }
      unwrittenJoin = unwrittenJoin || unwritten_.contains(guard.value());
      if (all.has_value()) {
        MARBLE_CHECK(both, refuse(made(math::Formula{.op = Op::logical_and, .args = {*all, guard}})));
        all = *both;
      } else {
        all = guard;
      }
    }
    if (!all.has_value()) { // a use with nothing further: the common guards suffice
      return common;
    }
    if (either.has_value()) {
      MARBLE_CHECK(one, refuse(made(math::Formula{.op = Op::logical_or, .args = {*either, *all}})));
      either = *one;
    } else {
      either = all;
    }
  }
  if (unwrittenJoin) {
    unwritten_.insert(either->value()); // NOLINT(bugprone-unchecked-optional-access): a use reached here has one
  }
  return extended(common, *either); // NOLINT(bugprone-unchecked-optional-access): every use gave one
}

const Analyzer::RenamedBinder *Analyzer::withBinders(const RenamedBinder *outer,
                                                     llvm::ArrayRef<mlir::Operation *> binders) {
  for (mlir::Operation *binder : binders) {
    bool held = false;
    for (const RenamedBinder *at = outer; at != nullptr && !held; at = at->outer) {
      held = at->binder == binder;
      ++pathSteps_;
    }
    if (!held) {
      outer = std::construct_at(scaleGuardPaths_.Allocate<RenamedBinder>(),
                                RenamedBinder{.binder = binder, .outer = outer});
    }
  }
  return outer;
}

llvm::SmallVector<mlir::Operation *, 2> Analyzer::bindersOf(const RenamedBinder *renamed) {
  llvm::SmallVector<mlir::Operation *, 2> out;
  for (; renamed != nullptr; renamed = renamed->outer) {
    out.push_back(renamed->binder);
    ++pathSteps_;
  }
  std::ranges::reverse(out);
  return out;
}

Analyzer::ScaleGuards Analyzer::appendScaleGuards(ScaleGuards outer, llvm::ArrayRef<math::ExprId> added,
                                                  llvm::ArrayRef<mlir::Operation *> renamed) {
  if (added.empty()) {
    return outer;
  }
  return ScaleGuards{.guards = extended(outer.guards, added), .renamed = withBinders(outer.renamed, renamed)};
}

// The same operation may be read by several sites in one region. A single use shares its entire outer path.
Traversal<mlir::FailureOr<Analyzer::ScaleGuards>> Analyzer::scaleGuards(mlir::Operation *op, mlir::Region *scope) {
  const auto key = std::make_pair(scope, op);
  if (const auto found = scaleGuards_.find(key); found != scaleGuards_.end()) {
    co_return found->second;
  }
  llvm::SmallVector<ScaleGuards> uses;
  for (mlir::Operation *user : op->getUsers()) {
    ScaleGuards own;
    if (mlir::isa<YieldOp>(user)) {
      MARBLE_CO_CHECK(outer, co_await marble::visit(&Analyzer::scaleGuards, this, user->getParentOp(), scope));
      own = *outer;
      ++pathSteps_;
    } else if (user->getNumResults() != 0) {
      MARBLE_CO_CHECK(outer, co_await marble::visit(&Analyzer::scaleGuards, this, user, scope));
      own = *outer;
      ++pathSteps_;
      if (auto scale = mlir::dyn_cast<ScaleOp>(user)) {
        auto condition = scaleConditions_.find(user);
        if (condition == scaleConditions_.end()) {
          MARBLE_CO_CHECK(guards, scaleCondition(scale));
          condition = scaleConditions_.try_emplace(user, std::move(*guards)).first;
        }
        llvm::SmallVector<math::ExprId> placed;
        llvm::SmallVector<mlir::Operation *, 2> renamed;
        for (const math::ExprId guard : condition->second) {
          MARBLE_CO_CHECK(atScope, guardAt(scope, scale, guard, renamed));
          placed.push_back(*atScope);
          ++pathSteps_;
        }
        own = appendScaleGuards(own, placed, renamed);
      }
    }
    uses.push_back(own);
  }
  ScaleGuards result = uses.empty() ? ScaleGuards{} : uses.front();
  if (llvm::any_of(
          uses, [&](const ScaleGuards &use) { return use.guards != result.guards || use.renamed != result.renamed; })) {
    // the binders every use renames, the first use's first, each once
    llvm::SmallVector<mlir::Operation *, 2> renamed;
    llvm::SmallPtrSet<mlir::Operation *, 4> seen;
    llvm::SmallVector<const SharedPath *> paths;
    for (const ScaleGuards &use : uses) {
      for (mlir::Operation *binder : bindersOf(use.renamed)) {
        if (seen.insert(binder).second) {
          renamed.push_back(binder);
        }
      }
      paths.push_back(use.guards);
    }
    MARBLE_CO_CHECK(joined, joinedGuards(paths));
    // a joined path with no guard renames nothing
    result =
        *joined == nullptr ? ScaleGuards{} : ScaleGuards{.guards = *joined, .renamed = withBinders(nullptr, renamed)};
  }
  scaleGuards_.try_emplace(key, result);
  co_return result;
}

mlir::LogicalResult Analyzer::placeScaleGuards(Site &site) {
  mlir::Operation *op = site.op;
  MARBLE_CHECK(guards, Traversal<mlir::FailureOr<ScaleGuards>>::run(
                           marble::visit(&Analyzer::scaleGuards, this, op, op->getParentRegion())));
  for (const mlir::Operation *binder : bindersOf(guards->renamed)) {
    site.scope.add(binderAliases_.at(binder).declared);
  }
  site.path = guards->guards;
  site.scalePath = site.path;
  site.scalePathScope = scopeKey(site.scope);
  return mlir::success();
}

} // namespace marble::obligations
