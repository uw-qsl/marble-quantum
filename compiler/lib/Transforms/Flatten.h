#pragma once

#include <cstdint>
#include <utility>

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/Transforms/Faults.h"

namespace marble::detail {

// Visit SSA users before definitions, with a configurable visit order for binders and their bodies. MLIR's
// region walk recurses, so keep suspended operations on a work list. A pre-order visitor that erases an
// operation must skip its body.
inline void visitNestedOperationsInReverse(mlir::Operation *parent, mlir::WalkOrder order,
                                           llvm::function_ref<mlir::WalkResult(mlir::Operation *)> visit) {
  struct Pending {
    mlir::Operation *operation;
    bool bodyVisited;
  };
  llvm::SmallVector<Pending> pending;
  const auto enterBodies = [&](mlir::Operation *owner) {
    for (mlir::Region &region : owner->getRegions()) {
      for (mlir::Block &block : region) {
        if (!block.empty()) {
          pending.emplace_back(&block.back(), false);
        }
      }
    }
  };
  enterBodies(parent);
  while (!pending.empty()) {
    const auto [operation, bodyVisited] = pending.pop_back_val();
    if (!bodyVisited) {
      if (mlir::Operation *previous = operation->getPrevNode()) {
        pending.emplace_back(previous, false);
      }
      if (order == mlir::WalkOrder::PostOrder && operation->getNumRegions() != 0) {
        pending.emplace_back(operation, true);
        enterBodies(operation);
        continue;
      }
    }
    const mlir::WalkResult result = visit(operation);
    if (result.wasInterrupted()) {
      return;
    }
    if (order == mlir::WalkOrder::PreOrder && !result.wasSkipped()) {
      enterBodies(operation);
    }
  }
}

struct FlattenWork {
  std::uint64_t operationsVisited = 0;
  std::uint64_t operandsPlaced = 0;
};

inline mlir::LogicalResult reportSharedFlattenedOperand(mlir::Operation *operation) {
  return reportInternalError(operation, "flattening matrix operands",
                             math::internal_error("A flattened operand must have exactly one use").error());
}

// Remove dead terms before asking which values have only one use. Then collect each root's operands in order, with
// one visit per same-operation definition. Each merge preserves all other use counts, so no iteration is needed.
// Marble operations have no fold hooks, and the bodies have one block with no arguments or control-flow edges.
inline mlir::LogicalResult flattenMatrixOperands(ProgramOp program, FlattenWork *measuredWork = nullptr) {
  FlattenWork work;
  llvm::SmallVector<mlir::Operation *> variadicOperations;
  visitNestedOperationsInReverse(program.getOperation(), mlir::WalkOrder::PreOrder, [&](mlir::Operation *operation) {
    ++work.operationsVisited;
    if (mlir::isOpTriviallyDead(operation)) {
      operation->erase();
      return mlir::WalkResult::skip();
    }
    if (mlir::isa<AddOp, MatmulOp, KronOp>(operation)) {
      variadicOperations.push_back(operation);
    }
    return mlir::WalkResult::advance();
  });

  struct Replacement {
    mlir::Operation *root;
    llvm::SmallVector<mlir::Value> operands;
  };
  llvm::SmallVector<Replacement> replacements;
  llvm::SmallSetVector<mlir::Operation *, 8> consumed;
  mlir::Operation *sharedOperand = nullptr;
  for (mlir::Operation *root : variadicOperations) {
    if (consumed.contains(root)) {
      continue;
    }
    const auto consumedBefore = consumed.size();
    llvm::SmallVector<mlir::Value> operands;
    llvm::SmallVector<mlir::OperandRange> pending = {root->getOperands()};
    while (!pending.empty()) {
      if (pending.back().empty()) {
        pending.pop_back();
        continue;
      }
      const mlir::Value operand = pending.back().front();
      pending.back() = pending.back().drop_front();
      mlir::Operation *definition = operand.getDefiningOp();
      if (definition != nullptr && definition->getName() == root->getName()) {
        const bool onlyUse = operand.hasOneUse();
        if (onlyUse || compilerFault(CompilerFault::flatten_shared)) {
          if (!consumed.insert(definition)) {
            return reportSharedFlattenedOperand(definition);
          }
          if (!onlyUse) {
            sharedOperand = definition;
          }
          pending.push_back(definition->getOperands());
          continue;
        }
      }
      operands.push_back(operand);
      ++work.operandsPlaced;
    }
    if (consumed.size() != consumedBefore) {
      replacements.emplace_back(root, std::move(operands));
    }
  }
  // With the fault active, a shared value may be reached only once through a matching operation and still have
  // another user of a different kind. Its definition must not be erased while that use is live.
  if (sharedOperand != nullptr) {
    return reportSharedFlattenedOperand(sharedOperand);
  }

  // Plans are in users-first order, so replacing a definition updates only already-built roots or unmodified users.
  mlir::IRRewriter rewriter(program.getContext());
  for (const auto &[root, operands] : replacements) {
    rewriter.setInsertionPoint(root);
    rewriter.replaceOp(
        root, rewriter.create(root->getLoc(), root->getName().getIdentifier(), operands, root->getResultTypes()));
  }
  for (mlir::Operation *operation : consumed) {
    rewriter.eraseOp(operation);
  }
  if (measuredWork != nullptr) {
    *measuredWork = work;
  }
  return mlir::success();
}

} // namespace marble::detail
