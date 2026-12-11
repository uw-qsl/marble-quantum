// The unfolder's first phase (Unfolder.h): what each block of the unfolded program holds and how many operations it
// builds, collected before anything is built, so that a program past the budget is refused, with its cause, up front.

#include "Unfolder.h"
#include "marble/Support/Check.h"

#include <algorithm>

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "marble/Transforms/Faults.h"
#include "marble/math/Sorting.h"

namespace marble::detail {
namespace {

YieldOp yieldOf(mlir::Operation *binder) { return mlir::cast<YieldOp>(binder->getRegion(0).front().getTerminator()); }

} // namespace

Kind kindOf(mlir::Operation *op) {
  if (mlir::isa_and_nonnull<TransposeOp>(op)) {
    return kSwap;
  }
  return mlir::isa_and_nonnull<AdjointOp>(op) ? kSwap | kConj : 0;
}

Pair throughSwaps(Pair pair) {
  auto [value, kind] = pair;
  for (Kind inner = kindOf(value.getDefiningOp()); inner != 0; inner = kindOf(value.getDefiningOp())) {
    value = value.getDefiningOp()->getOperand(0);
    kind ^= inner;
  }
  return {value, kind};
}

Traversal<Unfolder::Body> Unfolder::collect(mlir::Block &block, llvm::ArrayRef<Pair> roots) {
  Body out;
  llvm::DenseSet<Pair> seen;
  llvm::SmallVector<Pair> work(roots);
  while (!work.empty()) {
    const Pair pair = throughSwaps(work.pop_back_val());
    mlir::Operation *op = pair.first.getDefiningOp();
    if (!seen.insert(pair).second) {
      continue;
    }
    if (op->getBlock() != &block) { // defined around the block: built there
      out.captures.push_back(pair);
      continue;
    }
    out.pairs.push_back(pair);
    out.operations = out.operations + 1;
    if (!mlir::isa<SumOp, DsumOp>(op)) { // scale, add, matmul and kron read their operands with their kind
      for (const mlir::Value operand : op->getOperands()) {
        work.emplace_back(operand, pair.second);
      }
      continue;
    }
    const Body &body = *(co_await visit(&Unfolder::collectBody, this, pair));
    out.inner.push_back(&body);
    out.operations = out.operations + body.operations;
    llvm::SmallPtrSet<const Body *, 8> walked; // what the body and those inside it read from this block
    llvm::SmallVector<const Body *> bodies = {&body};
    while (!bodies.empty()) {
      const Body *b = bodies.pop_back_val();
      if (!walked.insert(b).second) {
        continue;
      }
      for (const Pair &capture : b->captures) {
        if (capture.first.getDefiningOp()->getBlock() == &block) {
          work.push_back(capture);
        }
      }
      llvm::append_range(bodies, b->inner);
    }
  }
  marble::sort(out.pairs, [](const Pair &a, const Pair &b) {
    mlir::Operation *x = a.first.getDefiningOp();
    mlir::Operation *y = b.first.getDefiningOp();
    return x == y ? a.second < b.second : x->isBeforeInBlock(y);
  });
  co_return out;
}

Traversal<const Unfolder::Body *> Unfolder::collectBody(Pair binder) {
  if (const Body *found = made_.lookup(binder)) {
    co_return found;
  }
  mlir::Operation *op = binder.first.getDefiningOp();
  const Pair root{yieldOf(op).getValue(), binder.second};
  Body collected = co_await visit(&Unfolder::collect, this, op->getRegion(0).front(), llvm::ArrayRef(root));
  const Body &body = bodies_.emplace_back(std::move(collected));
  made_.try_emplace(binder, &body);
  co_return &body;
}

mlir::LogicalResult Unfolder::unfold(ProgramOp program) {
  mlir::Block &block = program.getBody().front();
  auto result = mlir::cast<ReturnOp>(block.getTerminator());
  const auto swap = [](mlir::Operation *op) {
    return kindOf(op) != 0 ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
  };
  // With no swap the program is already unfolded and nothing is built, unless the injected fault unfold-dsum has a ⊕
  // to rewrite, so that the fault also reaches programs without a swap.
  const auto dsum = [](DsumOp) { return mlir::WalkResult::interrupt(); };
  if (!program.walk(swap).wasInterrupted() &&
      !(compilerFault(CompilerFault::unfold_dsum) && program.walk(dsum).wasInterrupted())) {
    return mlir::success();
  }
  const Pair root{result.getValue(), 0};
  const Body body = Traversal<Body>::run(visit(&Unfolder::collect, this, block, llvm::ArrayRef(root)));
  if (body.operations.exceeds(dialect_.getBudget().unfolded_program_size)) {
    return refuse(program, body.operations);
  }
  llvm::SmallVector<mlir::Operation *> terms; // the program's, erased once the unfolded program reads none
  for (mlir::Operation &op : block.without_terminator()) {
    if (op.getNumResults() == 1) { // not a const or a table
      terms.push_back(&op);
    }
  }
  mlir::OpBuilder builder(result);
  MARBLE_CHECK(unfolded,
               Traversal<mlir::FailureOr<mlir::Value>>::run([&] { return build(builder, block, body, root); }));
  result->setOperand(0, *unfolded);
  for (mlir::Operation *op : llvm::reverse(terms)) { // each after its users
    op->erase();
  }
  return mlir::success();
}

mlir::LogicalResult Unfolder::refuse(ProgramOp program, math::SaturatingCount operations) const {
  llvm::DenseMap<mlir::Operation *, unsigned> forms; // the kinds each binder is read with, over the bodies collected
  for (const auto &[pair, body] : made_) {
    ++forms[pair.first.getDefiningOp()];
  }
  llvm::DenseMap<mlir::Operation *, std::uint64_t> around; // the binders around each binder
  mlir::Operation *copied = nullptr; // the deepest binder read in several forms, the first in the program's order
  program.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *binder) {
    if (!mlir::isa<SumOp, DsumOp>(binder)) {
      return;
    }
    mlir::Operation *outer = binder->getParentOp();
    const std::uint64_t depth = mlir::isa<SumOp, DsumOp>(outer) ? around.lookup(outer) + 1 : 0;
    around[binder] = depth;
    if (forms.lookup(binder) >= 2 && (copied == nullptr || depth > around.lookup(copied))) {
      copied = binder;
    }
  });
  const std::uint64_t budget = dialect_.getBudget().unfolded_program_size;
  const auto past = [&](mlir::InFlightDiagnostic diagnostic) {
    diagnostic << "the unfolded program has " << operations.decimal().value_or("2^128 or more")
               << " operations, more than the budget of expanded trees, " << budget
               << math::refusal_text("compiler.expanded", math::knobName(math::Knob::unfolded_program_size), operations,
                                     budget);
    return mlir::failure();
  };
  if (copied == nullptr) {
    return past(program->emitOpError());
  }
  return past(copied->emitOpError() << "is read in " << forms.lookup(copied)
                                    << " of its forms (itself, transposed, conjugated, adjoint) under "
                                    << around.lookup(copied) << " binders, each of which holds a copy of each: ");
}

} // namespace marble::detail
