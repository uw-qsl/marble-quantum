#include "marble/Transforms/TestPasses.h"

#include <cstdint>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"

#include "Flatten.h"

namespace marble {
namespace {

// Emits one remark on the module with the number of marble.smoke operations.
struct TestCountSmokePass : mlir::PassWrapper<TestCountSmokePass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestCountSmokePass)

  [[nodiscard]] llvm::StringRef getArgument() const final { return "marble-test-count-smoke"; }
  [[nodiscard]] llvm::StringRef getDescription() const final {
    return "Remark with the number of marble.smoke operations";
  }

  void runOnOperation() final {
    std::uint64_t count = 0;
    getOperation().walk([&](SmokeOp) { ++count; });
    getOperation().emitRemark() << "marble.smoke operations: " << count;
  }
};

// Tests attribute uniquing: one remark on whether the module's attributes marble.a and marble.b are the same
// attribute, as two equal marble_math values must be (uniqued by their id).
struct TestSameAttrPass : mlir::PassWrapper<TestSameAttrPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestSameAttrPass)

  [[nodiscard]] llvm::StringRef getArgument() const final { return "marble-test-same-attr"; }
  [[nodiscard]] llvm::StringRef getDescription() const final {
    return "Remark whether the module's attributes marble.a and marble.b are the same attribute";
  }

  void runOnOperation() final {
    mlir::Operation *module = getOperation().getOperation();
    const mlir::Attribute a = module->getAttr("marble.a");
    const mlir::Attribute b = module->getAttr("marble.b");
    if (!a || !b) {
      getOperation().emitError("--marble-test-same-attr needs the module attributes marble.a and marble.b");
      return signalPassFailure();
    }
    getOperation().emitRemark() << (a == b ? "same" : "different");
  }
};

// Expands each program's sharing into a tree: an operation with more than one use is cloned, regions and all, for
// each use past its first, until every value has one use. A tree past the budget of expanded trees is an error at the
// program instead of an unbounded blowup.
struct TestUnsharePass : mlir::PassWrapper<TestUnsharePass, mlir::OperationPass<ProgramOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestUnsharePass)

  [[nodiscard]] llvm::StringRef getArgument() const final { return "marble-test-unshare"; }
  [[nodiscard]] llvm::StringRef getDescription() const final {
    return "Expand the program's sharing into a tree: each operation once for each use";
  }

  void runOnOperation() final {
    ProgramOp program = getOperation();
    const std::uint64_t budget = MarbleDialect::of(&getContext()).getBudget().unfolded_program_size;
    const auto refuse = [&](std::uint64_t terms) {
      program.emitOpError() << "its tree is over the budget of expanded trees, " << budget
                            << math::refusal_text("compiler.expanded",
                                                  math::knobName(math::Knob::unfolded_program_size), terms, budget);
      signalPassFailure();
    };
    for (bool shared = true; shared;) {
      shared = false;
      llvm::SmallVector<mlir::Operation *> operations;
      detail::visitNestedOperationsInReverse(program.getOperation(), mlir::WalkOrder::PostOrder,
                                             [&](mlir::Operation *operation) {
                                               if (operation->getNumResults() == 1) {
                                                 operations.push_back(operation);
                                               }
                                               return mlir::WalkResult::advance();
                                             });
      std::uint64_t terms = operations.size();
      if (terms > budget) {
        return refuse(terms);
      }
      for (mlir::Operation *operation : operations) {
        const mlir::Value result = operation->getResult(0);
        if (result.use_empty() || result.hasOneUse()) {
          continue;
        }
        std::uint64_t copiedTerms = 1;
        detail::visitNestedOperationsInReverse(operation, mlir::WalkOrder::PostOrder, [&](mlir::Operation *nested) {
          copiedTerms += nested->getNumResults() == 1;
          return mlir::WalkResult::advance();
        });
        llvm::SmallVector<mlir::OpOperand *> usesToSplit;
        for (mlir::OpOperand &use : llvm::drop_begin(result.getUses())) {
          usesToSplit.push_back(&use);
        }
        mlir::OpBuilder builder(operation->getContext());
        builder.setInsertionPointAfter(operation);
        for (mlir::OpOperand *use : usesToSplit) {
          terms += copiedTerms;
          if (terms > budget) {
            return refuse(terms);
          }
          use->set(builder.clone(*operation)->getResult(0));
          shared = true;
        }
      }
    }
    if (mlir::failed(detail::flattenMatrixOperands(program))) {
      signalPassFailure();
    }
  }
};

#if MARBLE_ASAN_SELFTEST
// A deliberate heap-use-after-free (erase the first marble.smoke, then read it), so the self-test can confirm that a
// run under `asan` reports one. Never built outside the self-test.
struct TestAsanUseAfterErasePass : mlir::PassWrapper<TestAsanUseAfterErasePass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestAsanUseAfterErasePass)

  [[nodiscard]] llvm::StringRef getArgument() const final { return "marble-test-asan-use-after-erase"; }
  [[nodiscard]] llvm::StringRef getDescription() const final { return "ASan self-test: reads an erased operation"; }

  void runOnOperation() final {
    mlir::Operation *first = nullptr;
    getOperation().walk([&](SmokeOp op) {
      if (first == nullptr) {
        first = op.getOperation();
      }
    });
    if (first == nullptr) {
      getOperation().emitError("the ASan self-test needs one marble.smoke operation");
      return signalPassFailure();
    }
    mlir::IRRewriter rewriter(&getContext());
    rewriter.eraseOp(first);
    getOperation().emitRemark() << "read after erase: " << first->getName(); // the deliberate use after free
  }
};
#endif

} // namespace

void registerTestPasses() {
  mlir::PassRegistration<TestCountSmokePass>();
  mlir::PassRegistration<TestSameAttrPass>();
  mlir::PassRegistration<TestUnsharePass>();
#if MARBLE_ASAN_SELFTEST
  mlir::PassRegistration<TestAsanUseAfterErasePass>();
#endif
}

} // namespace marble
