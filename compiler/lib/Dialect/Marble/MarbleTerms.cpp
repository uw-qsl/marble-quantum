// The program's checks of its terms (ProgramOp::verifyRegions, MarbleVerify.cpp): what each term reads of the program
// around it, its domain (sizes compared and decided on it, the parameters a formula reads), the binders around it (the
// variables a formula reads, the names a binder or a comprehension may take) and the consts and tables it names, in one
// walk over the terms that keeps the binders open. Linear in the program however deeply binders nest, where each term
// walking up to its program, as a verifier of its own would, is quadratic.

#include "marble/Dialect/Marble/MatrixTranspose.h"
#include "marble/Support/Check.h"
#include <array>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "MarbleChecks.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

namespace marble::detail {
namespace {

// What a term's checks read of the program around it, which the program's walk (checkTerms) holds as it goes: its
// domain's Context, on which sizes are compared and decided and whose parameters a formula may read, and the variables
// the binders around the term bind.
struct Around {
  math::Context &ctx;
  Bound &bound;
};

// The result's type against the one its operands give: a diagnostic when they differ, or when comparing is refused.
mlir::LogicalResult expectType(mlir::Operation *op, math::Context &ctx, MatrixType expected) {
  const auto result = mlir::cast<MatrixType>(op->getResult(0).getType());
  const std::optional<bool> same = sameType(op, ctx, result, expected);
  if (!same.has_value()) {
    return mlir::failure();
  }
  if (!*same) {
    return op->emitOpError() << "has the type " << result << ", not " << expected;
  }
  return mlir::success();
}

// Their sizes, and their operands' types against the result's.
template <class Op> mlir::LogicalResult checkVariadic(Op op, math::Context &ctx) {
  MARBLE_CHECK_OK(checkSizes(op, ctx, mlir::cast<MatrixType>(op.getResult().getType())));
  std::vector<MatrixType> types;
  for (const mlir::Value operand : op.getOperands()) {
    types.push_back(mlir::cast<MatrixType>(operand.getType()));
  }
  if constexpr (std::is_same_v<Op, AddOp>) {
    for (const MatrixType type : types) {
      const std::optional<bool> same = sameType(op, ctx, type, types.front());
      if (!same.has_value()) {
        return mlir::failure();
      }
      if (!*same) {
        return op.emitOpError() << "adds terms of different shapes: " << types.front() << " and " << type;
      }
    }
    return expectType(op, ctx, types.front());
  } else if constexpr (std::is_same_v<Op, MatmulOp>) {
    for (std::size_t i = 0; i + 1 < types.size(); ++i) {
      const std::optional<bool> same = sameShape(op, ctx, types[i].getCols(), types[i + 1].getRows());
      if (!same.has_value()) {
        return mlir::failure();
      }
      if (!*same) {
        return op.emitOpError() << "multiplies " << types[i] << " by " << types[i + 1]
                                << ": the columns are not the next rows";
      }
    }
    return expectType(op, ctx, MatrixType::get(op.getContext(), types.front().getRows(), types.back().getCols()));
  } else {
    std::vector<ShapeType> rows;
    std::vector<ShapeType> cols;
    for (const MatrixType type : types) {
      rows.push_back(type.getRows());
      cols.push_back(type.getCols());
    }
    return expectType(
        op, ctx,
        MatrixType::get(op.getContext(), concatenated(op.getContext(), rows), concatenated(op.getContext(), cols)));
  }
}

// Its shape's sizes, its variable bound by no binder around it, and its type's sizes.
template <class Op> mlir::LogicalResult checkBinder(Op op, const Around &around) {
  MARBLE_CHECK_OK(checkIntroducedSizes(op, around.ctx, op.getShape()));
  // The variable is a name no enclosing binder binds, as the front end's reader requires: with shadowing, a value
  // made outside the inner binder and read inside it would read the inner variable in the normal form but the outer
  // one in the verifier, two different matrices.
  if (around.bound.contains(op.getVar())) {
    return op.emitOpError() << "binds \"" << op.getVar() << "\", which an enclosing binder binds";
  }
  return checkSizes(op, around.ctx, mlir::cast<MatrixType>(op.getResult().getType()));
}

// A binder's type from its body's, read only once the body is verified, when its block is known to end with a
// terminator whose operand is a matrix; read before the body, a generic yield with no operand would crash the
// verifier. The program's walk checks it on leaving the binder.
template <class Op> mlir::LogicalResult checkBinderBody(Op op, math::Context &ctx) {
  auto yield = mlir::cast<YieldOp>(op.getBody().front().back());
  const auto body = mlir::cast<MatrixType>(yield.getValue().getType());
  if constexpr (std::is_same_v<Op, DsumOp>) { // a dsum's rows and columns are its binder's shape and the body's
    const std::array rows = {op.getShape(), body.getRows()};
    const std::array cols = {op.getShape(), body.getCols()};
    return expectType(
        op, ctx,
        MatrixType::get(op.getContext(), concatenated(op.getContext(), rows), concatenated(op.getContext(), cols)));
  } else {
    return expectType(op, ctx, body);
  }
}

template <class Op> mlir::LogicalResult checkSwap(Op op, math::Context &ctx) {
  const auto operand = mlir::cast<MatrixType>(op.getOperand().getType());
  MARBLE_CHECK_OK(checkSizes(op, ctx, mlir::cast<MatrixType>(op.getResult().getType())));
  return expectType(op, ctx, transposedType(operand));
}

// A comprehension's sizes, its row and column names bound by no binder around it, and its body against the binders
// around it and its own two names.
mlir::LogicalResult checkComp(CompOp op, const Around &around) {
  const auto type = mlir::cast<MatrixType>(op.getResult().getType());
  if (mlir::failed(checkIntroducedSizes(op, around.ctx, type.getRows())) ||
      mlir::failed(checkIntroducedSizes(op, around.ctx, type.getCols()))) {
    return mlir::failure();
  }
  // The row and column names are ones no enclosing binder binds, as for a family (checkBinder): otherwise the normal
  // form would read a row named like an enclosing family's index as that index
  // (`sum i. sum k. [| k * [i == j] | i, j |]`).
  for (const llvm::StringRef name : {op.getRow(), op.getCol()}) {
    if (around.bound.contains(name)) {
      return op.emitOpError() << "binds \"" << name << "\", which an enclosing binder binds";
    }
  }
  around.bound.try_emplace(op.getRow(), type.getRows().getSizes().size());
  around.bound.try_emplace(op.getCol(), type.getCols().getSizes().size());
  const mlir::LogicalResult body = checkFormula(op, around.ctx, op.getBody().getId(), around.bound, "the body");
  around.bound.erase(op.getRow());
  around.bound.erase(op.getCol());
  return body;
}

// The checks of a term on entering it that read the program around it; none for a const or a table, whose own
// verifiers read their program, the operation around them.
mlir::LogicalResult checkTerm(mlir::Operation *op, const Around &around) {
  return llvm::TypeSwitch<mlir::Operation *, mlir::LogicalResult>(op)
      .Case([&](CompOp comp) { return checkComp(comp, around); })
      .Case([&](AddOp add) { return checkVariadic(add, around.ctx); })
      .Case([&](MatmulOp matmul) { return checkVariadic(matmul, around.ctx); })
      .Case([&](KronOp kron) { return checkVariadic(kron, around.ctx); })
      .Case([&](SumOp sum) { return checkBinder(sum, around); })
      .Case([&](DsumOp dsum) { return checkBinder(dsum, around); })
      .Case([&](AdjointOp adjoint) { return checkSwap(adjoint, around.ctx); })
      .Case([&](TransposeOp transpose) { return checkSwap(transpose, around.ctx); })
      .Case([&](ScaleOp scale) {
        return checkFormula(scale, around.ctx, scale.getFactor().getId(), around.bound, "the factor");
      })
      .Default([](mlir::Operation *) { return mlir::success(); });
}

// The binder `op` is, as the walk opens and leaves it: its variable and its shape's axes.
std::optional<std::pair<llvm::StringRef, std::size_t>> bindsOf(mlir::Operation *op) {
  if (auto sum = mlir::dyn_cast<SumOp>(op)) {
    return std::pair(sum.getVar(), sum.getShape().getSizes().size());
  }
  if (auto dsum = mlir::dyn_cast<DsumOp>(op)) {
    return std::pair(dsum.getVar(), dsum.getShape().getSizes().size());
  }
  return std::nullopt;
}

} // namespace

// Every term of `program`'s body checked against the program around it, in the order the verifier meets the terms
// (checkTerm on entering each, a binder's type on leaving it, once its body is checked), on an explicit stack that
// keeps the binders around the term open. Then the consts and tables each comprehension's and scale's formula names,
// in the order MLIR's symbol checks meet them (its table's region, then each region nested in an operation of it,
// the last first).
mlir::LogicalResult checkTerms(ProgramOp program) {
  math::Context *ctx = contextOf(program, program);
  if (ctx == nullptr) {
    return mlir::failure();
  }
  MarbleDialect &dialect = MarbleDialect::of(program->getContext());
  Bound bound;
  const Around around{.ctx = *ctx, .bound = bound};
  // Each term, and whether its body is checked (a binder is met again on leaving it).
  llvm::SmallVector<llvm::PointerIntPair<mlir::Operation *, 1, bool>> work;
  const auto enter = [&](mlir::Block &block) {
    for (mlir::Operation &op : llvm::reverse(block)) {
      work.emplace_back(&op, false);
    }
  };
  enter(program.getBody().front());
  while (!work.empty()) {
    const auto [op, leaving] = std::pair(work.back().getPointer(), work.back().getInt());
    work.pop_back();
    dialect.countVerificationVisits(1);
    const std::optional<std::pair<llvm::StringRef, std::size_t>> binds = bindsOf(op);
    if (leaving) {
      MARBLE_CHECK_OK(mlir::isa<SumOp>(op) ? checkBinderBody(mlir::cast<SumOp>(op), *ctx)
                                           : checkBinderBody(mlir::cast<DsumOp>(op), *ctx));
      bound.erase(binds->first);
      continue;
    }
    MARBLE_CHECK_OK(checkTerm(op, around));
    if (binds.has_value()) {
      bound.try_emplace(binds->first, binds->second);
      work.emplace_back(op, true);
      enter(op->getRegion(0).front());
    }
  }
  mlir::SymbolTableCollection symbols;
  llvm::SmallVector<mlir::Region *> regions = {&program.getBody()};
  while (!regions.empty()) {
    for (mlir::Operation &op : regions.pop_back_val()->getOps()) {
      dialect.countVerificationVisits(1);
      if (auto comp = mlir::dyn_cast<CompOp>(op)) {
        MARBLE_CHECK_OK(checkNames(comp, program, comp.getBody().getId(), symbols, "the body"));
      } else if (auto scale = mlir::dyn_cast<ScaleOp>(op)) {
        MARBLE_CHECK_OK(checkNames(scale, program, scale.getFactor().getId(), symbols, "the factor"));
      }
      for (mlir::Region &region : op.getRegions()) {
        regions.push_back(&region);
      }
    }
  }
  return mlir::success();
}

} // namespace marble::detail
