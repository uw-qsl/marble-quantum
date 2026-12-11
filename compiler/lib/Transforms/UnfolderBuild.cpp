// The unfolder's second phase (Unfolder.h): each block's collected pairs are made in source order, each reading the
// values built in its own block or one around it, and a binder's body is built inside the binder.

#include "Unfolder.h"
#include "marble/Dialect/Marble/MatrixTranspose.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <expected>
#include <format>
#include <string>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"

#include "marble/Transforms/Faults.h"
#include "marble/math/Formula.h"

namespace marble::detail {
namespace {

// The type of `value` with `kind` applied: rows and columns exchanged by a swap.
MatrixType typeOf(mlir::Value value, Kind kind) {
  const auto type = mlir::cast<MatrixType>(value.getType());
  return (kind & kSwap) != 0 ? transposedType(type) : type;
}

} // namespace

mlir::Value Unfolder::built(Pair pair) const {
  pair = throughSwaps(pair);
  return scopes_.lookup(pair.first.getDefiningOp()->getBlock())->lookup(pair);
}

Traversal<mlir::FailureOr<mlir::Value>> Unfolder::build(mlir::OpBuilder &builder, mlir::Block &from, const Body &body,
                                                        Pair root) {
  llvm::DenseMap<Pair, mlir::Value> made;
  scopes_[&from] = &made;
  const llvm::scope_exit leave([&] { scopes_.erase(&from); });
  for (const Pair &pair : body.pairs) {
    MARBLE_CO_CHECK(value, co_await visit(&Unfolder::make, this, builder, pair));
    made[pair] = *value;
  }
  co_return built(root);
}

mlir::FailureOr<ScalarAttr> Unfolder::entry(mlir::Operation *op, ScalarAttr s, Kind kind) {
  // the conjugate pushed to the leaves (math::formula): conj([i = j]) is [i = j], conj((-1)^x / √2) itself
  if ((kind & kConj) == 0) {
    return s;
  }
  const std::expected<math::ExprId, math::Error> conj = math::formula(
      dialect_.formulas(), math::Formula{.op = math::FormulaOp::conj, .args = {s.getId()}}, dialect_.getBudget());
  if (!conj.has_value()) {
    return op->emitOpError() << "cannot conjugate " << s.text() << ": " << conj.error().message;
  }
  return ScalarAttr::get(op->getContext(), *conj);
}

Traversal<mlir::FailureOr<mlir::Value>> Unfolder::make(mlir::OpBuilder &builder, Pair pair) {
  auto [value, kind] = pair;
  mlir::Operation *op = value.getDefiningOp();
  const mlir::Location loc = op->getLoc();
  const MatrixType type = typeOf(value, kind);
  if (auto comp = mlir::dyn_cast<CompOp>(op)) {
    MARBLE_CO_CHECK(body, entry(op, comp.getBody(), kind));
    const bool swap = (kind & kSwap) != 0;
    co_return CompOp::create(builder, loc, type, swap ? comp.getColAttr() : comp.getRowAttr(),
                             swap ? comp.getRowAttr() : comp.getColAttr(), *body)
        .getResult();
  }
  if (auto scale = mlir::dyn_cast<ScaleOp>(op)) {
    MARBLE_CO_CHECK(factor, entry(op, scale.getFactor(), kind));
    co_return ScaleOp::create(builder, loc, type, *factor, built({scale.getOperand(), kind})).getResult();
  }
  if (mlir::isa<AddOp, MatmulOp, KronOp>(op)) {
    llvm::SmallVector<mlir::Value> operands;
    for (const mlir::Value operand : op->getOperands()) {
      operands.push_back(built({operand, kind}));
    }
    if (mlir::isa<MatmulOp>(op) && (kind & kSwap) != 0) {
      std::ranges::reverse(operands);
    }
    const mlir::OperationState state(loc, op->getName(), operands, mlir::TypeRange{type}, op->getAttrs());
    co_return builder.create(state)->getResult(0);
  }
  auto dsum = mlir::dyn_cast<DsumOp>(op);
  const bool selectors = dsum && compilerFault(CompilerFault::unfold_dsum); // ⊕ t. M unfolded as Σ t. E_t ⊗ M
  mlir::Operation *binder = selectors ? SumOp::create(builder, loc, type, dsum.getVar(), dsum.getShape()).getOperation()
                                      : builder.cloneWithoutRegions(*op); // a sum or a dsum: its body built inside it
  binder->getResult(0).setType(type);
  mlir::Block &from = op->getRegion(0).front();
  mlir::OpBuilder inside = mlir::OpBuilder::atBlockEnd(&binder->getRegion(0).emplaceBlock());
  const mlir::FailureOr<mlir::Value> result =
      co_await visit(&Unfolder::build, this, inside, from, *made_.lookup(pair),
                     Pair{mlir::cast<YieldOp>(from.getTerminator()).getValue(), kind});
  MARBLE_CO_CHECK_OK(result);
  mlir::Value body = checked(result);
  if (selectors) {
    MARBLE_CO_CHECK(selector, this->selector(inside, op, dsum.getVar(), dsum.getShape()));
    body = KronOp::create(inside, loc, type, mlir::ValueRange{*selector, body}).getResult();
  }
  YieldOp::create(inside, loc, body);
  co_return binder->getResult(0);
}

mlir::FailureOr<mlir::Value> Unfolder::selector(mlir::OpBuilder &builder, mlir::Operation *op, llvm::StringRef var,
                                                ShapeType shape) {
  const std::string t = var.str(); // the rows and columns are tr and tc, names that are not the index's
  const std::size_t axes = shape.getSizes().size();
  std::string text = axes == 0 ? "1" : "";
  for (std::size_t k = 1; k <= axes; ++k) {
    const std::string at = axes == 1 ? "" : std::format(".{}", k);
    text += std::format("{}[${}r{} == ${}{}] * [${}c{} == ${}{}]", k == 1 ? "" : " * ", t, at, t, at, t, at, t, at);
  }
  const std::expected<math::ExprId, math::Error> body =
      math::parse_formula(dialect_.formulas(), text, dialect_.getBudget());
  if (!body.has_value()) {
    return op->emitOpError() << "cannot build a selector: " << body.error().message;
  }
  return CompOp::create(builder, op->getLoc(), MatrixType::get(op->getContext(), shape, shape), t + "r", t + "c",
                        ScalarAttr::get(op->getContext(), *body))
      .getResult();
}

} // namespace marble::detail
