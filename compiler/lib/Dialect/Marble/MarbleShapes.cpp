#include "MarbleChecks.h"
#include "marble/Support/Check.h"

#include <expected>

#include "marble/math/Canonical.h"
#include "marble/math/Context.h"
#include "marble/math/Decide.h"
#include "marble/math/Formula.h"
#include "marble/math/PolynomialPower.h"

namespace marble::detail {

mlir::LogicalResult checkSizes(mlir::Operation *op, const math::Context &ctx, ShapeType shape) {
  MarbleDialect &dialect = MarbleDialect::of(op->getContext());
  for (const math::ExprId size : shape.getSizes()) {
    const Reads reads = readsOf(dialect, size);
    if (!reads.variables.empty() || !reads.names.empty()) {
      return op->emitOpError() << "a size reads only parameters, not " << dialect.text(size);
    }
    MARBLE_CHECK_OK(checkParams(op, ctx, reads.params, "a size"));
    if (!math::is_size(dialect.formulas(), size)) {
      return op->emitOpError() << "has the size " << dialect.text(size)
                               << ", which is not a size: sizes are built from whole-number literals and parameters "
                                  "with +, -, *, c^m and s^k";
    }
  }
  return mlir::success();
}

mlir::LogicalResult checkSizes(mlir::Operation *op, const math::Context &ctx, MatrixType type) {
  return mlir::failure(mlir::failed(checkSizes(op, ctx, type.getRows())) ||
                       mlir::failed(checkSizes(op, ctx, type.getCols())));
}

mlir::LogicalResult checkIntroducedSizes(mlir::Operation *op, math::Context &ctx, ShapeType shape) {
  MARBLE_CHECK_OK(checkSizes(op, ctx, shape));
  const math::MeterSite checking(ctx, {.stage = "checking obligations for introduced sizes"});
  MarbleDialect &dialect = MarbleDialect::of(op->getContext());
  for (const math::ExprId size : shape.getSizes()) {
    // Only a size below 1 everywhere is refused, which the decider settles without a witness search: evaluating a
    // power of parameters at points near the minima would exceed the bits budget (d^L + d^(L − 1) − d at 2^100).
    const std::expected<math::Tri, math::Error> atLeastOne =
        math::canonical(ctx, dialect.formulas(), size).and_then([&](math::PolyId p) {
          return ctx.sub(p, ctx.constant(math::Rational(1), math::Sort::index)).and_then([&](math::PolyId q) {
            return math::nonneg(ctx, q);
          });
        });
    if (!atLeastOne.has_value()) {
      return op->emitOpError() << "cannot decide that the size " << dialect.text(size)
                               << " is at least 1: " << atLeastOne.error().message;
    }
    if (*atLeastOne == math::Tri::false_) { // the domain is the box of the minima, larger than the program's
      return op->emitOpError() << "has the size " << dialect.text(size)
                               << ", which is below 1 everywhere on the program's domain";
    }
  }
  return mlir::success();
}

std::optional<bool> sameShape(mlir::Operation *op, math::Context &ctx, ShapeType a, ShapeType b) {
  if (a == b) {
    return true;
  }
  if (a.getSizes().size() != b.getSizes().size()) {
    return false;
  }
  MarbleDialect &dialect = MarbleDialect::of(op->getContext());
  for (const auto [x, y] : llvm::zip_equal(a.getSizes(), b.getSizes())) {
    const std::expected<bool, math::Error> same = math::equal_sizes(ctx, dialect.formulas(), x, y);
    if (!same.has_value()) {
      op->emitOpError() << "cannot compare the sizes " << dialect.text(x) << " and " << dialect.text(y) << ": "
                        << same.error().message;
      return std::nullopt;
    }
    if (!*same) {
      return false;
    }
  }
  return true;
}

std::optional<bool> sameType(mlir::Operation *op, math::Context &ctx, MatrixType a, MatrixType b) {
  const std::optional<bool> rows = sameShape(op, ctx, a.getRows(), b.getRows());
  if (!rows.has_value() || !*rows) {
    return rows;
  }
  return sameShape(op, ctx, a.getCols(), b.getCols());
}

ShapeType concatenated(mlir::MLIRContext *context, llvm::ArrayRef<ShapeType> shapes) {
  std::vector<math::ExprId> sizes;
  for (const ShapeType shape : shapes) {
    llvm::append_range(sizes, shape.getSizes());
  }
  return ShapeType::get(context, sizes);
}

} // namespace marble::detail
