#pragma once

#include "Construct/FixedVectorAngleCache.h"
#include "Construct/Loader.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"
#include "Select/Combinators.h"
#include "marble/Support/Check.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/ExactEval.h"

namespace marble::construct {

using circuit::Qubit;
using math::XId;

// One side's state: uniform on its shape, or a fixed table, its values by register code (0 at padding codes).
struct StatePreparation {
  ShapeType shape;
  bool table = false;
  std::vector<XId> values;
  XId norm;
  std::shared_ptr<const FixedVectorAngles> preparation;

  friend bool operator==(const StatePreparation &, const StatePreparation &) = default;
};

struct FixedVectorTable {
  math::ExprId value;
  Slot slot;
  std::uint64_t codes;
  math::SaturatingCount readWork;
};

// Read the fixed table's shape before spending any of the work of evaluating its values.
inline mlir::FailureOr<std::optional<FixedVectorTable>>
readVectorTable(MatchContext &cx, std::string_view var, ShapeType shape, llvm::ArrayRef<math::ExprId> factors) {
  if (factors.empty()) {
    return std::optional<FixedVectorTable>();
  }
  std::optional<std::vector<math::PolyId>> extents = cx.queries.extents(shape);
  std::optional<math::ExprId> t = cx.build.product(factors);
  if (!extents || !t) {
    return mlir::failure();
  }
  std::vector<math::Integer> fixed;
  for (const math::PolyId p : *extents) {
    const auto m = cx.queries.context().constant_value(p);
    if (!m.has_value()) {
      return std::optional<FixedVectorTable>(); // a parametric shape needs a per-value state, which a fallback builds
    }
    fixed.push_back(m->numerator());
  }
  const std::uint64_t width = unnarrowedWidthOf(fixed);
  if (!cx.permitsWidth(width, math::kLargestTableWidth, "rank-one table")) {
    return std::optional<FixedVectorTable>();
  }
  const std::uint64_t codes = std::uint64_t{1} << width;
  if (!permitsTable(cx, codes, "rank-one table")) {
    return std::optional<FixedVectorTable>();
  }
  const auto readWork = fixedTableReadOps(fixed, codes, fixed.size());
  return std::optional(FixedVectorTable{.value = *t,
                                        .slot = {.name = std::string(var), .extents = std::move(fixed)},
                                        .codes = codes,
                                        .readWork = readWork});
}

// The side over `shape`: its uniform state, or its fixed values, with zeros at padding codes.
inline mlir::FailureOr<std::optional<StatePreparation>> readState(MatchContext &cx, ShapeType shape,
                                                                  const FixedVectorTable *table) {
  math::ExactExprs &x = cx.exact;
  StatePreparation out{.shape = shape, .table = table != nullptr, .values = {}, .norm = x.number(math::Rational(0))};
  if (table == nullptr) {
    std::optional<XId> values = select::valuesOf(x, cx.queries, shape);
    if (!values) {
      return mlir::failure();
    }
    out.norm = x.sqrt(*values);
    return std::optional(out);
  }
  if (!x.context().spend_ops(table->readWork, "evaluating a rank-one table")) {
    return mlir::failure();
  }
  const XId zero = x.number(math::Rational(0));
  math::Denoter denoter(x, cx.fixed);
  std::vector<XId> squares;
  for (std::uint64_t code = 0; code < table->codes; ++code) {
    if (!math::check_for_compilation_stop(x.context())) {
      return mlir::failure();
    }
    const auto at = decode(code, table->slot);
    if (!at) {
      out.values.push_back(zero);
      continue;
    }
    std::expected<XId, math::Error> v = denoter.scalar(table->value, *at);
    if (!v.has_value()) {
      if (x.context().meter_refused()) {
        return mlir::failure();
      }
      if (v.error().code == math::ErrorCode::misuse) {
        return std::optional<StatePreparation>(); // it reads a parameter
      }
      return reportInternalError(cx.queries.terms().here(), "evaluating a state", v.error(), {}, {},
                                 "cannot evaluate a state: ");
    }
    if (x.is_real(*v) != math::Truth::yes) {
      return std::optional<StatePreparation>(); // real states only
    }
    out.values.push_back(*v);
    squares.push_back(x.mul(*v, *v));
    if (x.context().meter_refused()) {
      return mlir::failure();
    }
  }
  out.norm = x.sqrt(x.add(squares));
  return std::optional(std::move(out));
}

// Share the certified angles for equal fixed vectors.
inline mlir::LogicalResult prepareAngles(MatchContext &cx, StatePreparation &state) {
  if (!state.table)
    return mlir::success();
  if (!cx.fixedVectorAngles)
    cx.fixedVectorAngles = std::make_shared<FixedVectorAngleCache>();
  auto prepared = cx.fixedVectorAngles->prepare(cx.exact, std::move(state.values));
  if (!prepared)
    return mlir::emitError(cx.queries.terms().here()) << "cannot prepare a state: " << prepared.error();
  state.preparation = *std::move(prepared);
  return mlir::success();
}

inline mlir::LogicalResult prepare(LowerContext &lx, const StatePreparation &side, llvm::ArrayRef<Qubit> reg,
                                   bool inverse) {
  if (!side.preparation) {
    std::optional<std::vector<math::Integer>> extents = extentsAt(lx, side.shape);
    if (!extents) {
      return mlir::failure();
    }
    uniformState(lx.builder, reg, *extents, inverse);
    return mlir::success();
  }
  // The angles are those the match priced, read at the target: a state whose values read a size (the roots of a
  // Walsh sum's weights) has angles that are numbers only there; angles of closed values are themselves.
  circuit::TableAngles angles = side.preparation->angles;
  for (std::vector<XId> &level : angles.levels)
    for (XId &theta : level) {
      MARBLE_CHECK(at, valueAt(lx, theta, "a table state's angle"));
      theta = *at;
    }
  circuit::applyTableAngles(lx.builder, reg, angles, inverse);
  return mlir::success();
}

} // namespace marble::construct
