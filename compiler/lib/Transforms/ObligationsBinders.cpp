// The sites that are not one operation of a formula (ObligationsWalk.cpp has the rest): a formula's own sum or product,
// opened into a fresh variable of the scope so that range analysis, which reads a whole formula, reads what is under
// it; and the bit patterns (e >> k) & 1 and e xor (1 << k), whose position is one site.

#include "ObligationsAnalyzer.h"

#include <algorithm>
#include <format>

#include "marble/math/Formula.h"

namespace marble::obligations {

Traversal<mlir::LogicalResult> Analyzer::openBinder(Site &frame, math::ExprId e) {
  const math::Formula f = math::node(*formulas_, e);
  std::string name;
  do { // a name the program never writes, each opened binder its own: shown_ names it alone, for every site
    name = "b" + std::to_string(opened_++);
  } while (written_.contains(name));
  math::Scope::Variable variable{.name = name};
  for (const math::ExprId size : f.shape) {
    std::expected<math::PolyId, math::Error> p = math::canonical(*ctx_, *formulas_, size);
    if (!p.has_value()) {
      co_return fail(p.error());
    }
    variable.extents.push_back(*p);
  }
  const std::expected<math::ExprId, math::Error> image =
      math::formula(*formulas_, math::Formula{.op = math::FormulaOp::variable, .name = variable.name});
  if (!image.has_value()) {
    co_return fail(image.error());
  }
  const std::expected<math::ExprId, math::Error> body = math::instantiate(*formulas_, f.args[0], *image);
  if (!body.has_value()) {
    co_return fail(body.error());
  }
  shown_.insert_or_assign(variable.name,
                          std::format("{}#{}", f.op == math::FormulaOp::sum ? "sum" : "prod", open_ + 1));
  frame.scope.add(std::move(variable));
  ++open_;
  const mlir::LogicalResult walked = co_await marble::visit(&Analyzer::visit, this, frame, *body);
  --open_;
  frame.scope.drop_last();
  co_return walked;
}

// bit(e, k) = (e >> k) & 1 and a mask 1 << k under xor or & with e are sites of position, not of shift. Returns
// whether e was one.
Traversal<mlir::FailureOr<bool>> Analyzer::bitSite(Site &frame, math::ExprId e) {
  const math::Formula f = math::node(*formulas_, e);
  const auto shifted = [&](math::ExprId x, math::FormulaOp op) -> std::optional<math::Formula> {
    const math::Formula &g = math::node(*formulas_, x);
    return g.op == op ? std::optional(g) : std::nullopt;
  };
  if (f.op == math::FormulaOp::bit_and) {
    for (std::size_t i = 0; i < 2; ++i) {
      const std::optional<math::Formula> shift = shifted(f.args[i], math::FormulaOp::shr);
      if (shift.has_value() && isInteger(*formulas_, f.args[1 - i], 1)) {
        record(frame, Convention::bitPosition, e, {shift->args[1], shift->args[0]});
        if (mlir::failed(co_await marble::visit(&Analyzer::visit, this, frame, shift->args[0])) ||
            mlir::failed(co_await marble::visit(&Analyzer::visit, this, frame, shift->args[1]))) {
          co_return mlir::failure();
        }
        co_return true;
      }
    }
  }
  for (std::size_t i = 0; i < 2; ++i) {
    const std::optional<math::Formula> mask = shifted(f.args[i], math::FormulaOp::shl);
    if (mask.has_value() && isInteger(*formulas_, mask->args[0], 1)) {
      record(frame, Convention::maskPosition, e, {mask->args[1], f.args[1 - i]});
      if (mlir::failed(co_await marble::visit(&Analyzer::visit, this, frame, f.args[1 - i])) ||
          mlir::failed(co_await marble::visit(&Analyzer::visit, this, frame, mask->args[1]))) {
        co_return mlir::failure();
      }
      co_return true;
    }
  }
  co_return false;
}

} // namespace marble::obligations
