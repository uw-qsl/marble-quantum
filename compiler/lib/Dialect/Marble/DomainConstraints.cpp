#include "marble/Dialect/Marble/DomainConstraints.h"

#include <algorithm>
#include <set>
#include <utility>

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Domain.h"

namespace marble {

mlir::FailureOr<math::Domain> givenConstraints(ProgramOp program, const math::Domain &domain) {
  const auto attribute = program->getAttr("given");
  if (!attribute) {
    return math::Domain{};
  }
  const auto text = mlir::dyn_cast<mlir::StringAttr>(attribute);
  if (!text) {
    return program.emitOpError() << "give fixed sizes in the given attribute as a string of size constraints";
  }
  std::uint64_t visits = 0;
  auto fixed = math::Domain::parse(text.getValue(), &domain, &visits);
  MarbleDialect::of(program->getContext()).countVerificationVisits(visits);
  if (!fixed) {
    return program.emitOpError() << "correct the fixed sizes in given: " << fixed.error().message;
  }
  return *std::move(fixed);
}

mlir::FailureOr<std::vector<DomainConstraint>> domainConstraints(ProgramOp program) {
  using Kind = DomainConstraint::Kind;
  math::Formulas &formulas = MarbleDialect::of(program->getContext()).formulas();
  std::vector<DomainConstraint> out;
  std::set<std::pair<std::uint32_t, math::Integer>> met;
  std::set<std::pair<std::uint32_t, bool>> walked; // a formula is a DAG: each node once in a size and once outside
  const auto add = [&](math::ExprId expr, const math::Integer &bound, Kind kind) {
    if (met.emplace(expr.value(), bound).second) {
      out.push_back({.expr = expr, .bound = bound, .kind = kind});
    }
  };
  const std::expected<math::Domain, math::Error> domain = math::Domain::parse(program.getDomain());
  if (!domain.has_value()) {
    return program.emitOpError() << "has the domain \"" << program.getDomain() << "\": " << domain.error().message;
  }
  for (const math::Domain::Constraint &c : domain->constraints()) {
    const std::expected<math::ExprId, math::Error> expr = math::parse_formula(formulas, c.expr);
    if (!expr.has_value()) {
      return program.emitOpError() << "cannot read the domain's constraint " << c.expr << " >= " << c.bound.text()
                                   << ": " << expr.error().message;
    }
    add(*expr, c.bound, Kind::declared);
  }
  // Visits a formula's nodes once each: inside a size a power's exponent must be at least 0, and anywhere a binder's
  // extents are sizes.
  const auto walk = [&](math::ExprId root, bool inSize) {
    std::vector<std::pair<math::ExprId, bool>> todo{{root, inSize}};
    while (!todo.empty()) {
      const auto [e, sized] = todo.back();
      todo.pop_back();
      if (!walked.emplace(e.value(), sized).second) {
        continue;
      }
      const math::Formula &n = math::node(formulas, e);
      if (sized && n.op == math::FormulaOp::pow) {
        add(n.args[1], math::Integer(0), Kind::exponent);
      }
      for (const math::ExprId extent : n.shape) {
        add(extent, math::Integer(1), Kind::size);
        todo.emplace_back(extent, true);
      }
      for (const math::ExprId a : n.args) {
        todo.emplace_back(a, sized);
      }
    }
  };
  const auto size = [&](math::ExprId s) {
    add(s, math::Integer(1), Kind::size);
    walk(s, true);
  };
  const auto shape = [&](ShapeType s) {
    for (const math::ExprId extent : s.getSizes()) {
      size(extent);
    }
  };
  std::vector<mlir::Attribute> attrs;
  program.walk([&](mlir::Operation *op) {
    for (const mlir::Type type : op->getResultTypes()) {
      if (const auto matrix = mlir::dyn_cast<MatrixType>(type)) {
        shape(matrix.getRows());
        shape(matrix.getCols());
      }
    }
    for (const mlir::NamedAttribute attr : op->getAttrs()) {
      attrs.push_back(attr.getValue());
    }
    while (!attrs.empty()) { // a formula wherever it is written: a body, a factor, a table's entries in an array
      const mlir::Attribute a = attrs.back();
      attrs.pop_back();
      if (const auto type = mlir::dyn_cast<mlir::TypeAttr>(a)) {
        if (const auto s = mlir::dyn_cast<ShapeType>(type.getValue())) {
          shape(s);
        }
      } else if (const auto scalar = mlir::dyn_cast<ScalarAttr>(a)) {
        walk(scalar.getId(), false);
      } else if (const auto index = mlir::dyn_cast<IndexAttr>(a)) {
        walk(index.getId(), false);
      } else if (const auto array = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
        attrs.insert(attrs.end(), array.begin(), array.end());
      }
    }
  });
  return out;
}

std::expected<math::PolyId, math::Error> roomOf(math::Context &ctx, math::Formulas &formulas,
                                                const DomainConstraint &c) {
  std::expected<math::PolyId, math::Error> e = math::canonical(ctx, formulas, c.expr);
  return e.has_value() ? ctx.sub(*e, ctx.constant(math::Rational(c.bound))) : e;
}

bool provedOnTheBox(math::Context &ctx, math::PolyId room) {
  const std::expected<math::Tri, math::Error> held = math::nonneg(ctx, room);
  return held.has_value() && *held == math::Tri::true_;
}

} // namespace marble
