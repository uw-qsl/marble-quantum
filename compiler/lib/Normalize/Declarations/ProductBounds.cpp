#include "Normalize/Declarations/Matching.h"
#include "marble/Support/Check.h"
#include "marble/math/Affine.h"
#include "marble/math/Decide.h"
#include "marble/math/Rewrite.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize::declaration {
namespace {

struct Bound {
  math::ExprId on;
  bool upper;
  math::Rational value;
};

std::optional<Bound> literalBound(const math::Formulas &formulas, math::ExprId factor) {
  const auto &bracket = math::node(formulas, factor);
  if (bracket.op != math::FormulaOp::lt && bracket.op != math::FormulaOp::le) {
    return std::nullopt;
  }
  const auto &left = math::node(formulas, bracket.args.front());
  const auto &right = math::node(formulas, bracket.args.back());
  const bool strict = bracket.op == math::FormulaOp::lt;
  const math::Rational one(1);
  if (right.op == math::FormulaOp::integer && left.op != math::FormulaOp::integer) {
    return Bound{.on = bracket.args.front(), .upper = true, .value = strict ? right.number : right.number + one};
  }
  if (left.op == math::FormulaOp::integer && right.op != math::FormulaOp::integer) {
    return Bound{.on = bracket.args.back(), .upper = false, .value = strict ? left.number + one : left.number};
  }
  return std::nullopt;
}

struct Endpoint {
  math::Rational value;
  math::ExprId factor;
};

struct Bounds {
  std::optional<Endpoint> lower;
  std::optional<Endpoint> upper;
};

// A half-open endpoint whose order is a question about the parameters alone.
struct ParameterBound {
  math::ExprId axis;
  math::ExprId value;
  bool upper;
  bool next;
};

std::optional<ParameterBound> parameterBound(const math::Formulas &formulas, math::ExprId factor) {
  using Op = math::FormulaOp;
  const auto &bracket = math::node(formulas, factor);
  if (bracket.op != Op::lt && bracket.op != Op::le) {
    return std::nullopt;
  }
  const auto a = bracket.args.front();
  const auto b = bracket.args.back();
  const auto axis = [&](math::ExprId value) {
    const auto op = math::node(formulas, value).op;
    return op == Op::variable || op == Op::project;
  };
  const auto endpoint = [&](math::ExprId value) {
    return math::sort(formulas, value) == math::Sort::index && math::free_bound(formulas, value) == 0 &&
           math::free_variables(formulas, value).empty();
  };
  if (axis(a) && endpoint(b)) {
    return ParameterBound{.axis = a, .value = b, .upper = true, .next = bracket.op == Op::le};
  }
  if (axis(b) && endpoint(a)) {
    return ParameterBound{.axis = b, .value = a, .upper = false, .next = bracket.op == Op::lt};
  }
  return std::nullopt;
}

mlir::FailureOr<bool> anyEmptyInterval(const Build &build, llvm::ArrayRef<math::ExprId> factors) {
  auto &queries = build.queries();
  auto &formulas = queries.formulas();
  auto &context = queries.context();
  const auto atMost = [&](math::PolyId lower, math::PolyId upper) -> mlir::FailureOr<bool> {
    if (lower == upper) {
      return true;
    }
    MARBLE_CHECK(affine, queries.answered(math::affine_difference_nonnegative(context, upper, lower, 0)));
    if (*affine) {
      return **affine;
    }
    MARBLE_CHECK(gap, queries.answered(context.sub(upper, lower)));
    MARBLE_CHECK(proof, queries.answered(math::nonneg(context, *gap)));
    return *proof == math::Tri::true_;
  };
  struct Limits {
    std::optional<math::PolyId> lower;
    std::optional<math::PolyId> upper;
  };
  llvm::DenseMap<std::uint32_t, Limits> onAxis;
  for (const auto factor : factors) {
    const auto bound = parameterBound(formulas, factor);
    if (!bound) {
      continue;
    }
    MARBLE_CHECK(form, queries.answered(math::canonical(context, formulas, bound->value)));
    if (bound->next) {
      MARBLE_CHECK(next, queries.answered(context.add(*form, context.constant(math::Rational(1)))));
      form = *next;
    }
    auto &limits = onAxis[bound->axis.value()];
    const auto &other = bound->upper ? limits.lower : limits.upper;
    if (other) {
      MARBLE_CHECK(empty, bound->upper ? atMost(*form, *other) : atMost(*other, *form));
      if (*empty) {
        return true;
      }
    }
    auto &same = bound->upper ? limits.upper : limits.lower;
    if (!same) {
      same = *form;
    } else {
      MARBLE_CHECK(tighter, bound->upper ? atMost(*form, *same) : atMost(*same, *form));
      if (*tighter) {
        same = *form;
      }
    }
  }
  return false;
}

} // namespace

mlir::FailureOr<math::ExprId> tightenProduct(Build &build, math::ExprId value) {
  const auto &formulas = build.queries().formulas();
  const auto &node = math::node(formulas, value);
  if (node.op != math::FormulaOp::mul) {
    return value;
  }
  llvm::DenseMap<std::uint32_t, Bounds> byExpression;
  llvm::DenseSet<std::uint32_t> boundedFactors;
  for (const auto factor : node.args) {
    const auto bound = literalBound(formulas, factor);
    if (!bound) {
      continue;
    }
    boundedFactors.insert(factor.value());
    auto &bounds = byExpression[bound->on.value()];
    auto &endpoint = bound->upper ? bounds.upper : bounds.lower;
    if (!endpoint || (bound->upper ? bound->value < endpoint->value : endpoint->value < bound->value)) {
      endpoint = Endpoint{.value = bound->value, .factor = factor};
    }
  }

  llvm::DenseSet<std::uint32_t> retained;
  for (const auto &[expression, bounds] : byExpression) {
    if (bounds.lower && bounds.upper && !(bounds.lower->value < bounds.upper->value)) {
      return build.integer(0);
    }
    if (bounds.lower) {
      retained.insert(bounds.lower->factor.value());
    }
    if (bounds.upper) {
      retained.insert(bounds.upper->factor.value());
    }
  }

  // Ordinary literal products have already been decided. Symbolic endpoints need the domain proof.
  if (llvm::any_of(node.args, [&](math::ExprId factor) {
        const auto bound = parameterBound(formulas, factor);
        return bound && math::node(formulas, bound->value).op != math::FormulaOp::integer;
      })) {
    MARBLE_CHECK(empty, anyEmptyInterval(build, node.args));
    if (*empty) {
      return build.integer(0);
    }
  }

  llvm::DenseSet<std::uint32_t> seenBrackets;
  llvm::SmallVector<math::ExprId> once;
  for (const auto factor : node.args) {
    if (boundedFactors.contains(factor.value()) && !retained.contains(factor.value())) {
      continue;
    }
    if (!math::is_bracket(math::node(formulas, factor).op) || seenBrackets.insert(factor.value()).second) {
      once.push_back(factor);
    }
  }
  return once.size() == node.args.size() ? mlir::FailureOr<math::ExprId>(value) : build.product(once);
}

} // namespace marble::normalize::declaration
