#include "Saturate/ExplorationDeclaration.h"

#include "Normalize/RuleBuilds.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/PointValue.h"
#include "marble/math/Views.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

namespace marble::saturate {
namespace {

using math::ExprId;
using math::FormulaOp;

// A quotient restricted away from an equality, or a product containing the equality and a quotient.
struct GuardedQuotient {
  math::ComparisonSupport support;
  ExprId denominator;
};

std::optional<math::ComparisonSupport> equalitySupport(math::Formulas &formulas, ExprId expression) {
  const auto guard = math::as_guard_support(formulas, expression);
  if (!guard || !guard->comparison) {
    return std::nullopt;
  }
  const auto comparison = *guard->comparison;
  return comparison.op == FormulaOp::eq || comparison.op == FormulaOp::ne ? guard->comparison : std::nullopt;
}

std::optional<GuardedQuotient> guardedQuotient(math::Formulas &formulas, ExprId expression) {
  const auto &entry = math::node(formulas, expression);
  if (entry.op == FormulaOp::quotient) {
    if (const auto guard = equalitySupport(formulas, entry.args[0])) {
      return GuardedQuotient{.support = *guard, .denominator = entry.args[1]};
    }
  } else if (entry.op == FormulaOp::mul) {
    // In an expanded complement, [a = b] * (1 / d) is the term subtracted from 1 / d.
    const auto quotient = llvm::find_if(
        entry.args, [&](ExprId factor) { return math::node(formulas, factor).op == FormulaOp::quotient; });
    if (quotient != entry.args.end()) {
      for (const ExprId factor : entry.args) {
        if (const auto guard = equalitySupport(formulas, factor); guard && guard->op == FormulaOp::eq) {
          return GuardedQuotient{.support = *guard, .denominator = math::node(formulas, *quotient).args[1]};
        }
      }
    }
  }
  return std::nullopt;
}

// Whether the expression is one axis plus an offset that reads neither axis.
bool axisWithFixedOffset(const math::Formulas &formulas, ExprId expression, std::string_view axis) {
  if (math::is_free_variable(formulas, expression, axis)) {
    return true;
  }
  const auto &value = math::node(formulas, expression);
  if (value.op == FormulaOp::sub) {
    return math::is_free_variable(formulas, value.args[0], axis) && !math::reads_free(formulas, value.args[1]);
  }
  if (value.op != FormulaOp::add) {
    return false;
  }
  bool found = false;
  for (const ExprId summand : value.args) {
    if (!found && math::is_free_variable(formulas, summand, axis)) {
      found = true;
    } else if (math::reads_free(formulas, summand)) {
      return false;
    }
  }
  return found;
}

// If the denominator is i + j plus terms independent of the axes, it changes under translation of both axes
// and cannot be read through their difference.
bool changesWithBothAxes(const math::Formulas &formulas, ExprId denominator, const normalize::Term &comp) {
  const auto &value = math::node(formulas, denominator);
  if (value.op != FormulaOp::add) {
    return false;
  }
  bool row = false;
  bool column = false;
  for (const ExprId summand : value.args) {
    if (math::is_free_variable(formulas, summand, comp.row)) {
      row = true;
    } else if (math::is_free_variable(formulas, summand, comp.col)) {
      column = true;
    } else if (math::reads_free(formulas, summand)) {
      return false;
    }
  }
  return row && column;
}

} // namespace

mlir::FailureOr<std::optional<normalize::TermId>>
asQuotientOnEqualitySupport(const Seeded &seeded, const normalize::Term &comp, const normalize::Env &env) {
  using Out = std::optional<normalize::TermId>;
  auto &queries = *seeded.queries;
  auto &formulas = queries.formulas();
  const auto guarded = guardedQuotient(formulas, comp.formula);
  if (!guarded) {
    return Out();
  }
  const auto comparison = guarded->support;
  if (math::sort(formulas, comparison.left) != math::Sort::index ||
      (!math::reads_free(formulas, comparison.left) && !math::reads_free(formulas, comparison.right)) ||
      !math::reads_free(formulas, guarded->denominator)) {
    return Out();
  }
  ExprId base = guarded->denominator;
  for (const math::Formula *power = &math::node(formulas, base); power->op == FormulaOp::pow;
       power = &math::node(formulas, base)) {
    const auto &exponent = math::node(formulas, power->args[1]);
    if (exponent.op != FormulaOp::integer || exponent.number.sign() <= 0) {
      break;
    }
    base = power->args[0];
  }
  if (changesWithBothAxes(formulas, base, comp) && ((axisWithFixedOffset(formulas, comparison.left, comp.row) &&
                                                     axisWithFixedOffset(formulas, comparison.right, comp.col)) ||
                                                    (axisWithFixedOffset(formulas, comparison.right, comp.row) &&
                                                     axisWithFixedOffset(formulas, comparison.left, comp.col)))) {
    return Out();
  }
  auto &build = *seeded.build;
  MARBLE_CHECK(difference, build.formula({.op = FormulaOp::sub, .args = {comparison.left, comparison.right}}));
  MARBLE_CHECK(same, queries.equal(comp, env, base, *difference));
  if (!*same) {
    MARBLE_CHECK(opposite, build.formula({.op = FormulaOp::neg, .args = {*difference}}));
    MARBLE_CHECK(flipped, queries.equal(comp, env, base, *opposite));
    if (!*flipped) {
      return Out();
    }
  }
  if (comparison.op == FormulaOp::eq) {
    MARBLE_CHECK(zero, build.integer(0));
    return build.comp(comp.type, comp.row, comp.col, *zero);
  }
  MARBLE_CHECK(one, build.integer(1));
  MARBLE_CHECK(reciprocal, build.formula({.op = FormulaOp::quotient, .args = {*one, guarded->denominator}}));
  return build.comp(comp.type, comp.row, comp.col, *reciprocal);
}

mlir::FailureOr<normalize::TermId> renameOffsetBindersAndDropZeroWeights(const Seeded &seeded,
                                                                         normalize::TermId reading,
                                                                         normalize::TermId right,
                                                                         const normalize::Env &env) {
  using normalize::Kind;
  using normalize::TermId;
  const auto &terms = *seeded.terms;
  auto &queries = *seeded.queries;
  auto &build = *seeded.build;
  const auto &result = terms.at(right);
  const llvm::ArrayRef parts =
      result.kind == Kind::add ? llvm::ArrayRef<TermId>(result.operands) : llvm::ArrayRef<TermId>(right);
  llvm::SmallDenseSet<mlir::Type, 2> shapes;
  for (const auto part : parts) {
    const auto &family = terms.at(part);
    if (family.kind != Kind::sum || !shapes.insert(family.shape).second) {
      return right;
    }
    const auto &body = terms.at(family.operands.front());
    if (body.kind != Kind::scale || terms.at(body.operands.front()).kind != Kind::comp) {
      return right;
    }
  }

  llvm::StringSet<> used;
  for (const auto &binder : env) {
    used.insert(binder.name);
  }
  std::size_t position = 0;
  std::string name = queries.freshAt("offset", position);
  while (used.contains(name)) {
    name = queries.freshAt("offset", ++position);
  }
  llvm::SmallVector<TermId, 2> shared;
  for (const auto part : parts) {
    const auto &family = terms.at(part);
    const auto &body = terms.at(family.operands.front());
    const auto &entry = terms.at(body.operands.front());
    const auto &weight = math::node(queries.formulas(), body.formula);
    if ((weight.op == FormulaOp::integer || weight.op == FormulaOp::rational) && weight.number.is_zero()) {
      continue;
    }
    MARBLE_CHECK(value, normalize::renamed(build, body.formula, family.var, name));
    MARBLE_CHECK(map, normalize::renamed(build, entry.formula, family.var, name));
    MARBLE_CHECK(common, build.comp(entry.type, entry.row, entry.col, *map));
    MARBLE_CHECK(scaled, build.scale(*value, *common));
    MARBLE_CHECK(written, build.family(Kind::sum, name, family.shape, *scaled));
    shared.push_back(*written);
  }
  if (shared.empty()) {
    const auto &comp = terms.at(reading);
    MARBLE_CHECK(zero, build.integer(0));
    return build.comp(comp.type, comp.row, comp.col, *zero);
  }
  return build.join(Kind::add, result.type, shared);
}

mlir::LogicalResult OffsetFamiliesByValue::merge(const Seeded &seeded, normalize::TermId right,
                                                 const normalize::Env &env) {
  using normalize::Kind;
  using normalize::TermId;
  const auto &terms = *seeded.terms;
  auto &queries = *seeded.queries;
  EGraph &graph = *seeded.graph;
  const auto &result = terms.at(right);
  const llvm::ArrayRef parts =
      result.kind == Kind::add ? llvm::ArrayRef<TermId>(result.operands) : llvm::ArrayRef<TermId>(right);
  for (const TermId part : parts) {
    const auto &family = terms.at(part);
    if (family.kind != Kind::sum) {
      continue;
    }
    const auto &body = terms.at(family.operands.front());
    if (body.kind != Kind::scale) {
      continue;
    }
    const auto common = body.operands.front();
    const auto cls = graph.classOf(part, env);
    if (!cls) {
      continue;
    }
    const Key key{common.value, family.shape.getAsOpaquePointer(), queries.irreducibleKey(part, env).environment};
    Weights &weights = classes_[key];
    if (const auto found = weights.written.find(body.formula.value()); found != weights.written.end()) {
      graph.merge(found->second, *cls);
      continue;
    }
    auto inside = env;
    inside.push_back({.name = family.var, .shape = family.shape, .sum = true});
    const auto canonicalize = [&](math::ExprId formula, ClassId member, CanonicalWeights &forms) {
      MARBLE_CHECK(weight, queries.canonicalIn(terms.at(common), inside, formula));
      const auto [known, inserted] = forms.try_emplace(weight->value(), member);
      if (!inserted) {
        graph.merge(known->second, member);
      }
      return mlir::success();
    };
    if (!weights.withoutPoint) {
      MARBLE_CHECK(scope, queries.scopeOf(terms.at(common), inside));
      MARBLE_CHECK(value, queries.answered(math::value_at_scope_point(queries.context(), queries.formulas(),
                                                                      body.formula, scope->get())));
      if (*value) {
        // Differing evaluations rule out equal canonical forms. Collisions still use the exact key.
        const auto [at, inserted] = weights.byPoint.try_emplace(**value, Bucket{.first = {body.formula, *cls}});
        if (!inserted) {
          Bucket &bucket = at->second;
          const auto [formula, member] = bucket.first;
          const auto &formulas = queries.formulas();
          const bool sameSort = math::sort(formulas, formula) == math::sort(formulas, body.formula);
          MARBLE_CHECK(equal, sameSort ? queries.equal(terms.at(common), inside, formula, body.formula)
                                       : mlir::FailureOr<bool>(false));
          if (*equal) {
            graph.merge(member, *cls);
          } else {
            if (bucket.forms.empty()) {
              MARBLE_CHECK_OK(canonicalize(formula, member, bucket.forms));
            }
            MARBLE_CHECK_OK(canonicalize(body.formula, *cls, bucket.forms));
          }
        }
        weights.written.try_emplace(body.formula.value(), *cls);
        continue;
      }
      // A weight without an evaluation may agree with any bucket. Build the canonical keys once.
      CanonicalWeights forms;
      for (const auto &[point, bucket] : weights.byPoint) {
        if (bucket.forms.empty()) {
          const auto [formula, member] = bucket.first;
          MARBLE_CHECK_OK(canonicalize(formula, member, forms));
        } else {
          for (const auto &[form, member] : bucket.forms) {
            const auto [known, inserted] = forms.try_emplace(form, member);
            if (!inserted) {
              graph.merge(known->second, member);
            }
          }
        }
      }
      weights.withoutPoint.emplace(std::move(forms));
      weights.byPoint.clear();
    }
    MARBLE_CHECK_OK(canonicalize(body.formula, *cls, *weights.withoutPoint));
    weights.written.try_emplace(body.formula.value(), *cls);
  }
  return mlir::success();
}

} // namespace marble::saturate

namespace marble::saturate::exploration {

bool canReuseUnderTranspose(const normalize::Rule &rule) {
  using ::marble::declaration::detail::NodeId;
  using ::marble::declaration::detail::Operation;
  using ::marble::declaration::detail::RuleIdentity;
  using ::marble::declaration::detail::Sort;

  // A match that only reads these operations has no distinguished coordinate.
  // Axis-group operations use the subject's original axis order in both views.
  static constexpr std::array preservesTranspose{
      Operation::integer,
      Operation::wildcard,
      Operation::truth,
      Operation::slot,
      Operation::eachSlot,
      Operation::anySlot,
      Operation::noIndex,
      Operation::anyIndex,
      Operation::add,
      Operation::subtract,
      Operation::multiply,
      Operation::kronecker,
      Operation::eachGroup,
      Operation::scaleMatrix,
      Operation::equal,
      Operation::unequal,
      Operation::less,
      Operation::atMost,
      Operation::greater,
      Operation::atLeast,
      Operation::conjunction,
      Operation::disjunction,
      Operation::negation,
      Operation::bracket,
      Operation::size,
      Operation::sum,
      Operation::product,
      Operation::asWritten,
      Operation::comprehension,
      Operation::pattern,
      Operation::splitIntoAxisGroups,
      Operation::axisGroupsInOrder,
      Operation::kroneckerByAxisGroups,
  };
  llvm::SmallDenseSet<const normalize::Rule *, 4> checked;
  llvm::SmallVector<const normalize::Rule *, 4> rules{&rule};
  while (!rules.empty()) {
    const auto *candidate = rules.pop_back_val();
    if (!checked.insert(candidate).second) {
      continue;
    }
    const auto *header = candidate->selfContainedTerms ? candidate->selfContainedTerms() : nullptr;
    if (!header || header->issue()) {
      return false;
    }
    llvm::SmallDenseSet<std::size_t, 16> seen;
    llvm::SmallVector<NodeId, 16> pending;
    for (const auto &alternative : header->cases()) {
      pending.append({alternative.left, alternative.right, alternative.condition});
    }
    while (!pending.empty()) {
      const auto next = pending.pop_back_val();
      if (!seen.insert(next.position).second) {
        continue;
      }
      const auto *node = header->arena().find(next);
      if (!node) {
        return false;
      }
      const auto operation = node->operation;
      if (operation == Operation::applies || operation == Operation::rewrittenBy) {
        if (!node->rule) {
          return false;
        }
        rules.push_back(static_cast<const RuleIdentity *>(node->rule)->target());
      } else if (!llvm::is_contained(preservesTranspose, operation) ||
                 ((operation == Operation::multiply || operation == Operation::product) &&
                  node->sort == Sort::matrix)) {
        return false;
      }
      llvm::append_range(pending, header->arena().operands(*node));
    }
  }
  return true;
}

} // namespace marble::saturate::exploration
