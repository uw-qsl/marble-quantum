#include "RuleExamples.h"

#include "Normalize/Transfer.h"
#include "Saturate/Explore.h"
#include "Saturate/Stencil.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/compiler/Report.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

#include <gtest/gtest.h>

#include <cmath>

namespace marble::normalize::testing {
namespace {

// Rename every comprehension locally. Even repeated instances with identical scalar
// entries then occupy distinct written matrix nodes, and all family references stay in scope.
mlir::FailureOr<TermId> namedInstance(Build &build, TermId root, unsigned place) {
  using Frame = TraversalFrame<TermId, mlir::FailureOr<TermId>>;
  llvm::DenseMap<TermId, TermId> done;
  return Frame::run(root, [&](TermId id) -> Frame {
    if (const auto it = done.find(id); it != done.end())
      co_return it->second;
    Term term = build.terms().at(id);
    for (auto &operand : term.operands) {
      MARBLE_CO_CHECK(part, co_await operand);
      operand = *part;
    }
    if (term.kind == Kind::comp) {
      const auto assign = [&](std::string &coordinate) -> mlir::FailureOr<math::Substitution> {
        const auto old = coordinate;
        coordinate = std::format("{}Site{}", old, place);
        MARBLE_CHECK(variable, build.variable(coordinate));
        return math::Substitution{.name = old, .image = *variable};
      };
      MARBLE_CO_CHECK(row, assign(term.row));
      MARBLE_CO_CHECK(column, assign(term.col));
      MARBLE_CO_CHECK(formula, build.queries().answered(math::substitute(build.queries().formulas(), term.formula,
                                                                         std::array{*row, *column})));
      term.formula = *formula;
    }
    MARBLE_CO_CHECK(result, build.terms().make(std::move(term)));
    done.try_emplace(id, *result);
    co_return *result;
  });
}

// Keep the original lhs at each place. A distinct closed offset distinguishes the
// summands. For a Boolean connective also nest it in itself, as in a many-way condition.
mlir::FailureOr<TermId> occurrences(Build &build, TermId subject, unsigned count, Repetition repetition) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  const auto &term = build.terms().at(subject);
  llvm::SmallVector<TermId> matrices;
  std::vector<math::ExprId> factors;
  auto &formulas = build.queries().formulas();
  for (unsigned index = 0; index < count; ++index) {
    MARBLE_CHECK(tag, build.integer(index + 1));
    if (term.kind == Kind::comp && repetition != Repetition::matrixSum) {
      if (repetition == Repetition::nestedCondition) {
        const auto op = math::node(formulas, term.formula).op;
        if (op != math::FormulaOp::logical_or && op != math::FormulaOp::logical_and)
          return subject;
        // The extra comparison makes the siblings distinct without changing the
        // inner lhs or the connective's Boolean operand sort.
        MARBLE_CHECK(axis, build.variable(term.row));
        MARBLE_CHECK(guard, build.pin(*axis, *tag));
        MARBLE_CHECK(part, build.formula({.op = op, .args = {term.formula, *guard}}));
        if (factors.empty())
          factors.push_back(*part);
        else {
          MARBLE_CHECK(combined, build.formula({.op = op, .args = {factors.back(), *part}}));
          factors.back() = *combined;
        }
      } else {
        if (math::is_bracket(math::node(formulas, term.formula).op)) {
          MARBLE_CHECK(axis, build.variable(term.row));
          MARBLE_CHECK(shift, build.sum({*axis, *tag}));
          const std::array replace{math::Substitution{.name = term.row, .image = *shift}};
          MARBLE_CHECK(part, build.queries().answered(math::substitute(formulas, term.formula, replace)));
          factors.push_back(*part);
        } else {
          MARBLE_CHECK(part, build.product({*tag, term.formula}));
          factors.push_back(*part);
        }
      }
    } else {
      MARBLE_CHECK(instance, namedInstance(build, subject, index));
      matrices.push_back(*instance);
    }
  }
  if (!matrices.empty())
    return build.join(Kind::add, term.type, matrices);
  const bool product = math::is_bracket(math::node(formulas, term.formula).op);
  MARBLE_CHECK(entry, product ? build.product(factors) : build.sum(factors));
  return build.comp(term.type, term.row, term.col, *entry);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

struct Work {
  std::uint64_t steps;
  std::uint64_t operands;
  std::size_t nodes;
};

// Measure only the rule, after the test has built the input. Use fresh queries and a
// fresh graph on each rung. The production exploration driver follows all published
// alternatives; reduction rules use their bound match and writer at every input node.
void measure(ProgramOp prototype, const RegisteredRule &rule, unsigned count, Repetition repetition, Work &work) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  const mlir::OwningOpRef<ProgramOp> copy = mlir::cast<ProgramOp>(prototype->clone());
  auto seeded = saturate::seed(*copy, {});
  ASSERT_TRUE(mlir::succeeded(seeded));
  auto &seed = **seeded;
  const auto imported = importTerm(*seed.terms, (*copy).getBody().front().getTerminator()->getOperand(0));
  ASSERT_TRUE(mlir::succeeded(imported));
  const auto subject = occurrences(*seed.build, *imported, count, repetition);
  ASSERT_TRUE(mlir::succeeded(subject));
  seed.graph = std::make_unique<saturate::EGraph>(*seed.terms);
  seed.written = *subject;
  seed.normal = *subject;
  seed.root = seed.graph->add(*subject, {});
  seed.writtenNodeCount = seed.graph->nodeCount();
  const auto &meter = seed.queries->context();
  meter.settle_work();
  const auto initial = meter.work_spent();
  const auto operands = seed.terms->operandsBuilt();
  if (rule.family == "Reduction") {
    const auto reduce = [&](TermId term, const Env &env) {
      return seed.driver->normal(term, env, ReductionOf::alternative);
    };
    for (std::size_t index = 0; index < seed.writtenNodeCount; ++index) {
      const auto node = seed.graph->node({static_cast<std::uint32_t>(index)});
      declaration::Scope scope{.queries = *seed.queries,
                               .term = node.term,
                               .env = node.scope,
                               .reduce = reduce,
                               .projectFormula = saturate::matchPeriodicSum};
      const auto matches = rule.find(scope);
      ASSERT_TRUE(mlir::succeeded(matches));
      for (const auto &match : *matches) {
        if (!match.patternRefusal) {
          const auto right = declaration::writeRightSide(*seed.build, match, node.scope);
          ASSERT_TRUE(mlir::succeeded(right) && right->term);
          seed.graph->add(*right->term, node.scope);
        }
      }
    }
  } else {
    compiler::Report report;
    const auto names = saturate::explorationRuleNames();
    std::set<std::string> excluded(names.begin(), names.end());
    excluded.erase(std::string(rule.name));
    const auto closed = saturate::explore(seed, excluded, report);
    ASSERT_TRUE(mlir::succeeded(closed));
    ASSERT_FALSE(report.explorationStopped || !report.explorationNotFinished.empty())
        << "Linear work failed. Generate one alternative per occurrence and guard against splitting its subsets.";
  }
  meter.settle_work();
  work = {.steps = meter.work_spent() - initial,
          .operands = seed.terms->operandsBuilt() - operands,
          .nodes = seed.graph->nodeCount()};
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace

void checkRuleWork(ProgramOp program, const RegisteredRule &rule, Repetition repetition) {
  constexpr std::array counts{8U, 16U, 32U, 64U, 128U};
  std::array<Work, counts.size()> measured{};
  for (const auto [i, count] : llvm::enumerate(counts)) {
    SCOPED_TRACE(count);
    ASSERT_NO_FATAL_FAILURE(measure(program, rule, count, repetition, measured[i]));
    ::testing::Test::RecordProperty(std::format("{}_{}",
                                                repetition == Repetition::nestedCondition ? "nested"
                                                : repetition == Repetition::matrixSum     ? "sum"
                                                                                          : "occurrences",
                                                count),
                                    std::format("{} steps, {} built operands, {} nodes", measured[i].steps,
                                                measured[i].operands, measured[i].nodes));
  }
  const auto check = [&](auto field, std::string_view what) {
    const auto cost = [&](std::size_t i) {
      return static_cast<double>(std::max<std::uint64_t>(1, measured[i].*field));
    };
    // Least-squares slope on the three equally spaced upper log-rungs (32, 64, 128).
    const auto slope = std::log2(cost(4) / cost(2)) / 2;
    EXPECT_LE(slope, 1.1)
        << "Linear work failed. Generate one alternative per occurrence and guard against splitting its subsets. "
        << what << " at 32, 64, 128 occurrences: " << cost(2) << ", " << cost(3) << ", " << cost(4);
  };
  check(&Work::steps, "Math steps");
  check(&Work::operands, "Built operands");
  check(&Work::nodes, "Graph nodes");
}

} // namespace marble::normalize::testing
