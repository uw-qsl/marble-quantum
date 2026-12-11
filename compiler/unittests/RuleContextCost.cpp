#include "RuleContextLedger.h"
#include "RuleExamples.h"

#include "Normalize/Declarations/Matching.h"
#include "Normalize/Rule.h"
#include "Normalize/RuleAction.h"
#include "Saturate/Explore.h"
#include "Saturate/Stencil.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/compiler/Report.h"
#include "marble/math/CompactViews.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringExtras.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace marble::normalize::testing {
namespace {

enum class Context : std::uint8_t { row, column, constant };

std::string_view describe(Context context) {
  switch (context) {
  case Context::row:
    return "factors that read only the row";
  case Context::column:
    return "factors that read only the column";
  case Context::constant:
    return "factors that read no index";
  }
  return {};
}

// The `count` factors of one kind padded into `comp`'s entry, each distinct: its row's or column's first axis (the
// other side where `transposed`), or the parameter n, plus 17, 18, ...
mlir::FailureOr<std::vector<math::ExprId>> padding(Build &build, const Term &comp, Context context, unsigned count,
                                                   bool transposed = false) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK, and axis is set in both branches
  auto &queries = build.queries();
  std::optional<math::ExprId> axis;
  if (context == Context::constant) {
    MARBLE_CHECK(parameter, queries.answered(math::parse_formula(queries.formulas(), "n")));
    axis = *parameter;
  } else {
    const bool row = (context == Context::row) != transposed;
    const auto shape = row ? comp.type.getRows() : comp.type.getCols();
    const auto axes = shape.getSizes().size();
    if (axes == 0)
      return std::vector<math::ExprId>{};
    MARBLE_CHECK(variable, build.variableAxis(row ? comp.row : comp.col, 0, axes));
    axis = *variable;
  }
  std::vector<math::ExprId> factors;
  for (unsigned index = 0; index < count; ++index) {
    MARBLE_CHECK(offset, build.integer(index + 17));
    MARBLE_CHECK(factor, build.sum({*axis, *offset}));
    factors.push_back(*factor);
  }
  return factors;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Every comprehension of `subject` with its entry multiplied by `count` distinct factors of one kind.
mlir::FailureOr<TermId> padded(Build &build, TermId subject, Context context, unsigned count) {
  using Frame = TraversalFrame<TermId, mlir::FailureOr<TermId>>;
  llvm::DenseMap<TermId, TermId> done;
  return Frame::run(subject, [&](TermId id) -> Frame {
    if (const auto it = done.find(id); it != done.end())
      co_return it->second;
    Term term = build.terms().at(id);
    for (auto &operand : term.operands) {
      MARBLE_CO_CHECK(part, co_await operand);
      operand = *part;
    }
    if (term.kind == Kind::comp) {
      MARBLE_CO_CHECK(factors, padding(build, term, context, count));
      if (!factors->empty()) {
        factors->insert(factors->begin(), term.formula);
        MARBLE_CO_CHECK(entry, build.product(*factors));
        term.formula = *entry;
      }
    }
    MARBLE_CO_CHECK(result, build.terms().make(std::move(term)));
    done.try_emplace(id, *result);
    co_return *result;
  });
}

// Whether some summand of `comp`'s entry has one of the padded factors among its factors, in either orientation.
mlir::FailureOr<bool> holdsAPad(Build &build, const Term &comp, Context context, unsigned count) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  auto &queries = build.queries();
  MARBLE_CHECK(summands, queries.summands(comp.formula));
  for (const bool transposed : {false, true}) {
    MARBLE_CHECK(pads, padding(build, comp, context, count, transposed));
    for (const auto summand : *summands) {
      MARBLE_CHECK(factors, queries.answered(math::compact_factors(queries.context(), queries.formulas(), summand)));
      if (llvm::any_of(*pads, [&](math::ExprId pad) { return llvm::is_contained(*factors, pad); }))
        return true;
    }
  }
  return false;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// How the entries of `subject` read the row and the column: for each comprehension, each summand as the readings of its
// factors (closed, row only, column only, both), sorted. Matches of one shape meet the same extractions and splits, so
// the padded factors fare alike in them.
mlir::FailureOr<std::string> readingShape(const Build &build, TermId subject) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  auto &queries = build.queries();
  std::vector<std::string> comprehensions;
  llvm::SmallVector<TermId> stack{subject};
  llvm::DenseSet<std::uint32_t> visited;
  while (!stack.empty()) {
    const auto id = stack.pop_back_val();
    if (!visited.insert(id.value).second)
      continue;
    const Term term = build.terms().at(id);
    llvm::append_range(stack, term.operands);
    if (term.kind != Kind::comp)
      continue;
    MARBLE_CHECK(summands, queries.summands(term.formula));
    std::vector<std::string> readings;
    for (const auto summand : *summands) {
      MARBLE_CHECK(factors, queries.answered(math::compact_factors(queries.context(), queries.formulas(), summand)));
      std::string factorReadings;
      for (const auto factor : *factors) {
        MARBLE_CHECK(reading, queries.reading(term, {}, factor));
        factorReadings += static_cast<char>('0' + std::to_underlying(*reading));
      }
      marble::sort(factorReadings);
      readings.push_back(std::move(factorReadings));
    }
    marble::sort(readings);
    comprehensions.push_back(llvm::join(readings, "+"));
  }
  marble::sort(comprehensions);
  return llvm::join(comprehensions, " ");
  // NOLINTEND(bugprone-unchecked-optional-access)
}

enum class Carry : std::uint8_t {
  notMatched,  // the rule does not match the padded subject
  takenApart,  // it matches, and no comprehension of its right side holds a padded factor unchanged
  byReference, // it keeps them only in comprehensions of the subject, which it does not write again
  writtenAgain // some comprehension it writes holds one of them, unchanged
};

struct Carried {
  Carry carry = Carry::notMatched;
  std::string placeholder;
  unsigned copies = 0; // the comprehensions of the right side that hold a padded factor unchanged
};

// What the rule does with the padded factors, over every application to the padded subject `input`: whether some
// comprehension a right side writes holds one of them unchanged (the context copied, to be measured), and which
// placeholder holds them: one of that right side, else one of the left side (a right side computed from it, as a
// substitution is), else none (the framework writes them, beside a formula the rule rewrites).
void carried(Build &build, Driver &driver, const RegisteredRule &rule, TermId input, Context context, unsigned count,
             Carried &out) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  auto &queries = build.queries();
  const auto reduce = [&](TermId term, const Env &env) { return driver.normal(term, env, ReductionOf::alternative); };
  declaration::Scope scope{
      .queries = queries, .term = input, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
  const auto found = rule.find(scope);
  ASSERT_TRUE(mlir::succeeded(found));
  llvm::DenseSet<std::uint32_t> pads;
  llvm::DenseSet<std::uint32_t> ownTerms;
  {
    llvm::SmallVector<TermId> stack{input};
    while (!stack.empty()) {
      const auto id = stack.pop_back_val();
      if (!ownTerms.insert(id.value).second)
        continue;
      const Term term = build.terms().at(id);
      llvm::append_range(stack, term.operands);
      if (term.kind == Kind::comp && pads.empty()) {
        const auto made = padding(build, term, context, count);
        ASSERT_TRUE(mlir::succeeded(made));
        for (const auto pad : *made)
          pads.insert(pad.value());
      }
    }
  }
  const auto holds = [&](const declaration::Expression &placeholder) {
    llvm::DenseSet<std::uint32_t> held;
    for (const auto &value : placeholder.boundFormulas()) {
      held.insert(value.value.value());
      if (const auto factors = math::compact_factors(queries.context(), queries.formulas(), value.value))
        for (const auto factor : *factors)
          held.insert(factor.value());
    }
    return !pads.empty() && llvm::all_of(pads, [&](std::uint32_t pad) { return held.contains(pad); });
  };
  for (const auto &redex : *found) {
    if (redex.patternRefusal)
      continue;
    if (out.carry == Carry::notMatched)
      out.carry = Carry::takenApart;
    // The right side as a compilation writes it: a writer that fails fails the property, as it fails the compilation.
    const auto right = builtAsTheyStand(queries, redex, declaration::writeRightSide(build, redex, {}));
    ASSERT_TRUE(mlir::succeeded(right)) << rule.name << " could not write its right side on "
                                        << text(build.terms(), input);
    unsigned copies = 0;
    bool kept = false;
    llvm::SmallVector<TermId> stack{*right};
    llvm::DenseSet<std::uint32_t> visited;
    while (!stack.empty()) {
      const auto id = stack.pop_back_val();
      if (!visited.insert(id.value).second)
        continue;
      const Term term = build.terms().at(id);
      llvm::append_range(stack, term.operands);
      if (term.kind != Kind::comp)
        continue;
      const auto held = holdsAPad(build, term, context, count);
      ASSERT_TRUE(mlir::succeeded(held));
      if (*held && ownTerms.contains(id.value))
        kept = true;
      else if (*held)
        ++copies;
    }
    if (copies == 0) {
      if (kept)
        out.carry = Carry::byReference;
      continue;
    }
    out.carry = Carry::writtenAgain;
    out.copies = copies;
    std::string holder;
    ASSERT_TRUE(mlir::succeeded(redex.readRight(
        queries, {}, redex.operands, [&](const declaration::Matrix &matrix, const declaration::Scope &) {
          holder = boundHolder(queries, declaration::FrameworkAccess::expression(matrix), holds, rule.form);
          return mlir::success();
        })));
    if (holder.empty() && rule.holder) {
      declaration::Scope left{
          .queries = queries, .term = input, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
      holder = rule.holder(left, holds);
    }
    out.placeholder = holder;
    return;
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// One compilation's exploration of `source` in a context of its own, so that no memo of another run is shared:
// with every rule, or with `rule` left out (an exploration rule by name, a reduction rule's applications skipped).
void explored(const std::string &source, const RegisteredRule &rule, bool withRule, ExploredCounts &counted) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows a MARBLE_CHECK or an ASSERT_TRUE on the value
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.getOrLoadDialect<MarbleDialect>();
  const bool reduction = rule.family == "Reduction";
  if (!withRule && reduction) {
    context.registerActionHandler([&](llvm::function_ref<void()> apply, const mlir::tracing::Action &action) {
      if (!llvm::isa<RuleApplication>(action) || action.getTag() != llvm::StringRef(rule.name))
        apply();
    });
  }
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  ASSERT_TRUE(module) << source;
  const auto program = *module->getOps<ProgramOp>().begin();
  const auto &meter = MarbleDialect::of(&context).math();
  meter.settle_work();
  const auto before = meter.work_spent();
  auto seeded = saturate::seed(program, {});
  ASSERT_TRUE(mlir::succeeded(seeded)) << source;
  std::set<std::string> excluded;
  if (!withRule && !reduction)
    excluded.insert(std::string(rule.name));
  compiler::Report report;
  ASSERT_TRUE(mlir::succeeded(saturate::explore(**seeded, excluded, report))) << source;
  meter.settle_work();
  counted.classes = static_cast<std::int64_t>((*seeded)->graph->classes().size());
  counted.nodes = static_cast<std::int64_t>((*seeded)->graph->nodeCount());
  counted.steps = static_cast<std::int64_t>(meter.work_spent() - before);
  counted.stopped = report.explorationStopped.has_value() || !report.explorationNotFinished.empty();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// The explorations of `subject` padded with the counts of the ladder's `rungs`, with the rule and without it.
void explorationsOfLadder(Build &build, ProgramOp program, const RegisteredRule &rule, TermId subject, Context context,
                          std::initializer_list<std::size_t> rungs, Ladder &withRule, Ladder &withoutRule) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  for (const auto rung : rungs) {
    const auto input = padded(build, subject, context, kPaddedCounts[rung]);
    ASSERT_TRUE(mlir::succeeded(input));
    const auto copy = programReturning(build.terms(), program, *input);
    ASSERT_TRUE(mlir::succeeded(copy));
    std::string source;
    llvm::raw_string_ostream stream(source);
    (**copy)->print(stream);
    ASSERT_NO_FATAL_FAILURE(explored(source, rule, true, withRule[rung]));
    ASSERT_NO_FATAL_FAILURE(explored(source, rule, false, withoutRule[rung]));
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// The factors the rule is first applied to, to see what it does with them.
constexpr unsigned kProbedCount = 4;

std::string contextFailure(const RegisteredRule &rule, Context context, const Carried &carry,
                           const ContextGrowth &growth, std::string_view example) {
  std::string carrier;
  std::string remedy;
  if (carry.carry == Carry::notMatched) {
    carrier = std::format("{} does not match a comprehension that holds {}, yet the work it adds grows with them: it "
                          "applies to a piece that still holds them.",
                          rule.name, describe(context));
    remedy = "Narrow its left side so that it matches only once these terms are taken out of the piece.";
  } else if (carry.placeholder.empty()) {
    carrier = std::format("{} writes {} again, unchanged, in a comprehension of its right side, and no formula "
                          "placeholder of its left side takes them: they come with the formula or the matrix it "
                          "rewrites.",
                          rule.name, describe(context));
    remedy = "Match only where these terms are already taken out. Where the framework writes them (beside a formula "
             "the rule rewrites), the header has nothing to narrow: report this failure.";
  } else {
    carrier = std::format("{} writes {} again, unchanged, in a comprehension of its right side. Its placeholder {} "
                          "takes them, and the other rules take them apart again on each copy.",
                          rule.name, describe(context), carry.placeholder);
    remedy = carry.placeholder.starts_with("Each<")
                 ? "Give that placeholder the requirements reads(row) and reads(column): terms that read only the "
                   "row, only the column or neither are then taken out first, and the e-graph carries the result into "
                   "every product that holds the comprehension."
                 : "Match only the part the rule changes, beside an Each<Formula> whose terms read both the row and "
                   "the column (reads(row), reads(column)): the other terms are then taken out first, and the e-graph "
                   "carries the result into every product that holds the comprehension.";
  }
  return std::format("Context cost failed. Write the smallest match: context the rule does not change is not part of "
                     "it.\n{}\n{}\nWork the rule adds at 8, 16, 32 such factors: {} (upper-half order {:.2f}, of "
                     "the work or of what each doubling of the factors adds to it; flat is an order of at most 0.25, "
                     "or at most five steps more at 32 than at 8).\nWith two of them: {}",
                     carrier, remedy, growth.table, growth.order, example);
}

std::string stopFailure(const RegisteredRule &rule, Context context, const ContextGrowth &growth,
                        std::string_view example) {
  return std::format("Context cost failed: an exploration stopped before its fixpoint with {} padded into a match of "
                     "{}, so its cost there is not known. A stop is never a known context cost: find why the "
                     "exploration does not finish.\nWork the rule adds at 8, 16, 32 such factors: {}.\nWith two of "
                     "them: {}",
                     describe(context), rule.name, growth.table, example);
}

} // namespace

void checkContextCost(Build &build, Driver &driver, ProgramOp program, const RegisteredRule &rule,
                      llvm::ArrayRef<TermId> matched) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  ASSERT_FALSE(matched.empty());
  // The matches as a compilation reads them: each distinct written form once (the generated spellings of one subject
  // are written alike before any rule sees them). A generated match the language refuses (an equality between an
  // Index and a Value, kept among the subjects to test right sides on boundary inputs) is no program to compile.
  llvm::SmallVector<TermId> programs;
  llvm::DenseSet<TermId> written;
  for (const auto subject : matched) {
    if (equalityErrorIn(build, subject))
      continue;
    const auto form = driver.written(subject, {});
    ASSERT_TRUE(mlir::succeeded(form)) << text(build.terms(), subject);
    if (written.insert(*form).second)
      programs.push_back(*form);
  }
  ASSERT_FALSE(programs.empty()) << "No generated match of " << rule.name
                                 << " is a program the language accepts: check the left side and when().";
  KnownContextCosts known(rule.family, rule.name, contextCostRows());
  for (const auto context : {Context::row, Context::column, Context::constant}) {
    SCOPED_TRACE(describe(context));
    // Every generated match is read, and each distinct way one carries the padded factors is measured: a rule that
    // writes them again in any comprehension, or does not match them at all (it may still meet them in a piece
    // another rule makes), may add work that grows with them. One that takes them apart (its linear work is
    // LinearWork's to check) or keeps them only in comprehensions it does not write again copies nothing. A way of
    // carrying them is what the rule does (copies them, or does not match), the placeholder that holds them, the
    // number of comprehensions it writes them in, and the match's reading shape. The first match whose cost grows or
    // whose exploration stops is the verdict.
    ContextVerdict verdict;
    std::set<std::string> carriedAlike;
    for (const auto subject : programs) {
      SCOPED_TRACE(text(build.terms(), subject));
      const auto probe = padded(build, subject, context, kProbedCount);
      ASSERT_TRUE(mlir::succeeded(probe));
      Carried carry;
      ASSERT_NO_FATAL_FAILURE(carried(build, driver, rule, *probe, context, kProbedCount, carry));
      if (carry.carry == Carry::takenApart || carry.carry == Carry::byReference)
        continue;
      const auto placeholder = llvm::StringRef(carry.placeholder).split(" (here ").first;
      const auto shape = readingShape(build, subject);
      ASSERT_TRUE(mlir::succeeded(shape));
      if (!carriedAlike
               .insert(
                   std::format("{} {} {} {}", std::to_underlying(carry.carry), placeholder.str(), carry.copies, *shape))
               .second)
        continue;
      // The middle and top rungs first: where the work the rule adds is no more at the top than at the middle, beyond
      // rounding, it is flat. Elsewhere the rung between them is measured too, and the verdict reads all three: the
      // order of what each doubling of the factors adds is not hidden by a part that does not grow with them.
      Ladder withRule{};
      Ladder withoutRule{};
      ASSERT_NO_FATAL_FAILURE(explorationsOfLadder(build, program, rule, subject, context,
                                                   {0, kPaddedCounts.size() - 1}, withRule, withoutRule));
      if (!mayGrow(withRule, withoutRule))
        continue;
      ASSERT_NO_FATAL_FAILURE(explorationsOfLadder(build, program, rule, subject, context, {1}, withRule, withoutRule));
      const auto growth = contextGrowth(withRule, withoutRule);
      if (!growth.stopped && !growth.grows)
        continue;
      const auto example = padded(build, subject, context, 2);
      ASSERT_TRUE(mlir::succeeded(example));
      if (growth.stopped)
        verdict.stop = stopFailure(rule, context, growth, text(build.terms(), *example));
      else
        verdict.growth = contextFailure(rule, context, carry, growth, text(build.terms(), *example));
      const auto carrier = carry.carry == Carry::notMatched ? std::string("not matched")
                           : carry.placeholder.empty()      ? std::string("written again by no formula placeholder")
                                                            : "written again by " + carry.placeholder;
      ::testing::Test::RecordProperty(std::format("context {}", describe(context)),
                                      std::format("{}, {}: {}; order {:.2f}; match {}",
                                                  growth.stopped ? "stopped" : "grows", carrier, growth.table,
                                                  growth.order, text(build.terms(), subject)));
      break;
    }
    if (!verdict.stop && !verdict.growth)
      ::testing::Test::RecordProperty(
          std::format("context {}", describe(context)),
          std::format("flat in {} ways of carrying them over {} matches", carriedAlike.size(), programs.size()));
    known.observe(describe(context), verdict);
  }
  known.finish();
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace marble::normalize::testing
