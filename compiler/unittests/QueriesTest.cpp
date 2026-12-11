// The normalization's questions (Normalize/Queries.h): a dev check's allowance saturates where a budget sets
// normalized near 2^64 (the terms made plus the budget wrapped to a few terms). And index-map extraction's invariant
// (Normalize/IndexMaps.cpp): a right side whose rest still reads the side is an error, never a capture. And the measure
// (Normalize/Measure.h) reads a conditional with a branch 0 as the rules do, as its product, and a sign's exponent as
// the exponential split does, through a modulus even at every size.

#include <array>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "Normalize/Build.h"
#include "Normalize/Measure.h"
#include "Normalize/OneRule.h"
#include "Normalize/Queries.h"
#include "Normalize/RuleBuilds.h"
#include "Normalize/RuleReads.h"
#include "Normalize/Transfer.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/BudgetStops.h"

namespace marble::normalize {
namespace {

TEST(QueriesTest, SharedScalarViewsKeepMultiplicitiesCompact) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  const auto subject = importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue());
  ASSERT_TRUE(mlir::succeeded(subject));
  std::optional<Queries> queries = Queries::of(program, terms, true);
  ASSERT_TRUE(queries);
  auto &formulas = queries->formulas();
  Build build(*queries);
  const auto leaf = math::parse_formula(formulas, "$i + 2");
  const auto gate = math::parse_formula(formulas, "[$i >= 0]");
  const auto zero = build.integer(0);
  ASSERT_TRUE(leaf && gate && mlir::succeeded(zero));
  auto product = *leaf;
  auto sum = *leaf;
  std::optional<std::pair<std::size_t, std::size_t>> previous;
  for (unsigned depth = 1; depth <= 16; ++depth) {
    const auto squared = build.formula({.op = math::FormulaOp::mul, .args = {product, product}});
    const auto doubled = build.formula({.op = math::FormulaOp::add, .args = {sum, sum}});
    ASSERT_TRUE(mlir::succeeded(squared) && mlir::succeeded(doubled));
    const auto kept = build.formula({.op = math::FormulaOp::conditional, .args = {*gate, *squared, *zero}});
    const auto upOne = build.formula({.op = math::FormulaOp::sub, .args = {*doubled, *leaf}});
    ASSERT_TRUE(mlir::succeeded(kept) && mlir::succeeded(upOne));
    product = *kept;
    sum = *upOne;
    if (depth != 2 && depth != 4 && depth != 8 && depth != 16) {
      continue;
    }
    SCOPED_TRACE(depth);
    const std::optional<std::vector<math::ExprId>> factors = queries->factors(terms.at(*subject), {}, product);
    const std::optional<std::vector<math::ExprId>> summands = queries->summands(sum);
    ASSERT_TRUE(factors && summands);
    ASSERT_FALSE(factors->empty());
    ASSERT_FALSE(summands->empty());
    if (previous && depth >= 8) {
      EXPECT_LE(factors->size(), 2.2 * previous->first);
      EXPECT_LE(summands->size(), 2.2 * previous->second);
    }
    previous = {factors->size(), summands->size()};
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(QueriesTest, TheCheckAllowanceUsesItsOwnTermsAllowance) {
  mlir::MLIRContext context;
  auto *dialect = context.getOrLoadDialect<MarbleDialect>();
  ASSERT_TRUE(mlir::succeeded(dialect->setBudget(math::Budget{.compilation_steps = 1'000})));
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                                                                                     &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  ASSERT_TRUE(
      mlir::succeeded(importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue())));
  std::optional<Queries> queries = Queries::of(program, terms, true);
  ASSERT_TRUE(queries.has_value());
  EXPECT_EQ(queries->checkAllowance(), terms.size() + kDevelopmentCheckTerms);
}

TEST(QueriesTest, ADevelopmentCheckDoesNotEmitTermBudgetErrors) {
  mlir::MLIRContext context;
  auto *dialect = context.getOrLoadDialect<MarbleDialect>();
  const mlir::Location loc = mlir::UnknownLoc::get(&context);
  Terms terms(loc);
  auto core = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
    marble.return %0 : !marble.matrix<["2"], ["2"]>
  })mb",
                                                      &context);
  ASSERT_TRUE(core);
  auto program = *core->getOps<ProgramOp>().begin();
  const auto value = mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue();
  std::vector<std::string> messages;
  const mlir::ScopedDiagnosticHandler collect(&context, [&](mlir::Diagnostic &diagnostic) {
    messages.push_back(diagnostic.str());
    return mlir::success();
  });
  auto &meter = dialect->math();
  {
    const math::MeterScope check(meter, math::ScopeKind::check, 0);
    EXPECT_TRUE(mlir::failed(terms.chargeOperands(math::kStepOps)));
  }
  {
    const math::MeterScope check(meter, math::ScopeKind::check, 0);
    EXPECT_FALSE(meter.spend_ops(math::SaturatingCount(math::kStepOps), "a step past the check's").has_value());
    EXPECT_TRUE(mlir::failed(importTerm(terms, value)));
  }
  EXPECT_TRUE(messages.empty());
  EXPECT_FALSE(meter.meter_refused());
  EXPECT_TRUE(mlir::succeeded(importTerm(terms, value)));
}

// A refusal at zero steps and a contradiction in the candidate can occur independently, in either order.
TEST(QueriesTest, OptionalWorkPreservesACompilerFaultAlongsideABudgetCut) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
    marble.return %0 : !marble.matrix<["2"], ["2"]>
  })mb",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  std::optional<Queries> queries = Queries::of(program, terms, true);
  ASSERT_TRUE(queries.has_value());
  std::vector<std::string> messages;
  const mlir::ScopedDiagnosticHandler collect(&context, [&](mlir::Diagnostic &d) {
    messages.push_back(d.str());
    return mlir::success();
  });
  for (const bool throughMathAnswer : {false, true}) {
    for (const math::ScopeKind kind :
         {math::ScopeKind::attempt, math::ScopeKind::decision, math::ScopeKind::check, math::ScopeKind::pricing,
          math::ScopeKind::certificate, math::ScopeKind::circuit}) {
      for (const bool fault : {false, true}) {
        for (const bool cutFirst : {false, true}) {
          SCOPED_TRACE(::testing::Message() << "scope " << static_cast<int>(kind) << ", fault " << fault
                                            << ", budget first " << cutFirst << ", math answer " << throughMathAnswer);
          messages.clear();
          std::optional<math::Error> cut;
          const auto exhaust = [&] {
            EXPECT_FALSE(queries->context()
                             .spend_ops(math::SaturatingCount::pastAnyBudget(), "exhausting optional work")
                             .has_value());
          };
          math::MeterAllowance allowance(kind, 0);
          const auto result = queries->optionalWork(
              allowance,
              [&] {
                if (cutFirst) {
                  exhaust();
                }
                if (fault) {
                  const auto error = math::internal_error("Expected 1 entry, found 0");
                  if (throughMathAnswer) {
                    EXPECT_TRUE(mlir::failed(queries->answered(std::expected<int, math::Error>(error))));
                  } else {
                    (void)reportInternalError(program.getLoc(), "checking a candidate", error.error());
                  }
                }
                if (!cutFirst) {
                  exhaust();
                }
                return mlir::failure();
              },
              cut);
          EXPECT_EQ(mlir::failed(result), fault);
          EXPECT_EQ(cut.has_value(), !fault);
          EXPECT_EQ(messages.size(), fault ? 1U : 0U);
          if (fault && messages.size() == 1) {
            EXPECT_NE(messages.front().find("Expected 1 entry, found 0"), std::string::npos);
          }
        }
      }
    }
  }
}

TEST(QueriesTest, AReturnedDecisionCutKeepsItsRemedyAndLeavesTheMeterUsable) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
    marble.return %0 : !marble.matrix<["2"], ["2"]>
  })mb",
                                                        &context);
  ASSERT_TRUE(module);
  ProgramOp program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  std::optional<Queries> made = Queries::of(program, terms, true);
  ASSERT_TRUE(made.has_value());
  Queries &queries = *made;
  std::vector<std::string> messages;
  const mlir::ScopedDiagnosticHandler collect(&context, [&](mlir::Diagnostic &d) {
    messages.push_back(d.str());
    return mlir::success();
  });
  for (const auto &[kind, setting] :
       {std::pair{math::ScopeKind::attempt, "attempt_steps"}, std::pair{math::ScopeKind::decision, "decision_steps"}}) {
    for (const bool fault : {false, true}) {
      SCOPED_TRACE(setting);
      math::BudgetStops::Causes causes;
      const math::BudgetStops stops(queries.context(), causes);
      std::optional<math::Error> cut;
      messages.clear();
      math::MeterAllowance allowance(math::ScopeKind::certificate, 2);
      const auto result = queries.optionalWork(
          allowance,
          [&] {
            auto answer = [&] {
              const math::MeterScope inner(queries.context(), kind, 0);
              return queries.context().spend_ops(math::SaturatingCount(math::kStepOps), "reading a proof");
            }();
            EXPECT_FALSE(answer);
            if (answer) {
              return mlir::failure();
            }
            EXPECT_FALSE(queries.context().meter_refused());
            EXPECT_TRUE(mlir::failed(
                queries.answered(std::expected<int, math::Error>(std::unexpected(std::move(answer).error())))));
            EXPECT_TRUE(
                queries.context().spend_ops(math::SaturatingCount(math::kStepOps), "reading a completed price"));
            if (fault) {
              return reportInternalError(terms.here(), "checking a proof", math::internal_error("a bad proof").error());
            }
            return mlir::failure();
          },
          cut);
      EXPECT_EQ(mlir::failed(result), fault);
      EXPECT_EQ(messages.size(), fault ? 1U : 0U);
      if (fault && messages.size() == 1) {
        EXPECT_NE(messages.front().find("a bad proof"), std::string::npos);
      }
      EXPECT_TRUE(causes.contains(setting));
      EXPECT_EQ(cut.has_value(), !fault);
      if (cut) {
        ASSERT_TRUE(cut->resource());
        EXPECT_EQ(cut->resource()->name, setting);
      }
    }
  }
}

// comp's parts, i + 1 and the i of 2·i: with i + 1 alone the rest reads i, which partsAreEveryRead says and
// buildIndexMap refuses; `said` what it says.
// NOLINTBEGIN(bugprone-unchecked-optional-access): each checked by MARBLE_CHECK
mlir::LogicalResult leavesARead(ProgramOp program, std::string &said) {
  Terms terms(program.getLoc());
  MARBLE_CHECK(t, importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue()));
  MARBLE_CHECK(asked, Queries::of(program, terms, true));
  Queries &queries = *asked;
  const Term comp = terms.at(*t);
  Build build(queries);
  MARBLE_CHECK(body, partsAsRead(queries, comp, {}));
  MARBLE_CHECK(parts, indexParts(queries, comp, {}, *body, math::Reading::row_only));
  EXPECT_EQ(parts->size(), 2U);
  // The part $i + 1, wherever the value order puts it: the other part, the axis $i, is read inside it too.
  const bool sumFirst = math::text(queries.formulas(), parts->front().expr) == "$i + 1";
  const IndexPart &first = sumFirst ? parts->front() : parts->back();
  const IndexPart &other = sumFirst ? parts->back() : parts->front();
  EXPECT_EQ(math::text(queries.formulas(), first.expr), "$i + 1");
  MARBLE_CHECK(one, partsAreEveryRead(queries, comp, {}, {first.expr}, comp.row));
  EXPECT_FALSE(*one);
  const std::array both = {first.expr, other.expr};
  MARBLE_CHECK(two, partsAreEveryRead(queries, comp, {}, both, comp.row));
  EXPECT_TRUE(*two);
  const mlir::ScopedDiagnosticHandler handler(comp.type.getContext(), [&](mlir::Diagnostic &diagnostic) {
    said = diagnostic.str();
    return mlir::success();
  });
  const Redex missing = {.term = *t, .formulas = {first.expr}, .positions = {0U}, .found = {first.found}};
  EXPECT_TRUE(mlir::failed(buildIndexMap(build, missing, {})));
  return mlir::success();
}
// NOLINTEND(bugprone-unchecked-optional-access)

TEST(QueriesTest, AnExtractionThatLeavesAReadOfTheSideIsRefused) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * (2 * $i) * [$j == 0]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                                                                                     &context);
  ASSERT_TRUE(module);
  std::string said;
  ASSERT_TRUE(mlir::succeeded(leavesARead(*module->getOps<ProgramOp>().begin(), said)));
  EXPECT_NE(said.find("outside its parts"), std::string::npos) << said;
}

// The program of the comprehension whose body is `body`, on N >= 1 and i, j over Range N; null, a failure added, where
// it does not parse.
mlir::OwningOpRef<mlir::ModuleOp> comprehensionProgram(mlir::MLIRContext &context, const std::string &body) {
  context.getOrLoadDialect<MarbleDialect>();
  const std::string text = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
                           body + R"mb(">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module) {
    ADD_FAILURE() << "not parsed: " << body;
  }
  return module;
}

// The row parts of the comprehension whose body is `body`, as index-map extraction lists them (the body with its parts
// as read, then its parts): their texts, in the order they come in.
// NOLINTBEGIN(bugprone-unchecked-optional-access): each checked by MARBLE_CHECK
mlir::FailureOr<std::vector<std::string>> rowPartsOf(ProgramOp program) {
  Terms terms(program.getLoc());
  MARBLE_CHECK(t, importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue()));
  MARBLE_CHECK(asked, Queries::of(program, terms, true));
  Queries &queries = *asked;
  const Term comp = terms.at(*t);
  MARBLE_CHECK(read, partsAsRead(queries, comp, {}));
  MARBLE_CHECK(parts, indexParts(queries, comp, {}, *read, math::Reading::row_only));
  std::vector<std::string> texts;
  for (const IndexPart &part : *parts) {
    texts.push_back(math::text(queries.formulas(), part.expr));
  }
  return texts;
}
// NOLINTEND(bugprone-unchecked-optional-access)

// The same of the comprehension whose body is `body`, on N >= 1 and i, j over Range N.
mlir::FailureOr<std::vector<std::string>> rowPartsOf(const std::string &body) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module = comprehensionProgram(context, body);
  if (!module) {
    return mlir::failure();
  }
  return rowPartsOf(*module->getOps<ProgramOp>().begin());
}

// NOLINTBEGIN(bugprone-unchecked-optional-access): each read after an ASSERT_TRUE that it succeeded
// The factors of a product and the summands of a sum commute, so the order they are written in is no order of the
// index parts read off them: every written order gives the parts in one order, their value order. Three factors in
// their six orders; two summands of an exponent in both; and two parts of one value written two ways, which the
// canonical order does not tell apart, in both.
TEST(QueriesTest, TheIndexPartsOfCommutingOperandsComeInOneOrder) {
  const std::array<std::string_view, 3> factors = {"[$i mod 3 == $j]", "exp($i div 2)", "($i * $i + 1)"};
  std::optional<std::vector<std::string>> first;
  for (const std::array<std::size_t, 3> order :
       {std::array<std::size_t, 3>{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}) {
    const std::string body = std::format("{} * {} * {}", factors[order[0]], factors[order[1]], factors[order[2]]);
    const mlir::FailureOr<std::vector<std::string>> parts = rowPartsOf(body);
    ASSERT_TRUE(mlir::succeeded(parts)) << body;
    EXPECT_EQ(parts->size(), 3U) << body;
    if (!first) {
      first = *parts;
    }
    EXPECT_EQ(*parts, *first) << body;
  }
  for (const auto &[one, other] :
       {std::pair<std::string_view, std::string_view>{"exp(0.5 * ($i div 2) + 0.25 * ($i mod 3)) * [$j == 0]",
                                                      "exp(0.25 * ($i mod 3) + 0.5 * ($i div 2)) * [$j == 0]"},
        {"[$i mod 2 == $j] * exp($i - 2 * ($i div 2))", "exp($i - 2 * ($i div 2)) * [$i mod 2 == $j]"}}) {
    const mlir::FailureOr<std::vector<std::string>> parts = rowPartsOf(std::string(one));
    const mlir::FailureOr<std::vector<std::string>> swapped = rowPartsOf(std::string(other));
    ASSERT_TRUE(mlir::succeeded(parts) && mlir::succeeded(swapped)) << one;
    EXPECT_EQ(parts->size(), 2U) << one;
    EXPECT_EQ(*parts, *swapped) << one;
  }
}

// The axes of a coordinate have an order of their own, which belongs to the matrix: the parts of a tuple's first axis
// come before those of its second, whatever their forms and however the entry is written, so that an entry that
// factors over the axes still does once its parts are a map's components.
TEST(QueriesTest, TheIndexPartsOfATupleComeAxisByAxis) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  const std::array<std::string_view, 4> factors = {"exp($i.1 mod 2)", "exp(0.5 * ($i.1 div 3))", "exp($i.2 mod 2)",
                                                   "exp(0.5 * ($i.2 div 3))"};
  for (const std::array<std::size_t, 4> order :
       {std::array<std::size_t, 4>{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 0, 3, 1}, {1, 3, 0, 2}}) {
    const std::string text = std::format(R"mb(marble.program "" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"{} * {} * {} * {} * [$j == 0]">) : !marble.matrix<["6", "6"], ["6"]>
    marble.return %0 : !marble.matrix<["6", "6"], ["6"]>
  }})mb",
                                         factors[order[0]], factors[order[1]], factors[order[2]], factors[order[3]]);
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    ASSERT_TRUE(module) << text;
    const mlir::FailureOr<std::vector<std::string>> parts = rowPartsOf(*module->getOps<ProgramOp>().begin());
    ASSERT_TRUE(mlir::succeeded(parts)) << text;
    ASSERT_EQ(parts->size(), 4U) << text;
    for (const std::size_t position : {0U, 1U}) {
      EXPECT_NE((*parts)[position].find("$i.1"), std::string::npos) << (*parts)[position] << " of " << text;
      EXPECT_NE((*parts)[position + 2].find("$i.2"), std::string::npos) << (*parts)[position + 2] << " of " << text;
    }
    EXPECT_EQ((*parts)[0].substr(4), (*parts)[2].substr(4)) << text; // the same order within each axis
  }
}
// NOLINTEND(bugprone-unchecked-optional-access)

// How many terms the rule `rule` rewrites, once where it matches (applyRule), in the comprehension whose body is
// `body`; nullopt, a failure added, where it does not run.
std::optional<std::uint64_t> rewrittenBy(const std::string &body, std::string_view rule) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module = comprehensionProgram(context, body);
  if (!module) {
    return std::nullopt;
  }
  const mlir::FailureOr<std::uint64_t> rewritten = applyRule(*module->getOps<ProgramOp>().begin(), rule);
  if (mlir::failed(rewritten)) {
    ADD_FAILURE() << "the rule `" << rule << "` did not run on " << body;
  }
  return static_cast<const std::optional<std::uint64_t> &>(rewritten); // the std::optional a FailureOr derives from
}

// The measure (Measure.h) of the comprehension whose body is `body`, on N >= 1 and i, j over Range N, or, where a rule
// is named, of the right side that rule writes of it, as written (applyRule: nothing normalized); nullopt, a failure
// added, where it is not measured or the rule rewrites nothing.
std::optional<Measure> measured(const std::string &body, std::optional<std::string_view> rule = std::nullopt) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module = comprehensionProgram(context, body);
  if (!module) {
    return std::nullopt;
  }
  auto program = *module->getOps<ProgramOp>().begin();
  if (rule) {
    const mlir::FailureOr<std::uint64_t> rewritten = applyRule(program, *rule);
    if (rewritten.value_or(0) == 0) { // the rule did not run, or rewrote no term
      ADD_FAILURE() << "the rule `" << *rule << "` rewrote nothing of " << body;
      return std::nullopt;
    }
  }
  Terms terms(program.getLoc());
  const std::optional<TermId> t =
      importTerm(terms, mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue());
  if (!t) {
    ADD_FAILURE() << "not imported: " << body;
    return std::nullopt;
  }
  std::optional<Queries> queries = Queries::of(program, terms, true);
  if (!queries) {
    ADD_FAILURE() << "no queries: " << body;
    return std::nullopt;
  }
  std::optional<Measure> m = measureOf(*queries, *t, {});
  if (!m) {
    ADD_FAILURE() << "not measured: " << body;
  }
  return m;
}

// Its counts, in the order they compare.
std::string counts(const std::optional<Measure> &m) {
  if (!m) {
    return "none";
  }
  std::string out;
  for (const math::Integer *count : {&m->debts, &m->binders, &m->liftable, &m->nonPiece, &m->splits, &m->mixed,
                                     &m->parts, &m->sinkable, &m->size, &m->axes}) {
    out += count->text() + " ";
  }
  return out;
}

// A conditional with a branch 0 is [c]·a to every rule (math::factors) and to the order (math::reads_as_product, one
// list): its measure is its product's, each count. Read as no product, its branch would be off the spine, and
// distribution would write [c]·a's summands' products on the spine, raising the mixed weight; read as the product,
// the measure is lower.
TEST(QueriesTest, TheMeasureReadsAConditionalWithABranch0AsItsProduct) {
  for (const auto &[conditional, product] : std::initializer_list<std::pair<const char *, const char *>>{
           {"if $i == $j then 0 else $i + 2 * $j + 1", "[$i != $j] * ($i + 2 * $j + 1)"},
           {"if $i != $j then $i + 2 * $j + 1 else 0", "[$i != $j] * ($i + 2 * $j + 1)"},
           {"if $i < $j then 0 else $i * $j + 1", "[$i >= $j] * ($i * $j + 1)"},
           {"if $i < $j then ($i - $j) ^ 2 else 0", "[$i < $j] * ($i - $j) ^ 2"},
           {"(if $i < $j then $i + $j else 0) * ($i - $j + 1)", "[$i < $j] * ($i + $j) * ($i - $j + 1)"},
           {"if $i < $j then (if $i + 1 == $j then 0 else $i + $j) else 0", "[$i < $j] * [$i + 1 != $j] * ($i + $j)"},
           {"if $i < $j then 1 else 0", "[$i < $j]"}}) {
    EXPECT_EQ(counts(measured(conditional)), counts(measured(product))) << conditional;
  }
  const std::optional<Measure> before = measured("if $i == $j then 0 else $i + 2 * $j + 1");
  const std::optional<Measure> after = measured("[$i != $j] * $i + [$i != $j] * 2 * $j + [$i != $j]");
  ASSERT_TRUE(before && after);
  EXPECT_LT(*after, *before) << counts(after) << "against " << counts(before);
}

// A conditional with no branch 0 is a sum to every rule (math::summands) and to the order (math::reads_as_sum, one
// list for both): each measure count of it is its bracket spelling's, [c]·a + [not c]·b, and entry sum, which splits
// it into its two branches' matrices, lowers the measure.
TEST(QueriesTest, TheMeasureReadsAConditionalWithNoBranch0AsItsSum) {
  for (const auto &[conditional, sum] : std::initializer_list<std::pair<const char *, const char *>>{
           {"if $i == $j then 2 else 3", "[$i == $j] * 2 + [$i != $j] * 3"},
           {"if $i < $j then $i + $j else $i * $j", "[$i < $j] * ($i + $j) + [$i >= $j] * ($i * $j)"},
           {"if $i == $j then 2 else if $i + 1 == $j then 5 else 3",
            "[$i == $j] * 2 + [$i != $j] * ([$i + 1 == $j] * 5 + [$i + 1 != $j] * 3)"},
           {"(if $i < $j then $i else $j) * ($i - $j + 1)", "([$i < $j] * $i + [$i >= $j] * $j) * ($i - $j + 1)"}}) {
    EXPECT_EQ(counts(measured(conditional)), counts(measured(sum))) << conditional;
  }
  for (const char *body : {"if $i == $j then 2 else 3", "if $i < $j then $i + $j else $i * $j",
                           "if $i == $j then 2 else if $i + 1 == $j then 5 else 3"}) {
    const std::optional<Measure> before = measured(body);
    const std::optional<Measure> after = measured(body, "entry sum");
    ASSERT_TRUE(before && after) << body;
    EXPECT_LT(*after, *before) << body << ": " << counts(before) << "to " << counts(after);
  }
}

// The exponential split lowers the splits count by its groups less one (MeasureCounts.cpp), so the count reads an
// exponent as the split groups it (math::components). The split reads a sign's exponent under a modulus that is even at
// every size as the sum inside, (-1)^(e mod 2m) = (-1)^e, so the count must too: (-1)^(($i * $i + N) mod 2), counted
// as one part that is no bare axis, splits into (-1)^($i * $i), which is such a part again, and (-1)^N. Each sum is
// taken bare (counted so always) and under each even modulus; under a modulus that is not even at every size the split
// reads nothing through and rewrites nothing.
TEST(QueriesTest, TheExponentialSplitLowersTheSplitsOfASignUnderAnEvenModulus) {
  const std::array<std::string_view, 4> sums = {"$i * $i + $j", "$i * $i + N", "$i + $j", "2 * $i + $j + 1"};
  const std::array<std::string_view, 5> evenModuli = {"2", "4", "2 ^ N", "(2 * N)", "2 ^ (N + 1)"};
  const std::array<std::string_view, 2> moduliNotEvenAtEverySize = {"3", "2 ^ (N - 1)"};
  for (const std::string_view sum : sums) {
    std::vector<std::string> exponents = {std::string(sum)};
    for (const std::string_view modulus : evenModuli) {
      exponents.push_back(std::format("({}) mod {}", sum, modulus));
    }
    for (const std::string &exponent : exponents) {
      const std::string body = std::format("(-1) ^ ({})", exponent);
      const std::optional<Measure> before = measured(body);
      const std::optional<Measure> after = measured(body, "exponential split");
      EXPECT_TRUE(before && after && after->splits < before->splits)
          << body << ": " << counts(before) << "to " << counts(after);
    }
    for (const std::string_view modulus : moduliNotEvenAtEverySize) {
      const std::string body = std::format("(-1) ^ (({}) mod {})", sum, modulus);
      EXPECT_EQ(rewrittenBy(body, "exponential split"), std::optional<std::uint64_t>(0)) << body;
    }
  }
}

} // namespace
} // namespace marble::normalize
