// The queries' memory (Normalize/Queries.h): a question asked again is answered from memory, and the remembered
// answer is the fresh one, over random formulas under random scopes (a comprehension's row and column over their
// shapes, the families around it). The oracle shares no code with the memory: marble_math asked directly, under a
// scope this test builds itself, and, for the questions the queries compose (asRead, factors), queries of their own
// asked each question once.

#include <cstdint>
#include <format>
#include <optional>
#include <random>
#include <ranges>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "Normalize/Declarations/Matching.h"
#include "Normalize/Queries.h"
#include "Normalize/Transfer.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Interval.h"
#include "marble/math/Views.h"

namespace marble::normalize {
namespace {

// Three comprehensions of other shapes; each question is asked under one of them and some families around it.
constexpr const char *kProgram = R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["4"]>
    %2 = marble.comp "x", "y" (#marble.scalar<"[$x == $y]">) : !marble.matrix<["8"], ["N"]>
    %3 = marble.add %0, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %3 : !marble.matrix<["N"], ["N"]>
  })mb";

// What `result` holds; where it holds nothing (the call that made it failed), a test failure and T{}, so that the test
// fails instead of crashing.
template <class T> T valueOrFail(std::optional<T> result) {
  if (!result.has_value()) {
    ADD_FAILURE() << "the call that makes this value failed";
    return T{};
  }
  return *std::move(result);
}

struct Program {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::optional<Terms> terms;
  std::vector<TermId> comprehensions;
  std::optional<TermId> sum; // %3, a term that is no comprehension

  Program() {
    context.getOrLoadDialect<MarbleDialect>();
    module = mlir::parseSourceString<mlir::ModuleOp>(kProgram, &context);
    auto program = *module->getOps<ProgramOp>().begin();
    terms.emplace(program.getLoc());
    for (mlir::Operation &op : program.getBody().front()) {
      if (auto comp = mlir::dyn_cast<CompOp>(op)) {
        comprehensions.push_back(valueOrFail(importTerm(*terms, comp.getResult())));
      } else if (auto add = mlir::dyn_cast<AddOp>(op)) {
        sum = valueOrFail(importTerm(*terms, add.getResult()));
      }
    }
  }
  ProgramOp program() { return *module->getOps<ProgramOp>().begin(); }
};

// A random formula over the comprehension's row and column, the families' indices and N: leaves, then `steps`
// operations, each on two formulas made before it, the last one made.
std::string randomFormula(std::mt19937 &random, const std::vector<std::string> &names, int steps) {
  const auto pick = [&](std::size_t n) { return static_cast<std::size_t>(random() % n); };
  std::vector<std::string> made = {"N", std::to_string(pick(5))};
  for (const std::string &name : names) {
    made.push_back("$" + name);
  }
  for (int step = 0; step < steps; ++step) {
    const std::string &a = made[pick(made.size())];
    const std::string &b = made[pick(made.size())];
    switch (pick(9)) {
    case 0:
      made.push_back(std::format("({} + {})", a, b));
      break;
    case 1:
      made.push_back(std::format("({} - {})", a, b));
      break;
    case 2:
      made.push_back(std::format("({} * {})", a, b));
      break;
    case 3:
      made.push_back(std::format("[{} == {}]", a, b));
      break;
    case 4:
      made.push_back(std::format("[{} < {}]", a, b));
      break;
    case 5:
      made.push_back(std::format("({} mod {})", a, 2 + pick(3)));
      break;
    case 6:
      made.push_back(std::format("bit({}, {})", a, pick(3)));
      break;
    case 7:
      made.push_back(std::format("parity({})", a));
      break;
    default:
      made.push_back(std::format("[{} == {}] * [{} < N]", a, b, b));
      break;
    }
  }
  return made.back();
}

std::string text(const math::Context &ctx, const std::optional<math::Interval> &range) {
  return range ? std::format("[{}, {}]", ctx.text(range->lo), ctx.text(range->hi)) : "unknown";
}

TEST(QueriesMemory, ARememberedAnswerIsTheFreshOne) {
  Program program;
  ASSERT_TRUE(program.terms.has_value());
  Terms &terms = *program.terms;
  std::optional<Queries> remembering = Queries::of(program.program(), terms, true);
  ASSERT_TRUE(remembering.has_value());
  const mlir::ScopedDiagnosticHandler quiet(&program.context, [](mlir::Diagnostic &) { return mlir::success(); });
  math::Context &ctx = remembering->context();
  math::Formulas &formulas = remembering->formulas();
  const ShapeType three = ShapeType::get(&program.context, {*math::parse_formula(formulas, "3")});
  const ShapeType byN = ShapeType::get(&program.context, {*math::parse_formula(formulas, "N")});
  std::size_t compared = 0;
  for (const std::uint32_t seed : {20261123U, 7U, 4096U}) { // fixed seeds: the same formulas every run
    std::mt19937 random(seed);
    for (int round = 0; round < 100; ++round) {
      const Term &comp = terms.at(program.comprehensions[random() % program.comprehensions.size()]);
      Env env;
      for (const char *family : {"a", "b"}) {
        if (random() % 2 == 0) {
          env.push_back(Family{.name = family, .shape = random() % 2 == 0 ? three : byN});
        }
      }
      std::vector<std::string> names = {comp.row, comp.col};
      for (const Family &family : env) {
        names.push_back(family.name);
      }
      const std::expected<math::ExprId, math::Error> e = math::parse_formula(formulas, randomFormula(random, names, 6));
      const std::expected<math::ExprId, math::Error> other =
          math::parse_formula(formulas, randomFormula(random, names, 3));
      if (!e || !other) {
        continue;
      }
      // The oracle's scope: the row, the column, then the families from the innermost.
      std::vector<math::Scope::Variable> variables;
      for (const auto &[name, shape] :
           {std::pair(comp.row, comp.type.getRows()), std::pair(comp.col, comp.type.getCols())}) {
        const std::optional<std::vector<math::PolyId>> extents = remembering->extents(shape);
        ASSERT_TRUE(extents.has_value());
        variables.push_back({.name = name, .extents = *extents});
      }
      for (const Family &family : std::views::reverse(env)) {
        const std::optional<std::vector<math::PolyId>> extents = remembering->extents(family.shape);
        ASSERT_TRUE(extents.has_value());
        variables.push_back({.name = family.name, .extents = *extents});
      }
      const math::Scope scope(std::move(variables));
      std::optional<Queries> fresh = Queries::of(program.program(), terms, true);
      ASSERT_TRUE(fresh.has_value());

      // Each question twice: the second from memory, the same answer as the first and as the oracle's.
      const auto twice = [&](auto ask, auto oracle, auto same) {
        const auto first = ask(*remembering);
        const std::uint64_t remembered = remembering->questionsAnsweredFromMemory();
        const auto second = ask(*remembering);
        const auto truth = oracle();
        if (mlir::failed(first) || !truth.has_value()) {
          return;
        }
        ASSERT_TRUE(mlir::succeeded(second));
        EXPECT_EQ(remembering->questionsAnsweredFromMemory(), remembered + 1) << math::text(formulas, *e);
        EXPECT_TRUE(same(*second, *first)) << math::text(formulas, *e);
        EXPECT_TRUE(same(*second, *truth)) << math::text(formulas, *e);
        ++compared;
      };
      const auto equalValues = [](const auto &a, const auto &b) { return a == b; };
      twice([&](Queries &q) { return q.reads(comp, env, *e); }, [&] { return math::reads(ctx, formulas, *e, scope); },
            equalValues);
      twice([&](Queries &q) { return q.reading(comp, env, *e); },
            [&] { return math::reading(ctx, formulas, *e, comp.row, comp.col, scope); }, equalValues);
      twice([&](Queries &q) { return q.canonicalIn(comp, env, *e); },
            [&] { return math::canonical(ctx, formulas, *e, scope); }, equalValues);
      twice([&](Queries &q) { return q.equal(comp, env, *e, *other); },
            [&] { return math::equal(ctx, formulas, *e, *other, scope); }, equalValues);
      twice([&](Queries &q) { return q.asPowers(comp, env, *e); },
            [&] {
              return math::as_powers(ctx, formulas, *e, scope,
                                     program.context.getOrLoadDialect<MarbleDialect>()->getBudget());
            },
            equalValues);
      if (math::sort(formulas, *e) == math::Sort::index) {
        twice([&](Queries &q) { return q.range(comp, env, *e); },
              [&] { return math::interval(ctx, formulas, *e, scope); },
              [&](const auto &a, const auto &b) { return text(ctx, a) == text(ctx, b); });
        twice([&](Queries &q) { return q.even(comp, env, *e); }, [&] { return math::even(ctx, formulas, *e, scope); },
              equalValues);
      }
      // The composed questions, against queries that ask each once (formulas are the dialect's: one arena for both).
      const auto composed = [&](auto ask) {
        auto truth = ask(*fresh);
        return static_cast<std::optional<typename decltype(truth)::value_type> &&>(truth);
      };
      twice([&](Queries &q) { return q.asRead(comp, env, *e); },
            [&] { return composed([&](Queries &q) { return q.asRead(comp, env, *e); }); }, equalValues);
      twice([&](Queries &q) { return q.factors(comp, env, *e); },
            [&] { return composed([&](Queries &q) { return q.factors(comp, env, *e); }); }, equalValues);
    }
  }
  EXPECT_GT(compared, 1000U);
}

// A question is remembered by everything its answer reads: one formula asked under two scopes whose answers differ, a
// term that is no comprehension under families that spell a comprehension's row and column (the answers read the
// term's own row and column), and each switch of `components` against the others. Each question is asked of one
// queries in turn under every place, and each answer must be that of queries of its own asked once there (a memory
// keyed by the formula alone, or by a scope that does not say which variables are the term's row and column, answers
// the second place with the first's answer). Each pair of places is checked to differ in its fresh answers, so that the
// test can fail.
TEST(QueriesMemory, AnAnswerIsRememberedByAllItReads) {
  Program program;
  ASSERT_TRUE(program.terms.has_value());
  Terms &terms = *program.terms;
  std::optional<Queries> remembering = Queries::of(program.program(), terms, true);
  ASSERT_TRUE(remembering.has_value());
  const mlir::ScopedDiagnosticHandler quiet(&program.context, [](mlir::Diagnostic &) { return mlir::success(); });
  math::Formulas &formulas = remembering->formulas();
  const auto formula = [&](const char *text) { return *math::parse_formula(formulas, text); };
  const ShapeType three = ShapeType::get(&program.context, {formula("3")});
  const ShapeType byN = ShapeType::get(&program.context, {formula("N")});
  const Term &byNColumns = terms.at(program.comprehensions[0]);  // ⟦i, j⟧ over N × N
  const Term &fourColumns = terms.at(program.comprehensions[1]); // ⟦i, j⟧ over N × 4
  ASSERT_TRUE(program.sum.has_value());
  const Term &sum = terms.at(*program.sum); // %0 + %0, no comprehension
  // under Σi Σj (j innermost): the scope of ⟦i, j⟧ over N × N, its variables families of a term with no row or column
  const Env familiesIJ = {Family{.name = "j", .shape = byN}, Family{.name = "i", .shape = byN}};
  const Env overThree = {Family{.name = "a", .shape = three}};
  const Env overN = {Family{.name = "a", .shape = byN}};
  struct Place {
    const Term *term;
    Env env;
    const char *name;
  };
  // Each question asked at each place by one queries, in order, against fresh queries asked once at that place. An
  // answer is shown as text in its queries' own Context (a polynomial's id is its Context's).
  const auto everyPlace = [&](const char *question, const std::vector<Place> &places, auto ask, auto shown) {
    std::vector<std::string> fresh;
    for (const Place &place : places) {
      std::optional<Queries> once = Queries::of(program.program(), terms, true);
      ASSERT_TRUE(once.has_value());
      const auto answer = ask(*once, place);
      ASSERT_TRUE(mlir::succeeded(answer)) << question << " at " << place.name;
      fresh.push_back(shown(*once, *answer));
    }
    for (std::size_t k = 1; k < fresh.size(); ++k) {
      ASSERT_NE(fresh[k], fresh[k - 1]) << question << ": " << places[k - 1].name << " and " << places[k].name
                                        << " answer alike, so a memory that confuses them would pass";
    }
    for (std::size_t k = 0; k < places.size(); ++k) {
      const auto answer = ask(*remembering, places[k]);
      ASSERT_TRUE(mlir::succeeded(answer)) << question << " at " << places[k].name;
      EXPECT_EQ(shown(*remembering, *answer), fresh[k])
          << question << " at " << places[k].name << ", after " << (k == 0 ? "nothing" : places[k - 1].name);
    }
  };
  // formulas are the dialect's, one arena for every queries
  const auto formulaText = [&](Queries &, math::ExprId e) { return math::text(formulas, e); };
  const auto formulasText = [&](const std::vector<math::ExprId> &es) {
    std::string out;
    for (const math::ExprId e : es) {
      out += math::text(formulas, e) + "; ";
    }
    return out;
  };
  const auto factorsText = [&](Queries &, const std::vector<math::ExprId> &es) { return formulasText(es); };
  const auto truth = [](Queries &, bool answer) { return std::string(answer ? "yes" : "no"); };
  const auto rangeText = [](Queries &q, const std::optional<math::Interval> &range) {
    return text(q.context(), range);
  };

  const math::ExprId j = formula("$j");
  everyPlace(
      "the range of $j",
      {{.term = &byNColumns, .env = {}, .name = "N columns"}, {.term = &fourColumns, .env = {}, .name = "4 columns"}},
      [&](Queries &q, const Place &at) { return q.range(*at.term, at.env, j); }, rangeText);
  const math::ExprId a = formula("$a");
  everyPlace(
      "the range of $a",
      {{.term = &byNColumns, .env = overThree, .name = "a over 3"},
       {.term = &byNColumns, .env = overN, .name = "a over N"}},
      [&](Queries &q, const Place &at) { return q.range(*at.term, at.env, a); }, rangeText);
  const math::ExprId belowFour = formula("[$j < 4]");
  everyPlace(
      "the canonical form of [$j < 4]",
      {{.term = &byNColumns, .env = {}, .name = "N columns"}, {.term = &fourColumns, .env = {}, .name = "4 columns"}},
      [&](Queries &q, const Place &at) { return q.asCanonical(*at.term, at.env, belowFour); }, formulaText);
  const math::ExprId twoLessA = formula("2 - $a");
  everyPlace(
      "2 - $a decided nonnegative",
      {{.term = &byNColumns, .env = overThree, .name = "a over 3"},
       {.term = &byNColumns, .env = overN, .name = "a over N"}},
      [&](Queries &q, const Place &at) -> mlir::FailureOr<bool> {
        MARBLE_CHECK(p, q.canonicalIn(*at.term, at.env, twoLessA)); // in q's Context
        return q.decidedNonnegative(*at.term, at.env, *p);
      },
      truth);
  // the term's own row and column, which a scope of the same variables as families does not have
  const math::ExprId both = formula("$i + $j");
  const std::vector<Place> rowAndColumn = {
      {.term = &byNColumns, .env = {}, .name = "the row i and the column j of a comprehension"},
      {.term = &sum, .env = familiesIJ, .name = "families i and j around no comprehension"}};
  everyPlace(
      "the reading of $i + $j", rowAndColumn,
      [&](Queries &q, const Place &at) { return q.reading(*at.term, at.env, both); },
      [](Queries &, math::Reading reading) { return std::to_string(static_cast<int>(reading)); });
  const math::ExprId pin = formula("[$i + $j == 2]");
  everyPlace(
      "the solved factors of [$i + $j == 2]", rowAndColumn,
      [&](Queries &q, const Place &at) { return q.factors(*at.term, at.env, pin, true); }, factorsText);
  const auto groupsText = [&](const std::vector<std::vector<math::ExprId>> &groups) {
    std::string out;
    for (const std::vector<math::ExprId> &group : groups) {
      out += "{" + formulasText(group) + "} ";
    }
    return out;
  };
  const auto componentsText = [&](Queries &, const std::vector<std::vector<math::ExprId>> &groups) {
    return groupsText(groups);
  };
  everyPlace(
      "the components of $i + $j", rowAndColumn,
      [&](Queries &q, const Place &at) { return q.components(*at.term, at.env, both, false, false); }, componentsText);
  // each switch of components against the others: one place, eight questions
  const math::ExprId exponent = formula("2 * $i + $i * $j - $j + 3");
  std::vector<std::string> fresh(8);
  for (unsigned switches = 0; switches < 8; ++switches) {
    std::optional<Queries> once = Queries::of(program.program(), terms, true);
    ASSERT_TRUE(once.has_value());
    const std::optional<std::vector<std::vector<math::ExprId>>> groups =
        once->components(byNColumns, {}, exponent, (switches & 1U) != 0, (switches & 2U) != 0, (switches & 4U) != 0);
    ASSERT_TRUE(groups.has_value()) << switches;
    fresh[switches] = groupsText(*groups);
  }
  for (const unsigned bit : {1U, 2U, 4U}) { // each switch changes some answer, so a key without it would fail
    EXPECT_TRUE(llvm::any_of(std::views::iota(0U, 8U),
                             [&](unsigned switches) { return fresh[switches] != fresh[switches ^ bit]; }))
        << "switch " << bit << " changes no answer of " << math::text(formulas, exponent);
  }
  for (unsigned switches = 0; switches < 8; ++switches) {
    const std::optional<std::vector<std::vector<math::ExprId>>> groups = remembering->components(
        byNColumns, {}, exponent, (switches & 1U) != 0, (switches & 2U) != 0, (switches & 4U) != 0);
    ASSERT_TRUE(groups.has_value()) << switches;
    EXPECT_EQ(groupsText(*groups), fresh[switches]) << "components with switches " << switches;
  }
}

TEST(QueriesMemory, SharedPrefixesAreReadWithLinearCountedWork) {
  std::vector<std::uint64_t> work;
  for (const unsigned count : {8U, 16U, 32U, 64U, 128U, 256U}) {
    Program program;
    ASSERT_TRUE(program.terms.has_value());
    Terms &terms = *program.terms;
    std::optional<Queries> queries = Queries::of(program.program(), terms, true);
    ASSERT_TRUE(queries.has_value());
    const Term &entry = terms.at(program.comprehensions[0]);
    auto &formulas = queries->formulas();
    const auto bracket = math::parse_formula(formulas, "[($i & 1) == 1]");
    ASSERT_TRUE(bracket.has_value());
    std::vector<math::ExprId> prefixes;
    // Several disjoint prefixes let the meter resolve the work without testing its fractional unit.
    constexpr unsigned seedCount = 16;
    prefixes.reserve(static_cast<std::size_t>(count) * seedCount);
    for (unsigned seed = 0; seed < seedCount; ++seed) {
      auto prefix = math::parse_formula(formulas, std::format("$i + {}", seed));
      ASSERT_TRUE(prefix.has_value());
      for (unsigned size = 0; size < count; ++size) {
        prefix = math::formula(formulas, {.op = math::FormulaOp::sub, .args = {*prefix, *bracket}});
        ASSERT_TRUE(prefix.has_value());
        prefixes.push_back(*prefix);
      }
    }
    const auto &context = queries->context();
    context.settle_work();
    const auto before = context.work_spent();
    for (const math::ExprId expression : prefixes) {
      const std::optional<std::optional<Queries::ReadBitComparison>> answer =
          queries->readBitComparison(entry, {}, expression);
      ASSERT_TRUE(answer.has_value());
      EXPECT_FALSE(answer->has_value());
    }
    context.settle_work();
    work.push_back(context.work_spent() - before);
  }
  std::string steps;
  for (const auto count : work) {
    steps += std::format("{} ", count);
  }
  RecordProperty("steps", steps);
  ASSERT_GT(work.back(), 0U);
  // The upper half of the ladder doubles the number of distinct formula nodes at each rung.
  for (std::size_t rung = work.size() / 2 + 1; rung < work.size(); ++rung) {
    EXPECT_LE(work[rung], 2 * work[rung - 1] + 1);
  }
}

TEST(QueriesMemory, EquivalentBitComparisonsReadTheSameCoordinate) {
  Program program;
  ASSERT_TRUE(program.terms.has_value());
  Terms &terms = *program.terms;
  std::optional<Queries> queries = Queries::of(program.program(), terms, true);
  ASSERT_TRUE(queries.has_value());
  const Term &entry = terms.at(program.comprehensions[2]);
  auto &formulas = queries->formulas();
  const auto three = math::parse_formula(formulas, "2 + 1");
  ASSERT_TRUE(three.has_value());
  const Env families = {Family{.name = "a", .shape = ShapeType::get(&program.context, {*three})}};
  for (const char *form : {"[(($a >> 1) & 1) == 1]", "[0 != (($a >> 1) & 1)]", "[(($a >> 1) & 1) >= 1]",
                           "[0 < (($a >> 1) & 1)]", "[(($a >> 1) mod 2) == 1]", "1 - [(($a >> 1) & 1) <= 0]"}) {
    SCOPED_TRACE(form);
    const auto comparison = math::parse_formula(formulas, form);
    ASSERT_TRUE(comparison.has_value());
    const std::optional<std::optional<Queries::ReadBitComparison>> answer =
        queries->readBitComparison(entry, families, *comparison);
    ASSERT_TRUE(answer.has_value());
    const auto &bit = *answer;
    ASSERT_TRUE(bit.has_value());
    const auto &reading = *bit;
    EXPECT_EQ(reading.axis, (math::Axis{.name = "a", .path = {}}));
    EXPECT_EQ(reading.position, math::Integer(1));
    EXPECT_FALSE(reading.failsOnOdd);
    EXPECT_TRUE(reading.indexIsNonlinear);
  }
}

// A scoped reading (declaration::Scope::scopedReading) is kept once for every term of its scope, so it may read only
// the scope (the row, the column, their shapes, the environment) and its subject. In builds with assertions a reading
// found kept is asked again inside a check and compared, so one that reads more of the term is an internal error naming
// its question. Generator: two comprehensions of one scope with other bodies, read with the same subject by a reading
// of the subject's text alone (a scoped reading: no fault) and by a planted one that reads the term's own formula.
TEST(QueriesMemory, AScopedReadingThatReadsMoreThanItsScopeIsAnInternalError) {
#ifdef NDEBUG
  GTEST_SKIP() << "the comparison runs in builds with assertions";
#endif
  static constexpr const char *kTwins = R"mb(marble.program "N >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i < $j]">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %2 : !marble.matrix<["N"], ["N"]>
  })mb";
  for (const bool readsTheTerm : {false, true}) {
    SCOPED_TRACE(readsTheTerm ? "a reading of the term" : "a reading of the subject");
    mlir::MLIRContext context;
    context.getOrLoadDialect<MarbleDialect>();
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(kTwins, &context);
    ASSERT_TRUE(module);
    auto program = *module->getOps<ProgramOp>().begin();
    Terms terms(program.getLoc());
    std::vector<TermId> twins;
    for (mlir::Operation &op : program.getBody().front()) {
      if (auto comp = mlir::dyn_cast<CompOp>(op)) {
        twins.push_back(valueOrFail(importTerm(terms, comp.getResult())));
      }
    }
    ASSERT_EQ(twins.size(), 2U);
    std::optional<Queries> queries = Queries::of(program, terms, true);
    ASSERT_TRUE(queries.has_value());
    std::vector<std::string> faults;
    const mlir::ScopedDiagnosticHandler collect(&context, [&](mlir::Diagnostic &diagnostic) {
      faults.push_back(diagnostic.str());
      return mlir::success();
    });
    const math::ExprId subject = valueOrFail(std::optional(*math::parse_formula(queries->formulas(), "$i + $j")));
    static constexpr const char *kQuestion = "a planted reading";
    std::vector<std::uint32_t> answers;
    for (const TermId twin : twins) {
      declaration::Scope scope{.queries = *queries, .term = twin};
      const std::uint32_t read = readsTheTerm ? terms.at(twin).formula.value() : subject.value();
      const auto ask = [read]() -> mlir::FailureOr<std::uint32_t> { return read; };
      const auto *answer = scope.scopedReading<std::uint32_t>(kQuestion, subject, ask);
      answers.push_back(answer != nullptr ? *answer : 0);
    }
    if (readsTheTerm) {
      ASSERT_EQ(faults.size(), 1U);
      EXPECT_NE(faults.front().find(kQuestion), std::string::npos) << faults.front();
    } else {
      EXPECT_TRUE(faults.empty()) << faults.front();
      EXPECT_EQ(answers.front(), answers.back());
    }
  }
}

} // namespace
} // namespace marble::normalize
