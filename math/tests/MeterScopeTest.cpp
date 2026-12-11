// Meter scopes (Context.h's MeterScope): a query's work charged to an allowance
// of its own, its refusal its own, the compilation's meter as it was after it.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Cost.h"
#include "FormulaArena.h"
#include "Metered.h"
#include "Store.h"
#include "TestUtil.h"
#include "marble/math/BudgetCuts.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using testing::refused;
using testing::value_or_fail;

// Work past the scope's allowance is refused there; after the scope the compilation goes on, its steps unchanged by the
// scope's, and the same work again in the compilation is not refused.
TEST(MeterScope, ARefusalInsideAnswersTheScopeOnly) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  const std::uint64_t before = ctx.work_spent();
  {
    const MeterScope scope(ctx, ScopeKind::check, 100);
    EXPECT_TRUE(refused(ctx.parse("(n + m + 1)^30")));
    ASSERT_TRUE(scope.refusal().has_value());
    EXPECT_EQ(scope.refusal()->code, ErrorCode::budget_exceeded);
    EXPECT_TRUE(refused(ctx.parse("n + 1"))); // sticky within the scope
  }
  EXPECT_EQ(ctx.work_spent(), before);
  EXPECT_FALSE(refused(ctx.parse("n + 1")));
  EXPECT_FALSE(refused(ctx.parse("(n + m + 1)^30")));
  EXPECT_GT(ctx.work_spent(), before);
}

// The meter in force's refusal, asked: none before, one once a charge in the scope is refused, none after the scope
// (the compilation's meter did not refuse).
TEST(MeterScope, ItsRefusalIsAskedOfTheMeterInForce) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  EXPECT_FALSE(ctx.meter_refused());
  {
    const MeterScope scope(ctx, ScopeKind::check, 100);
    EXPECT_FALSE(ctx.meter_refused());
    EXPECT_TRUE(refused(ctx.parse("(n + m + 1)^30")));
    EXPECT_TRUE(ctx.meter_refused());
  }
  EXPECT_FALSE(ctx.meter_refused());
}

// The scope's work is not the compilation's: a program near its budget is refused alike whether a check runs in a scope
// or not (what a dev build adds and a release build does not).
TEST(MeterScope, ItsWorkIsNotTheCompilations) {
  Context plain(Domain(), Budget{.compilation_steps = 1'000'000});
  (void)value_or_fail(plain.parse("(n + 1)^12"));
  Context checked(Domain(), Budget{.compilation_steps = 1'000'000});
  {
    const MeterScope scope(checked, ScopeKind::check, 1'000'000);
    (void)value_or_fail(checked.parse("(n + m + 2)^25")); // the check's work
    EXPECT_FALSE(scope.refusal().has_value());
  }
  (void)value_or_fail(checked.parse("(n + 1)^12"));
  EXPECT_EQ(checked.work_spent(), plain.work_spent());
}

// What a scope memoized is erased when it ends, so the same query outside it is charged again, where without the
// journal it would be a memo hit; what the scope interned stays interned (ids may be held), so the charge is at most a
// fresh compilation's: a program's work is never more for a check having run (a build with assertions never refuses
// what release accepts), and differs only by what interning saved.
TEST(MeterScope, ItsMemoizedWorkIsChargedAgainOutside) {
  const std::string_view query = "(n + m + 1)^12 * (n + 2)";
  Context fresh(Domain(), Budget{.compilation_steps = 1'000'000});
  (void)value_or_fail(fresh.parse(query));
  const std::uint64_t first = fresh.work_spent();
  (void)value_or_fail(fresh.parse(query));
  const std::uint64_t memoized = fresh.work_spent() - first; // the same query again: its memo entries hit
  Context checked(Domain(), Budget{.compilation_steps = 1'000'000});
  {
    const MeterScope scope(checked, ScopeKind::check, 1'000'000);
    (void)value_or_fail(checked.parse(query));
  }
  (void)value_or_fail(checked.parse(query));
  EXPECT_GT(checked.work_spent(), memoized);
  EXPECT_LE(checked.work_spent(), first);
}

// What a check makes is not the compilation's: the nodes it interns are counted when the compilation first asks for
// them outside a check, once, so the nodes held are the same with the check as without it (what a build with
// assertions adds and a release build does not). Generator: queries of several shapes and sizes, each made inside a
// check beside another the compilation never asks for, then outside, then again.
TEST(MeterScope, TheNodesHeldAreTheSameWithAChecksWorkAsWithout) {
  for (const std::string_view query :
       {"(n + m + 1)^12 * (n + 2)", "(n + 1)^20 - (m + 2)^7", "(2 * n + 3 * m + 5)^9 / 7", "n * m * (n + m)^6 + 1"}) {
    SCOPED_TRACE(query);
    Context plain;
    (void)value_or_fail(plain.parse(query));
    Context checked;
    const std::uint64_t before = checked.nodes_held();
    {
      const MeterScope scope(checked, ScopeKind::check, 1'000'000);
      (void)value_or_fail(checked.parse(query));
      (void)value_or_fail(checked.parse("(n + m + 3)^10"));
    }
    EXPECT_EQ(checked.nodes_held(), before);
    (void)value_or_fail(checked.parse(query));
    EXPECT_EQ(checked.nodes_held(), plain.nodes_held());
    (void)value_or_fail(checked.parse(query));
    EXPECT_EQ(checked.nodes_held(), plain.nodes_held());
  }
}

// The work outside a check is the work without it: what the check made and the compilation then makes is charged as
// made there (a product's charge for the monomials it makes, as the nodes held are counted: ApartTable.h), so the steps
// are the same with the check as without it. Generator: queries of several shapes and sizes, each made inside a check
// beside another the compilation never asks for, then outside.
TEST(MeterScope, TheWorkIsTheSameWithAChecksWorkAsWithout) {
  for (const std::string_view query :
       {"(n + m + 1)^12 * (n + 2)", "(n + 1)^20 - (m + 2)^7", "(2 * n + 3 * m + 5)^9 / 7", "n * m * (n + m)^6 + 1"}) {
    SCOPED_TRACE(query);
    Context plain(Domain(), Budget{.compilation_steps = 1'000'000});
    (void)value_or_fail(plain.parse(query));
    Context checked(Domain(), Budget{.compilation_steps = 1'000'000});
    {
      const MeterScope scope(checked, ScopeKind::check, 1'000'000);
      (void)value_or_fail(checked.parse(query));
      (void)value_or_fail(checked.parse("(n + m + 3)^10"));
    }
    (void)value_or_fail(checked.parse(query));
    EXPECT_EQ(checked.work_spent(), plain.work_spent());
  }
}

// The formulas a check makes are not the compilation's: kept apart (FormulaArena.h), so that the compilation numbers
// its own as it would without the check, and so orders and reads them alike, and a check's conjugates leave no memo
// naming its formulas. Generator: formulas of several shapes (sums, products, powers, brackets, conjugates), made
// inside a check, then the compilation's, some the same, made outside in another order.
TEST(MeterScope, TheFormulasACheckMakesAreNotTheCompilations) {
  const std::vector<std::string_view> checks = {"$x * $y + 3", "conj(@a + $x) * $y", "($x + 1)^2 - $y",
                                                "[$x == $y + 1]"};
  const std::vector<std::string_view> own = {"$y + 1", "($x + 1)^2 - $y", "conj(@a + $x) * $y", "[$x == $y + 1]",
                                             "$x * $y + 3"};
  Formulas plain;
  std::vector<std::uint32_t> expected;
  expected.reserve(own.size());
  for (const std::string_view written : own) {
    expected.push_back(value_or_fail(parse_formula(plain, written)).value());
  }
  Formulas formulas;
  Context ctx;
  {
    const MeterScope check(ctx, ScopeKind::check, 1'000'000);
    for (const std::string_view written : checks) {
      const ExprId made = value_or_fail(parse_formula(formulas, written));
      EXPECT_TRUE(detail::ApartTable<Formulas::Arena::Entry>::made_in_a_check(made.value())) << written;
    }
  }
  std::vector<std::uint32_t> made;
  made.reserve(own.size());
  for (const std::string_view written : own) {
    made.push_back(value_or_fail(parse_formula(formulas, written)).value());
  }
  EXPECT_EQ(made, expected);
}

// The values a check makes are not the compilation's either: the Context's tables (symbols, monomials, polynomials,
// scopes) and the exact expressions keep a check's entries apart (ApartTable.h), so the compilation's own get the ids
// they would get without the check, and a reader that orders them by id reads the same order. Generator: queries of
// several shapes made inside a check, then the compilation's (some the same) in another order, against a plain
// Context's ids; exact expressions likewise (numbers, sums, products, powers).
TEST(MeterScope, TheValuesACheckMakesAreNotTheCompilations) {
  const std::vector<std::string_view> checks = {"(n + m + 1)^3", "n * m + 7", "(2 * n + 3)^4 - m"};
  const std::vector<std::string_view> own = {"m + 5", "n * m + 7", "(n + m + 1)^3", "(2 * n + 3)^4 - m", "n^2"};
  const auto made = [&](Context &ctx) {
    std::vector<std::uint32_t> ids;
    ids.reserve(own.size());
    for (const std::string_view query : own) {
      ids.push_back(value_or_fail(ctx.parse(query)).value());
    }
    return ids;
  };
  Context plain;
  const std::vector<std::uint32_t> expected = made(plain);
  Context checked;
  {
    const MeterScope check(checked, ScopeKind::check, 1'000'000);
    for (const std::string_view query : checks) {
      (void)value_or_fail(checked.parse(query));
    }
  }
  EXPECT_EQ(made(checked), expected);
  const auto expressions = [](ExactExprs &x) {
    const XId three = x.number(Rational(3));
    const XId half = x.number(*Rational::fraction(Integer(1), Integer(2)));
    return std::vector<std::uint32_t>{x.add(three, half).value, x.mul(three, x.sqrt(half)).value,
                                      x.pow(half, x.number(Rational(5))).value, three.value};
  };
  Context plainContext;
  Formulas plainFormulas;
  ExactExprs plainExprs(plainContext, plainFormulas);
  const std::vector<std::uint32_t> expectedExprs = expressions(plainExprs);
  Context checkedContext;
  Formulas checkedFormulas;
  ExactExprs checkedExprs(checkedContext, checkedFormulas);
  {
    const MeterScope check(checkedContext, ScopeKind::check, 1'000'000);
    (void)checkedExprs.mul(checkedExprs.number(Rational(3)), checkedExprs.sqrt(checkedExprs.number(Rational(7))));
    (void)expressions(checkedExprs);
  }
  EXPECT_EQ(expressions(checkedExprs), expectedExprs);
  EXPECT_EQ(checkedExprs.size(), plainExprs.size());
}

// A check's value never reaches the compilation: in builds with assertions, an entry a check made that is read after
// the check is an internal error naming its table (ApartTable.h), so a memo or cache that keeps a check's id past the
// check shows where it is read. Generator: a planted leak in each kind of hash-consed table (the formulas, the exact
// expressions, the Context's polynomials), each read once after its check; and a read inside a later check, which is
// no leak.
TEST(MeterScope, ACheckEntryReadAfterItsCheckIsAnInternalError) {
#ifdef NDEBUG
  GTEST_SKIP() << "the guard runs in builds with assertions";
#endif
  struct Leak {
    std::string_view table;
    std::function<std::function<void()>(Context &, Formulas &, ExactExprs &)> plant; // makes, returns the read
  };
  const std::vector<Leak> leaks = {
      {.table = "formulas",
       .plant =
           [](Context &, Formulas &formulas, ExactExprs &) {
             const ExprId made = value_or_fail(parse_formula(formulas, "$x * $y + 11"));
             return std::function<void()>([&formulas, made] { (void)node(formulas, made); });
           }},
      {.table = "exact expressions",
       .plant =
           [](Context &, Formulas &, ExactExprs &exprs) {
             const XId made = exprs.sqrt(exprs.number(Rational(13)));
             return std::function<void()>([&exprs, made] { (void)exprs.node(made); });
           }},
      {.table = "polynomials",
       .plant =
           [](Context &ctx, Formulas &, ExactExprs &) {
             const PolyId made = value_or_fail(ctx.parse("(n + 17)^2"));
             return std::function<void()>([&ctx, made] { (void)ctx.terms(made); });
           }},
  };
  for (const Leak &leak : leaks) {
    SCOPED_TRACE(leak.table);
    Context ctx;
    Formulas formulas;
    ExactExprs exprs(ctx, formulas);
    std::function<void()> read;
    {
      const MeterScope check(ctx, ScopeKind::check, 1'000'000);
      read = leak.plant(ctx, formulas, exprs);
    }
    {
      const MeterScope again(ctx, ScopeKind::check, 1'000'000);
      read(); // inside a check, the check's value is the check's to read
    }
    EXPECT_FALSE(ctx.internal_error().has_value());
    read(); // the planted leak
    ASSERT_TRUE(ctx.internal_error().has_value());
    EXPECT_NE(ctx.internal_error()->message.find(leak.table), std::string::npos) << ctx.internal_error()->message;
  }
}

// What a check memoizes is forgotten at the end of the outermost check, in every memo it filled on the thread (the
// Context's, another Context's, a formula arena's), and only then; what is memoized outside a check stays; and a memo
// that goes before the check ends is not read at its end (ApartTable.h's Journaled).
TEST(MeterScope, WhatACheckMemoizesIsForgottenAtTheOutermostChecksEnd) {
  using Memo = detail::Journaled<std::map<int, int>>;
  Context ctx;
  Memo kept;
  Memo other;
  kept.memoize(1, 10);
  {
    const MeterScope outer(ctx, ScopeKind::check, 1'000'000);
    kept.memoize(2, 20);
    {
      const MeterScope inner(ctx, ScopeKind::check, 1'000'000);
      other.memoize(3, 30);
      auto gone = std::make_unique<Memo>();
      gone->memoize(4, 40); // destroyed before the check ends
    }
    EXPECT_NE(kept.find(2), kept.end()); // the inner check's end is not the outermost's
    EXPECT_NE(other.find(3), other.end());
  }
  EXPECT_NE(kept.find(1), kept.end());
  EXPECT_EQ(kept.find(2), kept.end());
  EXPECT_EQ(other.find(3), other.end());
  kept.memoize(2, 21); // memoized again outside, kept
  {
    const MeterScope later(ctx, ScopeKind::check, 1'000'000);
  }
  ASSERT_NE(kept.find(2), kept.end());
  EXPECT_EQ(kept.find(2)->second, 21);
}

// A hash-consed table finds every entry under a hash its entries share, and a check's only while a check runs: entries
// under one hash (a collision), made outside and inside a check, each found as itself, a check's with its mark.
TEST(MeterScope, AHashConsedTableFindsEachEntryUnderASharedHash) {
  detail::ApartTable<int> table("integers");
  const auto find = [&](int value, bool checking) {
    return table.find(7, [&](int entry) { return entry == value; }, checking);
  };
  std::vector<std::uint32_t> own;
  for (int value = 0; value < 5; ++value) {
    ASSERT_FALSE(find(value, false).has_value());
    own.push_back(table.add(7, value, false));
  }
  const std::uint32_t made = table.add(7, 99, true);
  EXPECT_TRUE(detail::ApartTable<int>::made_in_a_check(made));
  for (int value = 0; value < 5; ++value) {
    EXPECT_EQ(find(value, false), own[value]);
    EXPECT_EQ(find(value, true), own[value]);
  }
  EXPECT_FALSE(find(99, false).has_value());
  EXPECT_EQ(find(99, true), made);
  EXPECT_EQ(table.size(), 6U);
  EXPECT_EQ(table.own().size(), 5U);
}

// What a compilation keeps is charged to no meter (Context.cpp, charge_storage): the memory net is its ceiling. Kept
// past every budget, in the compilation and in a scope of every kind, it spends nothing and refuses nothing; the nodes
// held are still counted (the report's work.held).
TEST(MeterScope, StorageIsChargedToNoMeter) {
  constexpr std::uint64_t kPastEveryBudget = 1'000'000;
  constexpr std::array kEveryScopeKind = {ScopeKind::check,    ScopeKind::attempt,      ScopeKind::independent_attempt,
                                          ScopeKind::decision, ScopeKind::pricing,      ScopeKind::certificate,
                                          ScopeKind::circuit,  ScopeKind::optional_read};
  Context ctx(
      Domain(),
      Budget{.compilation_steps = 10, .attempt_steps = 10, .decision_steps = 10, .certificate_steps_per_size = 10});
  const std::uint64_t held = ctx.nodes_held();
  ctx.keep_storage(kPastEveryBudget);
  EXPECT_TRUE(ctx.try_keep_storage(kPastEveryBudget).has_value());
  ctx.hold_nodes(kPastEveryBudget);
  EXPECT_EQ(ctx.nodes_held(), held + kPastEveryBudget);
  for (const ScopeKind kind : kEveryScopeKind) {
    const std::uint64_t before = ctx.nodes_held();
    const MeterScope scope(ctx, kind, 10);
    ctx.keep_storage(kPastEveryBudget);
    EXPECT_TRUE(ctx.try_keep_storage(kPastEveryBudget).has_value()) << static_cast<int>(kind);
    ctx.hold_nodes(kPastEveryBudget);
    EXPECT_EQ(scope.spent(), 0U) << static_cast<int>(kind);
    EXPECT_FALSE(scope.refusal().has_value()) << static_cast<int>(kind);
    EXPECT_EQ(ctx.nodes_held() - before, kPastEveryBudget) << static_cast<int>(kind);
  }
  EXPECT_EQ(ctx.work_spent(), 0U);
  EXPECT_FALSE(ctx.meter_refused());
}

// A decision's own limit sees the numbers it writes: writing them is work, charged to the decision, which stops at
// decision_steps with its answer undecided while the compilation goes on.
TEST(MeterScope, ADecisionsOwnLimitSeesTheNumbersItWrites) {
  Context ctx(Domain(), Budget{.compilation_steps = 10'000'000, .decision_steps = 100});
  Formulas formulas;
  ExactExprs exprs(ctx, formulas);
  const Rational big = value_or_fail(pow(Rational(3), 400'000, Budget{})); // about 10,000 limbs
  const std::optional<bool> wrote = detail::decided_within(ctx, [&] {
    for (int k = 0; k < 64; ++k) { // 64 distinct numbers: about 10,000 steps of writing
      (void)exprs.number(big + Rational(k));
    }
    return std::optional<bool>(true);
  });
  EXPECT_FALSE(wrote.has_value()); // stopped at its own limit, the safe answer
  EXPECT_EQ(ctx.undecided(), 1U);
  EXPECT_FALSE(ctx.meter_refused()); // the compilation goes on
}

// The same for a candidate's attempt: its limit bounds the numbers it writes.
TEST(MeterScope, AnAttemptsLimitSeesTheNumbersItWrites) {
  Context ctx(Domain(), Budget{.compilation_steps = 10'000'000, .attempt_steps = 100});
  Formulas formulas;
  ExactExprs exprs(ctx, formulas);
  const Rational big = value_or_fail(pow(Rational(3), 400'000, Budget{}));
  {
    const MeterScope attempt(ctx, ScopeKind::attempt, 100);
    for (int k = 0; k < 64 && !attempt.refusal(); ++k) {
      (void)exprs.number(big + Rational(k));
    }
    EXPECT_TRUE(attempt.refusal().has_value());
  }
  EXPECT_FALSE(ctx.meter_refused());
}

// The same for the exact expressions a check builds: counted when the compilation builds them, once.
TEST(MeterScope, AnExactExpressionACheckBuiltIsCountedWhenTheCompilationBuildsIt) {
  const auto build = [](ExactExprs &exprs) {
    const XId third = exprs.number(value_or_fail(Rational::fraction(Integer(1), Integer(3))));
    return exprs.add(exprs.mul(third, exprs.number(Rational(123456789))), exprs.pow(third, exprs.number(Rational(5))));
  };
  Context plain;
  Formulas plainFormulas;
  ExactExprs plainExprs(plain, plainFormulas);
  (void)build(plainExprs);
  Context checked;
  Formulas checkedFormulas;
  ExactExprs checkedExprs(checked, checkedFormulas);
  const std::uint64_t before = checked.nodes_held();
  {
    const MeterScope scope(checked, ScopeKind::check, 1'000'000);
    (void)build(checkedExprs);
  }
  EXPECT_EQ(checked.nodes_held(), before);
  (void)build(checkedExprs);
  EXPECT_EQ(checked.nodes_held(), plain.nodes_held());
  (void)build(checkedExprs);
  EXPECT_EQ(checked.nodes_held(), plain.nodes_held());
}

// The limbs of a number a check built are charged where the compilation first asks for it outside a check, as they are
// where no check built it: the compilation's work is the same with checks as without them.
TEST(MeterScope, ANumberACheckBuiltIsChargedWhenTheCompilationBuildsIt) {
  const Rational big = value_or_fail(pow(Rational(3), 400'000, Budget{}));
  const auto cost = [&](Context &ctx, ExactExprs &exprs) {
    const std::uint64_t before = ctx.work_spent();
    (void)exprs.number(big);
    return ctx.work_spent() - before;
  };
  Context plain;
  Formulas plainFormulas;
  ExactExprs plainExprs(plain, plainFormulas);
  const std::uint64_t built = cost(plain, plainExprs);
  ASSERT_GT(built, 0U);
  Context checked;
  Formulas checkedFormulas;
  ExactExprs checkedExprs(checked, checkedFormulas);
  {
    const MeterScope scope(checked, ScopeKind::check, 1'000'000);
    (void)checkedExprs.number(big);
  }
  EXPECT_EQ(cost(checked, checkedExprs), built);
  EXPECT_EQ(cost(checked, checkedExprs), 0U); // asked again: found, charged nothing more
}

// Scopes nest: an inner refusal leaves the outer scope and the compilation going on.
TEST(MeterScope, Nests) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  const MeterScope outer(ctx, ScopeKind::check, 1'000'000);
  {
    const MeterScope inner(ctx, ScopeKind::check, 10);
    EXPECT_TRUE(refused(ctx.parse("(n + m + 1)^30")));
  }
  EXPECT_FALSE(outer.refusal().has_value());
  EXPECT_FALSE(refused(ctx.parse("(n + 1)^3")));
}

// A compilation refused before the scope stays refused inside it: a refusal is final.
TEST(MeterScope, ARefusalBeforeIsFinal) {
  Context ctx(Domain(), Budget{.compilation_steps = 100});
  EXPECT_TRUE(refused(ctx.parse("(n + m + 1)^30")));
  const MeterScope scope(ctx, ScopeKind::check, 1'000'000);
  EXPECT_TRUE(refused(ctx.parse("n + 1")));
}

TEST(MeterScope, APhaseChecksItsOwnStepsAfterAnEarlierStop) {
  for (const ScopeKind kind : {ScopeKind::pricing, ScopeKind::certificate, ScopeKind::circuit}) {
    const std::string_view stepsName =
        kind == ScopeKind::certificate ? "certificate_steps_per_size" : "compilation_steps";
    SCOPED_TRACE(static_cast<int>(kind));
    Context ctx;
    EXPECT_FALSE(ctx.spend_ops(SaturatingCount(ctx.budget().compilation_steps + 1) * kStepOps, "earlier work"));
    ASSERT_TRUE(ctx.meter_refusal());
    ASSERT_TRUE(ctx.meter_refusal()->resource());
    EXPECT_EQ(ctx.meter_refusal()->resource()->name, "compilation_steps");
    {
      const MeterScope phase(ctx, kind, 2);
      if (kind != ScopeKind::certificate) {
        ASSERT_TRUE(phase.refusal());
        ASSERT_TRUE(phase.refusal()->resource());
        EXPECT_EQ(phase.refusal()->resource()->name, "compilation_steps");
        EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "work after the compilation alarm"));
        continue;
      }
      EXPECT_FALSE(phase.refusal());
      EXPECT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "reading a priced value"));
      EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps) * 2, "this phase's work"));
      ASSERT_TRUE(phase.refusal());
      ASSERT_TRUE(phase.refusal()->resource());
      EXPECT_EQ(phase.refusal()->resource()->name, stepsName);
    }
    ASSERT_TRUE(ctx.meter_refusal());
    ASSERT_TRUE(ctx.meter_refusal()->resource());
    EXPECT_EQ(ctx.meter_refusal()->resource()->name, "compilation_steps");
  }
}

// A charged scope (an optional candidate's, the compiler's Selector::optional) charges its steps to the
// meter around it as it ends, and its refusal is still its own: past its allowance the compilation goes on, charged
// at most the allowance.
TEST(MeterScope, AChargedScopesStepsAreTheCompilations) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  std::uint64_t before = ctx.work_spent();
  {
    const MeterScope scope(ctx, ScopeKind::attempt, 1'000'000);
    (void)value_or_fail(ctx.parse("(n + m + 2)^25"));
  }
  EXPECT_GT(ctx.work_spent(), before);
  before = ctx.work_spent();
  {
    const MeterScope scope(ctx, ScopeKind::attempt, 100);
    EXPECT_TRUE(refused(ctx.parse("(n + m + 1)^30")));
    ASSERT_TRUE(scope.refusal().has_value());
  }
  EXPECT_GT(ctx.work_spent(), before);
  EXPECT_LE(ctx.work_spent(), before + 100);
  EXPECT_FALSE(refused(ctx.parse("n + 1")));
}

TEST(MeterScope, InnerOffersChargeTheirAttemptAndTheCompilation) {
  Context ctx(Domain(), Budget{.compilation_steps = 40});
  const MeterScope setup(ctx, ScopeKind::attempt, 5);
  const auto spend = [&](std::uint64_t steps) { return ctx.spend_ops(SaturatingCount(steps) * kStepOps, "an offer"); };
  ASSERT_TRUE(spend(2).has_value());
  {
    const MeterScope table(ctx, ScopeKind::independent_attempt, 12);
    ASSERT_TRUE(spend(12).has_value());
    EXPECT_FALSE(spend(1).has_value());
    EXPECT_TRUE(table.stopped());
  }
  {
    const MeterScope interval(ctx, ScopeKind::independent_attempt, 12);
    EXPECT_TRUE(spend(12).has_value());
    EXPECT_FALSE(interval.refusal().has_value());
  }
  EXPECT_FALSE(setup.refusal().has_value());
  EXPECT_EQ(setup.spent(), 2U);
  EXPECT_TRUE(spend(3).has_value());
  EXPECT_EQ(ctx.work_spent(), 29U);
  {
    const MeterScope another(ctx, ScopeKind::independent_attempt, 12);
    EXPECT_FALSE(spend(12).has_value());
    ASSERT_TRUE(another.refusal().has_value());
    ASSERT_TRUE(another.refusal()->resource().has_value());
    EXPECT_EQ(another.refusal()->resource()->name, "compilation_steps");
  }
}

TEST(MeterScope, FindingTheAccountForIndependentOffersTakesLinearTotalWork) {
  std::uint64_t upperHalfBase = 0;
  std::uint64_t largest = 0;
  for (std::uint64_t depth = 2; depth <= 256; depth *= 2) {
    Context ctx;
    std::vector<std::unique_ptr<MeterScope>> enclosing;
    enclosing.reserve(depth);
    std::uint64_t work = 0;
    for (std::uint64_t level = 0; level < depth; ++level) {
      enclosing.push_back(std::make_unique<MeterScope>(ctx, ScopeKind::attempt, 1));
      work += testing::work_in(ctx, [&] {
        const MeterScope offer(ctx, ScopeKind::independent_attempt, 1);
        EXPECT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "an inner offer").has_value());
      });
    }
    EXPECT_EQ(ctx.work_spent(), depth);
    while (!enclosing.empty()) {
      EXPECT_EQ(enclosing.back()->spent(), 0U);
      enclosing.pop_back();
    }
    if (depth == 16) {
      upperHalfBase = work;
    }
    RecordProperty(std::format("depth_{}", depth), std::to_string(work));
    largest = work;
  }
  ASSERT_GT(upperHalfBase, 0U);
  const double slope =
      std::log2(static_cast<double>(largest) / static_cast<double>(upperHalfBase)) / std::log2(256 / 16);
  EXPECT_LE(slope, 1.1);
}

TEST(MeterScope, AnIndependentOfferKeepsTheFirstEnclosingNonAttemptAllowance) {
  Context ctx;
  const MeterScope decision(ctx, ScopeKind::decision, 2);
  const MeterScope setup(ctx, ScopeKind::attempt, 1);
  const auto spend = [&](std::uint64_t steps) { return ctx.spend_ops(SaturatingCount(steps) * kStepOps, "an offer"); };
  {
    const MeterScope offer(ctx, ScopeKind::independent_attempt, 3);
    EXPECT_TRUE(spend(2).has_value());
    EXPECT_FALSE(spend(1).has_value());
    ASSERT_TRUE(offer.refusal().has_value());
    ASSERT_TRUE(offer.refusal()->resource().has_value());
    EXPECT_EQ(offer.refusal()->resource()->name, "decision_steps");
  }
  EXPECT_EQ(setup.spent(), 0U);
  EXPECT_EQ(decision.spent(), 2U);
  EXPECT_EQ(ctx.work_spent(), 2U);
}

// A charged scope keeps its budget's refusal to itself (above), but not an internal error: that ends the compilation,
// whichever scope met it (one met in a lowering's or a candidate's scope must not be dropped
// with the scope).
TEST(MeterScope, AChargedScopePassesOnAnInternalError) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  {
    const MeterScope scope(ctx, ScopeKind::attempt, 1'000'000);
    (void)ctx.store().metering->active().refuse(Error{.code = ErrorCode::internal, .message = "a broken invariant"});
    ASSERT_TRUE(scope.refusal().has_value());
  }
  const std::expected<PolyId, Error> after = ctx.parse("n + 1");
  ASSERT_FALSE(after.has_value());
  EXPECT_EQ(after.error().code, ErrorCode::internal);
  EXPECT_EQ(after.error().message, "a broken invariant");
  Context nested(Domain(), Budget{.compilation_steps = 1'000'000}); // through a scope inside a scope
  {
    const MeterScope outer(nested, ScopeKind::attempt, 1'000'000);
    {
      const MeterScope inner(nested, ScopeKind::attempt, 1'000'000);
      (void)nested.store().metering->active().refuse(Error{.code = ErrorCode::internal, .message = "inner"});
    }
    ASSERT_TRUE(outer.refusal().has_value());
    EXPECT_EQ(outer.refusal()->code, ErrorCode::internal);
  }
  const std::expected<PolyId, Error> nestedAfter = nested.parse("n + 1");
  ASSERT_FALSE(nestedAfter.has_value());
  EXPECT_EQ(nestedAfter.error().code, ErrorCode::internal);
}

// A check's scope (uncharged) passes on the implementation's mistake as a charged one does, an internal error; an
// undecided answer (domain) and a misuse (a value with no meaning at a point) stay the scope's in both kinds.
TEST(MeterScope, EveryScopePassesOnTheImplementationsMistake) {
  for (const ScopeKind kind : {ScopeKind::check, ScopeKind::attempt, ScopeKind::decision, ScopeKind::pricing,
                               ScopeKind::certificate, ScopeKind::circuit}) {
    {
      Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
      {
        const MeterScope scope(ctx, kind, 1'000'000);
        (void)ctx.store().metering->active().refuse(
            Error{.code = ErrorCode::internal, .message = "a broken invariant"});
      }
      const std::expected<PolyId, Error> after = ctx.parse("n + 1");
      ASSERT_FALSE(after.has_value()) << static_cast<int>(kind);
      EXPECT_EQ(after.error().code, ErrorCode::internal) << static_cast<int>(kind);
    }
    for (const ErrorCode code : {ErrorCode::domain, ErrorCode::misuse}) {
      Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
      {
        const MeterScope scope(ctx, kind, 1'000'000);
        (void)ctx.store().metering->active().refuse(Error{.code = code, .message = "no answer here"});
        EXPECT_FALSE(scope.refusal().has_value()); // a question's own answer, no meter's refusal (Meter::refuse)
      }
      EXPECT_TRUE(ctx.parse("n + 1").has_value()) << static_cast<int>(kind);
    }
  }
}

TEST(MeterScope, ACompilerFaultOutranksABudgetRefusalAtEveryScopeBoundary) {
  for (const ScopeKind kind : {ScopeKind::check, ScopeKind::attempt, ScopeKind::decision, ScopeKind::pricing,
                               ScopeKind::certificate, ScopeKind::circuit}) {
    SCOPED_TRACE(static_cast<int>(kind));
    Context ctx(Domain{}, Budget{.compilation_steps = 0});
    const auto fault = internal_error("the size found a compiler fault").error();
    EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "earlier work"));
    {
      const MeterScope phase(ctx, ScopeKind::pricing, 2);
      ASSERT_TRUE(phase.refusal());
      {
        const MeterScope child(ctx, kind, 0);
        EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "its own work"));
        (void)detail::meter_of(ctx).refuse(fault);
        ASSERT_TRUE(child.refusal());
        EXPECT_EQ(child.refusal()->code, ErrorCode::internal);
      }
      ASSERT_TRUE(phase.refusal());
      EXPECT_EQ(phase.refusal()->code, ErrorCode::internal);
      EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "after the fault"));
    }
    ASSERT_TRUE(ctx.meter_refusal());
    EXPECT_EQ(ctx.meter_refusal()->message, fault.message);
    const MeterScope next(ctx, ScopeKind::certificate, 2);
    ASSERT_TRUE(next.refusal());
    EXPECT_EQ(next.refusal()->code, ErrorCode::internal);
  }
}

TEST(MeterScope, AnAffordableSiblingCanUseTheWorkAnEarlierChildCouldNot) {
  Context ctx(Domain{}, Budget{.compilation_steps = 2, .attempt_steps = 1, .decision_steps = 10});
  EXPECT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "parent work"));
  {
    const MeterScope child(ctx, ScopeKind::decision, ctx.budget().decision_steps);
    const auto cut = ctx.spend_ops(SaturatingCount(2 * kStepOps), "unaffordable child");
    ASSERT_FALSE(cut);
    ASSERT_TRUE(cut.error().resource());
    EXPECT_EQ(cut.error().resource()->name, "compilation_steps");
  }
  {
    const MeterScope child(ctx, ScopeKind::attempt, ctx.budget().attempt_steps);
    EXPECT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "affordable child"));
  }
  EXPECT_EQ(ctx.work_spent(), 2U);
  {
    const MeterScope child(ctx, ScopeKind::decision, ctx.budget().decision_steps);
    EXPECT_EQ(ctx.work_left(), 0U);
    EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "exhausted parent"));
  }
  {
    const MeterScope pricing(ctx, ScopeKind::pricing, 1);
    EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "shared pricing"));
  }
  {
    const MeterScope certificate(ctx, ScopeKind::certificate, 1);
    EXPECT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps), "independent certificate"));
  }
  EXPECT_EQ(ctx.work_spent(), 3U);
}

// What a charged scope memoizes is kept (its work is every build's: nothing for a check to hide), so the same query
// outside it is a memo hit; an uncharged scope's is computed again (ItsMemoizedWorkIsChargedAgainOutside).
TEST(MeterScope, AChargedScopesMemoIsKept) {
  const std::string_view query = "(n + m + 1)^12 * (n + 2)";
  Context fresh(Domain(), Budget{.compilation_steps = 1'000'000});
  (void)value_or_fail(fresh.parse(query));
  const std::uint64_t first = fresh.work_spent();
  (void)value_or_fail(fresh.parse(query));
  const std::uint64_t memoized = fresh.work_spent() - first;
  Context charged(Domain(), Budget{.compilation_steps = 1'000'000});
  {
    const MeterScope scope(charged, ScopeKind::attempt, 1'000'000);
    (void)value_or_fail(charged.parse(query));
  }
  const std::uint64_t inside = charged.work_spent();
  (void)value_or_fail(charged.parse(query));
  EXPECT_LE(charged.work_spent() - inside, memoized + 1); // a step's operations left in the scope's meter
  EXPECT_LT(memoized + 1, first);
}

// The work left is the meter in force's: inside a scope its allowance less what it spent, the compilation's outside;
// none once refused.
TEST(MeterScope, TheWorkLeftIsTheScopes) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  EXPECT_EQ(ctx.work_left(), 1'000'000U - ctx.work_spent());
  {
    const MeterScope outer(ctx, ScopeKind::attempt, 5'000);
    EXPECT_EQ(ctx.work_left(), 5'000U);
    (void)value_or_fail(ctx.parse("(n + 1)^6"));
    EXPECT_LT(ctx.work_left(), 5'000U);
    {
      const MeterScope inner(ctx, ScopeKind::attempt, 10);
      EXPECT_EQ(ctx.work_left(), 10U);
      EXPECT_TRUE(refused(ctx.parse("(n + m + 1)^30")));
      EXPECT_EQ(ctx.work_left(), 0U);
    }
    EXPECT_GT(ctx.work_left(), 0U);
  }
}

// A recipe's limit is its own (ScopeKind::attempt): the steps it is given, however much the compilation spent before
// it, so that whether it stops depends on its own work only (the meter guards, it never rations); only near the guard
// around it does it get what is left, so that it stops before it would take the compilation past that guard.
TEST(MeterScope, ARecipesLimitDoesNotShrink) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  (void)value_or_fail(ctx.parse("(n + m + 2)^25")); // the compilation's own work first
  ASSERT_GT(ctx.work_spent(), 0U);
  for (const std::uint64_t steps : {std::uint64_t{5'000}, std::uint64_t{50'000}}) {
    const MeterScope scope(ctx, ScopeKind::attempt, steps);
    EXPECT_EQ(ctx.work_left(), steps); // not steps less what the compilation spent, nor a share of what is left
  }
  Context tight(Domain(), Budget{.compilation_steps = 2'000});
  (void)value_or_fail(tight.parse("(n + 1)^6"));
  const std::uint64_t left = tight.work_left();
  ASSERT_LT(left, 2'000U);
  {
    const MeterScope scope(tight, ScopeKind::attempt, 2'000); // a recipe's whole limit, near the guard
    EXPECT_EQ(tight.work_left(), left);
    const auto parsed = tight.parse("(n + m + 2)^25"); // within the recipe's limit, or refused by it alone
    EXPECT_TRUE(parsed.has_value() || parsed.error().code == ErrorCode::budget_exceeded);
  }
  EXPECT_LE(tight.work_spent(), 2'000U); // whatever the recipe spent, the compilation stays within its guard
}

// Pricing debits the active recipe as well as the compilation.
TEST(MeterScope, ASizesWorkIsChargedToTheEnclosingMeter) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  const MeterScope recipe(ctx, ScopeKind::attempt, 10'000);
  const std::uint64_t left = ctx.work_left();
  const std::uint64_t before = ctx.work_spent();
  {
    const MeterScope size(ctx, ScopeKind::pricing, 1'000'000);
    ASSERT_TRUE(ctx.spend_ops(SaturatingCount(2) * kStepOps, "pricing a size"));
    ASSERT_FALSE(size.refusal());
  }
  EXPECT_EQ(ctx.work_left(), left - 2);
  EXPECT_EQ(ctx.work_spent(), before + 2);
  EXPECT_FALSE(recipe.refusal().has_value());
}

// An optional exact decision (detail::decided_within) is a recipe: within its limit its answer, its steps the meter's
// around it; past it none, the safe answer, counted (Context::undecided), and the compilation goes on.
TEST(MeterScope, ADecisionPastItsLimitIsUndecidedAndCounted) {
  Context ctx(Domain(), Budget{.compilation_steps = 1'000'000, .decision_steps = 100});
  const std::uint64_t before = ctx.work_spent();
  const std::optional<bool> cheap =
      detail::decided_within(ctx, [&] { return std::optional<bool>(ctx.parse("n + 1").has_value()); });
  EXPECT_EQ(cheap, std::optional<bool>(true));
  EXPECT_EQ(ctx.undecided(), 0U);
  const std::optional<bool> dear =
      detail::decided_within(ctx, [&] { return std::optional<bool>(ctx.parse("(n + m + 1)^30").has_value()); });
  EXPECT_FALSE(dear.has_value());
  EXPECT_EQ(ctx.undecided(), 1U);
  // no BudgetStops observer collected it: the enclosing phase reports it, with the setting that stopped it
  EXPECT_EQ(ctx.uncollected_decision_stops(), 1U);
  ASSERT_EQ(ctx.decision_remedies_since(0).size(), 1U);
  EXPECT_EQ(ctx.decision_remedies_since(0).front().limit, "decision_steps");
  EXPECT_GT(ctx.work_spent(), before);       // the decisions' steps are the compilation's
  EXPECT_LE(ctx.work_spent(), before + 200); // each at most its limit
  EXPECT_FALSE(refused(ctx.parse("n + 2"))); // and the compilation goes on
}

// Only a decision's own stop is counted (not any refusal): at its limit of work, not a refusal it inherits from a
// scope already refused around it, nor another budget's (a number past the bits, which is the question's answer, not a
// runaway); and a candidate's stop is its caller's to report (Selector::optional: a cut), not counted here.
TEST(MeterScope, OnlyADecisionsOwnStopIsCounted) {
  const auto dear = [](Context &ctx) {
    return detail::decided_within(ctx, [&] { return std::optional<bool>(ctx.parse("(n + m + 1)^30").has_value()); });
  };
  Context own(Domain(), Budget{.compilation_steps = 1'000'000, .decision_steps = 10});
  EXPECT_FALSE(dear(own).has_value()); // past its own work, within the compilation's
  EXPECT_EQ(own.undecided(), 1U);
  EXPECT_FALSE(refused(own.parse("(n + m + 1)^30"))); // the compilation's work is the budget's
  Context inherited(Domain(), Budget{.compilation_steps = 1'000'000});
  {
    const MeterScope around(inherited, ScopeKind::check, 10);
    EXPECT_TRUE(refused(inherited.parse("(n + m + 1)^30")));
    EXPECT_FALSE(dear(inherited).has_value());
  }
  EXPECT_EQ(inherited.undecided(), 0U);
  Context bits(Domain(), Budget{.number_bits = 64});
  EXPECT_FALSE(detail::decided_within(bits, [&] {
                 return std::optional<bool>(bits.parse("2^(2^20)").has_value());
               }).has_value());
  EXPECT_EQ(bits.undecided(), 0U);
  Context candidate(Domain(), Budget{.compilation_steps = 1'000'000});
  {
    const MeterScope scope(candidate, ScopeKind::attempt, 100);
    EXPECT_TRUE(refused(candidate.parse("(n + m + 1)^30")));
    EXPECT_TRUE(scope.stopped());
  }
  EXPECT_EQ(candidate.undecided(), 0U);
}

TEST(MeterScope, ADecisionReportedInItsOwnScopeDoesNotEnterTheEnclosingPhasesStops) {
  Context ctx(Domain{}, Budget{.decision_steps = 0});
  BudgetStops::Causes causes;
  {
    const BudgetStops stops(ctx, causes);
    const MeterScope decision(ctx, ScopeKind::decision, ctx.budget().decision_steps);
    EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps), "one step"));
  }
  EXPECT_EQ(ctx.undecided(), 1U);
  EXPECT_EQ(ctx.uncollected_decision_stops(), 0U);
  EXPECT_TRUE(ctx.decision_remedies_since(0).empty());
  ASSERT_TRUE(causes.contains("decision_steps"));
  EXPECT_EQ(causes.at("decision_steps").advice(), "Raise decision_steps to at least 1 with --budget decision_steps=1.");
}

TEST(MeterScope, AChildOwnsItsFractionAndDebitsTheParentSeparately) {
  for (std::uint64_t steps = 0; steps < 4; ++steps) {
    for (const bool nested : {false, true}) {
      SCOPED_TRACE(steps);
      SCOPED_TRACE(nested);
      Context ctx(Domain{}, Budget{.compilation_steps = 10, .decision_steps = steps});
      ASSERT_TRUE(ctx.spend_ops(SaturatingCount(kStepOps / 2), "parent half-step"));
      const auto run = [&] {
        const MeterScope child(ctx, ScopeKind::decision, steps);
        EXPECT_TRUE(ctx.spend_ops(SaturatingCount(steps) * kStepOps + kStepOps / 2, "child work"));
        EXPECT_EQ(child.spent(), steps);
        EXPECT_FALSE(ctx.spend_ops(SaturatingCount(kStepOps / 2), "child passes its allowance"));
      };
      if (nested) {
        const MeterScope attempt(ctx, ScopeKind::attempt, 10);
        run();
      } else {
        run();
      }
      EXPECT_EQ(ctx.work_spent(), steps + 1);
    }
  }
}

TEST(MeterScope, SearchProbesDebitFractionalWork) {
  for (std::uint64_t steps = 0; steps < 4; ++steps) {
    SCOPED_TRACE(steps);
    const Context ctx(Domain{}, Budget{.compilation_steps = steps});
    auto &meter = detail::meter_of(ctx);
    for (std::uint64_t part = 0; part < 2 * steps + 2; ++part) {
      detail::Probe probe(meter);
      ASSERT_TRUE(probe.meter().spend_ops(kStepOps / 2, "probe work"));
      EXPECT_EQ(probe.charge(meter, "a search point").has_value(), part < 2 * steps + 1);
    }
    EXPECT_EQ(ctx.work_spent(), steps);
  }
}

// The unavailable expression (XId{}, what an operation past a refusal leaves) never becomes a completed number: every
// operation on it is unavailable, even where its other operand would decide the value (0 times it, 1 to its power),
// and the arena goes on.
TEST(MeterScope, AnUnavailableExactExpressionCannotBecomeACompletedNumber) {
  Context ctx;
  Formulas formulas;
  ExactExprs exact(ctx, formulas);
  const XId zero = exact.number(Rational(0));
  const XId one = exact.number(Rational(1));
  const XId two = exact.number(Rational(2));
  const XId missing{};
  EXPECT_FALSE(exact.rational(missing));
  EXPECT_EQ(exact.add(two, missing), missing);
  EXPECT_EQ(exact.mul(zero, missing), missing);
  EXPECT_EQ(exact.quotient(zero, missing), missing);
  EXPECT_EQ(exact.pow(one, missing), missing);
  EXPECT_EQ(exact.sqrt(missing), missing);
  EXPECT_EQ(exact.rational(two), Rational(2));
  EXPECT_NE(exact.number(Rational(3)), XId{});
}

TEST(MeterScope, AttemptAndDecisionDefaultsAreIndependentOfCompilationLimits) {
  constexpr Budget kSmall{.compilation_steps = 1'000};
  EXPECT_EQ(kSmall.attempt_steps, 5'000'000U);
  EXPECT_EQ(kSmall.decision_steps, 5'000'000U);
  constexpr Budget kSet{.compilation_steps = 1'000, .decision_steps = 7};
  EXPECT_EQ(kSet.decision_steps, 7U);
  EXPECT_EQ(kSet.attempt_steps, kSmall.attempt_steps);
}

// Work done outside marble_math on its numbers is charged by the cost model: 1,024 products of 100 limbs, 5,000
// operations each (schoolbook, x·y/2), are 5,000 steps; past the work left, refused.
TEST(MeterScope, ProductsAreChargedByTheModel) {
  const Context ctx(Domain(), Budget{.compilation_steps = 1'000'000});
  constexpr std::uint64_t kBits = 6'336; // 1 + 6,336 / 64 = 100 limbs in the model
  const std::uint64_t before = ctx.work_spent();
  ASSERT_TRUE(ctx.spend_products(SaturatingCount(1'024), kBits, kBits, "products").has_value());
  EXPECT_EQ(ctx.work_spent() - before, 5'000U);
  std::expected<void, Error> past = ctx.spend_products(SaturatingCount(1'000'000), kBits, kBits, "products");
  ASSERT_FALSE(past.has_value());
  EXPECT_EQ(past.error().code, ErrorCode::budget_exceeded);
}

TEST(MeterScope, TheWorkNeededByAPrecheckCanBeSetWithoutSpendingIt) {
  constexpr std::uint64_t kBits = 6'336; // 5,000 operations per product
  for (const auto limit : {19'999U, 20'000U}) {
    const Context ctx(Domain{}, Budget{.compilation_steps = limit});
    EXPECT_EQ(ctx.fits_products(SaturatingCount(4'096), kBits, kBits, "products"), limit == 20'000);
    EXPECT_EQ(ctx.work_spent(), 0U);
    if (limit < 20'000) {
      ASSERT_TRUE(ctx.meter_refusal());
      ASSERT_TRUE(ctx.meter_refusal()->resource());
      EXPECT_EQ(ctx.meter_refusal()->resource()->remedy.advice(),
                "Raise compilation_steps to at least 20000 with --budget compilation_steps=20000.");
    }
  }
}

// A precheck asks the same model and charges nothing (affords_products: dense's, before its exact work); a gcd is
// charged by its own model (spend_gcds: Gram–Schmidt's contents), more than a product of the same numbers.
TEST(MeterScope, APrecheckChargesNothing) {
  const Context ctx(Domain(), Budget{.compilation_steps = 10'000});
  constexpr std::uint64_t kBits = 6'336; // 100 limbs: 5,000 operations a product, 1,024 operations a step
  EXPECT_TRUE(ctx.affords_products(SaturatingCount(1'024), kBits, kBits));  // 5,000 steps
  EXPECT_FALSE(ctx.affords_products(SaturatingCount(4'096), kBits, kBits)); // 20,000 steps
  EXPECT_EQ(ctx.work_spent(), 0U);
  const std::uint64_t before = ctx.work_spent();
  ASSERT_TRUE(ctx.spend_gcds(SaturatingCount(64), kBits, kBits, "gcds").has_value());
  const std::uint64_t gcds = ctx.work_spent() - before;
  const Context other(Domain(), Budget{.compilation_steps = 10'000});
  ASSERT_TRUE(other.spend_products(SaturatingCount(64), kBits, kBits, "products").has_value());
  EXPECT_GT(gcds, other.work_spent());
  EXPECT_FALSE(ctx.spend_gcds(SaturatingCount(100'000), kBits, kBits, "gcds").has_value());
}

} // namespace
} // namespace marble::math
