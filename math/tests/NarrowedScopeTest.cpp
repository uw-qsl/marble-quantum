// A formula's answers read the scope's extents only where it names an axis: asked again under a scope that differs
// only in axes it leaves unnamed (another comprehension whose other components are numbered again, or have other
// extents), its canonical form and its range are the ones already found, at no further work; asked where an axis it
// names has another extent, they are found again, and may differ.

#include <string>
#include <string_view>
#include <vector>

#include "Cost.h"
#include "FormulaFixture.h"

namespace marble::math {
namespace {

using testing::value_or_fail;

struct Asked {
  std::string answer;
  std::uint64_t work = 0;
};

class NarrowedScopes : public ::testing::Test {
protected:
  // A scope of the row $i over 2^n and the column $j over `columns`, each extent a literal.
  Scope scopeOf(const std::vector<std::int64_t> &columns) {
    std::vector<PolyId> extents;
    extents.reserve(columns.size());
    for (const std::int64_t extent : columns) {
      extents.push_back(ctx.constant(Rational(extent)));
    }
    return Scope({{.name = "i", .extents = {testing::read(ctx, "2^n")}}, {.name = "j", .extents = extents}});
  }

  // A question under `scope` first, so that its own entry (its extents checked once for the Context) is made before
  // the work measured.
  void enter(const Scope &scope) {
    (void)value_or_fail(canonical(ctx, formulas, value_or_fail(parse_formula(formulas, "$i")), scope));
  }

  Asked canonicalUnder(std::string_view source, const Scope &scope) {
    enter(scope);
    const ExprId e = value_or_fail(parse_formula(formulas, source));
    const std::uint64_t before = ctx.work_spent();
    const PolyId form = value_or_fail(canonical(ctx, formulas, e, scope));
    return {.answer = ctx.text(form), .work = ctx.work_spent() - before};
  }

  Asked rangeUnder(std::string_view source, const Scope &scope) {
    enter(scope);
    const ExprId e = value_or_fail(parse_formula(formulas, source));
    const std::uint64_t before = ctx.work_spent();
    const std::optional<Interval> range = value_or_fail(interval(ctx, formulas, e, scope));
    const std::string text = range ? "[" + ctx.text(range->lo) + ", " + ctx.text(range->hi) + "]" : "unknown";
    return {.answer = text, .work = ctx.work_spent() - before};
  }

  Context ctx{testing::domain_of("n >= 8")};
  Formulas formulas;
};

// Comparisons of a loader's kind, each naming the row and one column component: the column's other components, their
// count and their extents do not change what a canonical form reads.
TEST_F(NarrowedScopes, ACanonicalFormIsFoundOnceWhereOnlyUnnamedAxesDiffer) {
  // each names $j.2, of 3 values in every scope here
  for (const std::string_view source :
       {"[($i >> 5) & 1 == $j.2]", "[parity($i & 12) == $j.2]", "[(-1) ^ (($i >> 3) & 1) + 1 == $j.2]",
        "(1 + (-1) ^ (($i >> 1) + $j.2)) / 2"}) {
    const Asked first = canonicalUnder(source, scopeOf({2, 3, 2, 2}));
    EXPECT_GT(first.work, 0U) << source;
    for (const std::vector<std::int64_t> &columns :
         {std::vector<std::int64_t>{2, 3}, std::vector<std::int64_t>{2, 3, 2, 2, 2, 2},
          std::vector<std::int64_t>{3, 3, 3, 3}, std::vector<std::int64_t>{7, 3, 2, 7, 2}}) {
      const Asked again = canonicalUnder(source, scopeOf(columns));
      EXPECT_EQ(again.answer, first.answer) << source;
      EXPECT_EQ(again.work, 0U) << source << " under " << columns.size() << " columns";
    }
  }
}

// Where an axis the formula names has another extent, the form is found again: [$j.2 < 4] is 1 on a component of 4
// values and a comparison on one of 8.
TEST_F(NarrowedScopes, ACanonicalFormIsFoundAgainWhereANamedAxisDiffers) {
  const Asked four = canonicalUnder("[$j.2 < 4]", scopeOf({3, 4, 2}));
  const Asked eight = canonicalUnder("[$j.2 < 4]", scopeOf({3, 8, 2}));
  EXPECT_EQ(four.answer, "1");
  EXPECT_NE(eight.answer, "1");
  EXPECT_GT(eight.work, 0U);
  // and a component numbered past the column's axes reads no extent at all: no answer of a scope that has one
  const Asked shorter = canonicalUnder("[$j.2 < 4]", scopeOf({3}));
  EXPECT_NE(shorter.answer, "1");
}

// The row's whole extent is read where the formula names the row whole, so a scope with another row extent finds the
// form again.
TEST_F(NarrowedScopes, AWholeVariableReadsEveryExtentOfIt) {
  const Scope wide = scopeOf({2, 2});
  const Scope narrow({{.name = "i", .extents = {ctx.constant(Rational(4))}},
                      {.name = "j", .extents = {ctx.constant(Rational(2)), ctx.constant(Rational(2))}}});
  const Asked first = canonicalUnder("[$i < 4] * [$j.1 == 0]", wide);
  const Asked second = canonicalUnder("[$i < 4] * [$j.1 == 0]", narrow);
  EXPECT_NE(first.answer, second.answer);
  EXPECT_GT(second.work, 0U);
}

// A range is the same answer: found once where only unnamed axes differ, again where a named one does.
TEST_F(NarrowedScopes, ARangeIsFoundOnceWhereOnlyUnnamedAxesDiffer) {
  for (const std::string_view source : {"(($i >> 5) & 1) + $j.2", "parity($i & 12) + 2 * $j.2", "$j.2 - ($i >> 7)"}) {
    const Asked first = rangeUnder(source, scopeOf({2, 3, 2}));
    EXPECT_GT(first.work, 0U) << source;
    for (const std::vector<std::int64_t> &columns :
         {std::vector<std::int64_t>{2, 3}, std::vector<std::int64_t>{5, 3, 2, 2}, std::vector<std::int64_t>{7, 3}}) {
      const Asked again = rangeUnder(source, scopeOf(columns));
      EXPECT_EQ(again.answer, first.answer) << source;
      EXPECT_EQ(again.work, 0U) << source << " under " << columns.size() << " columns";
    }
  }
  EXPECT_EQ(rangeUnder("$j.2 + 1", scopeOf({2, 3})).answer, "[1, 3]");
  EXPECT_EQ(rangeUnder("$j.2 + 1", scopeOf({2, 5})).answer, "[1, 5]");
}

// A scope's extents are checked once for the Context (each an index that reads no variable and is not empty on the
// whole domain): a new scope over extents already checked, in another order and number, as each of bracket signs'
// alternatives enters one, is entered at the same work whether it has 256 components or 4096 (none of them checked
// again); an extent empty on the domain is refused in every scope over it, its refusal never kept as a check passed.
TEST_F(NarrowedScopes, AScopesExtentsAreCheckedOnceForTheContext) {
  const auto many = [](std::int64_t count, std::int64_t first) {
    std::vector<std::int64_t> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::int64_t k = 0; k < count; ++k) {
      out.push_back((k + first) % 3 == 0 ? 3 : 2);
    }
    return out;
  };
  enter(scopeOf(many(3, 0)));
  // the operations of entering, counted from a step's start
  const auto entering = [&](const std::vector<std::int64_t> &columns) {
    ctx.settle_work();
    const std::uint64_t before = ctx.work_spent();
    enter(scopeOf(columns));
    return static_cast<std::int64_t>((ctx.work_spent() - before) * kStepOps);
  };
  const std::int64_t few = entering(many(256, 1));
  EXPECT_LE(entering(many(4096, 2)), few + static_cast<std::int64_t>(kStepOps)); // the two steps' roundings
  for (int again = 0; again < 2; ++again) {
    Scope empty = scopeOf({2, 3});
    Scope::Variable column = *empty.find("j");
    column.extents.push_back(ctx.constant(Rational(0)));
    empty.drop_last();
    empty.add(std::move(column));
    const std::expected<PolyId, Error> form =
        canonical(ctx, formulas, value_or_fail(parse_formula(formulas, "$i")), empty);
    ASSERT_FALSE(form.has_value()) << again;
    EXPECT_EQ(form.error().code, ErrorCode::misuse) << again;
  }
}

} // namespace
} // namespace marble::math
