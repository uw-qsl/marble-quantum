// Rewriting formula trees (Rewrite.h): substitution, a binder's variable given a value or opened,
// a free variable bound; new nodes only, and a shared formula walked once per binder depth.

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "FormulaArena.h"
#include "FormulaFixture.h"
#include "marble/math/FormulaProjection.h"
#include "marble/math/Rewrite.h"

namespace marble::math {
namespace {

using testing::value_or_fail;
using Rewrites = testing::FormulaFixture;

TEST_F(Rewrites, ASubstitutionReplacesAVariableAndEachOfItsComponents) {
  const ExprId e = read("$x.1 + 2 * $x.2 + $y");
  const auto with = [&](std::string name, std::vector<std::uint32_t> path, std::string_view image) {
    const std::vector<Substitution> one = {{.name = std::move(name), .path = std::move(path), .image = read(image)}};
    return print(value_or_fail(substitute(formulas, e, one)));
  };
  EXPECT_EQ(with("x", {}, "($i, $j + 1)"), "$i + 2 * ($j + 1) + $y"); // a tuple's items
  EXPECT_EQ(with("x", {}, "$z"), "$z.1 + 2 * $z.2 + $y");             // a variable's components
  EXPECT_EQ(with("x", {2}, "$k"), "$x.1 + 2 * $k + $y");              // one component
  EXPECT_EQ(with("w", {}, "$k"), print(e));                           // nothing to replace
  EXPECT_EQ(value_or_fail(substitute(formulas, e, {})), e);           // kept, not rebuilt
}

// An image under the formula's binders keeps its meaning: the bound indices free in it move out as many binders, so
// $^1 (the first binder outside the text) is still $^1 under the sum, its index one more.
TEST_F(Rewrites, AnImageUnderBindersKeepsItsMeaning) {
  const ExprId e = read("sum $k : Range N. $k * $x");
  const std::vector<Substitution> one = {{.name = "x", .image = read("$^1 + 1")}};
  const ExprId out = value_or_fail(substitute(formulas, e, one));
  EXPECT_EQ(out, read("sum $k : Range N. $k * ($^1 + 1)"));
  EXPECT_NE(out, read("sum $k : Range N. $k * ($k + 1)"));
}

TEST_F(Rewrites, ProjectingSharedRootsVisitsTheirSubformulasOnce) {
  std::vector<std::uint64_t> work;
  for (const unsigned count : {16U, 32U, 64U, 128U, 256U}) {
    std::vector<ExprId> roots;
    ExprId prefix = read("$x.1 + $x.2");
    const ExprId step = read("$y - (1 << 100)");
    for (unsigned index = 0; index < count; ++index) {
      prefix = value_or_fail(formula(formulas, {.op = FormulaOp::sub, .args = {prefix, step}}));
      roots.push_back(prefix);
    }
    for (const ExprId bound : {read("$z"), read("$^1 + 1")}) {
      const std::vector<Substitution> projection = {{.name = "x", .path = {2}, .image = bound},
                                                    {.name = "x", .image = read("($t, $y)")}};
      const ExprId underBinder =
          value_or_fail(formula(formulas, {.op = FormulaOp::sum, .args = {prefix}, .shape = {read("2")}}));
      roots.push_back(underBinder);
      std::vector<ExprId> images;
      const auto spent = testing::steps_in(
          ctx, [&] { images = value_or_fail(substitute_formulas(ctx, formulas, roots, projection)); });
      ASSERT_EQ(images.size(), roots.size());
      const ExprId base = value_or_fail(formula(formulas, {.op = FormulaOp::add, .args = {read("$t"), bound}}));
      ExprId expected = base;
      for (std::size_t index = 0; index < count; ++index) {
        expected = value_or_fail(formula(formulas, {.op = FormulaOp::sub, .args = {expected, step}}));
        EXPECT_EQ(images[index], expected);
      }
      const auto inside = bound == read("$z") ? bound : read("$^2 + 1");
      ExprId body = value_or_fail(formula(formulas, {.op = FormulaOp::add, .args = {read("$t"), inside}}));
      for (unsigned index = 0; index < count; ++index) {
        body = value_or_fail(formula(formulas, {.op = FormulaOp::sub, .args = {body, step}}));
      }
      EXPECT_EQ(images.back(),
                value_or_fail(formula(formulas, {.op = FormulaOp::sum, .args = {body}, .shape = {read("2")}})));
      roots.pop_back();
      if (bound == read("$z")) {
        work.push_back(spent);
      }
    }
  }
  ASSERT_GT(work.back(), 0U);
  for (std::size_t rung = work.size() / 2 + 1; rung < work.size(); ++rung) {
    EXPECT_LE(work[rung], 2 * work[rung - 1] + 1);
  }
}

TEST_F(Rewrites, InstantiatingGivesTheBindersVariableAValue) {
  const ExprId sum = read("sum $k : Range N. $k * $x + (sum $j : Range 2. $j * $k + $^1)");
  const ExprId body = node(formulas, sum).args[0];
  EXPECT_EQ(value_or_fail(instantiate(formulas, body, read("$y + 1"))),
            read("($y + 1) * $x + (sum $j : Range 2. $j * ($y + 1) + $^1)"));
  const ExprId pair = read("sum $p : Range 2 * Range 3. $p.1 + 2 * $p.2");
  EXPECT_EQ(value_or_fail(instantiate(formulas, node(formulas, pair).args[0], read("$q"))), read("$q.1 + 2 * $q.2"));
  EXPECT_EQ(value_or_fail(instantiate(formulas, node(formulas, pair).args[0], read("(1, $y)"))), read("1 + 2 * $y"));
}

// Opening a binder's variable as a fresh free variable, then binding it again, gives the body back.
TEST_F(Rewrites, OpeningThenBindingIsTheIdentity) {
  for (const std::string_view source :
       {"sum $k : Range N. $k * $x + (sum $j : Range 2. $j * $k + $^1)", "sum $p : Range 2 * Range 3. $p.1 * $p.2",
        "prod $k : Range n. (if ($x >> $k & 1) == 1 then $k else 1)"}) {
    const ExprId body = node(formulas, read(source)).args[0];
    const ExprId open = value_or_fail(instantiate(formulas, body, read("$fresh")));
    EXPECT_EQ(value_or_fail(abstract(formulas, open, "fresh")), body) << source;
  }
}

// A subformula reading no bound variable is replaced wherever it occurs; one that reads one is refused.
TEST_F(Rewrites, ASubformulaIsReplacedWhereItOccurs) {
  const ExprId e = read("($x div 2 + 1) * 3 + (sum $k : Range N. $k * ($x div 2))");
  const std::vector<std::pair<ExprId, ExprId>> images = {{read("$x div 2"), read("$q + 1")}};
  EXPECT_EQ(value_or_fail(replace(formulas, e, images)), read("($q + 1 + 1) * 3 + (sum $k : Range N. $k * ($q + 1))"));
  const ExprId body = node(formulas, read("sum $k : Range N. $k + 1")).args[0];
  const std::vector<std::pair<ExprId, ExprId>> bound = {{body, read("0")}};
  EXPECT_FALSE(replace(formulas, e, bound).has_value());
}

// An image is walked too: a subformula replaced inside another's image is replaced there (such as the exponential
// split's factor 2^(x + y) inside another split factor's pieces). An image holding what it replaces is a
// misuse.
TEST_F(Rewrites, ReplaceWalksItsImages) {
  const std::vector<std::pair<ExprId, ExprId>> nested = {{read("$x * 2"), read("$y + $x * 3")},
                                                         {read("$x * 3"), read("$z")}};
  EXPECT_EQ(value_or_fail(replace(formulas, read("$x * 2 + $x * 3 + 1"), nested)), read("$y + $z + $z + 1"));
  const std::vector<std::pair<ExprId, ExprId>> chained = {{read("$x * 2"), read("$y * 2")},
                                                          {read("$y * 2"), read("$z")}};
  EXPECT_EQ(value_or_fail(replace(formulas, read("$x * 2 + 1"), chained)), read("$z + 1"));
  const std::vector<std::pair<ExprId, ExprId>> cycle = {{read("$x * 2"), read("$x * 2 + 1")}};
  EXPECT_FALSE(replace(formulas, read("$x * 2"), cycle).has_value());
  const std::vector<std::pair<ExprId, ExprId>> loop = {{read("$x * 2"), read("$y * 2")},
                                                       {read("$y * 2"), read("$x * 2")}};
  EXPECT_FALSE(replace(formulas, read("$x * 2"), loop).has_value());
}

// A rewriting's units left out from the leaves up: zero summands, one factors, a product of zero; the rest as written.
TEST_F(Rewrites, UnitsArePruned) {
  EXPECT_EQ(value_or_fail(pruned(formulas, read("$i + 0 - 0"))), read("$i"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("$i * 1 + $j * 0 * $k"))), read("$i"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("[$i + 0 <= 2 * $j * 1]"))), read("[$i <= 2 * $j]"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("0 + 0"))), read("0"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("1 * 1"))), read("1"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("-(0 * $i) + $j"))), read("$j"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("sum $k : Range N. $k * 1 + 0"))), read("sum $k : Range N. $k"));
  const ExprId kept = read("($i + 1) * ($j - 1) + 2 * $i"); // no unit: the same node
  EXPECT_EQ(value_or_fail(pruned(formulas, kept)), kept);
  EXPECT_EQ(value_or_fail(pruned(formulas, read("0 - $i"))), read("-$i"));
  EXPECT_EQ(value_or_fail(pruned(formulas, read("0 - 0"))), read("0"));
}

// A rewriting keeps each node's sort: a scalar product with a 0 factor is the scalar 0.0, an index one the index 0, and
// a power of the scalar 0.0 is the scalar power still (2.0 * 0 + 0.5 ^ ($i - 1) as an index base).
TEST_F(Rewrites, PruningKeepsTheSort) {
  for (const char *text : {"exp($i) * 0", "2.0 * 0", "0 * 0.5 * $i", "($i - $i) * 0 + 2.0 * 0", "0 * (2.0 + $j)"}) {
    const ExprId e = read(text);
    const ExprId out = value_or_fail(pruned(formulas, e));
    EXPECT_EQ(out, read("0.0")) << text;
    EXPECT_EQ(sort(formulas, out), sort(formulas, e)) << text;
  }
  for (const char *text : {"$i * 0", "0 * $j * N", "($i + 1) * 0 + 0"}) {
    EXPECT_EQ(value_or_fail(pruned(formulas, read(text))), read("0")) << text;
  }
  for (const char *text : {"(2.0 * 0 + N) ^ ($i - 1)", "(0.5 + 0 * $i) ^ ($j - 2)", "$i * 1 + 2.0 * 0 * $j"}) {
    const ExprId e = read(text);
    EXPECT_EQ(sort(formulas, value_or_fail(pruned(formulas, e))), Sort::scalar) << text;
  }
  // a scalar unit that carries the sort stays, or an integer literal beside it becomes the decimal that carries it
  for (const auto &[in, out] : std::initializer_list<std::pair<const char *, const char *>>{
           {"1.0 * N", "1.0 * N"},
           {"N + 0.0", "N + 0.0"},
           {"-1 * 1.0", "-1.0"},
           {"-1 * 1.0 * $i", "-1.0 * $i"},
           {"N + 1 + 0.0", "N + 1.0"},
           {"2 * 1.0 * exp($i)", "2 * exp($i)"},
           {"N * 1.0 * 1", "N * 1.0"},
           {"1.0 * 1", "1.0"},
           {"0.0 + 0", "0.0"},
           {"$i - 0.0", "$i - 0.0"},
           {"0.0 - $i", "0.0 - $i"},
           {"exp($i) - 0.0", "exp($i)"},
           {"-(0.0)", "0.0"},
       }) {
    const ExprId e = read(in);
    const ExprId got = value_or_fail(pruned(formulas, e));
    EXPECT_EQ(got, read(out)) << in << " as " << text(formulas, got);
    EXPECT_EQ(sort(formulas, got), sort(formulas, e)) << in;
  }
}

TEST_F(Rewrites, FreeVariablesInTheOrderTheyAreRead) {
  EXPECT_EQ(free_variables(formulas, read("$y * (sum $k : Range N. $k + $x) + $y.2 + $z")),
            (std::vector<std::string>{"y", "x", "z"}));
  EXPECT_TRUE(free_variables(formulas, read("sum $k : Range N. $k")).empty());
}

// e_(k+1) = e_k * e_k + 1, 60 deep: a graph of about 120 nodes and a tree of 2^60, which no walk of the tree finishes.
// Each rewrite makes at most a copy of the graph.
TEST_F(Rewrites, ASharedFormulaIsNotWalkedAsItsTree) {
  ExprId e = read("$x + 1");
  const ExprId one = read("1");
  for (int i = 0; i < 60; ++i) {
    const ExprId square = value_or_fail(formula(formulas, Formula{.op = FormulaOp::mul, .args = {e, e}}));
    e = value_or_fail(formula(formulas, Formula{.op = FormulaOp::add, .args = {square, one}}));
  }
  const std::size_t graph = formulas.arena().entries.size();
  const std::vector<Substitution> rename = {{.name = "x", .image = read("$y")}};
  const ExprId renamed = value_or_fail(substitute(formulas, e, rename));
  EXPECT_EQ(free_variables(formulas, renamed), (std::vector<std::string>{"y"}));
  const ExprId bound = value_or_fail(abstract(formulas, renamed, "y"));
  EXPECT_EQ(value_or_fail(instantiate(formulas, bound, read("$x"))), e);
  EXPECT_LE(formulas.arena().entries.size(), 3 * graph); // the renamed copy and the bound one
}

} // namespace
} // namespace marble::math
