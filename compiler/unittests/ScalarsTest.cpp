// The scalar part of a class (Select/Scalars.h) on an e-graph with cycles: a ring of k classes, each holding a sum that
// reads the next, and a class whose sum reads itself. Every class answers whatever is asked first, the answers do not
// depend on the order of the requests, and the walk reads each class once: the classes walked grow linearly in k.

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <random>
#include <ranges>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Construct/Construction.h"
#include "Normalize/Build.h"
#include "Saturate/Seed.h"
#include "Select/ClassMatrix.h"
#include "Select/Scalars.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/ExactExpr.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"

namespace marble::select {
namespace {

constexpr const char *kType = R"(!marble.matrix<["N"], ["N"]>)";

std::string comp(const std::string &name, const std::string &body) {
  return "      " + name + R"( = marble.comp "i", "j" (#marble.scalar<")" + body + R"(">) : )" + kType + "\n";
}

std::string add(const std::string &out, const std::vector<std::string> &operands) {
  std::string types;
  std::string names;
  for (const auto &operand : operands) {
    names += (names.empty() ? "" : ", ") + operand;
    types += (types.empty() ? "" : ", ") + std::string(kType);
  }
  return "      " + out + " = marble.add " + names + " : (" + types + ") -> " + kType + "\n";
}

// A ring of k classes X_m = {⟦$i + m⟧, X_(m+1) + ⟦3·[$i = $j]⟧} (X_k is X_0), made by merging each sum with the
// comprehension it should equal; the classes X_0 … X_(k-1) in ring order.
struct Ring {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::unique_ptr<saturate::Seeded> seeded;
  std::vector<saturate::ClassId> classes;
};

Ring ring(mlir::MLIRContext &context, std::size_t k) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  std::string body = comp("%d", "3 * [$i == $j]");
  std::vector<std::string> sums;
  for (std::size_t m = 0; m < k; ++m) {
    body += comp(std::format("%c{}", m), std::format("$i + {}", m));
  }
  for (std::size_t m = 0; m < k; ++m) {
    body += add(std::format("%a{}", m), {std::format("%c{}", (m + 1) % k), "%d"});
    sums.push_back(std::format("%a{}", m)); // each sum twice: a sum read once by a sum is flattened into it
    sums.push_back(std::format("%a{}", m));
  }
  body += add("%r", sums);
  const std::string text = "marble.program \"N >= 2\" {\n" + body + "      marble.return %r : " + kType + "\n    }";
  Ring out{.module = mlir::parseSourceString<mlir::ModuleOp>(text, &context), .seeded = nullptr, .classes = {}};
  if (!out.module) {
    ADD_FAILURE() << "the program does not parse";
    return out;
  }
  auto seeds = saturate::seed(*out.module->getOps<ProgramOp>().begin(), {});
  if (mlir::failed(seeds)) {
    ADD_FAILURE() << "no seeds";
    return out;
  }
  out.seeded = std::move(*seeds);
  saturate::EGraph &graph = *out.seeded->graph;
  // The written root's + node reads the sums a_m; a_m's + node reads c_(m+1) and d.
  const auto sumOf = [&](saturate::ClassId c) -> const saturate::ENode * {
    for (const saturate::NodeId n : graph.nodes(graph.find(c))) {
      if (graph.node(n).kind == normalize::Kind::add) {
        return &graph.node(n);
      }
    }
    return nullptr;
  };
  std::vector<saturate::ClassId> sumClasses;
  for (const saturate::ClassId c : graph.classes()) {
    const saturate::ENode *node = sumOf(c);
    const bool pairs = node && node->children.size() == 2 * k &&
                       std::ranges::all_of(std::views::iota(std::size_t{0}, k), [&](std::size_t m) {
                         return graph.find(node->children[2 * m]) == graph.find(node->children[2 * m + 1]);
                       });
    if (pairs) {
      for (std::size_t m = 0; m < k; ++m) {
        sumClasses.push_back(node->children[2 * m]);
      }
      break;
    }
  }
  if (sumClasses.size() != k) {
    ADD_FAILURE() << "the root sum is not found";
    return out;
  }
  for (std::size_t m = 0; m < k; ++m) {
    const saturate::ENode *node = sumOf(sumClasses[(m + k - 1) % k]);
    if (!node) {
      ADD_FAILURE() << "a sum is missing";
      return out;
    }
    const saturate::ClassId next = node->children.front(); // c_m, read by a_(m-1)
    if (!graph.merge(sumClasses[m], next)) {
      ADD_FAILURE() << "the merge failed";
      return out;
    }
  }
  for (const saturate::ClassId c : sumClasses) {
    out.classes.push_back(graph.find(c));
  }
  return out;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// The answers of every class of the ring, asked in `order`, by one Scalars; and the classes it walked.
std::pair<std::map<std::uint32_t, std::optional<math::Rational>>, std::size_t>
answers(Ring &r, const std::vector<std::size_t> &order) {
  saturate::Seeded &seeded = *r.seeded;
  math::ExactExprs exact(seeded.queries->context(), seeded.queries->formulas());
  const math::Names fixed;
  construct::MatchContext match{.queries = *seeded.queries, .build = *seeded.build, .exact = exact, .fixed = fixed};
  Scalars scalars(seeded, match);
  std::map<std::uint32_t, std::optional<math::Rational>> out;
  for (const std::size_t m : order) {
    const std::optional<std::optional<math::Rational>> part = scalars.part(r.classes[m]);
    EXPECT_TRUE(part.has_value()) << "a diagnostic";
    if (part) {
      out[r.classes[m].value] = *part;
    }
  }
  return {out, scalars.steps()};
}

class ScalarsTest : public ::testing::Test {
protected:
  ScalarsTest() { context_.loadDialect<MarbleDialect>(); }
  mlir::MLIRContext context_;
};

// Every class of a ring answers (its comprehension does where its sum leads back), the answers are the same in every
// request order, and the classes walked grow linearly in the ring's length (upper-half slope).
TEST_F(ScalarsTest, ARingIsWalkedOnceInAnyOrder) {
  const std::vector<std::size_t> sizes = {4, 8, 16, 32, 64, 128};
  std::vector<double> walked;
  for (const std::size_t k : sizes) {
    SCOPED_TRACE(k);
    Ring r = ring(context_, k);
    ASSERT_EQ(r.classes.size(), k);
    std::vector<std::size_t> order(k);
    std::ranges::iota(order, std::size_t{0});
    const auto [forward, steps] = answers(r, order);
    for (const auto &[c, part] : forward) {
      EXPECT_TRUE(part.has_value()) << "class " << c << " gives no answer";
    }
    std::vector<std::vector<std::size_t>> orders = {{order.rbegin(), order.rend()}};
    std::mt19937 shuffle(static_cast<std::uint32_t>(k));
    for (int round = 0; round < 3; ++round) {
      std::ranges::shuffle(order, shuffle);
      orders.push_back(order);
    }
    for (const auto &sequence : orders) {
      EXPECT_EQ(answers(r, sequence).first, forward);
    }
    walked.push_back(static_cast<double>(steps));
  }
  const auto middle = sizes.size() / 2;
  const double slope = std::log(walked.back() / walked[middle]) /
                       std::log(static_cast<double>(sizes.back()) / static_cast<double>(sizes[middle]));
  EXPECT_LE(slope, 1.1) << ::testing::PrintToString(walked);
}

// A class whose sum reads itself (X = {⟦$i⟧, X + ⟦3·[$i = $j]⟧}) answers from its comprehension.
TEST_F(ScalarsTest, AClassWhoseSumReadsItselfAnswersFromItsOtherNodes) {
  Ring r = ring(context_, 1);
  ASSERT_EQ(r.classes.size(), 1U);
  const auto [parts, steps] = answers(r, {0});
  ASSERT_EQ(parts.size(), 1U);
  EXPECT_TRUE(parts.begin()->second.has_value());
  EXPECT_GE(steps, 1U);
}

// Every shell is a one-point sum, so the alternating scale merges are exact. The shell makes an acyclic seed for
// each class without giving either reader a witness. Only the first class has an independently readable member.
TEST_F(ScalarsTest, ExactRingsGiveZeroNonzeroAndUnavailableAnswersInAnyOrder) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  std::array<std::size_t, 3> previousScalarWork{};
  std::array<std::size_t, 3> previousMatrixWork{};
  for (const std::size_t length : {4U, 8U, 16U, 32U, 64U, 128U}) {
    for (const int value : {0, 1, 2}) {
      SCOPED_TRACE(length);
      SCOPED_TRACE(value);
      Ring fixture = ring(context_, 1);
      ASSERT_TRUE(fixture.seeded);
      auto &seeded = *fixture.seeded;
      auto &build = *seeded.build;
      auto &graph = *seeded.graph;
      const auto one = build.integer(1);
      const auto two = build.integer(2);
      const auto minusOne = build.integer(-1);
      ASSERT_TRUE(mlir::succeeded(one) && mlir::succeeded(two) && mlir::succeeded(minusOne));
      const auto unit = build.shape({*one});
      const auto shape = build.shape({*two});
      const auto type = build.type(shape, shape);
      const auto make = [&](std::string_view text) -> mlir::FailureOr<normalize::TermId> {
        const auto entry = seeded.queries->answered(math::parse_formula(seeded.queries->formulas(), text));
        if (mlir::failed(entry)) {
          return mlir::failure();
        }
        return build.comp(type, "row", "column", *entry);
      };
      const auto anchor = make(value == 0   ? "0 * [$row == $column]"
                               : value == 1 ? "[$row == $column]"
                                            : "sqrt(2) * [$row == $column]");
      const auto allOnes = make("1");
      ASSERT_TRUE(mlir::succeeded(anchor) && mlir::succeeded(allOnes));
      const auto opposite = build.scale(*minusOne, *anchor);
      ASSERT_TRUE(mlir::succeeded(opposite));
      std::vector<normalize::TermId> shells;
      std::vector<saturate::ClassId> classes;
      std::vector<saturate::ClassId> sums;
      for (std::size_t index = 0; index < length; ++index) {
        const auto shell = build.family(normalize::Kind::sum, std::format("slot{}", index), unit,
                                        index % 2 == 0 ? *anchor : *opposite);
        ASSERT_TRUE(mlir::succeeded(shell));
        shells.push_back(*shell);
        classes.push_back(graph.add(*shell, {}));
        const auto sum = build.join(normalize::Kind::add, type, {*shell, *allOnes});
        ASSERT_TRUE(mlir::succeeded(sum));
        sums.push_back(graph.add(*sum, {}));
      }
      for (std::size_t index = 0; index < length; ++index) {
        const auto scaled = build.scale(*minusOne, shells[(index + 1) % length]);
        ASSERT_TRUE(mlir::succeeded(scaled));
        ASSERT_TRUE(graph.merge(classes[index], graph.add(*scaled, {})));
      }
      ASSERT_TRUE(graph.merge(classes.front(), graph.add(*anchor, {})));
      math::ExactExprs exact(seeded.queries->context(), seeded.queries->formulas());
      const math::Names fixed;
      construct::MatchContext match{.queries = *seeded.queries, .build = build, .exact = exact, .fixed = fixed};
      std::vector<std::size_t> order(length);
      std::ranges::iota(order, std::size_t{0});
      std::mt19937 generator(static_cast<std::uint32_t>(length));
      for (int trial = 0; trial < 3; ++trial) {
        Scalars scalars(seeded, match);
        ClassMatrices matrices(seeded, match);
        for (const std::size_t index : order) {
          const auto matrix = matrices.of(classes[index]);
          ASSERT_TRUE(matrix.has_value());
          const math::Rational scale(value != 1 ? 0 : index % 2 == 0 ? 1 : -1);
          const auto part = scalars.part(sums[index]);
          ASSERT_TRUE(part.has_value() && part->has_value());
          EXPECT_EQ(**part, scale);
          if (value == 2) {
            EXPECT_FALSE(std::holds_alternative<construct::RMatrix>(*matrix));
          } else {
            const construct::RMatrix want{{scale, math::Rational(0)}, {math::Rational(0), scale}};
            const auto *actual = std::get_if<construct::RMatrix>(&*matrix);
            ASSERT_NE(actual, nullptr);
            EXPECT_EQ(*actual, want);
          }
        }
        if (trial == 0) {
          if (length >= 64) {
            EXPECT_LE(scalars.steps(), 3 * previousScalarWork[value]);
            EXPECT_LE(matrices.steps(), 3 * previousMatrixWork[value]);
          }
          previousScalarWork[value] = scalars.steps();
          previousMatrixWork[value] = matrices.steps();
        }
        std::ranges::shuffle(order, generator);
      }
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(ScalarsTest, ADeferredPureScalarContributesToTheSumAfterItsWitnessIsFound) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  Ring fixture = ring(context_, 1);
  ASSERT_TRUE(fixture.seeded);
  auto &seeded = *fixture.seeded;
  auto &build = *seeded.build;
  auto &graph = *seeded.graph;
  const auto two = build.integer(2);
  const auto minusOne = build.integer(-1);
  const auto one = build.integer(1);
  ASSERT_TRUE(mlir::succeeded(two) && mlir::succeeded(minusOne) && mlir::succeeded(one));
  const auto shape = build.shape({*two});
  const auto type = build.type(shape, shape);
  const auto make = [&](std::string_view text) -> mlir::FailureOr<normalize::TermId> {
    const auto entry = seeded.queries->answered(math::parse_formula(seeded.queries->formulas(), text));
    if (mlir::failed(entry)) {
      return mlir::failure();
    }
    return build.comp(type, "row", "column", *entry);
  };
  const auto exchange = make("[$row + $column == 1]");
  const auto allOnes = make("1");
  const auto identity = build.identity(shape);
  ASSERT_TRUE(mlir::succeeded(exchange) && mlir::succeeded(allOnes) && mlir::succeeded(identity));
  const auto product = build.join(normalize::Kind::matmul, type, {*exchange, *exchange});
  ASSERT_TRUE(mlir::succeeded(product));
  const auto opposite = build.scale(*minusOne, *product);
  ASSERT_TRUE(mlir::succeeded(opposite));
  const auto back = build.scale(*minusOne, *opposite);
  ASSERT_TRUE(mlir::succeeded(back));
  const auto together = build.join(normalize::Kind::add, type, {*product, *opposite, *allOnes});
  ASSERT_TRUE(mlir::succeeded(together));
  const auto a = graph.add(*product, {});
  const auto b = graph.add(*opposite, {});
  ASSERT_TRUE(graph.merge(a, graph.add(*back, {})));
  ASSERT_TRUE(graph.merge(a, graph.add(*identity, {})));
  const auto sum = graph.add(*together, {});
  const auto firstNegative = build.join(normalize::Kind::add, type, {*opposite, *product, *allOnes});
  ASSERT_TRUE(mlir::succeeded(firstNegative));
  const auto reverse = graph.add(*firstNegative, {});

  math::ExactExprs exact(seeded.queries->context(), seeded.queries->formulas());
  const math::Names fixed;
  construct::MatchContext match{.queries = *seeded.queries, .build = build, .exact = exact, .fixed = fixed};
  for (const auto root : {sum, reverse}) {
    Scalars scalars(seeded, match);
    const auto part = scalars.part(root);
    ASSERT_TRUE(part.has_value() && part->has_value());
    EXPECT_EQ(**part, math::Rational(0));
  }
  EXPECT_NE(graph.find(a), graph.find(b));
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(ScalarsTest, AClassCanUseTheIndependentMemberOfAnAncestor) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  Ring fixture = ring(context_, 1);
  ASSERT_TRUE(fixture.seeded);
  saturate::Seeded &seeded = *fixture.seeded;
  normalize::Build &build = *seeded.build;
  const auto two = build.integer(2);
  ASSERT_TRUE(mlir::succeeded(two));
  const auto shape = build.shape({*two});
  const auto identity = build.identity(shape);
  ASSERT_TRUE(mlir::succeeded(identity));

  // A is 2I by either witness. Its first member is a family, which the
  // class-matrix reader cannot open. B is I via A's last member.
  const auto family = build.family(normalize::Kind::sum, "t", shape, *identity);
  ASSERT_TRUE(mlir::succeeded(family));
  const auto halfValue = math::Rational::fraction(1, 2);
  ASSERT_TRUE(halfValue.has_value());
  const auto half = build.formula({.op = math::FormulaOp::rational, .number = *halfValue});
  ASSERT_TRUE(mlir::succeeded(half));
  const auto b = build.scale(*half, *family);
  ASSERT_TRUE(mlir::succeeded(b));
  const auto back = build.scale(*two, *b);
  const auto exact = build.scale(*two, *identity);
  ASSERT_TRUE(mlir::succeeded(back) && mlir::succeeded(exact));

  auto &graph = *seeded.graph;
  const auto aClass = graph.add(*family, {});
  const auto bClass = graph.add(*b, {});
  ASSERT_TRUE(graph.merge(aClass, graph.add(*back, {})).has_value());
  ASSERT_TRUE(graph.merge(aClass, graph.add(*exact, {})).has_value());

  math::ExactExprs exactValues(seeded.queries->context(), seeded.queries->formulas());
  const math::Names fixed;
  construct::MatchContext match{.queries = *seeded.queries, .build = build, .exact = exactValues, .fixed = fixed};
  const construct::RMatrix want{{math::Rational(1), math::Rational(0)}, {math::Rational(0), math::Rational(1)}};
  for (const bool aFirst : {false, true}) {
    ClassMatrices matrices(seeded, match);
    if (aFirst) {
      const auto a = matrices.of(aClass);
      ASSERT_TRUE(a.has_value() && std::holds_alternative<construct::RMatrix>(*a));
    }
    const auto read = matrices.of(bClass);
    ASSERT_TRUE(read.has_value() && std::holds_alternative<construct::RMatrix>(*read));
    EXPECT_EQ(std::get<construct::RMatrix>(*read), want);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(ScalarsTest, APlanSizeRefusalDoesNotAnswerALaterIndependentClassRead) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  math::Budget budget;
  budget.construction_plan_size = 16;
  ASSERT_TRUE(mlir::succeeded(context_.getOrLoadDialect<MarbleDialect>()->setBudget(budget)));
  for (const bool reverse : {false, true}) {
    for (const bool cyclic : {false, true}) {
      SCOPED_TRACE(reverse);
      SCOPED_TRACE(cyclic);
      Ring fixture = ring(context_, 1);
      ASSERT_TRUE(fixture.seeded);
      auto &seeded = *fixture.seeded;
      auto &build = *seeded.build;
      auto &graph = *seeded.graph;
      const auto two = build.integer(2);
      ASSERT_TRUE(mlir::succeeded(two));
      const auto shape = build.shape({*two});
      const auto type = build.type(shape, shape);
      auto &formulas = seeded.queries->formulas();
      const auto one = math::parse_formula(formulas, "1");
      const auto weight = math::parse_formula(formulas, "$i + 2 * $j + 1");
      ASSERT_TRUE(one && weight);
      const auto j = build.comp(type, "i", "j", *one);
      const auto k = build.comp(type, "i", "j", *weight);
      ASSERT_TRUE(mlir::succeeded(j) && mlir::succeeded(k));
      const auto a = build.join(normalize::Kind::matmul, type, {*j, *k});
      const auto b = build.join(normalize::Kind::matmul, type, {*k, *j});
      ASSERT_TRUE(mlir::succeeded(a) && mlir::succeeded(b));
      const auto first = reverse ? *b : *a;
      const auto later = reverse ? *a : *b;
      const auto root = build.join(normalize::Kind::add, type, {first, later});
      ASSERT_TRUE(mlir::succeeded(root));
      const auto laterClass = graph.add(later, {});
      if (cyclic) {
        const auto negation = build.integer(-1);
        ASSERT_TRUE(mlir::succeeded(negation));
        const auto other = build.scale(*negation, later);
        ASSERT_TRUE(mlir::succeeded(other));
        const auto back = build.scale(*negation, *other);
        ASSERT_TRUE(mlir::succeeded(back));
        ASSERT_TRUE(graph.merge(laterClass, graph.add(*back, {})));
      }
      const auto rootClass = graph.add(*root, {});
      math::ExactExprs exact(seeded.queries->context(), formulas);
      const math::Names fixed;
      construct::MatchContext match{.queries = *seeded.queries, .build = build, .exact = exact, .fixed = fixed};
      const construct::RMatrix wantA{{math::Rational(3), math::Rational(7)}, {math::Rational(3), math::Rational(7)}};
      const construct::RMatrix wantB{{math::Rational(4), math::Rational(4)}, {math::Rational(6), math::Rational(6)}};
      ClassMatrices independent(seeded, match);
      const auto expected = independent.of(laterClass);
      ASSERT_TRUE(expected && std::holds_alternative<construct::RMatrix>(*expected));
      EXPECT_EQ(std::get<construct::RMatrix>(*expected), reverse ? wantA : wantB);
      ClassMatrices after(seeded, match);
      const auto refused = after.of(rootClass);
      ASSERT_TRUE(refused && std::holds_alternative<NotFinished>(*refused));
      EXPECT_EQ(std::get<NotFinished>(*refused).reason, UnfinishedReason::sizeLimit);
      const auto observed = after.of(laterClass);
      ASSERT_TRUE(observed && std::holds_alternative<construct::RMatrix>(*observed));
      EXPECT_EQ(std::get<construct::RMatrix>(*observed), reverse ? wantA : wantB);
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::select
