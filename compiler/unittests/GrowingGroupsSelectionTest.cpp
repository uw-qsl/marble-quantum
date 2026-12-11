// Merging publishes a factor group as it grows, so which partial groups it has published depends on the
// order the factored spellings of the summands are revealed in: A ⊗ (B + C) + R when Q's is revealed first,
// A ⊗ (B + D) + Q when R's is, and A ⊗ (B + C + D) at the end of both. Exploration promises no maximal group and
// never withdraws a right side. What stays true is selection's answer: with every right side published in an order
// in the target's class, both orders give the same frontier by value and the same headlines.

#include "Entry/Compilation.h"
#include "Normalize/Declarations/Matching.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Rules/Merging.h"
#include "Saturate/Seed.h"
#include "Select/Selection.h"
#include "marble/math/Formula.h"

#include <array>
#include <format>
#include <set>
#include <string>
#include <tuple>

#include <gtest/gtest.h>

namespace marble::select {
namespace {

// α, T, R, qubits and gates of one result at the target size, in decimal.
using Point = std::tuple<std::string, std::string, std::string, std::string, std::string>;

struct Answer {
  std::set<Point> frontier;
  std::vector<Point> headlines;
  std::set<Point> exactFrontier;
  std::vector<Point> exactHeadlines;
  // the right sides Merging published, in publication order
  std::vector<std::string> published;
  auto operator<=>(const Answer &) const = default;
};

// P = A ⊗ B, Q = A ⊗ C and R = A ⊗ D with A = diag(i + 1) of size N and B = diag(2, 1), C = diag(1, 3),
// D = diag(5, 1); the target is P + Q + R. Q and R are written as 2A ⊗ C/2 and 3A ⊗ D/3, which share no factor with
// P; `qFirst` reveals Q's spelling A ⊗ C before R's A ⊗ D. Merging runs after each reveal, as exploration would, and
// every right side it publishes joins the target's class in that order. σ₁(B + C) + σ₁(D) = 9, σ₁(B + D) + σ₁(C) = 10
// and σ₁(B + C + D) = 8, so the two partial groups differ in α and the whole group is below both.
void answerOf(bool qFirst, std::int64_t size, Answer &answer) {
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(R"mlir(module {
      marble.program "N >= 4" {
        %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
        %b = marble.comp "k", "l" (#marble.scalar<"[$k == $l]">) : !marble.matrix<["2"], ["2"]>
        %w = marble.kron %a, %b : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["2"], ["2"]>)
          -> !marble.matrix<["N", "2"], ["N", "2"]>
        marble.return %w : !marble.matrix<["N", "2"], ["N", "2"]>
      }
    })mlir");
  ASSERT_TRUE(program);
  const auto seed = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seed));
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): succeeded(seed) is asserted just above
  auto &seeded = **seed;
  auto &terms = *seeded.terms;
  auto &queries = *seeded.queries;
  auto &build = *seeded.build;
  const auto whole = terms.at(seeded.written);
  ASSERT_EQ(whole.kind, normalize::Kind::kron);
  ASSERT_EQ(whole.operands.size(), 2U);
  const auto diagonal = [&](normalize::TermId identity, std::string_view weight) -> normalize::TermId {
    auto term = terms.at(identity);
    EXPECT_EQ(term.kind, normalize::Kind::comp);
    const auto value = math::parse_formula(
        queries.formulas(), std::format("({0}) * [${1} == ${2}]", std::vformat(weight, std::make_format_args(term.row)),
                                        term.row, term.col));
    EXPECT_TRUE(value);
    term.formula = *value;
    const auto made = terms.make(std::move(term));
    EXPECT_TRUE(mlir::succeeded(made));
    return *made;
  };
  const auto large = [&](std::string_view weight) { return diagonal(whole.operands[0], weight); };
  const auto small = [&](std::string_view weight) { return diagonal(whole.operands[1], weight); };
  const auto kron = [&](normalize::TermId left, normalize::TermId right) {
    const auto made = build.join(normalize::Kind::kron, whole.type, {left, right});
    EXPECT_TRUE(mlir::succeeded(made));
    return *made;
  };
  const auto common = large("${0} + 1");
  const auto p = kron(common, small("2 - ${0}"));
  const auto q = kron(large("2 * (${0} + 1)"), small("(1 + 2 * ${0}) / 2"));
  const auto r = kron(large("3 * (${0} + 1)"), small("(5 - 4 * ${0}) / 3"));
  const auto qFactored = kron(common, small("1 + 2 * ${0}"));
  const auto rFactored = kron(common, small("5 - 4 * ${0}"));
  const auto written = build.join(normalize::Kind::add, whole.type, {p, q, r});
  ASSERT_TRUE(mlir::succeeded(written));

  seeded.graph = std::make_unique<saturate::EGraph>(terms);
  auto &graph = *seeded.graph;
  // NOLINTBEGIN(bugprone-unchecked-optional-access): succeeded(written) is asserted just above
  seeded.root = graph.add(*written, {});
  seeded.normal = seeded.written = *written;
  // NOLINTEND(bugprone-unchecked-optional-access)
  seeded.writtenNodeCount = graph.nodeCount();
  seeded.firstExplorationClass = static_cast<std::uint32_t>(graph.classes().size());

  llvm::DenseMap<normalize::TermId, std::shared_ptr<normalize::declaration::AvailableMatrices>> revealed{
      {q, std::make_shared<normalize::declaration::AvailableMatrices>()},
      {r, std::make_shared<normalize::declaration::AvailableMatrices>()}};
  revealed.at(q)->add(q);
  revealed.at(r)->add(r);
  for (const auto next : qFirst ? std::array{qFactored, rFactored} : std::array{rFactored, qFactored}) {
    const auto plain = next == qFactored ? q : r;
    revealed.at(plain)->add(next);
    const auto plainClass = graph.classOf(plain, {});
    ASSERT_TRUE(plainClass);
    ASSERT_TRUE(graph.merge(*plainClass, graph.add(next, {})));
    const auto choices =
        [&](normalize::TermId term,
            const normalize::Env &) -> std::shared_ptr<const normalize::declaration::AvailableMatrices> {
      const auto found = revealed.find(term);
      return found != revealed.end() ? found->second : nullptr;
    };
    // NOLINTBEGIN(bugprone-unchecked-optional-access): each read below follows the ASSERT_TRUE that checks it
    normalize::declaration::Scope scope{.queries = queries, .term = *written, .matrixChoices = choices};
    const auto matched = normalize::declaration::HeaderRule<saturate::exploration::Merging>::find(scope);
    ASSERT_TRUE(mlir::succeeded(matched));
    ASSERT_FALSE(matched->empty());
    for (const auto &redex : *matched) {
      const auto right = normalize::declaration::writeRightSide(build, redex, {});
      ASSERT_TRUE(mlir::succeeded(right));
      ASSERT_TRUE(right->term.has_value());
      const auto publishedClass = graph.add(*right->term, {});
      if (graph.find(publishedClass) != graph.find(seeded.root)) {
        ASSERT_TRUE(graph.merge(seeded.root, publishedClass));
      }
      answer.published.push_back(normalize::text(terms, *right->term));
      // NOLINTEND(bugprone-unchecked-optional-access)
    }
  }
  seeded.root = graph.find(seeded.root);

  math::ExactExprs exact(queries.context(), queries.formulas());
  const compile::TargetSet targets({{.params = {{"N", math::Integer(size)}}}}, {});
  const std::set<std::string, std::less<>> logParams;
  const CostModel model;
  Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = model};
  construct::MatchContext match{.queries = queries, .build = build, .exact = exact, .fixed = targets.fixedNames()};
  Selector selector(seeded, combine, match, targets);
  selector.requestOffers();
  ASSERT_TRUE(mlir::succeeded(selector.run())) << compilation.collected();
  const auto pointOf = [&](const RealizationRef &result) -> Point {
    const auto values = selector.values(result);
    EXPECT_TRUE(mlir::succeeded(values)) << compilation.collected();
    if (mlir::failed(values)) {
      return {};
    }
    const Values &at = **values;
    return {exact.text(at.alpha.front()), at.t.front().text(), at.r.front().text(), at.qubits.front().text(),
            at.gates.front().text()};
  };
  for (const auto &result : selector.result()) {
    answer.frontier.insert(pointOf(result));
  }
  const auto headlines = selector.headlines();
  // NOLINTBEGIN(bugprone-unchecked-optional-access): succeeded(headlines) is checked first, in the same ASSERT_TRUE
  ASSERT_TRUE(mlir::succeeded(headlines) && headlines->alpha && headlines->cost) << compilation.collected();
  answer.headlines = {pointOf(headlines->alpha), pointOf(headlines->cost)};
  // NOLINTEND(bugprone-unchecked-optional-access)

  std::vector<compiler::ExactSelectionTarget> answered;
  const std::array<std::optional<math::XId>, 1> certifiedLower;
  ASSERT_TRUE(
      mlir::succeeded(selector.runExact(compiler::ExactSelection::forward, targets.listed(), answered, certifiedLower)))
      << compilation.collected();
  ASSERT_EQ(answered.size(), 1U);
  EXPECT_FALSE(answered.front().stopped) << answered.front().stopped.value_or("");
  const auto exactPoint = [](const compiler::ExactSelectionPoint &point) -> Point {
    return {point.alpha, point.t, point.r, point.qubits, point.gates};
  };
  for (const auto &point : answered.front().frontier) {
    answer.exactFrontier.insert(exactPoint(point));
  }
  for (const auto &point : answered.front().headlines) {
    answer.exactHeadlines.push_back(exactPoint(point));
  }
}

std::string shown(const std::set<Point> &points) {
  std::string out;
  for (const auto &[alpha, t, r, qubits, gates] : points) {
    out += std::format("(alpha {}, T {}, R {}, qubits {}, gates {}) ", alpha, t, r, qubits, gates);
  }
  return out;
}

TEST(GrowingGroupsSelection, BothRevealOrdersGiveTheSameFrontierAndHeadlines) {
  for (const std::int64_t size : {4, 8, 64}) {
    SCOPED_TRACE(size);
    Answer qFirst;
    Answer rFirst;
    ASSERT_NO_FATAL_FAILURE(answerOf(true, size, qFirst));
    ASSERT_NO_FATAL_FAILURE(answerOf(false, size, rFirst));
    // Publication is monotone and its partial groups differ with the order: the case the property is about.
    ASSERT_EQ(qFirst.published.size(), 2U);
    ASSERT_EQ(rFirst.published.size(), 2U);
    EXPECT_NE(qFirst.published.front(), rFirst.published.front());
    EXPECT_EQ(qFirst.published.back(), rFirst.published.back());
    EXPECT_FALSE(qFirst.frontier.empty());
    EXPECT_EQ(qFirst.frontier, rFirst.frontier) << shown(qFirst.frontier) << "\nagainst\n" << shown(rFirst.frontier);
    EXPECT_EQ(qFirst.headlines, rFirst.headlines);
    EXPECT_FALSE(qFirst.exactFrontier.empty());
    EXPECT_EQ(qFirst.exactFrontier, rFirst.exactFrontier) << shown(qFirst.exactFrontier) << "\nagainst\n"
                                                          << shown(rFirst.exactFrontier);
    EXPECT_EQ(qFirst.exactHeadlines, rFirst.exactHeadlines);
  }
}

} // namespace
} // namespace marble::select
