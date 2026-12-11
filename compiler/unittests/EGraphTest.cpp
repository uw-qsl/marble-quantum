// The e-graph (Saturate/EGraph.h) over a program's terms: one class per term and families' shapes,
// congruence after a merge, and the components in the order selection reads them, a cycle included.

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "Normalize/Transfer.h"
#include "Saturate/EGraph.h"
#include "Saturate/ZeroClasses.h"
#include "Select/ExactSelection.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Sorting.h"

namespace marble::saturate {
namespace {

class EGraphTest : public ::testing::Test {
protected:
  EGraphTest() { context_.loadDialect<MarbleDialect>(); }

  // The program's result as terms, and an e-graph over them with the result added; its class.
  ClassId read(const std::string &text) {
    module_ = mlir::parseSourceString<mlir::ModuleOp>(text, &context_);
    EXPECT_TRUE(module_);
    auto program = *module_->getOps<ProgramOp>().begin();
    auto result = mlir::cast<ReturnOp>(program.getBody().front().getTerminator());
    terms_ = std::make_unique<normalize::Terms>(program.getLoc());
    const std::optional<normalize::TermId> root = normalize::importTerm(*terms_, result.getValue());
    EXPECT_TRUE(root.has_value());
    if (root) {
      root_ = *root;
    }
    graph_ = std::make_unique<EGraph>(*terms_);
    return graph_->add(root_, {});
  }
  [[nodiscard]] const normalize::Term &term(normalize::TermId t) const { return terms_->at(t); }
  [[nodiscard]] normalize::TermId operand(normalize::TermId t, std::size_t k) const { return term(t).operands[k]; }
  // The class of the k-th child of the class's first node.
  [[nodiscard]] ClassId child(ClassId c, std::size_t k) const {
    return graph_->node(graph_->nodes(c).front()).children[k];
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<normalize::Terms> terms_;
  normalize::TermId root_;
  std::unique_ptr<EGraph> graph_;
};

TEST_F(EGraphTest, AClassReaderReceivesEachNewMemberInOrder) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto root = read(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["8"], ["8"]>
    marble.return %0 : !marble.matrix<["8"], ["8"]>
  })mb");
  std::array<ClassId, 5> classes{root};
  auto body = root_;
  for (auto &owner : llvm::MutableArrayRef(classes).drop_front()) {
    auto next = terms_->make(normalize::Term{
        .kind = normalize::Kind::scale, .type = term(root_).type, .operands = {body}, .formula = term(root_).formula});
    ASSERT_TRUE(mlir::succeeded(next));
    body = *next;
    owner = graph_->add(body, {});
  }
  std::optional<EGraph::MemberSnapshot> snapshot;
  std::vector<NodeId> retained;
  const auto visit = [&](ClassId owner) {
    std::vector<NodeId> before;
    std::vector<NodeId> after;
    graph_->newMembers(owner, snapshot,
                       [&](NodeId node, bool preceding) { (preceding ? before : after).push_back(node); });
    retained.insert(retained.begin(), before.begin(), before.end());
    retained.insert(retained.end(), after.begin(), after.end());
    EXPECT_TRUE(std::ranges::equal(retained, graph_->nodes(owner)));
    return before.size() + after.size();
  };

  EXPECT_EQ(visit(classes[2]), 1U);
  ASSERT_TRUE(graph_->merge(classes[1], classes[2]));
  ASSERT_TRUE(graph_->merge(classes[3], classes[4]));
  ASSERT_TRUE(graph_->merge(classes[4], classes[2]));
  EXPECT_EQ(visit(classes[2]), 3U);
  EXPECT_EQ(visit(classes[4]), 0U);
  ASSERT_TRUE(graph_->merge(classes[2], classes[0]));
  EXPECT_EQ(visit(classes[4]), 1U);
  EXPECT_EQ(visit(classes[0]), 0U);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(EGraphTest, JoiningOlderSingletonsDoesNotRecopyTheExistingClass) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  std::vector<std::pair<std::size_t, std::size_t>> sampled;
  for (const std::size_t count : {8U, 16U, 32U, 64U, 128U, 256U}) {
    const ClassId root = read(R"mb(marble.program "" {
      %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["8"], ["8"]>
      marble.return %0 : !marble.matrix<["8"], ["8"]>
    })mb");
    std::vector<ClassId> owners{root};
    auto body = root_;
    for (std::size_t k = 1; k < count; ++k) {
      const auto next = terms_->make(normalize::Term{.kind = normalize::Kind::scale,
                                                     .type = term(root_).type,
                                                     .operands = {body},
                                                     .formula = term(root_).formula});
      ASSERT_TRUE(mlir::succeeded(next));
      body = *next;
      owners.push_back(graph_->add(body, {}));
    }
    for (std::size_t k = count - 1; k != 0; --k) {
      ASSERT_TRUE(graph_->merge(owners[k - 1], owners[k]));
    }
    const auto members = graph_->nodes(root);
    ASSERT_EQ(members.size(), count);
    EXPECT_TRUE(std::ranges::is_sorted(members));
    sampled.emplace_back(count, graph_->memberEntriesWritten());
  }
  for (std::size_t k = sampled.size() / 2; k < sampled.size(); ++k) {
    const auto [count, writes] = sampled[k];
    const auto [previousCount, previousWrites] = sampled[k - 1];
    ASSERT_EQ(count, 2 * previousCount);
    EXPECT_LE(writes, 2.2 * previousWrites);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// One body, read under a : Range 3 and under a : Range 5: one term, two classes, each with its own family.
TEST_F(EGraphTest, FamiliesOfDifferentShapesAreDifferentClasses) {
  const ClassId root = read(R"mb(marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $a] * [$j == $a]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %1 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %2 = marble.sum "a" : !marble.shape<["5"]> {
      %3 = marble.comp "i", "j" (#marble.scalar<"[$i == $a] * [$j == $a]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %3 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %4 = marble.add %0, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %4 : !marble.matrix<["N"], ["N"]>
  })mb");
  ASSERT_EQ(operand(operand(root_, 0), 0), operand(operand(root_, 1), 0)); // one term
  const ClassId three = child(child(root, 0), 0);
  const ClassId five = child(child(root, 1), 0);
  EXPECT_NE(graph_->find(three), graph_->find(five));
  ASSERT_EQ(graph_->env(three).size(), 1U);
  ASSERT_EQ(graph_->env(five).size(), 1U);
  EXPECT_NE(graph_->env(three)[0].shape, graph_->env(five)[0].shape);
  EXPECT_EQ(graph_->env(three)[0].shape, term(operand(root_, 0)).shape);
  EXPECT_EQ(graph_->env(five)[0].shape, term(operand(root_, 1)).shape);
}

// A term and an equal one that reads fewer families (a normal form that folded an indicator of the family's index
// away) are not merged (merging each written subterm with its normal form would break unite's
// assertion that a class's nodes are under the same families); two classes under the same families are.
TEST_F(EGraphTest, AMergeKeepsAClassUnderOneScope) {
  const ClassId root = read(R"mb(marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * [$a < 5]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %1 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %2 = marble.sum "a" : !marble.shape<["3"]> {
      %3 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %3 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %4 = marble.add %0, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %4 : !marble.matrix<["N"], ["N"]>
  })mb");
  const ClassId reads = child(child(root, 0), 0);
  const ClassId plain = child(child(root, 1), 0);
  ASSERT_EQ(graph_->env(reads).size(), 1U);
  ASSERT_TRUE(graph_->env(plain).empty());
  EXPECT_FALSE(graph_->merge(reads, plain).has_value());
  EXPECT_NE(graph_->find(reads), graph_->find(plain));
  EXPECT_TRUE(graph_->merge(child(root, 0), child(root, 1)).has_value()); // both sums under no family
  EXPECT_EQ(graph_->find(child(root, 0)), graph_->find(child(root, 1)));
}

// The same body under families of one shape is one class.
TEST_F(EGraphTest, FamiliesOfOneShapeShareTheClass) {
  const ClassId root = read(R"mb(marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $a] * [$j == $a]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %1 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %5 = marble.kron %0, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N", "N"], ["N", "N"]>
    marble.return %5 : !marble.matrix<["N", "N"], ["N", "N"]>
  })mb");
  // the kron's two operands are one class; and the body under a family it does not read, then Σa:[3], is the body under
  // Σa:[3] alone
  EXPECT_EQ(graph_->find(child(root, 0)), graph_->find(child(root, 1)));
  const ClassId body = child(child(root, 0), 0);
  const normalize::Env underB{normalize::Family{.name = "b", .shape = term(operand(root_, 0)).shape, .sum = false},
                              normalize::Family{.name = "a", .shape = term(operand(root_, 0)).shape, .sum = true}};
  EXPECT_EQ(graph_->find(graph_->add(operand(operand(root_, 0), 0), underB)), graph_->find(body));
}

TEST_F(EGraphTest, ZeroDetectionFollowsUsersOfAChangedClass) {
  read(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["8"], ["8"]>
    marble.return %0 : !marble.matrix<["8"], ["8"]>
  })mb");
  auto program = *module_->getOps<ProgramOp>().begin();
  const auto measure = [&](std::size_t count) -> std::uint64_t {
    Seeded seeded;
    seeded.terms = std::make_unique<normalize::Terms>(program.getLoc());
    auto queries = normalize::Queries::of(program, *seeded.terms, true);
    if (mlir::failed(queries)) {
      ADD_FAILURE() << "Cannot read the program's queries";
      return 0;
    }
    seeded.queries = std::make_unique<normalize::Queries>(*std::move(queries));
    normalize::Build build(*seeded.queries);
    seeded.graph = std::make_unique<EGraph>(*seeded.terms);
    EGraph &graph = *seeded.graph;
    const auto zero = build.integer(0);
    const auto one = build.integer(1);
    const auto two = build.integer(2);
    if (mlir::failed(zero) || mlir::failed(one) || mlir::failed(two)) {
      ADD_FAILURE() << "Cannot build literal weights";
      return 0;
    }
    const MatrixType type = term(root_).type;
    // each term built, or a failure recorded and nothing further measured (the builder charges the shared meter)
    bool built = true;
    const auto made = [&](mlir::FailureOr<normalize::TermId> t) {
      if (mlir::failed(t)) {
        ADD_FAILURE() << "Cannot build a term";
        built = false;
        return normalize::TermId{};
      }
      return *t;
    };
    std::vector<normalize::TermId> pieces;
    for (std::size_t i = 0; i < count && built; ++i) {
      // These two distinct comparisons have no common point. The polynomial keeps their product.
      const auto weight = math::parse_formula(seeded.queries->formulas(), "[$i < 3] * [4 <= $i]");
      if (!weight) {
        ADD_FAILURE() << weight.error().message;
        return 0;
      }
      pieces.push_back(made(build.comp(type, "i", "j" + std::to_string(i), *weight)));
      if (built) {
        graph.add(pieces.back(), {});
      }
    }
    const auto other = made(build.comp(type, "i", "j", *one));
    const auto last = made(build.comp(type, "i", "j", *zero));
    if (!built) {
      return 0;
    }
    EXPECT_TRUE(graph.merge(graph.add(pieces.back(), {}), graph.add(last, {})));
    for (std::size_t i = 1; i < pieces.size(); ++i) {
      const auto scaled = made(build.scale(*two, pieces[i]));
      if (!built) {
        return 0;
      }
      EXPECT_TRUE(graph.merge(graph.add(pieces[i - 1], {}), graph.add(scaled, {})));
    }
    const ClassId first = graph.add(pieces.front(), {});
    const ClassId live = graph.add(other, {});
    const auto both = made(build.join(normalize::Kind::add, type, {pieces.front(), pieces.front()}));
    const auto mixed = made(build.join(normalize::Kind::add, type, {pieces.front(), other}));
    const auto product = made(build.join(normalize::Kind::matmul, type, {other, pieces.front()}));
    if (!built) {
      return 0;
    }
    const ClassId bothZero = graph.add(both, {});
    const ClassId someZero = graph.add(mixed, {});
    const ClassId productZero = graph.add(product, {});
    const auto before = seeded.queries->context().work_spent();
    EXPECT_TRUE(mlir::succeeded(markZeroClasses(seeded)));
    for (const ClassId zeroClass : {first, bothZero, productZero}) {
      EXPECT_TRUE(seeded.zero.contains(graph.find(zeroClass).value));
    }
    for (const ClassId liveClass : {live, someZero}) {
      EXPECT_FALSE(seeded.zero.contains(graph.find(liveClass).value));
    }
    return seeded.queries->context().work_spent() - before;
  };
  const auto small = measure(32);
  const auto large = measure(64);
  EXPECT_GT(small, 0U);
  EXPECT_LE(large, small * 2.15);
}

// markZeroClasses counts an add's zero summands one notification per occurrence, so a class an add reads twice lists
// the add among its users twice, whatever rebuild() keys again: its two summands merged (A + B, then A = B), beside a
// third zero summand (A + B + C), merged by congruence (2A + 2B, then A = B), and two congruent adds that different
// classes met in different orders (A1 + B1 and A2 + B2 with A1 older than A2 and B2 older than B1, then A1 = A2,
// B1 = B2 and A1 = A3). A sum with a live summand (A + B + L) is not zero.
TEST_F(EGraphTest, AnAddReadingAClassTwiceIsZeroWhenTheClassIs) {
  read(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["8"], ["8"]>
    marble.return %0 : !marble.matrix<["8"], ["8"]>
  })mb");
  auto program = *module_->getOps<ProgramOp>().begin();
  Seeded seeded;
  seeded.terms = std::make_unique<normalize::Terms>(program.getLoc());
  auto queries = normalize::Queries::of(program, *seeded.terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): asserted just above
  seeded.queries = std::make_unique<normalize::Queries>(*std::move(queries));
  normalize::Build build(*seeded.queries);
  seeded.graph = std::make_unique<EGraph>(*seeded.terms);
  EGraph &graph = *seeded.graph;
  const auto zero = build.integer(0);
  const auto one = build.integer(1);
  const auto two = build.integer(2);
  ASSERT_TRUE(mlir::succeeded(zero) && mlir::succeeded(one) && mlir::succeeded(two));
  const MatrixType type = term(root_).type;
  bool built = true;
  const auto made = [&](mlir::FailureOr<normalize::TermId> t) {
    built = built && mlir::succeeded(t);
    return mlir::succeeded(t) ? *t : normalize::TermId{};
  };
  // the zero comprehension whose column index is j<k>: a term of its own for each k
  const auto zeroAt = [&](int k) { return made(build.comp(type, "i", "j" + std::to_string(k), *zero)); };
  const auto sum = [&](const std::vector<normalize::TermId> &summands) {
    return made(build.join(normalize::Kind::add, type, summands));
  };
  const normalize::TermId a = zeroAt(1);
  const normalize::TermId b = zeroAt(2);
  const normalize::TermId c = zeroAt(3);
  // NOLINTBEGIN(bugprone-unchecked-optional-access): asserted above
  const normalize::TermId live = made(build.comp(type, "i", "j", *one));
  const normalize::TermId twoA = made(build.scale(*two, zeroAt(4)));
  const normalize::TermId twoB = made(build.scale(*two, zeroAt(5)));
  // NOLINTEND(bugprone-unchecked-optional-access)
  const normalize::TermId a1 = zeroAt(6);
  const normalize::TermId a2 = zeroAt(7);
  const normalize::TermId a3 = zeroAt(8);
  const normalize::TermId b1 = zeroAt(9);
  const normalize::TermId b2 = zeroAt(10);
  const normalize::TermId merged = sum({a, b});
  const normalize::TermId mergedBesideC = sum({a, b, c});
  const normalize::TermId mergedBesideLive = sum({a, b, live});
  const normalize::TermId congruent = sum({twoA, twoB});
  const normalize::TermId first = sum({a1, b1});
  const normalize::TermId second = sum({a2, b2});
  ASSERT_TRUE(built);
  const auto classOf = [&](normalize::TermId t) { return graph.find(graph.add(t, {})); };
  // the classes in the order their ids say: b2 before b1, a1 before a2
  for (const normalize::TermId t : {a, b, c, live, twoA, twoB, b2, a1, a2, a3, b1}) {
    classOf(t);
  }
  for (const normalize::TermId t : {merged, mergedBesideC, mergedBesideLive, congruent, first, second}) {
    classOf(t);
  }
  ASSERT_NE(classOf(a), classOf(b));
  ASSERT_NE(classOf(twoA), classOf(twoB));
  ASSERT_NE(classOf(first), classOf(second));

  EXPECT_TRUE(graph.merge(classOf(a), classOf(b)));
  const auto underTwoA = graph.node(graph.nodes(classOf(twoA)).front()).children.front();
  const auto underTwoB = graph.node(graph.nodes(classOf(twoB)).front()).children.front();
  EXPECT_TRUE(graph.merge(underTwoA, underTwoB));
  EXPECT_EQ(classOf(twoA), classOf(twoB));
  EXPECT_TRUE(graph.merge(classOf(a1), classOf(a2)));
  EXPECT_TRUE(graph.merge(classOf(b1), classOf(b2)));
  EXPECT_TRUE(graph.merge(classOf(a1), classOf(a3)));
  EXPECT_EQ(classOf(first), classOf(second));

  EXPECT_TRUE(mlir::succeeded(markZeroClasses(seeded)));
  for (const normalize::TermId t : {merged, mergedBesideC, congruent, first}) {
    EXPECT_TRUE(seeded.zero.contains(classOf(t).value)) << "sum " << t.value;
  }
  EXPECT_FALSE(seeded.zero.contains(classOf(mergedBesideLive).value));
}

constexpr const char *kTwoProducts = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"$i * $j">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !marble.matrix<["N"], ["N"]>
    %3 = marble.matmul %0, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %4 = marble.matmul %1, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %5 = marble.add %3, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %5 : !marble.matrix<["N"], ["N"]>
  })mb";

// A @ C and B @ C are one class once A and B are (egg's rebuild), and the sum of them then reads one class twice.
TEST_F(EGraphTest, CongruenceAfterAMerge) {
  const ClassId root = read(kTwoProducts);
  const ClassId ac = child(root, 0);
  const ClassId bc = child(root, 1);
  ASSERT_NE(graph_->find(ac), graph_->find(bc));
  const std::size_t before = graph_->classes().size();
  graph_->merge(child(ac, 0), child(bc, 0));
  EXPECT_EQ(graph_->find(ac), graph_->find(bc));
  EXPECT_EQ(graph_->classes().size(), before - 2);
  EXPECT_EQ(graph_->nodes(ac).size(), 2U);
  // adding A @ C again finds its class
  EXPECT_EQ(graph_->find(graph_->add(operand(root_, 0), {})), graph_->find(bc));
}

constexpr const char *kTwoProductsAndALeaf = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"$i * $j">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !marble.matrix<["N"], ["N"]>
    %3 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    %4 = marble.comp "i", "j" (#marble.scalar<"$i - $j">) : !marble.matrix<["N"], ["N"]>
    %5 = marble.matmul %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %6 = marble.matmul %2, %3 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %7 = marble.add %5, %6, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %7 : !marble.matrix<["N"], ["N"]>
  })mb";

// Two products made one node of one key by merges of their operands' classes are never missed by
// EGraph::nodesOnePerKey, whatever order the merges key them again in: the node the hash-cons holds for their key is
// offered, and at most one more (a node that held an earlier key of them, not keyed again since: read twice). The
// classes by age: the leaf L, the second product's right D, the first product's left A and right B (A @ B), the
// second's left C (C @ D); the merges A with C, B with D and A with L, in every order. In the first order exactly one
// is offered: merging B with D keys C @ D first (D is the older right), so A @ B is the one that shares its key;
// merging A with L keys A @ B first (A's list holds both products) under a key no node has had: it holds that key now,
// and C @ D is the one that shares it (with the flag set only once, both were marked and neither was offered).
TEST_F(EGraphTest, NodesOfOneKeyAreNeverMissedWhateverTheOrderOfMerges) {
  read(kTwoProductsAndALeaf);
  std::vector<normalize::TermId> products;
  std::optional<normalize::TermId> leaf;
  for (const normalize::TermId t : term(root_).operands) {
    if (term(t).kind == normalize::Kind::matmul) {
      products.push_back(t);
    } else {
      leaf = t;
    }
  }
  ASSERT_EQ(products.size(), 2U);
  ASSERT_TRUE(leaf.has_value());
  std::array<std::size_t, 3> order{0, 1, 2};
  bool firstOrder = true;
  do {
    EGraph graph(*terms_);
    const ClassId leafClass = graph.add(*leaf, {});
    const ClassId secondRight = graph.add(operand(products[1], 1), {});
    const ClassId first = graph.add(products[0], {});
    const ClassId second = graph.add(products[1], {});
    const NodeId firstNode = graph.nodes(first).front();
    const NodeId secondNode = graph.nodes(second).front();
    const ClassId firstLeft = graph.node(firstNode).children[0];
    const ClassId firstRight = graph.node(firstNode).children[1];
    const ClassId secondLeft = graph.node(secondNode).children[0];
    ASSERT_EQ(graph.find(graph.node(secondNode).children[1]), graph.find(secondRight));
    ASSERT_LT(graph.find(leafClass).value, graph.find(firstLeft).value);
    ASSERT_LT(graph.find(firstLeft).value, graph.find(secondLeft).value);
    ASSERT_LT(graph.find(secondRight).value, graph.find(firstRight).value);
    const std::array<std::pair<ClassId, ClassId>, 3> merges{
        {{firstLeft, secondLeft}, {firstRight, secondRight}, {firstLeft, leafClass}}};
    for (const std::size_t m : order) {
      ASSERT_TRUE(graph.merge(merges[m].first, merges[m].second));
      // the products' nodes offered in each one's class: one each while the classes differ, one or two once joined
      const auto offered = [&](ClassId c) {
        return llvm::count_if(graph.nodesOnePerKey(c), [&](NodeId n) { return n == firstNode || n == secondNode; });
      };
      if (graph.find(first) == graph.find(second)) {
        EXPECT_GE(offered(first), 1) << "merge " << m;
        EXPECT_LE(offered(first), 2) << "merge " << m;
        if (firstOrder) {
          EXPECT_EQ(offered(first), 1) << "merge " << m;
        }
      } else {
        EXPECT_EQ(offered(first), 1) << "merge " << m;
        EXPECT_EQ(offered(second), 1) << "merge " << m;
      }
    }
    firstOrder = false;
  } while (std::ranges::next_permutation(order).found);
}

// Four summands, each used by the sum and by a product of its own (A @ E, ...), so that each summand's class has
// users of its own besides the sum; the sum times the sum of the products is the result.
constexpr const char *kFourSummandsWithUsers = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"$i * $j">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !marble.matrix<["N"], ["N"]>
    %3 = marble.comp "i", "j" (#marble.scalar<"$i - $j">) : !marble.matrix<["N"], ["N"]>
    %4 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 3">) : !marble.matrix<["N"], ["N"]>
    %5 = marble.add %0, %1, %2, %3 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %6 = marble.matmul %0, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %7 = marble.matmul %1, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %8 = marble.matmul %2, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %9 = marble.matmul %3, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %10 = marble.add %6, %7, %8, %9 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %11 = marble.matmul %5, %10 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %11 : !marble.matrix<["N"], ["N"]>
  })mb";

// A joined class lists the older class's entries first, whichever of the two lists is the longer (the longer one's
// storage is kept): its nodes, which selection, the certificate and exploration read in order, and its users, which
// rebuild unites in theirs. The users of an older class never go after the younger's where the younger list
// is the longer (the oldest summand joining the two youngest below).
TEST_F(EGraphTest, AJoinedClassListsTheOlderClassesNodesFirst) {
  const ClassId root = read(kFourSummandsWithUsers);
  const ClassId sum = child(root, 0);
  std::vector<ClassId> summands;
  std::vector<NodeId> nodes;
  for (std::size_t k = 0; k < 4; ++k) {
    summands.push_back(child(sum, k));
    ASSERT_EQ(graph_->nodes(summands.back()).size(), 1U);
    ASSERT_EQ(graph_->users(summands.back()).size(), 2U); // the sum, and its own product
    nodes.push_back(graph_->nodes(summands.back()).front());
  }
  std::vector<std::size_t> byAge{0, 1, 2, 3}; // the summands' positions, the oldest class first
  marble::sort(byAge, {}, [&](std::size_t k) { return graph_->find(summands[k]).value; });
  const auto listed = [&](std::initializer_list<std::size_t> ages) {
    std::vector<NodeId> out;
    for (const std::size_t age : ages) {
      out.push_back(nodes[byAge[age]]);
    }
    return out;
  };
  const auto nodesOf = [&](std::size_t age) {
    const auto held = graph_->nodes(summands[byAge[age]]);
    return std::vector<NodeId>(held.begin(), held.end());
  };
  const auto usersOf = [&](std::size_t age) {
    const auto held = graph_->users(summands[byAge[age]]);
    return std::vector<NodeId>(held.begin(), held.end());
  };
  // Joins the classes of the summands of ages `older` and `younger`: its nodes and its users each the older class's
  // list, then the younger's. `youngerLonger` where the younger's users are the longer list, the longer-list case.
  const auto join = [&](std::size_t older, std::size_t younger, bool youngerLonger) {
    const std::vector<NodeId> olderNodes = nodesOf(older);
    const std::vector<NodeId> youngerNodes = nodesOf(younger);
    std::vector<NodeId> users = usersOf(older);
    const std::vector<NodeId> youngerUsers = usersOf(younger);
    EXPECT_EQ(youngerUsers.size() > users.size(), youngerLonger);
    graph_->merge(summands[byAge[older]], summands[byAge[younger]]);
    std::vector<NodeId> together = olderNodes;
    together.insert(together.end(), youngerNodes.begin(), youngerNodes.end());
    EXPECT_EQ(nodesOf(older), together);
    users.insert(users.end(), youngerUsers.begin(), youngerUsers.end());
    EXPECT_EQ(usersOf(older), users);
  };
  join(2, 3, false); // the two youngest: a class of two, its lists of equal length
  EXPECT_EQ(nodesOf(2), listed({2, 3}));
  join(0, 2, true); // the oldest, one node and two users, takes the longer lists
  EXPECT_EQ(nodesOf(0), listed({0, 2, 3}));
  join(0, 1, false); // a younger class of one node goes last
  EXPECT_EQ(nodesOf(0), listed({0, 2, 3, 1}));
}

// A node that reads one class at two places is listed once among the users its class's rebuild keys again (a ⊗ or a
// @ of k copies keyed k times, each time reading its k children, was k^2), and twice among its users (markZeroClasses
// counts an add's zero summands by them). Congruence holds as before: A @ A and B @ B are one class once A and B are.
TEST_F(EGraphTest, ANodeReadingAClassTwiceIsKeyedAgainOnce) {
  const ClassId root = read(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"$i * $j">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.matmul %0, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %3 = marble.matmul %1, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    %4 = marble.add %2, %3 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %4 : !marble.matrix<["N"], ["N"]>
  })mb");
  const ClassId aa = child(root, 0);
  const ClassId bb = child(root, 1);
  const ClassId a = child(aa, 0);
  ASSERT_EQ(graph_->find(child(aa, 1)), graph_->find(a));
  ASSERT_NE(graph_->find(a), graph_->find(child(bb, 0)));
  EXPECT_EQ(graph_->users(a).size(), 2U);
  EXPECT_EQ(graph_->usersKeyedAgain(a).size(), 1U);
  graph_->merge(a, child(bb, 0));
  EXPECT_EQ(graph_->find(aa), graph_->find(bb));
}

TEST_F(EGraphTest, DuplicatesAtCapacityDoNotAskForAnotherNode) {
  read(kTwoProducts);
  const normalize::TermId firstProduct = operand(root_, 0);
  const normalize::TermId secondProduct = operand(root_, 1);
  ASSERT_NE(firstProduct, secondProduct);
  EGraph graph(*terms_);
  const ClassId first = graph.add(firstProduct, {});
  const ClassId firstLeft = graph.node(graph.nodes(first).front()).children.front();
  const ClassId secondLeft = graph.add(operand(secondProduct, 0), {});
  ASSERT_NE(graph.find(firstLeft), graph.find(secondLeft));
  ASSERT_TRUE(graph.merge(firstLeft, secondLeft));
  const std::size_t capacity = graph.nodeCount();
  unsigned requests = 0;
  const auto canAddNode = [&] {
    ++requests;
    return graph.nodeCount() < capacity;
  };

  EXPECT_EQ(graph.addWithinLimit(firstProduct, {}, canAddNode), graph.find(first));
  EXPECT_EQ(graph.addWithinLimit(secondProduct, {}, canAddNode), graph.find(first));
  EXPECT_EQ(requests, 0U);
  EXPECT_EQ(graph.nodeCount(), capacity);
}

TEST_F(EGraphTest, AChildCanTakeTheLastSlotBeforeItsParentIsDenied) {
  read(kTwoProducts);
  const normalize::TermId product = operand(root_, 0);
  const normalize::TermId left = operand(product, 0);
  EGraph graph(*terms_);
  const ClassId right = graph.add(operand(product, 1), {});
  const std::size_t capacity = graph.nodeCount() + 1;
  unsigned requests = 0;
  const auto canAddNode = [&] {
    ++requests;
    return graph.nodeCount() < capacity;
  };

  EXPECT_FALSE(graph.addWithinLimit(product, {}, canAddNode));
  EXPECT_EQ(graph.nodeCount(), capacity);
  EXPECT_EQ(requests, 2U);
  const std::optional<ClassId> admitted = graph.addWithinLimit(left, {}, canAddNode);
  ASSERT_TRUE(admitted);
  EXPECT_EQ(requests, 2U);
  EXPECT_FALSE(graph.addWithinLimit(product, {}, canAddNode));
  EXPECT_EQ(requests, 3U);
  EXPECT_EQ(graph.nodeCount(), capacity);

  const std::optional<ClassId> retried =
      graph.addWithinLimit(product, {}, [&] { return graph.nodeCount() < capacity + 1; });
  ASSERT_TRUE(retried);
  EXPECT_EQ(graph.nodeCount(), capacity + 1);
  const ENode &node = graph.node(graph.nodes(*retried).front());
  ASSERT_EQ(node.children.size(), 2U);
  EXPECT_EQ(node.children[0], *admitted);
  EXPECT_EQ(node.children[1], right);
}

// Each component comes after every component it reaches; a merge that makes a cycle makes one component of it.
TEST_F(EGraphTest, ComponentsInSelectionOrder) {
  const ClassId root = read(kTwoProducts);
  const auto check = [&] {
    std::map<std::uint32_t, std::size_t> position;
    const std::vector<std::vector<ClassId>> components = graph_->components();
    for (std::size_t k = 0; k < components.size(); ++k) {
      for (const ClassId c : components[k]) {
        position[c.value] = k;
      }
    }
    EXPECT_EQ(position.size(), graph_->classes().size());
    for (const ClassId c : graph_->classes()) {
      for (const NodeId n : graph_->nodes(c)) {
        for (const ClassId k : graph_->node(n).children) {
          EXPECT_LE(position.at(graph_->find(k).value), position.at(c.value));
        }
      }
    }
    return components;
  };
  EXPECT_EQ(check().size(), graph_->classes().size());     // acyclic: one class each
  graph_->merge(child(root, 0), child(child(root, 0), 0)); // A @ C is A: a cycle through the class
  const std::vector<std::vector<ClassId>> components = check();
  EXPECT_TRUE(std::ranges::any_of(components, [&](const std::vector<ClassId> &component) {
    return std::ranges::find(component, graph_->find(child(root, 0))) != component.end();
  }));
}

TEST_F(EGraphTest, ExactSelectionAnswersReachableCyclicComponents) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  // Scaling twice by -1 is the identity, but the two e-classes are still distinct.
  const ClassId root = read(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["3"], ["3"]>
    %1 = marble.scale (#marble.scalar<"-1">) %0 : !marble.matrix<["3"], ["3"]>
    %2 = marble.scale (#marble.scalar<"-1">) %1 : !marble.matrix<["3"], ["3"]>
    marble.return %2 : !marble.matrix<["3"], ["3"]>
  })mb");
  const ClassId negative = child(root, 0);
  const ClassId positive = child(negative, 0);
  const ProgramOp program = *module_->getOps<ProgramOp>().begin();
  Seeded seeded{.terms = std::move(terms_), .graph = std::move(graph_), .root = root};
  seeded.normal = seeded.written = seeded.graph->node(seeded.graph->nodes(root).front()).term;
  auto queries = normalize::Queries::of(program, *seeded.terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  seeded.queries = std::make_unique<normalize::Queries>(*std::move(queries));
  seeded.build = std::make_unique<normalize::Build>(*seeded.queries);
  math::ExactExprs exact(seeded.queries->context(), seeded.queries->formulas());
  const std::set<std::string, std::less<>> logParams;
  select::Combine combine{.exact = exact, .queries = *seeded.queries, .logParams = logParams};
  const compile::TargetSet targets({math::Names{}}, {});
  construct::MatchContext match{
      .queries = *seeded.queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()};
  select::Selector selector(seeded, combine, match, targets);
  const auto acyclic = select::exact_selection::buildPlan(selector, seeded);
  ASSERT_TRUE(mlir::succeeded(acyclic));
  EXPECT_TRUE(acyclic->componentStepLimits.empty());

  ASSERT_TRUE(seeded.graph->merge(root, positive).has_value());
  const auto cyclic = select::exact_selection::buildPlan(selector, seeded);
  ASSERT_TRUE(mlir::succeeded(cyclic));
  ASSERT_EQ(cyclic->componentStepLimits.size(), 1U);
  EXPECT_EQ(cyclic->componentStepLimits.front(), 3U);
  const auto &component = seeded.graph->components();
  EXPECT_TRUE(std::ranges::any_of(component, [&](const auto &classes) {
    return classes.size() == 2 && std::ranges::contains(classes, seeded.graph->find(root)) &&
           std::ranges::contains(classes, seeded.graph->find(negative));
  }));
  selector.requestOffers();
  ASSERT_TRUE(mlir::succeeded(selector.run()));
  std::vector<compiler::ExactSelectionTarget> result;
  ASSERT_TRUE(mlir::succeeded(selector.runExact(compiler::ExactSelection::forward, targets.listed(), result)));
  ASSERT_EQ(result.size(), 1U);
  EXPECT_FALSE(result.front().stopped);
  ASSERT_FALSE(result.front().frontier.empty());
  ASSERT_FALSE(result.front().headlines.empty());
  EXPECT_EQ(result.front().headlines.front().alpha, "1");
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::saturate
