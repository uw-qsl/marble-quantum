// One value, a bounded number of members (Exploration.cpp, Exploration::adds): a rule that writes a matrix the class
// holds already, around the matrix itself, beside a group of summands whose value is zero, or with a product's factor
// at another scale, adds no member, so exploration settles as it does without that rule. Each planted rule below
// writes an identity of its own kind; on
// a ladder of programs, with the planted rule beside every registered rule, exploration settles with no more nodes
// than without it (the requirement: the identity adds no node at any size), and the graph is the same, class by
// class, read as the terms its classes hold. A zero that no member of the graph shows (a comprehension respelled
// with a zero inside its entry, each time a longer one) is not covered: exploration stops at the node budget and
// says so, and the compilation goes on.
#include <cctype>
#include <format>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "CompileFixture.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "marble/math/Sorting.h"

namespace marble::declaration {

// x = x + (y − y), y a summand of x.
struct PlantedSummandLessItself : Rule<"planted: a summand less itself"> {
  Matched<Matrix> y;
  Each<Matrix> others;
  [[nodiscard]] Pattern lhs() const { return y + others; }
  [[nodiscard]] Matrix rhs() const { return (y + others) + (y + Formula(-1) * y); }
  [[nodiscard]] Condition when() const { return true; }
};

// x = x + Z + Z, Z = 0·x a part proved zero (by its factor): the right side read without its zero parts is x.
struct PlantedAZeroPartTwice : Rule<"planted: a zero part twice"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const {
    return (entry_comprehension(entry) + Formula(0) * entry_comprehension(entry)) +
           Formula(0) * entry_comprehension(entry);
  }
};

// x = 2·Z + x, Z = 0·x a part proved zero.
struct PlantedTwiceAZeroPart : Rule<"planted: twice a zero part"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const {
    return Formula(2) * (Formula(0) * entry_comprehension(entry)) + entry_comprehension(entry);
  }
};

// x = (x + y) − y.
struct PlantedAddedAndTakenAway : Rule<"planted: added and taken away"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const {
    return (entry_comprehension(entry) + entry_comprehension(Formula(1))) +
           Formula(-1) * entry_comprehension(Formula(1));
  }
};

// x = 1·x.
struct PlantedTimesOne : Rule<"planted: times one"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const { return Formula(1) * entry_comprehension(entry); }
};

// x = x + [k = 0]·k for k = [e = 0] in {0, 1}, e the entry, written as bracket signs writes a bracket, (1 + (−1)^k)/2:
// (1/2)·⟦(−1)^k·k⟧ + (1/2)·⟦k⟧, a zero only by value.
struct PlantedZeroByValue : Rule<"planted: a zero by value"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const {
    const Formula k = bracket(entry == Formula(0));
    return entry_comprehension(entry) + (Formula(1) / 2) * entry_comprehension(power(Formula(-1), k) * k) +
           (Formula(1) / 2) * entry_comprehension(k);
  }
};

// x = 3·((1/3)·x).
struct PlantedScaleAndInverse : Rule<"planted: a scale and its inverse"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const { return Formula(3) * ((Formula(1) / 3) * entry_comprehension(entry)); }
};

// A ⊗ B = (1/2)·(A ⊗ (2·B)): a factor of a product written at another scale, each time another product node.
struct PlantedFactorAtAnotherScale : Rule<"planted: a factor at another scale"> {
  Each<Matrix> before;
  Any<Matrix> factor;
  Each<Matrix> after;
  [[nodiscard]] Pattern lhs() const { return kronecker(before, kronecker(factor, after)); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const {
    return (Formula(1) / 2) * kronecker(before, kronecker(Formula(2) * factor, after));
  }
};

// A @ B = (1/2)·(A @ (2·B)): the same inside a matrix product.
struct PlantedFactorAtAnotherScaleInAProduct : Rule<"planted: a factor at another scale in a product"> {
  Each<Matrix> before;
  Any<Matrix> factor;
  Each<Matrix> after;
  [[nodiscard]] Pattern lhs() const { return before * (factor * after); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const { return (Formula(1) / 2) * (before * ((Formula(2) * factor) * after)); }
};

// A ⊗ B = (1/2)·(A ⊗ (2·B)) with the 2 on the group instead: the scale moved across a nesting level,
// A ⊗ B ⊗ C = (1/2)·(A ⊗ (2·(B ⊗ C))).
struct PlantedScaleOnTheGroup : Rule<"planted: a scale on a nested group"> {
  Each<Matrix> before;
  Any<Matrix> factor;
  Each<Matrix> after;
  [[nodiscard]] Pattern lhs() const { return kronecker(before, kronecker(factor, after)); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const {
    return (Formula(1) / 2) * kronecker(before, Formula(2) * kronecker(factor, after));
  }
};

// ⟦e⟧ = ⟦e + [e = 0]·e⟧: one comprehension in place of another, the zero inside its entry, where no member of the
// graph shows it; each time a longer entry.
struct PlantedUnseenZero : Rule<"planted: a zero no member shows"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry + bracket(entry == Formula(0)) * entry); }
};

// x (x) a + x (x) b = x (x) (a + b): the gathered spelling, one product where the class holds a sum of two.
struct PlantedGatheredKronecker : Rule<"planted: a Kronecker factor gathered"> {
  Matched<Matrix> common;
  Matched<Matrix> left;
  Matched<Matrix> right;
  [[nodiscard]] Pattern lhs() const { return kronecker(common, left) + kronecker(common, right); }
  [[nodiscard]] Matrix rhs() const { return kronecker(common, left + right); }
  [[nodiscard]] Condition when() const { return true; }
};

// x (x) (a + b) = x (x) a + x (x) b: the gathered spelling written back.
struct PlantedGatheredKroneckerBack : Rule<"planted: a gathered Kronecker factor written back"> {
  Matched<Matrix> common;
  Matched<Matrix> left;
  Matched<Matrix> right;
  [[nodiscard]] Pattern lhs() const { return kronecker(common, left + right); }
  [[nodiscard]] Matrix rhs() const { return kronecker(common, left) + kronecker(common, right); }
  [[nodiscard]] Condition when() const { return true; }
};

} // namespace marble::declaration

namespace marble::compile::testing {
namespace {

// The stated requirement: a program of k summands of the ladder settles within this many nodes per summand, with or
// without a planted identity (the red family's budget, test_pin_closing_work.py, for each summand).
constexpr std::uint64_t kNodesPerSummand = 6000;

constexpr std::string_view kPair = R"(!marble.matrix<["2 ^ n", "2"], ["2 ^ n", "2"]>)";

// k summands on Range 2^n * Range 2: pins on the tuple components beside an order bracket, and a factor that closes
// on the pin (the shapes of test_pin_closing_work.py).
std::string ladder(int k) {
  constexpr std::array<std::string_view, 4> entries = {
      "[$i.1 == $j.1] * [$i.2 == 0] * [$i.1 < $j.2]",
      "[$i.2 == 0] * ($i.1 + $i.2 + 3) * [$i.1 == $j.1] * [$i.2 == $j.2] * [$i.1 < 1]",
      "[$i.1 == $j.1] * [$i.2 == $j.2] * ($i.1 + 2)",
      "[$i.2 == 0] * [$i.1 < $j.1]",
  };
  std::string body;
  for (int m = 0; m < k; ++m) {
    body += std::format("  %c{} = marble.comp \"i\", \"j\" (#marble.scalar<\"{}\">) : {}\n", m, entries[m], kPair);
  }
  if (k > 1) { // one sum of the k summands, as the dialect writes a sum
    std::string operands;
    std::string types;
    for (int m = 0; m < k; ++m) {
      operands += std::format("{}%c{}", m == 0 ? "" : ", ", m);
      types += std::format("{}{}", m == 0 ? "" : ", ", kPair);
    }
    body += std::format("  %out = marble.add {} : ({}) -> {}\n", operands, types, kPair);
  }
  if (k == 1) {
    body += std::format("  %out = marble.scale (#marble.scalar<\"-1\">) %c0 : {}\n", kPair);
  }
  return std::format("marble.program \"n >= 2\" {{\n{}  marble.return %out : {}\n}}", body, kPair);
}

// A term's text with its shared parts' labels (t followed by the term's id) numbered in the order they appear: the
// ids depend on what else was built in the arena, the text does not.
std::string withoutTermIds(const std::string &text) {
  std::map<std::string, std::size_t> labels;
  std::string out;
  for (std::size_t at = 0; at < text.size();) {
    const bool starts = text[at] == 't' && at + 1 < text.size() &&
                        std::isdigit(static_cast<unsigned char>(text[at + 1])) &&
                        (at == 0 || !std::isalnum(static_cast<unsigned char>(text[at - 1])));
    if (!starts) {
      out += text[at++];
      continue;
    }
    std::size_t end = at + 1;
    while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) {
      ++end;
    }
    const auto [label, inserted] = labels.try_emplace(text.substr(at, end - at), labels.size());
    out += std::format("t#{}", label->second);
    at = end;
  }
  return out;
}

struct Explored {
  std::size_t nodes = 0;
  bool stopped = false;
  std::set<std::vector<std::string>> classes; // each class as the texts of its members' terms, sorted
  bool holdsSumOfProducts = false;            // some class holds a sum of two Kronecker products
  bool holdsGatheredProduct = false;          // some class holds a Kronecker product with a sum as its second factor
};

// The program explored with every registered rule, and with `planted` beside them when given.
Explored explore(const std::string &text, const saturate::exploration::ScheduledRule *planted,
                 std::uint64_t nodes = math::Budget{}.exploration_nodes) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an EXPECT_TRUE and a return
  mlir::MLIRContext context;
  auto *dialect = context.getOrLoadDialect<MarbleDialect>();
  EXPECT_TRUE(mlir::succeeded(dialect->setBudget(math::Budget{.exploration_nodes = nodes})));
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  EXPECT_TRUE(module);
  if (!module) {
    return {};
  }
  auto seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
  EXPECT_TRUE(mlir::succeeded(seeded));
  if (mlir::failed(seeded)) {
    return {};
  }
  compiler::Report report;
  const mlir::LogicalResult explored =
      planted ? saturate::exploration::exploreBesideRegisteredRulesForTesting(**seeded, report, *planted)
              : saturate::explore(**seeded, {}, report);
  EXPECT_TRUE(mlir::succeeded(explored));
  Explored out{.nodes = (*seeded)->graph->nodeCount(), .stopped = report.explorationStopped.has_value()};
  const auto &graph = *(*seeded)->graph;
  for (const auto id : graph.classes()) {
    std::vector<std::string> members;
    for (const auto node : graph.nodes(id)) {
      members.push_back(withoutTermIds(normalize::text(*(*seeded)->terms, graph.node(node).term)));
    }
    marble::sort(members);
    out.classes.insert(std::move(members));
    const auto holds = [&](const auto cls, normalize::Kind kind) {
      return llvm::any_of(graph.nodes(cls), [&](const auto node) { return graph.node(node).kind == kind; });
    };
    for (const auto node : graph.nodes(id)) {
      const auto &entry = graph.node(node);
      if (entry.kind == normalize::Kind::add && entry.children.size() == 2 &&
          llvm::all_of(entry.children, [&](const auto child) { return holds(child, normalize::Kind::kron); })) {
        out.holdsSumOfProducts = true;
      }
      if (entry.kind == normalize::Kind::kron && entry.children.size() == 2 &&
          holds(entry.children[1], normalize::Kind::add)) {
        out.holdsGatheredProduct = true;
      }
    }
  }
  return out;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

template <class Planted> void expectAddsNothing() {
  const auto planted = saturate::exploration::scheduleHeader<Planted>();
  for (int k = 1; k <= 4; ++k) {
    SCOPED_TRACE(std::format("{} summands", k));
    const std::string text = ladder(k);
    static std::map<int, Explored> unplanted; // the same for every planted rule
    if (!unplanted.contains(k)) {
      unplanted.emplace(k, explore(text, nullptr, kNodesPerSummand * k));
    }
    const Explored &without = unplanted.at(k);
    const Explored with = explore(text, &planted, kNodesPerSummand * k);
    ASSERT_FALSE(without.stopped);
    EXPECT_FALSE(with.stopped);
    EXPECT_LE(with.nodes, without.nodes);
    EXPECT_EQ(with.classes, without.classes);
  }
}

TEST(ExplorationIdentities, ASummandLessItselfAddsNothing) {
  expectAddsNothing<declaration::PlantedSummandLessItself>();
}
TEST(ExplorationIdentities, AZeroPartTwiceAddsNothing) { expectAddsNothing<declaration::PlantedAZeroPartTwice>(); }
TEST(ExplorationIdentities, TwiceAZeroPartAddsNothing) { expectAddsNothing<declaration::PlantedTwiceAZeroPart>(); }
TEST(ExplorationIdentities, AddedAndTakenAwayAddsNothing) {
  expectAddsNothing<declaration::PlantedAddedAndTakenAway>();
}
TEST(ExplorationIdentities, TimesOneAddsNothing) { expectAddsNothing<declaration::PlantedTimesOne>(); }
TEST(ExplorationIdentities, AZeroByValueAddsNothing) { expectAddsNothing<declaration::PlantedZeroByValue>(); }
TEST(ExplorationIdentities, AScaleAndItsInverseAddNothing) { expectAddsNothing<declaration::PlantedScaleAndInverse>(); }
TEST(ExplorationIdentities, AFactorAtAnotherScaleAddsNothing) {
  expectAddsNothing<declaration::PlantedFactorAtAnotherScale>();
}

TEST(ExplorationIdentities, AFactorAtAnotherScaleInAProductAddsNothing) {
  expectAddsNothing<declaration::PlantedFactorAtAnotherScaleInAProduct>();
}
TEST(ExplorationIdentities, AScaleOnANestedGroupAddsNothing) {
  expectAddsNothing<declaration::PlantedScaleOnTheGroup>();
}

// I (x) A + I (x) B as the dialect writes it, A and B dense on Range 2: the gathered I (x) (A + B) is the cheaper
// spelling (a class that "held" the sum must not turn it away). The planted rules write it, and write it back.
constexpr std::string_view kBig = R"(!marble.matrix<["N"], ["N"]>)";
constexpr std::string_view kSmall = R"(!marble.matrix<["2"], ["2"]>)";
constexpr std::string_view kProduct = R"(!marble.matrix<["N", "2"], ["N", "2"]>)";

std::string distributedFactor() {
  return std::format(R"mb(marble.program "N >= 1" {{
  %f = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : {0}
  %a = marble.comp "i", "j" (#marble.scalar<"$i + $j + 1">) : {1}
  %b = marble.comp "i", "j" (#marble.scalar<"$i - $j + 2">) : {1}
  %fa = marble.kron %f, %a : ({0}, {1}) -> {2}
  %fb = marble.kron %f, %b : ({0}, {1}) -> {2}
  %out = marble.add %fa, %fb : ({2}, {2}) -> {2}
  marble.return %out : {2}
}})mb",
                     kBig, kSmall, kProduct);
}

// The graph holds the sum of the two products and, beside it, the gathered product (a member of the sum's class).
TEST(ExplorationIdentities, AGatheredKroneckerFactorIsAMember) {
  const Explored explored = explore(distributedFactor(), nullptr);
  EXPECT_FALSE(explored.stopped);
  EXPECT_TRUE(explored.holdsSumOfProducts);
  EXPECT_TRUE(explored.holdsGatheredProduct);
}

// Written by a planted rule, and written back by another: each is one more spelling of the sum's class, not an
// identity that adds nothing, so exploration is only held to settle (no stop at the node budget: the growth the
// invariant exists to stop) and to keep the gathered product a member of the class that holds the sum of products.
template <class Planted> void expectKroneckerSettlesAndKeepsTheGatheredProduct() {
  const auto planted = saturate::exploration::scheduleHeader<Planted>();
  const Explored with = explore(distributedFactor(), &planted);
  EXPECT_FALSE(with.stopped);
  EXPECT_TRUE(with.holdsSumOfProducts);
  EXPECT_TRUE(with.holdsGatheredProduct);
}

TEST(ExplorationIdentities, AGatheredKroneckerFactorWrittenIsKept) {
  expectKroneckerSettlesAndKeepsTheGatheredProduct<declaration::PlantedGatheredKronecker>();
}
TEST(ExplorationIdentities, AGatheredKroneckerFactorWrittenBackSettles) {
  expectKroneckerSettlesAndKeepsTheGatheredProduct<declaration::PlantedGatheredKroneckerBack>();
}

// Not covered: no member shows the zero. Exploration stops at the node budget, says so, and returns success.
TEST(ExplorationIdentities, AZeroNoMemberShowsStopsAtTheNodeBudget) {
  const auto planted = saturate::exploration::scheduleHeader<declaration::PlantedUnseenZero>();
  const Explored without = explore(ladder(1), nullptr);
  ASSERT_FALSE(without.stopped);
  const Explored with = explore(ladder(1), &planted, 4 * without.nodes);
  EXPECT_TRUE(with.stopped);
}

} // namespace
} // namespace marble::compile::testing
