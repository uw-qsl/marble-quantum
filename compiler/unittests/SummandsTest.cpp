// A sum's summands with nested sums flattened (Saturate/Summands.h) over a program's terms as written: a chain of
// sums that share their children, X_(k+1) = X_k + X_k, lists X_0 once with 2^depth copies after reading each class once
// (the list itself would have 2^depth entries: selection's block terms must not walk every path, and a common scale
// that gathers its own sums must not make such a chain); the order a tree's summands have, a summand read whole, a
// cycle below the top and at it, and a reading stopped.

#include <string>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "Normalize/Transfer.h"
#include "Saturate/Summands.h"
#include "Select/Selection.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"

namespace marble::saturate {
namespace {

constexpr const char *kType = R"(!marble.matrix<["N"], ["N"]>)";

std::string add(const std::string &out, const std::string &a, const std::string &b) {
  return "    " + out + " = marble.add " + a + ", " + b + " : (" + kType + ", " + kType + ") -> " + kType + "\n";
}

// a comprehension `name` whose entries are `body`
std::string comp(const std::string &name, const std::string &body) {
  return "    " + name + R"( = marble.comp "i", "j" (#marble.scalar<")" + body + R"(">) : )" + kType + "\n";
}

class SummandsTest : public ::testing::Test {
protected:
  SummandsTest() { context_.loadDialect<MarbleDialect>(); }

  // The program whose ops are `body`, returning %r, as terms (no normal form: the sums as written), and an e-graph
  // over them; the result's class.
  ClassId read(const std::string &body) {
    const std::string text =
        "marble.program \"N >= 1\" {\n" + body + "    marble.return %r : " + std::string(kType) + "\n  }";
    module_ = mlir::parseSourceString<mlir::ModuleOp>(text, &context_);
    EXPECT_TRUE(module_);
    auto program = *module_->getOps<ProgramOp>().begin();
    auto result = mlir::cast<ReturnOp>(program.getBody().front().getTerminator());
    terms_ = std::make_unique<normalize::Terms>(program.getLoc());
    const std::optional<normalize::TermId> root = normalize::importTerm(*terms_, result.getValue());
    graph_ = std::make_unique<EGraph>(*terms_);
    if (!root) {
      ADD_FAILURE() << "the result is no term";
      return {};
    }
    return graph_->add(*root, {});
  }
  // The class's + node.
  [[nodiscard]] const ENode &sum(ClassId c) const {
    for (const NodeId n : graph_->nodes(c)) {
      if (graph_->node(n).kind == normalize::Kind::add) {
        return graph_->node(n);
      }
    }
    ADD_FAILURE() << "no + node";
    return graph_->node(graph_->nodes(c).front());
  }
  // The class of the comprehension at the k-th child, through the + nodes' first children.
  [[nodiscard]] ClassId child(ClassId c, std::size_t k) const { return graph_->find(sum(c).children[k]); }
  // The flattening of c's + node, every class opened; `calls` counts the classes read.
  std::optional<Flattened> flatten(ClassId c, std::size_t &calls) {
    calls = 0;
    return flattenSum(*graph_, c, sum(c), [&](ClassId) -> std::optional<ReadAs> {
      ++calls;
      return ReadAs::open;
    });
  }

  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<normalize::Terms> terms_;
  std::unique_ptr<EGraph> graph_;
};

TEST_F(SummandsTest, ASharedChainIsOneSummandWithItsPathsAsCopies) {
  constexpr int kDepth = 100;
  std::string body = comp("%x0", "[$i == $j]") + comp("%y", "$i * $j");
  for (int k = 1; k <= kDepth; ++k) {
    body += add("%x" + std::to_string(k), "%x" + std::to_string(k - 1), "%x" + std::to_string(k - 1));
  }
  const std::string top = "%x" + std::to_string(kDepth);
  body += "    %r = marble.add " + top + ", " + top + ", %y : (" + kType + ", " + kType + ", " + kType + ") -> " +
          kType + "\n"; // X_100 twice: an operand of + used once is flattened into it
  const ClassId root = read(body);
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(root, calls);
  ASSERT_TRUE(flat.has_value());
  EXPECT_TRUE(flat->decomposed);
  EXPECT_FALSE(flat->cyclic);
  ASSERT_EQ(flat->summands.size(), 2U);
  math::Integer paths(1);
  for (int k = 0; k <= kDepth; ++k) {
    paths *= 2;
  }
  EXPECT_EQ(flat->summands[0].copies, paths); // 2^101: X_0 on every path
  EXPECT_EQ(flat->summands[1].copies, 1);
  EXPECT_EQ(calls, static_cast<std::size_t>(kDepth + 2)); // each class read once: X_100 to X_0, and y
}

// The summands in the order first met depth first, each with its copies: (a + b) + c + (a + b) + a.
TEST_F(SummandsTest, TheSummandsInTheOrderFirstMet) {
  const ClassId root = read(comp("%a", "$i") + comp("%b", "$j") + comp("%c", "$i + $j") + add("%ab", "%a", "%b") +
                            "    %r = marble.add %ab, %c, %ab, %a : (" + kType + ", " + kType + ", " + kType + ", " +
                            kType + ") -> " + kType + "\n");
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(root, calls);
  ASSERT_TRUE(flat.has_value());
  const ClassId a = child(child(root, 0), 0);
  const ClassId b = child(child(root, 0), 1);
  const ClassId c = child(root, 1);
  ASSERT_EQ(flat->summands.size(), 3U);
  EXPECT_EQ(flat->summands[0].k, a);
  EXPECT_EQ(flat->summands[0].copies, 3);
  EXPECT_EQ(flat->summands[1].k, b);
  EXPECT_EQ(flat->summands[1].copies, 2);
  EXPECT_EQ(flat->summands[2].k, c);
  EXPECT_EQ(flat->summands[2].copies, 1);
  EXPECT_EQ(calls, 4U); // a + b, a, b, c
}

// A class read whole is one summand with its copies, its sum not read.
TEST_F(SummandsTest, AClassReadWholeIsOneSummand) {
  const ClassId root = read(comp("%a", "$i") + comp("%b", "$j") + add("%ab", "%a", "%b") + add("%r", "%ab", "%ab"));
  const ClassId ab = child(root, 0);
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flattenSum(*graph_, root, sum(root), [&](ClassId k) -> std::optional<ReadAs> {
    ++calls;
    return k == ab ? ReadAs::whole : ReadAs::open;
  });
  ASSERT_TRUE(flat.has_value());
  ASSERT_EQ(flat->summands.size(), 1U);
  EXPECT_EQ(flat->summands[0].k, ab);
  EXPECT_EQ(flat->summands[0].copies, 2);
  EXPECT_EQ(calls, 1U);
}

// A + node with a child on the way down is passed over: the class is then one summand, and the reading cyclic.
TEST_F(SummandsTest, ACycleBelowTheTop) {
  const ClassId root =
      read(comp("%a", "$i") + comp("%b", "$j") + comp("%c", "$i + $j") + add("%ab", "%a", "%b") +
           "    %r = marble.add %ab, %c, %ab : (" + kType + ", " + kType + ", " + kType + ") -> " + kType + "\n");
  const ClassId c = child(root, 1);
  ASSERT_TRUE(graph_->merge(child(root, 0), child(child(root, 0), 0))); // a + b is a: a cycle through the class
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(root, calls);
  ASSERT_TRUE(flat.has_value());
  EXPECT_TRUE(flat->decomposed);
  EXPECT_TRUE(flat->cyclic);
  ASSERT_EQ(flat->summands.size(), 2U);
  EXPECT_EQ(flat->summands[0].k, graph_->find(child(root, 0)));
  EXPECT_EQ(flat->summands[0].copies, 2);
  EXPECT_EQ(flat->summands[1].k, c);
}

// A summand that is the sum's own class is no summand, and the sum is not decomposed.
TEST_F(SummandsTest, ACycleAtTheTop) {
  const ClassId root = read(comp("%a", "$i") + comp("%b", "$j") + add("%r", "%a", "%b"));
  const ClassId b = child(root, 1);
  ASSERT_TRUE(graph_->merge(root, child(root, 0))); // a + b is a
  const ClassId top = graph_->find(root);
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(top, calls);
  ASSERT_TRUE(flat.has_value());
  EXPECT_FALSE(flat->decomposed);
  EXPECT_TRUE(flat->cyclic);
  ASSERT_EQ(flat->summands.size(), 1U);
  EXPECT_EQ(flat->summands[0].k, graph_->find(b));
}

// A class twice in a nested sum, itself twice: (a + a) + (a + a) + b is a four times.
TEST_F(SummandsTest, ACopyInsideANestedSum) {
  const ClassId root =
      read(comp("%a", "$i") + comp("%b", "$j") + add("%aa", "%a", "%a") + "    %r = marble.add %aa, %aa, %b : (" +
           kType + ", " + kType + ", " + kType + ") -> " + kType + "\n");
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(root, calls);
  ASSERT_TRUE(flat.has_value());
  ASSERT_EQ(flat->summands.size(), 2U);
  EXPECT_EQ(flat->summands[0].copies, 4);
  EXPECT_EQ(flat->summands[1].copies, 1);
  EXPECT_EQ(calls, 3U); // a + a, a, b
}

// A class finished inside a + node that is then passed over for a cycle, and met again from the top: its copies are the
// paths through the + nodes read, none through the one passed over. R = q + R (s merged into q + s) is one summand.
TEST_F(SummandsTest, NoCopiesThroughANodePassedOver) {
  const ClassId root =
      read(comp("%q", "$i") + comp("%s", "$j") + add("%qs", "%q", "%s") + "    %r = marble.add %qs, %qs, %q : (" +
           kType + ", " + kType + ", " + kType + ") -> " + kType + "\n");
  const ClassId q = child(root, 2);
  ASSERT_TRUE(graph_->merge(child(child(root, 0), 1), child(root, 0))); // q + s is s: R's + node reads R
  const ClassId r = graph_->find(child(root, 0));
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(root, calls);
  ASSERT_TRUE(flat.has_value());
  EXPECT_TRUE(flat->cyclic);
  ASSERT_EQ(flat->summands.size(), 2U);
  EXPECT_EQ(flat->summands[0].k, r);
  EXPECT_EQ(flat->summands[0].copies, 2);
  EXPECT_EQ(flat->summands[1].k, graph_->find(q));
  EXPECT_EQ(flat->summands[1].copies, 1); // not 3: R's + node, through which q was read first, is passed over
}

// A class whose first + node is a cycle is read by its next: R = {q, R + s, s + t} (q merged into q + s + ...).
TEST_F(SummandsTest, TheNextNodeAfterACycle) {
  const ClassId root = read(comp("%q", "$i") + comp("%s", "$j") + comp("%t", "$i + $j") + add("%qs", "%q", "%s") +
                            add("%st", "%s", "%t") + "    %r = marble.add %qs, %qs, %st, %st : (" + kType + ", " +
                            kType + ", " + kType + ", " + kType + ") -> " + kType + "\n");
  const ClassId s = child(child(root, 2), 0);
  const ClassId t = child(child(root, 2), 1);
  ASSERT_TRUE(graph_->merge(child(root, 0), child(root, 2)));           // q + s is s + t: one class R
  ASSERT_TRUE(graph_->merge(child(child(root, 0), 0), child(root, 0))); // q is R: its first + node reads R
  const ClassId r = graph_->find(child(root, 0));
  const auto first =
      std::ranges::find_if(graph_->nodes(r), [&](NodeId n) { return graph_->node(n).kind == normalize::Kind::add; });
  ASSERT_NE(first, graph_->nodes(r).end());
  ASSERT_TRUE(std::ranges::any_of(graph_->node(*first).children, [&](ClassId k) { return graph_->find(k) == r; }))
      << "the first + node is the cycle";
  std::size_t calls = 0;
  const std::optional<Flattened> flat = flatten(root, calls);
  ASSERT_TRUE(flat.has_value());
  EXPECT_TRUE(flat->cyclic);
  EXPECT_TRUE(flat->decomposed);
  ASSERT_EQ(flat->summands.size(), 2U);
  EXPECT_EQ(flat->summands[0].k, graph_->find(s));
  EXPECT_EQ(flat->summands[0].copies, 4);
  EXPECT_EQ(flat->summands[1].k, graph_->find(t));
  EXPECT_EQ(flat->summands[1].copies, 4);
}

// A reading's nullopt stops the flattening.
TEST_F(SummandsTest, AReadingStopped) {
  const ClassId root = read(comp("%a", "$i") + comp("%b", "$j") + add("%r", "%a", "%b"));
  const std::optional<Flattened> flat =
      flattenSum(*graph_, root, sum(root), [](ClassId) -> std::optional<ReadAs> { return std::nullopt; });
  EXPECT_FALSE(flat.has_value());
}

// Block terms placed with their copies: the orientation the one most copies read (three left copies over two low
// summands), a block term's first copy placed and the rest summed beside, a pair taken summed beside whole.
TEST(PlaceBlockTermsTest, CopiesVoteAndPastTheFirstAreSummedBeside) {
  const auto summand = [](std::uint32_t k, std::int64_t copies) {
    return Summand{.k = ClassId{k}, .copies = copies, .term = {}};
  };
  const auto one = [](unsigned row, unsigned col, bool low) {
    return std::vector{select::BlockTerm{.row = row, .col = col, .low = low}};
  };
  std::vector<select::BlockSummand> read{{.summand = summand(1, 3), .terms = one(0, 0, false)},
                                         {.summand = summand(2, 1), .terms = one(1, 1, true)},
                                         {.summand = summand(3, 1), .terms = one(0, 1, true)},
                                         {.summand = summand(4, 1), .terms = one(0, 0, false)}};
  std::vector<select::BlockTerm> found;
  std::vector<Summand> rest;
  select::placeBlockTerms(std::move(read), found, rest);
  ASSERT_EQ(found.size(), 1U); // the left (0, 0) once
  EXPECT_FALSE(found[0].low);
  ASSERT_EQ(rest.size(), 4U);
  EXPECT_EQ(rest[0].k, ClassId{1});
  EXPECT_EQ(rest[0].copies, 2);     // its copies past the first
  EXPECT_EQ(rest[1].k, ClassId{2}); // low: not the orientation
  EXPECT_EQ(rest[2].k, ClassId{3});
  EXPECT_EQ(rest[3].k, ClassId{4}); // its pair taken
  EXPECT_EQ(rest[3].copies, 1);
}

} // namespace
} // namespace marble::saturate
