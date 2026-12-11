#include "../test/author-declarations/Examples.h"
#include "Construct/PartsWords.h"
#include "Normalize/Declarations/PatternRequirements.h"
#include "Normalize/RuleAdapter.h"

#include <gtest/gtest.h>

#include <array>

namespace marble::header_examples {
namespace {

using namespace declaration;
using declaration::detail::Access;
using declaration::detail::Arena;
using declaration::detail::DeclarationBuild;
using declaration::detail::Operation;
using declaration::detail::Sort;

template <class Header> void buildRule() {
  Arena arena;
  const DeclarationBuild build(arena);
  const Header header{};
  const auto left = Access::id(header.lhs());
  const auto right = Access::id(header.rhs());
  const auto condition = Access::id(header.when());
  ASSERT_FALSE(arena.issue().has_value());
  const auto *pattern = arena.find(left);
  ASSERT_NE(pattern, nullptr);
  ASSERT_EQ(pattern->operation, Operation::pattern);
  const auto *leftTerm = arena.find(arena.operands(*pattern).front());
  const auto *rightTerm = arena.find(right);
  const auto *guard = arena.find(condition);
  ASSERT_NE(leftTerm, nullptr);
  ASSERT_NE(rightTerm, nullptr);
  ASSERT_NE(guard, nullptr);
  EXPECT_EQ(leftTerm->sort, rightTerm->sort);
  EXPECT_EQ(guard->sort, Sort::condition);
}

template <class Header> void buildConstruction() {
  Arena arena;
  const DeclarationBuild build(arena);
  const Header header{};
  const auto left = Access::id(header.lhs());
  const auto condition = Access::id(header.when());
  const auto scale = Access::id(header.subnormalization());
  const auto circuit = Access::id(header.circuit());
  ASSERT_FALSE(arena.issue().has_value());
  const auto *pattern = arena.find(left);
  ASSERT_NE(pattern, nullptr);
  ASSERT_EQ(pattern->operation, Operation::pattern);
  const auto *leftTerm = arena.find(arena.operands(*pattern).front());
  ASSERT_NE(leftTerm, nullptr);
  EXPECT_EQ(leftTerm->sort, Sort::matrix);
  EXPECT_NE(arena.find(condition), nullptr);
  EXPECT_NE(arena.find(scale), nullptr);
  EXPECT_NE(arena.find(circuit), nullptr);
}

TEST(AuthorDeclarations, ApprovedRuleHeadersBuildTermsOfTheDeclaredSorts) {
  buildRule<DropFullTurns>();
  buildRule<ConstantExtraction>();
  buildRule<ShiftInterval>();
  buildRule<BracketComplement>();
  buildRule<ExponentialSplitOfExp>();
  buildRule<ExponentialSplitOfPhase>();
  buildRule<SumSinking>();
}

TEST(AuthorDeclarations, ApprovedConstructionHeadersBuildTermsOfTheDeclaredSorts) {
  buildConstruction<WalshHadamard>();
  buildConstruction<DiagonalOfParityPhase>();
  buildConstruction<IntervalDiagonal>();
  buildConstruction<Increment>();
  buildConstruction<MaskedZOrX>();
  buildConstruction<MaskPhase>();
}

TEST(AuthorDeclarations, ReportsOverlappingRequirementsForOneTerm) {
  constexpr std::array acceptsNone{false, false};
  constexpr std::array acceptsOne{false, true, false};
  constexpr std::array acceptsTwo{true, false, true};
  EXPECT_FALSE(declaration::detail::requirementOverlap(acceptsNone).has_value());
  EXPECT_FALSE(declaration::detail::requirementOverlap(acceptsOne).has_value());
  const auto diagnostic = declaration::detail::requirementOverlap(acceptsTwo);
  ASSERT_TRUE(diagnostic.has_value());
  EXPECT_EQ(*diagnostic, "make the requirements disjoint");
}

TEST(AuthorDeclarations, HeaderTermsKeepTheirBuildScope) {
  Arena first;
  const DeclarationBuild outer(first);
  const Formula original = phase(1, 4);
  {
    Arena second;
    const DeclarationBuild inner(second);
    const Formula rebuilt = abs(original);
    EXPECT_EQ(second.find(Access::id(rebuilt)), nullptr);
    const auto &issue = second.issue();
    ASSERT_TRUE(issue.has_value());
    EXPECT_EQ(issue->message, "term belongs to a different declaration");
    EXPECT_NE(issue->source.line(), 0U);
  }
  EXPECT_NE(first.find(Access::id(abs(original))), nullptr);
  EXPECT_FALSE(first.issue().has_value());
}

TEST(AuthorDeclarations, MissingComputeOrUseReportsALocatedDeclarationIssue) {
  for (const auto callbacks : std::array{std::pair{false, true}, std::pair{true, false}, std::pair{false, false}}) {
    const auto [hasCompute, hasUse] = callbacks;
    SCOPED_TRACE(::testing::Message() << "compute: " << hasCompute << ", use: " << hasUse);
    Arena arena;
    const DeclarationBuild build(arena);
    bool invoked = false;
    ComputeUseUncompute steps{.temporary_qubits = 0};
    if (hasCompute) {
      steps.compute = [&](Qubits) {
        invoked = true;
        return sequence();
      };
    }
    if (hasUse) {
      steps.use = [&](Qubits) {
        invoked = true;
        return sequence();
      };
    }
    const auto source = std::source_location::current();
    static_cast<void>(compute_use_uncompute(steps, source));
    EXPECT_FALSE(invoked);
    const auto &issue = arena.issue();
    ASSERT_TRUE(issue.has_value());
    EXPECT_EQ(issue->message, "Provide both .compute and .use in compute_use_uncompute");
    EXPECT_EQ(issue->source.line(), source.line());
    EXPECT_STREQ(issue->source.file_name(), source.file_name());
  }
}

TEST(AuthorDeclarations, ComputeUseUncomputeKeepsItsScopeInTheCircuitTerm) {
  Arena arena;
  const DeclarationBuild build(arena);
  const auto term = controlled_by(row.qubits(), DiagonalOfParityPhase{}.circuit());
  const auto *controlled = arena.find(Access::id(term));
  ASSERT_NE(controlled, nullptr);
  ASSERT_EQ(controlled->operation, Operation::controlled);
  const auto *structured = arena.find(arena.operands(*controlled).back());
  ASSERT_NE(structured, nullptr);
  ASSERT_EQ(structured->operation, Operation::computeUseUncompute);
  const auto operands = arena.operands(*structured);
  ASSERT_EQ(operands.size(), 4U);
  const auto *temporary = arena.find(operands[0]);
  const auto *compute = arena.find(operands[1]);
  const auto *undo = arena.find(operands[3]);
  ASSERT_NE(temporary, nullptr);
  ASSERT_NE(compute, nullptr);
  ASSERT_NE(undo, nullptr);
  EXPECT_EQ(temporary->operation, Operation::temporary);
  EXPECT_EQ(compute->operation, Operation::parityInto);
  EXPECT_EQ(undo->operation, Operation::inverse);
  EXPECT_EQ(arena.operands(*undo).front(), operands[1]);
}

// The words that read a class's matched sum (PartsWords.h), called where no class is being read (outside the when()
// of a construction read at a class: a contributor's mistake), report that mistake and answer as for no match: the
// header is refused by the message, and no reader dereferences the match that is not there.
TEST(AuthorDeclarations, AMatchedSumReadOutsideAClassIsReportedNotRead) {
  const auto refusedByName = [](auto read) {
    Arena arena;
    const DeclarationBuild build(arena);
    read();
    return arena.issue().has_value() &&
           arena.issue()->message.find("Read a matched sum only in the when()") != std::string::npos;
  };
  EXPECT_TRUE(refusedByName([] { EXPECT_TRUE(matched_summands().empty()); }));
  EXPECT_TRUE(refusedByName([] { EXPECT_FALSE(same(Index(1), Index(1))); }));
  EXPECT_TRUE(refusedByName([] { EXPECT_FALSE(is_one(Formula(1))); }));
  EXPECT_TRUE(refusedByName([] { EXPECT_EQ(in_order_of_cost_to_build({}).size(), 0U); }));
  EXPECT_TRUE(refusedByName([] { (void)block_register(); }));
}

} // namespace
} // namespace marble::header_examples
