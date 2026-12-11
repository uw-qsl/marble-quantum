// What a reduction rule reads of the operands of the term it is tried at: every read goes
// through the framework, which records per application the operands read and those only carried, lets a caller that
// asks for it (Operands::readOnceNormal) take a rule's answer only once every operand it read is normal, and checks
// what the reading relies on: no reduction rule's left side is a sum, and an application made before its operands were
// normal gives the normal form they give normalized first (the both-ways check).

#include "Normalize/Applications.h"
#include "Normalize/Driver.h"
#include "Normalize/ReductionRules.h"
#include "Normalize/RuleAdapter.h"
#include "SumNarrowingOfAWrittenBody.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Formula.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"

#include <gtest/gtest.h>

#include <cassert>
#include <optional>
#include <string>

namespace marble::operand_reads_test {
using namespace marble::declaration;

// A header with a sum of two matrices as its left side, which the check refuses too.
struct SumOfTwoHeader : Rule<"sum of two, a header"> {
  Matched<Matrix> left;
  Matched<Matrix> right;

  [[nodiscard]] Pattern lhs() const { return Matrix(left) + Matrix(right); }
  [[nodiscard]] Matrix rhs() const { return left; }
  [[nodiscard]] Condition when() const { return true; }
};

} // namespace marble::operand_reads_test

namespace marble::normalize {
namespace {

using declaration::Matrix;

// A rule whose left side is a sum: what the unit test and the driver's check refuse in ReductionRules.
struct SumOfTwo : declaration::Rule<"sum of two"> {
  Matrix left;
  Matrix right;

  [[nodiscard]] auto lhs() const { return left + right; }
  [[nodiscard]] auto rhs() const { return left; }
};

// The same, as one case among others.
struct SumAmongCases : declaration::Rule<"sum among cases"> {
  struct OfAProduct : declaration::Case {
    declaration::Each<Matrix> factor;

    [[nodiscard]] auto lhs() const { return product_over(factor, factor); }
    [[nodiscard]] auto rhs() const {
      return product(llvm::SmallVector<declaration::Term>(factor.begin(), factor.end()));
    }
  };
  struct OfASum : declaration::Case {
    declaration::Each<Matrix> summand;

    [[nodiscard]] auto lhs() const { return sum_over(summand, summand); }
    [[nodiscard]] auto rhs() const { return summand.front(); }
  };
  using cases = declaration::Cases<OfAProduct, OfASum>;
};

// What `result` holds; where it holds nothing (the call that made it failed), a test failure and T{}, so that the test
// fails instead of crashing.
template <class T> T valueOrFail(std::optional<T> result) {
  if (!result.has_value()) {
    ADD_FAILURE() << "the call that makes this value failed";
    return T{};
  }
  return *std::move(result);
}

// The terms of these tests: N×N comprehensions of distinct triangles, and what is made of them.
class Terms3 {
public:
  Terms3() {
    context_.getOrLoadDialect<MarbleDialect>();
    module_ = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
      marble.program "N >= 2" {
        %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
        marble.return %0 : !marble.matrix<["N"], ["N"]>
      })mlir",
                                                      &context_);
    program_ = *module_->getOps<ProgramOp>().begin();
    terms_.emplace(program_.getLoc());
    queries_ = Queries::of(program_, *terms_, true);
    if (!queries_.has_value()) {
      ADD_FAILURE() << "the program's queries are not made";
      return;
    }
    build_.emplace(*queries_);
    const std::optional<math::ExprId> n = queries_->answered(math::parse_formula(queries_->formulas(), "N"));
    const std::optional<math::ExprId> three = build_->integer(3);
    if (!n.has_value() || !three.has_value()) {
      ADD_FAILURE() << "N or 3 is not read";
      return;
    }
    square_ = build_->type(build_->shape({*n}), build_->shape({*n}));
    range3_ = build_->shape({*three});
  }

  // Each made by the constructor, which fails the test where it cannot make them.
  [[nodiscard]] Build &build() {
    assert(build_.has_value() && "made by the constructor");
    return *build_;
  }
  [[nodiscard]] Queries &queries() {
    assert(queries_.has_value() && "made by the constructor");
    return *queries_;
  }
  [[nodiscard]] Terms &terms() {
    assert(terms_.has_value() && "made by the constructor");
    return *terms_;
  }
  [[nodiscard]] ShapeType range3() const { return range3_; }

  TermId comp(std::string_view entry) {
    const std::optional<math::ExprId> body = queries().answered(math::parse_formula(queries().formulas(), entry));
    if (!body.has_value()) {
      ADD_FAILURE() << "the entry " << entry << " is not read";
      return TermId{};
    }
    return valueOrFail(build().comp(square_, "row", "column", *body));
  }
  TermId add(llvm::ArrayRef<TermId> summands) { return valueOrFail(build().join(Kind::add, square_, summands)); }
  TermId product(llvm::ArrayRef<TermId> factors) { return valueOrFail(build().joined(Kind::matmul, factors)); }
  TermId kron(llvm::ArrayRef<TermId> factors) { return valueOrFail(build().joined(Kind::kron, factors)); }
  TermId sum(const std::string &index, ShapeType shape, TermId body) {
    return valueOrFail(build().family(Kind::sum, index, shape, body));
  }

  // Every diagnostic emitted while `run` runs, joined.
  template <class Run> std::string diagnostics(Run &&run) {
    std::string out;
    const mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic &diagnostic) {
      out += diagnostic.str() + "\n";
      return mlir::success();
    });
    run();
    return out;
  }

private:
  mlir::MLIRContext context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  ProgramOp program_;
  std::optional<Terms> terms_;
  std::optional<Queries> queries_;
  std::optional<Build> build_;
  MatrixType square_;
  ShapeType range3_;
};

using enum OperandUse;

template <class RuleClass> void expectNoSumLeftSideOf() {
  EXPECT_FALSE(declaration::someLeftSideIsASum<RuleClass>()) << RuleClass::name;
}
template <class... RuleClasses> void expectNoSumLeftSide(RuleList<RuleClasses...>) {
  (expectNoSumLeftSideOf<RuleClasses>(), ...);
}

TEST(OperandReads, NoReductionRuleHasASumAsItsLeftSide) {
  expectNoSumLeftSide(declaration::flattenRuleLists(ReductionRules{}));
  EXPECT_TRUE(declaration::someLeftSideIsASum<SumOfTwo>());
  EXPECT_TRUE(declaration::someLeftSideIsASum<SumAmongCases>());
  EXPECT_TRUE(declaration::someLeftSideIsASum<operand_reads_test::SumOfTwoHeader>());
  EXPECT_FALSE(declaration::someLeftSideIsASum<IdentityRemoval>());
}

TEST(OperandReads, ARuleAtASumIsAnInternalError) {
  Terms3 t;
  const TermId sum = t.add({t.comp("[$row <= $column]"), t.comp("[$row < $column]")});
  const std::optional<Matched> found = ruleFor<SumOfTwo>.match(t.queries(), sum, {}, Operands::readAsTheyStand);
  ASSERT_TRUE(found.has_value());
  ASSERT_FALSE(found->redexes.empty());
  const std::string text =
      t.diagnostics([&] { EXPECT_TRUE(mlir::failed(reportRuleAtASum(t.queries(), ruleFor<SumOfTwo>, sum))); });
  EXPECT_NE(text.find("the rule `sum of two` applied at a sum"), std::string::npos) << text;
  EXPECT_NE(text.find("Take the rule out of ReductionRules"), std::string::npos) << text;
}

TEST(OperandReads, AnApplicationRecordsTheOperandsItReadAndCarried) {
  Terms3 t;
  const TermId a = t.comp("[$row <= $column]");
  const TermId b = t.comp("[$row < $column]");
  const TermId c = t.comp("[$column < $row]");
  const TermId d = t.comp("[$row + $column < N]");

  // Matrix distribution passes over A (First reads it), reads B + C for its summands, and carries D.
  const TermId distributed = t.product({a, t.add({b, c}), d});
  const std::optional<Matched> first =
      ruleFor<MatrixDistribution>.match(t.queries(), distributed, {}, Operands::readAsTheyStand);
  ASSERT_TRUE(first.has_value());
  ASSERT_FALSE(first->redexes.empty());
  EXPECT_TRUE(first->reads.known());
  EXPECT_EQ(first->redexes.front().operandUses(), (OperandUses{read, readForItsSummands, carried}));
  const std::optional<Built> right = ruleFor<MatrixDistribution>.build(t.build(), first->redexes.front(), {});
  ASSERT_TRUE(right.has_value());
  ASSERT_TRUE(right->term.has_value());
  EXPECT_EQ(right->reads.uses, (OperandUses{carried, carried, carried})); // its right side only copies

  // Identity removal's when() stops at the first identity; its right side asks is_identity of every factor.
  const TermId unit = valueOrFail(t.build().identity(t.terms().at(a).type.getRows()));
  const TermId withUnit = t.product({unit, b});
  const std::optional<Matched> removal =
      ruleFor<IdentityRemoval>.match(t.queries(), withUnit, {}, Operands::readAsTheyStand);
  ASSERT_TRUE(removal.has_value());
  ASSERT_EQ(removal->redexes.size(), 1U);
  EXPECT_EQ(removal->redexes.front().operandUses(), (OperandUses{read, carried}));
  const std::optional<Built> kept = ruleFor<IdentityRemoval>.build(t.build(), removal->redexes.front(), {});
  ASSERT_TRUE(kept.has_value());
  EXPECT_EQ(kept->term, std::optional(b));
  EXPECT_EQ(kept->reads.uses, (OperandUses{read, read}));
  EXPECT_EQ(usesOfApplication(removal->redexes.front(), *kept), (OperandUses{read, read}));

  // Sum narrowing reads its body: a condition on the placeholder, and matches in when().
  const std::optional<Matched> narrowed =
      ruleFor<SumNarrowing>.match(t.queries(), t.sum("x", t.range3(), b), {}, Operands::readAsTheyStand);
  ASSERT_TRUE(narrowed.has_value());
  ASSERT_FALSE(narrowed->redexes.empty());
  EXPECT_EQ(narrowed->redexes.front().operandUses(), (OperandUses{read}));

  // A rule whose left side is marked written(...) reads its operand as written.
  const std::optional<Matched> early = ruleFor<declaration::SumNarrowingOfAWrittenBody>.match(
      t.queries(), t.sum("x", t.range3(), t.product({a, t.add({b, c})})), {}, Operands::readAsTheyStand);
  ASSERT_TRUE(early.has_value());
  ASSERT_EQ(early->redexes.size(), 1U);
  EXPECT_EQ(early->redexes.front().operandUses(), (OperandUses{readAsWritten}));
}

TEST(OperandReads, AnOperandNotKnownNormalIsNotReadOnceNormal) {
  Terms3 t;
  const TermId a = t.comp("[$row <= $column]");
  const TermId b = t.comp("[$row < $column]");
  const TermId c = t.comp("[$column < $row]");
  const TermId sum = t.add({b, c});

  // A is normal but not yet known so: First must read it, so the answer waits for it; as they stand, it applies.
  const TermId distributed = t.product({a, sum});
  const std::optional<Matched> waiting =
      ruleFor<MatrixDistribution>.match(t.queries(), distributed, {}, Operands::readOnceNormal);
  ASSERT_TRUE(waiting.has_value());
  EXPECT_FALSE(waiting->reads.known());
  EXPECT_EQ(waiting->reads.notYetNormal, (llvm::SmallVector<std::uint32_t, 2>{0}));
  EXPECT_TRUE(waiting->redexes.empty());
  const std::optional<Matched> asTheyStand =
      ruleFor<MatrixDistribution>.match(t.queries(), distributed, {}, Operands::readAsTheyStand);
  ASSERT_TRUE(asTheyStand.has_value());
  EXPECT_EQ(asTheyStand->redexes.size(), 1U);
  ASSERT_TRUE(irreducible(t.queries(), a, {}).value_or(false));
  const std::optional<Matched> known =
      ruleFor<MatrixDistribution>.match(t.queries(), distributed, {}, Operands::readOnceNormal);
  ASSERT_TRUE(known.has_value());
  EXPECT_TRUE(known->reads.known());
  ASSERT_EQ(known->redexes.size(), 1U);
  EXPECT_EQ(known->redexes.front().operandUses(), (OperandUses{read, readForItsSummands}));

  // X = A @ (B + C) is not normal. Before it, the written sum is read for its summands and X is carried: the rule
  // applies once normal. After it (X @ (B + C)), First must read X first: not known.
  const TermId x = t.product({a, sum});
  ASSERT_FALSE(irreducible(t.queries(), x, {}).value_or(true));
  const std::optional<Matched> carried =
      ruleFor<MatrixDistribution>.match(t.queries(), t.product({sum, x}), {}, Operands::readOnceNormal);
  ASSERT_TRUE(carried.has_value());
  EXPECT_TRUE(carried->reads.known());
  ASSERT_EQ(carried->redexes.size(), 1U);
  EXPECT_EQ(carried->redexes.front().operandUses(), (OperandUses{readForItsSummands, OperandUse::carried}));
  const std::optional<Matched> passedOver =
      ruleFor<MatrixDistribution>.match(t.queries(), t.product({x, sum}), {}, Operands::readOnceNormal);
  ASSERT_TRUE(passedOver.has_value());
  EXPECT_FALSE(passedOver->reads.known());
  EXPECT_EQ(passedOver->reads.notYetNormal, (llvm::SmallVector<std::uint32_t, 2>{0}));
  EXPECT_TRUE(passedOver->redexes.empty());

  // A condition on a placeholder reads its operand: sum narrowing waits for the body X.
  const std::optional<Matched> narrowing =
      ruleFor<SumNarrowing>.match(t.queries(), t.sum("x", t.range3(), x), {}, Operands::readOnceNormal);
  ASSERT_TRUE(narrowing.has_value());
  EXPECT_FALSE(narrowing->reads.known());
  EXPECT_TRUE(narrowing->redexes.empty());

  // A carried operand of a ⊗ must be normal too: the ⊗ is kept flat, so its normal form could split it.
  ASSERT_TRUE(irreducible(t.queries(), sum, {}).value_or(false));
  const std::optional<Matched> flat =
      ruleFor<MatrixDistribution>.match(t.queries(), t.kron({sum, x}), {}, Operands::readOnceNormal);
  ASSERT_TRUE(flat.has_value());
  EXPECT_FALSE(flat->reads.known());
  EXPECT_EQ(flat->reads.notYetNormal, (llvm::SmallVector<std::uint32_t, 2>{1}));

  // So must a carried operand that reads a family's index: its normal form depends on where it stands.
  const Env family{Family{.name = "i", .shape = t.range3()}};
  const TermId readsIndex = t.product({t.comp("[$row <= $column + $i]"), sum});
  const std::optional<Matched> placed =
      ruleFor<MatrixDistribution>.match(t.queries(), t.product({sum, readsIndex}), family, Operands::readOnceNormal);
  ASSERT_TRUE(placed.has_value());
  EXPECT_FALSE(placed->reads.known());
  EXPECT_EQ(placed->reads.notYetNormal, (llvm::SmallVector<std::uint32_t, 2>{1}));
}

TEST(OperandReads, ARightSideThatReadsAnOperandNotYetNormalIsNotKnown) {
  Terms3 t;
  const TermId a = t.comp("[$row <= $column]");
  const TermId b = t.comp("[$row < $column]");
  const TermId unit = valueOrFail(t.build().identity(t.terms().at(a).type.getRows()));
  const TermId x = t.product({a, t.add({b, t.comp("[$column < $row]")})});
  ASSERT_TRUE(irreducible(t.queries(), unit, {}).value_or(false));
  ASSERT_FALSE(irreducible(t.queries(), x, {}).value_or(true));
  // when() stops at the identity, so X is carried; the right side asks is_identity of X, which is not normal yet.
  const std::optional<Matched> found =
      ruleFor<IdentityRemoval>.match(t.queries(), t.product({unit, x}), {}, Operands::readOnceNormal);
  ASSERT_TRUE(found.has_value());
  ASSERT_EQ(found->redexes.size(), 1U);
  EXPECT_EQ(found->redexes.front().operands, Operands::readOnceNormal);
  const std::optional<Built> right = ruleFor<IdentityRemoval>.build(t.build(), found->redexes.front(), {});
  ASSERT_TRUE(right.has_value());
  EXPECT_FALSE(right->term.has_value());
  EXPECT_EQ(right->reads.notYetNormal, (llvm::SmallVector<std::uint32_t, 2>{1}));
}

// An early application of `rule` at `term`: matched as the operands stand, built, and its right side normalized.
std::optional<EarlyApplication> appliedEarly(Terms3 &t, const Rule &rule, TermId term) {
  const std::optional<Matched> found = rule.match(t.queries(), term, {}, Operands::readOnceNormal);
  if (!found || found->redexes.empty()) {
    return std::nullopt;
  }
  const std::optional<Built> right = rule.build(t.build(), found->redexes.front(), {});
  if (!right || !right->term) {
    return std::nullopt;
  }
  Driver driver(t.build(), Options{});
  const std::optional<TermId> normalForm = driver.normal(*right->term, {}, ReductionOf::program);
  if (!normalForm) {
    return std::nullopt;
  }
  EarlyApplication out{.rule = &rule,
                       .term = term,
                       .normalForm = *normalForm,
                       .uses = usesOfApplication(found->redexes.front(), *right)};
  const Term &matched = t.terms().at(term);
  for (std::uint32_t position = 0; position < matched.operands.size(); ++position) {
    if (!irreducible(t.queries(), matched.operands[position], {}).value_or(false)) {
      out.notNormal.push_back(position);
    }
  }
  return out;
}

TEST(OperandReads, TheBothWaysCheckNamesAWrittenOperandThatChangesTheNormalForm) {
  Terms3 t;
  const TermId body =
      t.product({t.comp("[$row <= $column]"), t.add({t.comp("[$row < $column]"), t.comp("[$column < $row]")})});
  const std::optional<EarlyApplication> early =
      appliedEarly(t, ruleFor<declaration::SumNarrowingOfAWrittenBody>, t.sum("x", t.range3(), body));
  ASSERT_TRUE(early.has_value());
  EXPECT_EQ(early->notNormal, (llvm::SmallVector<std::uint32_t, 2>{0}));
  const std::string text =
      t.diagnostics([&] { EXPECT_TRUE(mlir::failed(checkEarlyApplication(t.build(), *early, Options{}))); });
  EXPECT_NE(text.find("the rule `sum narrowing of a written body` was applied to"), std::string::npos) << text;
  EXPECT_NE(text.find("before its operand 0 was in normal form"), std::string::npos) << text;
  EXPECT_NE(text.find("applied first:"), std::string::npos) << text;
  EXPECT_NE(text.find("operand first:"), std::string::npos) << text;
  EXPECT_NE(text.find("Remove written(...)"), std::string::npos) << text;
}

TEST(OperandReads, TheBothWaysCheckPassesAnEarlyApplicationThatChangesNothing) {
  Terms3 t;
  const TermId a = t.comp("[$row <= $column]");
  const TermId sum = t.add({t.comp("[$row < $column]"), t.comp("[$column < $row]")});
  // (B + C) @ X with X = A @ (B + C) not normal: matrix distribution carries X, as it stands.
  const std::optional<EarlyApplication> early =
      appliedEarly(t, ruleFor<MatrixDistribution>, t.product({sum, t.product({a, sum})}));
  ASSERT_TRUE(early.has_value());
  EXPECT_EQ(early->notNormal, (llvm::SmallVector<std::uint32_t, 2>{1}));
  EXPECT_EQ(early->uses, (OperandUses{readForItsSummands, carried}));
  const std::string text =
      t.diagnostics([&] { EXPECT_TRUE(mlir::succeeded(checkEarlyApplication(t.build(), *early, Options{}))); });
  EXPECT_EQ(text, "");
}

} // namespace
} // namespace marble::normalize
