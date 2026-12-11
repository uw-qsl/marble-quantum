// The termination order (Normalize/Order.h) is a development advisory of the program's own reduction.
// Exploration rules add alternatives with their normal forms (Exploration::addNormalized). Those reductions are
// unchecked by the order in every build.
// The alternative here is the body of a known miss (tests/ledger/
// termination_order_misses.tsv: the exponential split of (-1)^(((i·i + i + N) mod 2) + j) does not lower the order),
// added beside a program whose own reduction the order passes. Each test seeds one program of one comprehension
// (well under a second in any build).

#include "CompileFixture.h"
#include "Saturate/Exploration.h"

namespace marble::compile::testing {
namespace {

class TerminationOrderTest : public CompileFixture {};

constexpr std::string_view kKnownMiss = "(-1) ^ ((($i * $i + $i + N) mod 2) + $j)";

TEST_F(TerminationOrderTest, AnAlternativeWhoseReductionTheOrderMissesIsAddedWithItsNormalForm) {
  // 3·I: constant extraction takes the 3 out, which lowers the order
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"3 * [$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                                                        &context_);
  ASSERT_TRUE(module);
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded =
      saturate::seed(*module->getOps<ProgramOp>().begin(), {});
  ASSERT_TRUE(seeded.has_value()) << diagnostics_;
  saturate::Seeded &s = **seeded;
  ASSERT_NE(s.normal, s.written); // the program's own reduction applied a rule
  const std::expected<math::ExprId, math::Error> body = math::parse_formula(s.queries->formulas(), kKnownMiss);
  ASSERT_TRUE(body.has_value());
  const normalize::Term written = s.terms->at(s.written);
  const std::optional<normalize::TermId> built = s.build->comp(written.type, written.row, written.col, *body);
  ASSERT_TRUE(built.has_value());
  const normalize::TermId alternative = *built;
  compiler::Report report;
  saturate::Exploration exploration(s, report);
  ASSERT_TRUE(mlir::succeeded(exploration.attempt("exponential split", [&] {
    return exploration.addNormalized(alternative, {});
  }))) << diagnostics_;
  EXPECT_EQ(diagnostics_, "");
  const std::optional<normalize::TermId> normal =
      s.driver->normal(alternative, {}, normalize::ReductionOf::alternative); // memoized by addNormalized
  ASSERT_TRUE(normal.has_value());
  EXPECT_NE(*normal, alternative); // the exponential split applied
  EXPECT_EQ(s.graph->find(s.graph->add(alternative, {})), s.graph->find(s.graph->add(*normal, {})));
}

// The program's own reduction is where the order is checked; by default a miss there is recorded, not a fault (only
// --marble-normalize's enforce-termination-order makes it one), so the program is seeded with its normal form.
TEST_F(TerminationOrderTest, AProgramWhoseReductionTheOrderMissesIsSeeded) {
  auto module = mlir::parseSourceString<mlir::ModuleOp>(std::string(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb") + std::string(kKnownMiss) +
                                                            R"mb(">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                                                        &context_);
  ASSERT_TRUE(module);
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded =
      saturate::seed(*module->getOps<ProgramOp>().begin(), {});
  ASSERT_TRUE(seeded.has_value()) << diagnostics_;
  EXPECT_EQ(diagnostics_, "");
  EXPECT_NE((*seeded)->normal, (*seeded)->written);
  EXPECT_TRUE((*seeded)->driver->ruleCounts().contains("exponential split"));
}

} // namespace
} // namespace marble::compile::testing
