// The dialect's verifiers on sums nested inside sums: every check a term's verifier and its program's make
// (MarbleVerify.cpp) is work linear in the depth, where a term walking up to its program and through every binder
// around it would be quadratic. The work is what verification counts, the same in every run and on every platform: its
// visits (MarbleDialect::verificationVisits: each operation its walks take up, each formula node it reads) and the
// steps marble_math's meter counts for the sizes it compares. MLIR's own checks around them (a program's isolation from
// above walks up from each operand; the dominance of operands) are left out: they are MLIR's.

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/DeepNesting.h"

namespace marble {
namespace {

// Σ s0. Σ s1. … ⟦i⟧ scaled by @c{$s_k} at each level: `depth` sums each the body of the one around it, each reading
// its own variable and a table.
std::string nestedSums(unsigned depth) {
  std::string out = "!m = !marble.matrix<[\"N\"], [\"N\"]>\nmarble.program \"N >= 2\" {\n"
                    "marble.table @c : scalar [\"2\"] = [\"1\", \"2\"]\n";
  for (unsigned k = 0; k < depth; ++k) {
    out += std::format("%{} = marble.sum \"s{}\" : !marble.shape<[\"2\"]> {{\n", k + 1, k);
  }
  out += std::format("%{} = marble.comp \"i\", \"j\" (#marble.scalar<\"$i\">) : !m\n", depth + 1);
  for (unsigned k = depth; k >= 1; --k) {
    out += std::format("%x{0} = marble.scale (#marble.scalar<\"@c{{$s{1}}}\">) %{2} : !m\n", k, k - 1, k + 1);
    out += std::format("marble.yield %x{} : !m\n}} : !m\n", k);
  }
  return out + "marble.return %1 : !m\n}\n";
}

// Each operation's own checks, as MLIR's verifier calls them on entering it and on leaving it, and the program's own
// on leaving it (its checks of every term against the binders around it, and their names); not MLIR's traits of the
// program (its isolation from above walks up from every operand to the program, quadratic in the nesting; its table
// of symbols) nor the dominance of operands.
mlir::LogicalResult dialectChecks(ProgramOp program) {
  bool fits = true;
  program->walk([&](mlir::Operation *op) {
    if (op == program.getOperation() || !fits) {
      return;
    }
    const std::optional<mlir::RegisteredOperationName> name = op->getRegisteredInfo();
    fits = name.has_value() && mlir::succeeded(name->verifyInvariants(op)) &&
           mlir::succeeded(name->verifyRegionInvariants(op));
  });
  return mlir::success(fits && mlir::succeeded(program.verifyRegions()));
}

// The checks' work: verification's visits, and the steps of marble_math's meter.
struct ChecksWork {
  std::uint64_t visits = 0;
  std::uint64_t steps = 0;
};

ChecksWork workSoFar(MarbleDialect &dialect) {
  dialect.math().settle_work();
  return {.visits = dialect.verificationVisits(), .steps = dialect.math().work_spent()};
}

// 2,000 to 16,000 levels: each doubling within 2.5 times the checks' work over the upper half of the ladder (linear
// work is 2 times; a check walking up through every binder around its term, 4 times). Each level's sum is taken up by
// the program's walk, so the visits are at least the depth.
TEST(NestedVerify, TheDialectsChecksOfNestedSumsAreLinearWork) {
  mlir::DialectRegistry registry;
  registerMarbleDialect(registry);
  constexpr std::array kDepths = {2000U, 4000U, 8000U, 16000U};
  std::vector<ChecksWork> work;
  for (const unsigned depth : kDepths) {
    const std::string text = nestedSums(depth);
    // MLIR's parser calls itself per region: the work runs on a stack sized from the text's nesting
    const std::expected<void, std::string> ran = runOnStackForNesting(text, "<nested sums>", [&] {
      mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
      MarbleDialect &dialect = *context.getOrLoadDialect<MarbleDialect>();
      const mlir::ParserConfig config(&context, /*verifyAfterParse=*/false);
      mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(text, config);
      ASSERT_TRUE(module);
      const ProgramOp program = *module->getOps<ProgramOp>().begin();
      const ChecksWork before = workSoFar(dialect);
      const mlir::LogicalResult checked = dialectChecks(program);
      const ChecksWork after = workSoFar(dialect);
      work.push_back({.visits = after.visits - before.visits, .steps = after.steps - before.steps});
      EXPECT_TRUE(mlir::succeeded(checked)) << depth << " levels";
      eraseNestedOperations(module->getOperation()); // freed innermost first, not by a call per level
    });
    ASSERT_TRUE(ran.has_value()) << ran.error();
  }
  ASSERT_EQ(work.size(), kDepths.size());
  for (std::size_t k = 0; k < kDepths.size(); ++k) {
    EXPECT_GE(work[k].visits, kDepths[k]) << kDepths[k] << " levels";
  }
  for (std::size_t k = kDepths.size() / 2; k < kDepths.size(); ++k) {
    EXPECT_LE(work[k].visits, work[k - 1].visits * 5 / 2) << kDepths[k] << " levels: visits";
    EXPECT_LE(work[k].steps, work[k - 1].steps * 5 / 2) << kDepths[k] << " levels: steps";
  }
}

} // namespace
} // namespace marble
