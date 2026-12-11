// The work of exploring one comprehension whose entry holds k sums that each read one side only, (i + 17)·(i + 18)·…:
// the program's own size is k, so neither a rule that reads the piece nor a question it asks may read it once for each
// factor, nor multiply the sums out. Exploration is measured with every rule, and with diagonal factors and image
// extraction left out, so that a cost of either shows apart: diagonal factors peels the weight one factor at a time
// (k pieces of sizes k, k - 1, …), each of whose questions must cost its piece once; image extraction asks the range
// of the degree-k weight. The whole compilation is measured too, on the diagonal and beside a bracket (k sums reading
// the row alone have a certificate whose own cost is not this test's).

#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/compiler/Compile.h"
#include "marble/compiler/Report.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

namespace marble::saturate {
namespace {

// The rungs: each comprehension holds twice the factors of the one before. The upper half starts at the middle rung.
constexpr std::array<unsigned, 5> kFactors = {4, 8, 16, 32, 64};

// Linear work in the factors, with slack for a factor of the bits of the products' literals; work that reads the
// piece once for each factor grows with exponent 2.
constexpr double kLinearWithSlack = 1.25;

struct Rung {
  unsigned factors = 0;
  std::uint64_t steps = 0;
  std::uint64_t classes = 0;
  std::uint64_t seeding = 0; // the normalization's steps before exploration, shown beside
};

std::string factors(std::string_view side, unsigned count) {
  std::string out;
  for (unsigned m = 0; m < count; ++m) {
    out += std::format("{}({} + {})", m == 0 ? "" : " * ", side, m + 17);
  }
  return out;
}

std::string program(std::string_view entry) {
  constexpr std::string_view type = R"(!marble.matrix<["N"], ["N"]>)";
  return std::format("marble.program \"N >= 1048576\" {{\n  %out = marble.comp \"i\", \"j\" (#marble.scalar<\"{}\">) : "
                     "{}\n  marble.return %out : {}\n}}",
                     entry, type, type);
}

// The two rules measured apart.
const std::set<std::string> kPeelAndImages = {"diagonal factors", "image extraction"};

// Exploration's steps on the program, every rule but `without` at work.
Rung explored(unsigned count, const std::string &source, const std::set<std::string> &without) {
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  EXPECT_TRUE(module) << source;
  Rung rung{.factors = count};
  if (!module) {
    return rung;
  }
  const auto &meter = MarbleDialect::of(&context).math();
  meter.settle_work();
  const auto start = meter.work_spent();
  auto seeded = seed(*module->getOps<ProgramOp>().begin(), {});
  EXPECT_TRUE(mlir::succeeded(seeded)) << source;
  if (mlir::failed(seeded)) {
    return rung;
  }
  Seeded &state = **seeded; // NOLINT(bugprone-unchecked-optional-access): checked just above
  meter.settle_work();
  const auto before = meter.work_spent();
  rung.seeding = before - start;
  compiler::Report report;
  EXPECT_TRUE(mlir::succeeded(explore(state, without, report))) << source;
  EXPECT_FALSE(report.explorationStopped.has_value()) << source;
  // A cut attempt would count less work than the program needs: every attempt finishes.
  EXPECT_TRUE(report.explorationNotFinished.empty()) << source;
  meter.settle_work();
  rung.steps = meter.work_spent() - before;
  rung.classes = state.graph->classes().size();
  return rung;
}

// The whole compilation's steps (seeding, normalization, exploration, selection, certificates), without lowering.
Rung compiled(unsigned count, const std::string &source) {
  mlir::DialectRegistry registry;
  registerMarbleDialect(registry);
  registerCircuitDialect(registry);
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<MarbleDialect, circuit::CircuitDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &context);
  EXPECT_TRUE(module) << source;
  Rung rung{.factors = count};
  if (!module) {
    return rung;
  }
  compile::Request request;
  request.targets.push_back({{"N", "1048576"}});
  request.lower = false;
  auto result = compile::compileCircuits(*module->getOps<ProgramOp>().begin(), request);
  EXPECT_TRUE(mlir::succeeded(result)) << source;
  if (mlir::failed(result)) {
    return rung;
  }
  const compile::Compiled &done = **result; // NOLINT(bugprone-unchecked-optional-access): checked just above
  rung.steps = done.report().work.steps;
  rung.classes = done.report().work.classes;
  return rung;
}

using Measure = std::function<Rung(unsigned, const std::string &)>;

void expectLinear(std::string_view name, const std::function<std::string(unsigned)> &entry, const Measure &measure) {
  std::vector<Rung> ladder;
  std::string table;
  for (const unsigned k : kFactors) {
    ladder.push_back(measure(k, program(entry(k))));
    table += std::format("{} factors: {} steps, {} classes, {} seeding; ", k, ladder.back().steps,
                         ladder.back().classes, ladder.back().seeding);
  }
  ::testing::Test::RecordProperty(std::string(name), table);
  const Rung &middle = ladder[ladder.size() / 2];
  const Rung &top = ladder.back();
  ASSERT_GT(middle.steps, 0U) << table;
  const double exponent = std::log(static_cast<double>(top.steps) / static_cast<double>(middle.steps)) /
                          std::log(static_cast<double>(top.factors) / static_cast<double>(middle.factors));
  EXPECT_LE(exponent, kLinearWithSlack) << name << ": " << table;
}

std::string row(unsigned k) { return factors("$i", k); }
std::string column(unsigned k) { return factors("$j", k); }
std::string diagonal(unsigned k) { return "[$i == $j] * " + factors("$i", k); }
std::string bracket(unsigned k) { return "[$i < $j] * " + factors("$i", k); }
// beside a power of a Value that reads both sides: exponential split splits it and writes the k sums again in a new
// piece, whose readings (which axes it reads, its parts' ranges) must each read them once
std::string valuePower(unsigned k) { return "2.0^($i - $j) * " + factors("$j", k); }

Rung withoutTheTwo(unsigned k, const std::string &source) { return explored(k, source, kPeelAndImages); }
Rung withEveryRule(unsigned k, const std::string &source) { return explored(k, source, {}); }

TEST(OneSidedFactors, SumsReadingTheRowAreExploredInLinearWork) { expectLinear("row", row, withoutTheTwo); }
TEST(OneSidedFactors, SumsReadingTheColumnAreExploredInLinearWork) { expectLinear("column", column, withoutTheTwo); }
TEST(OneSidedFactors, SumsOnTheDiagonalAreExploredInLinearWork) { expectLinear("diagonal", diagonal, withoutTheTwo); }

TEST(OneSidedFactors, SumsReadingTheRowAreExploredByEveryRuleInLinearWork) {
  expectLinear("row, every rule", row, withEveryRule);
}
TEST(OneSidedFactors, SumsReadingTheColumnAreExploredByEveryRuleInLinearWork) {
  expectLinear("column, every rule", column, withEveryRule);
}
TEST(OneSidedFactors, SumsBesideABracketAreExploredByEveryRuleInLinearWork) {
  expectLinear("bracket, every rule", bracket, withEveryRule);
}

TEST(OneSidedFactors, SumsBesideAPowerOfAValueAreExploredByEveryRuleInLinearWork) {
  expectLinear("power of a Value, every rule", valuePower, withEveryRule);
}

TEST(OneSidedFactors, SumsOnTheDiagonalCompileInLinearWork) { expectLinear("diagonal, compiled", diagonal, compiled); }
TEST(OneSidedFactors, SumsBesideABracketCompileInLinearWork) { expectLinear("bracket, compiled", bracket, compiled); }

} // namespace
} // namespace marble::saturate
