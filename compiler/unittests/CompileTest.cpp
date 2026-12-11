// The pipeline end to end (Compile.h): each program's circuits simulated against its matrix (CompileFixture.h).

#include <cstdio>
#include <cstdlib>
#include <limits>

#include "Circuit/QasmAngle.h"
#include "Compile/LowerAll.h"
#include "CompileFixture.h"
#include "Construct/Diagonal.h"
#include "Construct/Registers.h"
#include "Entry/Compilation.h"
#include "Lower/Lower.h"
#include "Lower/LowerBlocks.h"
#include "Normalize/Transfer.h"
#include "ReportText.h"
#include "Saturate/Seed.h"
#include "Select/Selection.h"
#include "llvm/Support/Regex.h"

namespace marble::compile::testing {
namespace {

using CompileTest = CompileFixture;
using CompileDeathTest = CompileFixture;

TEST_F(CompileTest, Identity) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {1, 3, 4}, {"N"}, {"N"}, [](const Value &i, const Value &j) { return eq(i == j); });
}

// At N = 8 the identity leaf below writes exactly three qubits and no gates. Exercise the real count
// check with independent, deliberately inconsistent prices, including both directions of an exact mismatch.
constexpr std::string_view kDiagnosticProgram = R"mlir(module {
  marble.program "N >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]> loc("fault.mb":7:5)
    marble.return %id : !marble.matrix<["N"], ["N"]>
  }
})mlir";

TEST_F(CompileDeathTest, ARegisterWidthIsCheckedBeforeNarrowing) {
  EXPECT_EXIT(([&] {
                compiler::detail::Compilation compilation(math::Budget{});
                auto program = compilation.read(kDiagnosticProgram);
                if (!program)
                  std::_Exit(1);
                const auto matrix = mlir::cast<ReturnOp>(program->getBody().front().getTerminator()).getValue();
                program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
                auto insertion = mlir::OpBuilder::atBlockEnd((*program)->getParentOfType<mlir::ModuleOp>().getBody());
                circuit::CircuitBuilder builder(insertion, matrix.getLoc(), "width");
                const unsigned max = std::numeric_limits<unsigned>::max();
                for (const unsigned width : {0U, max - 1, max}) {
                  const auto size = construct::registerWidthIfRepresentable(builder, width);
                  if (mlir::failed(size) || *size != width || builder.failure())
                    std::_Exit(1);
                }
                const auto overflow = construct::registerWidthIfRepresentable(builder, math::Integer(max) + 1);
                if (mlir::succeeded(overflow) || !builder.failure())
                  std::_Exit(1);
                (void)reportInternalError(matrix.getLoc(), "checking a circuit's register width", *builder.failure());
                std::fputs(compilation.collected().c_str(), stderr);
                std::_Exit(0);
              }()),
              ::testing::ExitedWithCode(0), "fault.mb:7:5:.*compiler fault.*The register needs.*qubits.*available");
}

TEST_F(CompileDeathTest, MalformedCachedPricesAreLocatedFaults) {
  for (const std::size_t count : {0U, 1U, 3U}) {
    EXPECT_EXIT(
        ([&] {
          compiler::detail::Compilation compilation(math::Budget{});
          auto program = compilation.read(kDiagnosticProgram);
          if (!program)
            std::_Exit(1);
          const auto seeded = saturate::seed(*program, {});
          if (mlir::failed(seeded))
            std::_Exit(1);
          normalize::Queries &queries = *(*seeded)->queries;
          math::ExactExprs exact(queries.context(), queries.formulas());
          const auto model = select::CostModel::parse("t+r");
          if (!model)
            std::_Exit(1);
          const std::set<std::string, std::less<>> logParams;
          select::Combine combine{.exact = exact, .queries = queries, .logParams = logParams, .model = *model};
          const TargetSet sizes({{.params = {{"N", math::Integer(2)}}}, {.params = {{"N", math::Integer(4)}}}}, {});
          construct::MatchContext match{
              .queries = queries, .build = *(*seeded)->build, .exact = exact, .fixed = sizes.fixedNames()};
          select::Selector selector(**seeded, combine, match, sizes);
          const auto candidate = std::make_shared<select::Realization>(select::ExactCount{});
          candidate->op = select::Op::kron;
          const std::size_t targets = sizes.size();
          candidate->values =
              select::Values{.alpha = std::vector(targets, exact.number(math::Rational(1))),
                             .alphaBounds = std::vector<std::optional<select::Enclosure>>(targets),
                             .t = std::vector(targets, math::Integer(0)),
                             .r = std::vector(targets, math::Integer(0)),
                             .qubits = std::vector(targets, math::Integer(0)),
                             .gates = std::vector(targets, math::Integer(0)),
                             .cliffords = std::vector(targets, math::Integer(0)),
                             .rotationCounts = std::vector(targets, select::Values::RotationCounts::decided),
                             .past = std::vector<std::optional<std::string>>(targets),
                             .alphaOnly = std::vector(targets, false),
                             .openCounts = std::vector<std::optional<select::Values::Counts>>(targets),
                             .countsAreExact = std::vector(targets, true), // the claim priced with the counts
                             .open = std::vector(count, select::Values::Open::none)};
          const bool rejected = mlir::failed(selector.values(candidate));
          candidate->values->open.resize(sizes.size());
          if (!rejected || mlir::failed(selector.values(candidate)))
            std::_Exit(1);
          std::fputs(compilation.collected().c_str(), stderr);
          std::_Exit(0);
        }()),
        ::testing::ExitedWithCode(0), "compiler fault during pricing the candidate.*open entries for 2 target sizes");
  }
}

TEST_F(CompileTest, AContradictedCircuitCountNamesItsTermAndTarget) {
  constexpr std::string_view source =
      R"mlir(// The location of the matrix differs from that of the module and the program.
module {
  marble.program "N >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]> loc("identity.mb":9:5)
    marble.return %id : !marble.matrix<["N"], ["N"]>
  }
})mlir";
  for (const bool exactCount : {true, false}) {
    for (std::int64_t claimed : {2, 3, 4}) {
      SCOPED_TRACE(::testing::Message() << "claimed qubits " << claimed << ", exact " << exactCount);
      compiler::detail::Compilation compilation(math::Budget{.circuit_gates = 4093});
      auto read = compilation.read(source);
      ASSERT_TRUE(read.has_value()) << read.error();
      ProgramOp program = *read;
      const mlir::Value matrix = mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue();
      normalize::Terms terms(program.getLoc());
      const std::optional<normalize::TermId> piece = normalize::importTerm(terms, matrix);
      ASSERT_TRUE(piece.has_value());
      std::optional<normalize::Queries> queries = normalize::Queries::of(program, terms, true);
      ASSERT_TRUE(queries.has_value());
      math::ExactExprs x(queries->context(), queries->formulas());
      normalize::Build build(*queries);
      const math::Names fixed;
      construct::MatchContext match{.queries = *queries, .build = build, .exact = x, .fixed = fixed};
      const std::optional<std::vector<construct::Leaf>> matched =
          construct::catalogue().front()->match(match, terms.at(*piece), {});
      ASSERT_TRUE(matched.has_value());
      ASSERT_EQ(matched->size(), 1U);
      select::Realization identity(exactCount ? select::CountClaim(select::ExactCount{}) : select::CountBound{});
      identity.type = terms.at(*piece).type;
      identity.leaf = std::make_unique<const construct::Leaf>(matched->front());
      identity.piece = *piece;
      const select::Values price{.alpha = {x.number(math::Rational(1))},
                                 .alphaBounds = {std::nullopt},
                                 .t = {0},
                                 .r = {0},
                                 .qubits = {claimed},
                                 .gates = {0},
                                 .cliffords = {0},
                                 .rotationCounts = {select::Values::RotationCounts::decided},
                                 .past = {std::nullopt},
                                 .alphaOnly = {false},
                                 .openCounts = {std::nullopt},
                                 .countsAreExact = {exactCount}, // the claim priced with the counts, as Pricing.cpp
                                 .open = {select::Values::Open::none}};
      const std::array headlines{Lowering{.headline = &identity, .values = &price, .mark = "both"}};
      const std::vector<math::Names> sizes{{.params = {{"N", math::Integer(8)}}}};
      compiler::Report report{.targets = {{{"N", "8"}}}};
      const auto model = select::CostModel::parse("t@1e-5");
      ASSERT_TRUE(model.has_value());
      std::vector<circuit::CircuitOp> circuits;
      std::vector<math::XId> alphas;
      std::vector<math::WorkSite> circuitSites;
      std::vector<circuit::PreparedAngles> angles;
      std::vector<const select::Realization *> writtenResults;
      bool failed = false;
      MarbleDialect &dialect = MarbleDialect::of(program->getContext());
      program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
      dialect.setExact(&x);
      const auto noLadder = [](llvm::ArrayRef<const select::Realization *>, bool) {
        return mlir::FailureOr<std::optional<OnLadder>>(std::nullopt);
      };
      const mlir::LogicalResult result =
          lowerAll(program->getParentOfType<mlir::ModuleOp>(), *queries, x, sizes, headlines, noLadder, *model, false,
                   report, circuits, alphas, circuitSites, angles, writtenResults, failed);
      if (claimed == 3 || (!exactCount && claimed > 3)) {
        ASSERT_TRUE(mlir::succeeded(result)) << compilation.collected();
        ASSERT_EQ(circuits.size(), 1U);
        const auto block = circuit::simulate(circuits.front());
        ASSERT_TRUE(block.has_value()) << block.error();
        ASSERT_EQ(block->rows, 8U);
        ASSERT_EQ(block->cols, 8U);
        for (std::uint64_t col = 0; col < 8; ++col) {
          for (std::uint64_t row = 0; row < 8; ++row) {
            EXPECT_EQ(block->at(row, col), std::complex<double>(row == col ? 1 : 0));
          }
        }
      } else {
        ASSERT_TRUE(mlir::failed(result));
        EXPECT_TRUE(circuits.empty());
        EXPECT_TRUE(report.circuits.empty());
        const std::string message = compilation.failure();
        SCOPED_TRACE(message);
        for (const std::string_view fact : {"identity.mb:9:5", "error.internal", "compiler fault", "count",
                                            "smallest program", "imports", "diagnostic", "t@1e-5", "4093", "MLIR"}) {
          EXPECT_NE(message.find(fact), std::string::npos) << fact;
        }
        EXPECT_TRUE(llvm::Regex("program is not at fault|fault (is|lies) in (MARBLE|the compiler)").match(message));
        EXPECT_TRUE(llvm::Regex("[0-9]+[.][0-9]+[.][0-9]+ [(]MLIR ").match(message));
        EXPECT_TRUE(llvm::Regex("N ?= ?8").match(message));
        EXPECT_TRUE(llvm::Regex("(qubits[ =:]+3|3 qubits)").match(message));
        EXPECT_TRUE(llvm::Regex(std::format("(qubits[ =:]+{0}|{0} qubits)", claimed)).match(message));
        const std::size_t advice = message.find("smallest program");
        EXPECT_EQ(advice, message.rfind("smallest program"));
      }
      if (claimed == 3 && exactCount) {
        // The finish callback can discover a contradiction after the size's own allowance ran out.
        auto builder = mlir::OpBuilder::atBlockEnd(program->getParentOfType<mlir::ModuleOp>().getBody());
        std::optional<std::string> declined;
        constexpr std::uint64_t steps = 1000;
        const auto finish = [&](circuit::CircuitBuilder &) {
          EXPECT_FALSE(queries->context()
                           .spend_ops(math::SaturatingCount::pastAnyBudget(), "finishing the circuit")
                           .has_value());
          return reportInternalError(matrix.getLoc(), "checking the finished circuit",
                                     math::internal_error("Expected 1 output, found 2").error());
        };
        math::MeterAllowance allowance(math::ScopeKind::circuit, steps);
        const auto invalidCircuit = lower::lower(builder, matrix.getLoc(), "invalid", x, *queries, sizes.front(),
                                                 identity, allowance, finish, declined);
        EXPECT_TRUE(mlir::failed(invalidCircuit));
        EXPECT_FALSE(declined.has_value());
        EXPECT_NE(compilation.collected().find("Expected 1 output, found 2"), std::string::npos);
        select::Values missing = price;
        missing.open.clear();
        const std::array incomplete{Lowering{.headline = &identity, .values = &missing, .mark = "both"}};
        const auto invalid =
            lowerAll(program->getParentOfType<mlir::ModuleOp>(), *queries, x, sizes, incomplete, noLadder, *model,
                     false, report, circuits, alphas, circuitSites, angles, writtenResults, failed);
        EXPECT_TRUE(mlir::failed(invalid));
        const std::string diagnostic = compilation.collected();
        EXPECT_NE(diagnostic.find("0 open entries for 1 target"), std::string::npos);
        EXPECT_TRUE(llvm::Regex("Target sizes: N ?= ?8").match(diagnostic)) << diagnostic;
      }
      dialect.setExact(nullptr);
    }
  }
}

// Both block forms select under a real control. An empty register or a code beyond it must
// fail before the action, and a preparation cannot address levels beyond the register.
TEST_F(CompileTest, BlockControlChecksItsRegisterBeforeWriting) {
  const auto loc = mlir::UnknownLoc::get(&context_);
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(module->getBody());
  for (const unsigned width : {0U, 1U, 2U}) {
    for (const std::size_t code : {0U, 1U, 2U, 3U, 4U}) {
      circuit::CircuitBuilder b(builder, loc, "test");
      const auto reg = circuit::CircuitBuilder::qubits(b.input(width));
      bool invoked = false;
      const auto done = lower::whenTermSelected(b, reg, code, [&](circuit::Control) {
        invoked = true;
        return mlir::success();
      });
      const bool fits = width != 0 && code < (1U << width);
      EXPECT_EQ(mlir::succeeded(done), fits);
      EXPECT_EQ(invoked, fits);
      EXPECT_EQ(b.failure().has_value(), !fits);
    }
  }
  circuit::CircuitBuilder b(builder, loc, "preparation");
  const auto reg = circuit::CircuitBuilder::qubits(b.input(1));
  const auto pi = b.exact().pi();
  EXPECT_TRUE(mlir::failed(lower::prepareTerms(b, {}, reg, {{pi}, {pi, pi}}, false)));
  ASSERT_TRUE(b.failure().has_value());
  EXPECT_TRUE(llvm::hasSingleElement(b.circuit().getBody().front()));
}

// A warning and an error have separate meanings, even when they come from the same pass.
TEST_F(CompileTest, APassFailureAfterAWarningGetsOneLocatedError) {
  class WarnThenFail final : public mlir::PassWrapper<WarnThenFail, mlir::OperationPass<ProgramOp>> {
  public:
    [[nodiscard]] llvm::StringRef getArgument() const final { return "test-warning-before-failure"; }
    void runOnOperation() final {
      getOperation().emitWarning("earlier warning");
      signalPassFailure();
    }
  };
  compiler::detail::Compilation compilation({});
  const auto program = compilation.read(R"mlir(module {
  marble.program "" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
    marble.return %id : !marble.matrix<["2"], ["2"]>
  }
})mlir");
  ASSERT_TRUE(program.has_value()) << program.error();
  const auto result = compilation.run(
      [](mlir::PassManager &passes) { passes.addNestedPass<ProgramOp>(std::make_unique<WarnThenFail>()); });
  ASSERT_FALSE(result.has_value());
  const std::string &message = result.error();
  SCOPED_TRACE(message);
  EXPECT_NE(message.find("warning: earlier warning"), std::string::npos);
  EXPECT_NE(message.find("<marble>:2:3: error:"), std::string::npos);
  EXPECT_NE(message.find("error.internal"), std::string::npos);
  EXPECT_NE(message.find("test-warning-before-failure"), std::string::npos);
  EXPECT_EQ(message.find("error:"), message.rfind("error:"));
}

TEST_F(CompileTest, WeightedDiagonal) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"($i + 1) * [$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 3, 5}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return static_cast<double>(i[0] + 1) * eq(i == j); });
}

TEST_F(CompileTest, Entries) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + 2 * $j + 1">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 3}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return static_cast<double>(i[0] + 2 * j[0] + 1); });
}

TEST_F(CompileTest, Rectangular) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i - $j">) : !marble.matrix<["N"], ["3"]>
    marble.return %0 : !marble.matrix<["N"], ["3"]>
  })mb",
                {2, 5}, {"N"}, {"3"}, [](const Value &i, const Value &j) { return static_cast<double>(i[0] - j[0]); });
}

TEST_F(CompileTest, NegativeDiagonal) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (1 - $i)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {3, 4}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return eq(i == j) * static_cast<double>(1 - i[0]); });
}

TEST_F(CompileTest, ComplexDiagonal) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * phase($i, 3) * ($i + 1)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {3, 4}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
                  return eq(i == j) * (static_cast<double>(i[0]) + 1.0) *
                         std::polar(1.0, 2 * M_PI * static_cast<double>(i[0]) / 3);
                });
}

TEST_F(CompileTest, ComplexEntries) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i - im * $j">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 3}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
                  return std::complex<double>(static_cast<double>(i[0]), -static_cast<double>(j[0]));
                });
}

// A const's value in the matrix: exp(c) on the diagonal, as one piece's weight or as a scale (NF), α equal.
TEST_F(CompileTest, ConstWeight) {
  const std::string text = R"mb(marble.program "N >= 1" {
    marble.const @c
    %0 = marble.comp "i", "j" (#marble.scalar<"exp(@c) * [$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  Request request = at({2, 3});
  request.consts = {{"c", "0.3"}};
  std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  ASSERT_EQ((*c)->circuits().size(), 2U);
  for (std::size_t k = 0; k < 2; ++k) {
    const double alpha = reportDecimal((*c)->report().frontier[0].alpha.decimal[k]);
    std::expected<circuit::Block, std::string> block = circuit::simulate((*c)->circuits()[k]);
    ASSERT_TRUE(block.has_value()) << block.error();
    for (std::uint64_t i = 0; i < block->rows; ++i) {
      for (std::uint64_t j = 0; j < block->cols; ++j) {
        const double want = i == j && i < k + 2 ? std::exp(0.3) : 0.0;
        EXPECT_LT(std::abs(alpha * block->at(i, j) - want), kTolerance * alpha) << i << ", " << j;
      }
    }
  }
}

TEST_F(CompileTest, Sum) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j] * ($j + 1)">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %2 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 3}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
                  return eq(i == j) + eq(i[0] <= j[0]) * static_cast<double>(j[0] + 1);
                });
}

TEST_F(CompileTest, Scale) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i + 1 == $j]">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.scale (#marble.scalar<"-2 * im">) %0 : !marble.matrix<["N"], ["N"]>
    marble.return %1 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 3}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return std::complex<double>(0, -2) * eq(i[0] + 1 == j[0]); });
}

TEST_F(CompileTest, Product) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1)">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.matmul %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %2 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 3}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return static_cast<double>((i[0] + j[0]) * (j[0] + 1)); });
}

TEST_F(CompileTest, Kronecker) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + 2 * $j + 1">) : !marble.matrix<["2"], ["2"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.kron %0, %1 : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["2", "N"], ["2", "N"]>
    marble.return %2 : !marble.matrix<["2", "N"], ["2", "N"]>
  })mb",
                {2, 3}, {"2", "N"}, {"2", "N"}, [](const Value &i, const Value &j) {
                  return static_cast<double>(i[0] + 2 * j[0] + 1) * eq(i[1] <= j[1]);
                });
}

TEST_F(CompileTest, Select) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["2"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"($a + 1) * [$i <= $j]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %1 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["2", "N"], ["2", "N"]>
    marble.return %0 : !marble.matrix<["2", "N"], ["2", "N"]>
  })mb",
                {2, 3}, {"2", "N"}, {"2", "N"}, [](const Value &i, const Value &j) {
                  return eq(i[0] == j[0]) * static_cast<double>(i[0] + 1) * eq(i[1] <= j[1]);
                });
}

TEST_F(CompileTest, Family) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + $a]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %1 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 4}, {"N"}, {"N"},
                [](const Value &i, const Value &j) { return eq(i[0] >= j[0] && i[0] <= j[0] + 2); });
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// One body summed over a : Range 3 and over a : Range 2: two pieces, each with its own family's register:
// one class, priced and built under Range 3 twice.
TEST_F(CompileTest, OneBodyUnderTwoShapes) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + $a]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %1 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %2 = marble.sum "a" : !marble.shape<["2"]> {
      %3 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + $a]">) : !marble.matrix<["N"], ["N"]>
      marble.yield %3 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    %4 = marble.add %0, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %4 : !marble.matrix<["N"], ["N"]>
  })mb",
                {2, 4}, {"N"}, {"N"}, [](const Value &i, const Value &j) {
                  const std::int64_t d = i[0] - j[0];
                  return eq(d >= 0 && d <= 2) + eq(d >= 0 && d <= 1);
                });
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// The constant diagonal: a phase and the flags of each padded component (Range 3 × Range 5, and N), on Range 1 (no
// qubit), and a complex constant reading a parameter.
TEST_F(CompileTest, ConstantDiagonals) {
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"-3 * [$i.1 == $j.1] * [$i.2 == $j.2] * [$i.3 == $j.3]">) : !marble.matrix<["3", "5", "N"], ["3", "5", "N"]>
    marble.return %0 : !marble.matrix<["3", "5", "N"], ["3", "5", "N"]>
  })mb",
                {1, 2}, {"3", "5", "N"}, {"3", "5", "N"},
                [](const Value &i, const Value &j) { return -3.0 * eq(i == j); });
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * im * N">) : !marble.matrix<["1"], ["1"]>
    marble.return %0 : !marble.matrix<["1"], ["1"]>
  })mb",
                {1}, {"1"}, {"1"}, [](const Value &, const Value &) { return std::complex<double>(0, 1); });
  expectEncodes(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * im * N">) : !marble.matrix<["1"], ["1"]>
    marble.return %0 : !marble.matrix<["1"], ["1"]>
  })mb",
                {4}, {"1"}, {"1"}, [](const Value &, const Value &) { return std::complex<double>(0, 4); });
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// The interval class: bounds from either side and every comparison, in the parameters, outside [0, m], empty, an
// equality, with a constant's phase; on padded and unpadded sizes.
TEST_F(CompileTest, Intervals) {
  const auto program = [](const std::string &weight) {
    return R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  };
  const auto diagonalOf = [](const std::function<std::complex<double>(std::int64_t)> &u) {
    return [u](const Value &i, const Value &j) { return i == j ? u(i[0]) : 0.0; };
  };
  const std::vector<std::int64_t> sizes{1, 2, 3, 4, 5, 7, 8};
  for (const char *weight : {"[$i == $j] * [$i < N - 1] * [2 <= $i] * -2", "[$i == $j] * [$j > 1] * [6 >= $j] * im",
                             "[$i == $j] * [$i == N - 2]"}) { // [i >= N] is normalized to ⟦0⟧, no diagonal
    Request request = at({5});
    request.lower = false;
    std::optional<std::unique_ptr<Compiled>> c = compile(program(weight), request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    EXPECT_EQ((*c)->report().frontier[0].realization, "diagonal⟨interval⟩") << weight;
  }
  for (const std::int64_t n : sizes) { // one size at a time: the expected matrix reads N
    // [2 <= i < N - 1]: lo 2, hi N − 1, empty below N = 4
    expectEncodes(program("[$i == $j] * [$i < N - 1] * [2 <= $i] * -2"), {n}, {"N"}, {"N"},
                  diagonalOf([n](std::int64_t i) -> std::complex<double> { return i >= 2 && i < n - 1 ? -2.0 : 0.0; }));
    expectEncodes(program("[$i == $j] * [$j > 1] * [6 >= $j] * im"), {n}, {"N"}, {"N"},
                  diagonalOf([](std::int64_t i) { return i > 1 && i <= 6 ? std::complex<double>(0, 1) : 0.0; }));
    expectEncodes(program("[$i == $j] * [$i == N - 2]"), {n}, {"N"}, {"N"},
                  diagonalOf([n](std::int64_t i) -> std::complex<double> { return i == n - 2 ? 1.0 : 0.0; }));
    expectEncodes(program("[$i == $j] * [$i < 100] * [$i >= -3]"), {n}, {"N"}, {"N"},
                  diagonalOf([](std::int64_t) -> std::complex<double> { return 1.0; }));
    expectEncodes(program("[$i == $j] * [$i >= N]"), {n}, {"N"}, {"N"},
                  diagonalOf([](std::int64_t) -> std::complex<double> { return 0.0; }));
    expectEncodes(program("[$i == $j] * [$i < 1]"), {n}, {"N"}, {"N"},
                  diagonalOf([](std::int64_t i) -> std::complex<double> { return i < 1 ? 1.0 : 0.0; }));
  }
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// The phase class: phase(a·x + b, 2^k) with a odd, even and negative, b ≠ 0, k a literal past the register (R bits)
// and k = n on Range 2^n, a constant's phase; padded sizes and not.
TEST_F(CompileTest, Phases) {
  const auto program = [](const std::string &weight, const std::string &shape) {
    return R"mb(marble.program "n >= 1, N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<[")mb" + shape + R"mb("], [")mb" + shape + R"mb("]>
    marble.return %0 : !marble.matrix<[")mb" +
           shape + R"mb("], [")mb" + shape + R"mb("]>
  })mb";
  };
  const auto wave = [](std::int64_t a, std::int64_t b, double modulus, std::complex<double> c) {
    return [=](const Value &i, const Value &j) -> std::complex<double> {
      return i == j ? c * std::polar(1.0, 2 * M_PI * static_cast<double>(a * i[0] + b) / modulus) : 0.0;
    };
  };
  for (const std::int64_t n : {1, 3, 5, 6, 8}) {
    const std::map<std::string, std::int64_t> at{{"n", 1}, {"N", n}};
    expectEncodesAt(program("[$i == $j] * phase(3 * $i, 8)", "N"), at, {n}, {n}, wave(3, 0, 8, 1.0));
    expectEncodesAt(program("[$i == $j] * phase(-6 * $i + 5, 16) * -2", "N"), at, {n}, {n}, wave(-6, 5, 16, -2.0));
    expectEncodesAt(program("[$i == $j] * phase($i, 64) * im", "N"), at, {n}, {n},
                    wave(1, 0, 64, std::complex<double>(0, 1)));
    expectEncodesAt(program("[$i == $j] * phase(4 * $i + 1, 4)", "N"), at, {n}, {n}, wave(4, 1, 4, 1.0));
  }
  EXPECT_EQ(headline(program("[$i == $j] * phase(-6 * $i + 5, 16) * -2", "N"), {{"n", 1}, {"N", 5}}),
            "diagonal⟨phase⟩");
  EXPECT_EQ(headline(program("[$i == $j] * phase($j, 2^n)", "2^n"), {{"n", 40}, {"N", 1}}), "diagonal⟨phase⟩");
  for (const std::int64_t n : {1, 2, 3, 5}) { // phase(j, 2^n) on Range 2^n: the column's variable
    const auto side = static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(n));
    expectEncodesAt(program("[$i == $j] * phase($j, 2^n)", "2^n"), {{"n", n}, {"N", 1}}, {side}, {side},
                    wave(1, 0, static_cast<double>(side), 1.0));
  }
  // a coefficient past the bits budget, 2^n and 3^n·2^n: its trailing zeros and its odd part mod 2^(e + 1) read by
  // its 2-adic form, so that the circuit is written at n = 2^25, 2^40 and 2^100 with its lemma's counts; "no values"
  // or a lowering refusal there, linear work in n below
  for (const std::int64_t n : {1, 2, 3}) {
    const auto coefficient = static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(n));
    expectEncodesAt(program("[$i == $j] * phase(2^n * $i + 1, 2^(n + 3))", "8"), {{"n", n}, {"N", 1}}, {8}, {8},
                    wave(coefficient, 1, 8.0 * static_cast<double>(coefficient), 1.0));
  }
  for (const std::string weight :
       {"[$i == $j] * phase(2^n * $i + 1, 2^(n + 3))", "[$i == $j] * phase(3^n * 2^n * $i, 2^(n + 5))"}) {
    for (const std::string n : {"33554432", "1099511627776", "1267650600228229401496703205376"}) {
      Request request;
      request.targets.push_back({{"n", n}, {"N", "1"}});
      std::optional<std::unique_ptr<Compiled>> compiled = compile(program(weight, "8"), request);
      ASSERT_TRUE(compiled.has_value()) << diagnostics_;
      ASSERT_FALSE((*compiled)->failed()) << weight << " at n = " << n << ": " << diagnostics_;
      const compiler::Report &report = (*compiled)->report();
      ASSERT_EQ(report.circuits.size(), 1U) << weight << " at n = " << n;
      EXPECT_FALSE(report.circuits.front().refusal.has_value())
          << weight << " at n = " << n << ": " << report.circuits.front().refusal.value_or("");
      expectCounted(report);
    }
  }
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// The table class: F1's d, e and v on Range 3 (scalar and index tables), a formula on a fixed Range 1, 2, 5 and 6, the
// product W(a) on (Range 3)³ as one table, complex values (Rz beside Ry), and a constant's phase.
TEST_F(CompileTest, Tables) {
  const auto program = [](const std::string &weight, const std::string &shape) {
    return R"mb(marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<[)mb" + shape + R"mb(], [)mb" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
           shape + R"mb(], [)mb" + shape + R"mb(]>
  })mb";
  };
  const std::vector<double> w{0.25, 0.25, 1};
  const std::vector<double> vel{1, -1, 0};
  const auto diagonal = [](const std::function<std::complex<double>(const Value &)> &u) {
    return [u](const Value &a, const Value &b) { return a == b ? u(a) : 0.0; };
  };
  struct Case {
    std::string weight;
    std::string shape;
    std::vector<std::int64_t> extents;
    std::function<std::complex<double>(const Value &)> u;
  };
  const std::vector<Case> cases = {
      {.weight = "[$a == $b] * @w{$a}",
       .shape = R"("3")",
       .extents = {3},
       .u = [&](const Value &a) -> std::complex<double> { return w[a[0]]; }},
      {.weight = "[$a == $b] * @w{$a} * @vel[$a]",
       .shape = R"("3")",
       .extents = {3},
       .u = [&](const Value &a) -> std::complex<double> { return w[a[0]] * vel[a[0]]; }},
      {.weight = "[$a == $b] * @vel[$b] * -3",
       .shape = R"("3")",
       .extents = {3},
       .u = [&](const Value &a) -> std::complex<double> { return -3 * vel[a[0]]; }},
      {.weight = "[$a == $b] * ($a + 1)",
       .shape = R"("1")",
       .extents = {1},
       .u = [](const Value &a) -> std::complex<double> { return static_cast<double>(a[0]) + 1.0; }},
      {.weight = "[$a == $b] * ($a - 1)",
       .shape = R"("2")",
       .extents = {2},
       .u = [](const Value &a) -> std::complex<double> { return static_cast<double>(a[0]) - 1.0; }},
      {.weight = "[$a == $b] * ($a * $a - 3)",
       .shape = R"("5")",
       .extents = {5},
       .u = [](const Value &a) -> std::complex<double> { return static_cast<double>(a[0] * a[0]) - 3.0; }},
      {.weight = "[$a == $b] * phase(@vel[$a], 3) * ($a + 1)",
       .shape = R"("6")",
       .extents = {6},
       .u =
           [](const Value &a) {
             const double v = a[0] < 3 ? std::vector<double>{1, -1, 0}[a[0]] : 0.0; // a lookup outside is 0
             return (static_cast<double>(a[0]) + 1.0) * std::polar(1.0, 2 * M_PI * v / 3);
           }},
      {.weight = "[($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)] * @w{$a.1} * @w{$a.2} * @w{$a.3}",
       .shape = R"("3", "3", "3")",
       .extents = {3, 3, 3},
       .u = [&](const Value &a) -> std::complex<double> { return w[a[0]] * w[a[1]] * w[a[2]]; }},
  };
  for (const auto &c : cases) {
    expectEncodesAt(program(c.weight, c.shape), {}, c.extents, c.extents, diagonal(c.u));
    // W(a) on (Range 3)³: three tables (T6 R6, 9 qubits) beat one (64 R, 7 qubits) at equal α
    // a weight on Range 1 is one value: a + 1 is split by the scale split into a (0 at the one value) and 1, and the
    // identity diagonal beats the table
    EXPECT_EQ(headline(program(c.weight, c.shape), {}),
              c.extents.size() == 1 ? (c.extents[0] == 1 ? "diagonal⟨identity⟩" : "diagonal⟨table⟩")
                                    : "((diagonal⟨table⟩ ⊗ diagonal⟨table⟩) ⊗ diagonal⟨table⟩)")
        << c.weight;
  }
}

// F1's baseline realization, each NF piece its own leaf, at α = 355/4, among the
// results: the fused sum (1 + 81√6/32, 72 T + 16 R) and the compression (σ₁,
// 328 T + 105 R; per-sector frames) each cost less in every measure, so no member of the
// frontier has
// α = 355/4, and the headline is the compression.
TEST_F(CompileTest, F1Baseline) {
  const std::string f1 = R"mb(marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<"@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + 3 * (@vel[$a.1] * @vel[$b.1] + @vel[$a.2] * @vel[$b.2] + @vel[$a.3] * @vel[$b.3])) - [($a.1, $a.2, $a.3) == ($b.1, $b.2, $b.3)]">) : !marble.matrix<["3", "3", "3"], ["3", "3", "3"]>
    marble.return %0 : !marble.matrix<["3", "3", "3"], ["3", "3", "3"]>
  })mb";
  {
    Request request;
    request.lower = false;
    std::optional<std::unique_ptr<Compiled>> c = compile(f1, request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const compiler::Report &report = (*c)->report();
    ASSERT_FALSE(report.frontier.empty());
    EXPECT_FALSE(std::ranges::any_of(report.frontier, [](const compiler::ResultReport &r) {
      return r.alpha.at == std::vector<std::string>{"355/4"};
    }));
    EXPECT_TRUE(std::ranges::any_of(report.frontier, [](const compiler::ResultReport &r) {
      return r.alpha.decimal.front() == "7.200270911" && r.efficient;
    }));
    EXPECT_EQ(report.frontier.front().realization, "compression⟨split 2+2+2+2, c = -1, σ₁⟩");
  } // one compilation at a time in a context
  // and the headline's circuit simulates to F1, 0 on padding: on two columns, (0, 0, 0) and (2, 1, 0)
  const std::vector<double> w{0.25, 0.25, 1};
  const std::vector<double> vel{1, -1, 0};
  expectEncodesAt(f1, {}, {3, 3, 3}, {3, 3, 3},
                  [&](const Value &a, const Value &b) -> std::complex<double> {
                    double dot = 0;
                    for (std::size_t k = 0; k < 3; ++k) {
                      dot += vel[a[k]] * vel[b[k]];
                    }
                    return w[a[0]] * w[a[1]] * w[a[2]] * (1 + 3 * dot) - (a == b ? 1.0 : 0.0);
                  },
                  {0, (2U << 4U) | (1U << 2U)});
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// Rank one: J on fixed and parametric (padded) shapes and on (Range 3)³ (α 27), F1's momentum digit (w∘vel)(x)·vel(y)
// at α 1/2, a table against a uniform side on a rectangle, signed values, a constant's phase.
TEST_F(CompileTest, RankOne) {
  const auto program = [](const std::string &weight, const std::string &rows, const std::string &cols) {
    return R"mb(marble.program "N >= 1" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<")mb" +
           weight + R"mb(">) : !marble.matrix<[)mb" + rows + R"mb(], [)mb" + cols + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
           rows + R"mb(], [)mb" + cols + R"mb(]>
  })mb";
  };
  const std::vector<double> w{0.25, 0.25, 1};
  const std::vector<double> vel{1, -1, 0};
  for (const std::int64_t m : {1, 3, 5, 6, 7}) {
    const std::string shape = "\"" + std::to_string(m) + "\"";
    expectEncodesAt(program("1", shape, shape), {{"N", 1}}, {m}, {m},
                    [](const Value &, const Value &) -> std::complex<double> { return 1.0; });
    EXPECT_EQ(headline(program("1", shape, shape), {{"N", 1}}), "rank one⟨uniform ⊗ uniform⟩") << m;
  }
  for (const std::int64_t n : {1, 2, 3, 5}) {
    expectEncodesAt(program("-2 * im", R"("N")", R"("3")"), {{"N", n}}, {n}, {3},
                    [](const Value &, const Value &) { return std::complex<double>(0, -2); });
  }
  expectEncodesAt(program("1", R"("3", "3", "3")", R"("3", "3", "3")"), {{"N", 1}}, {3, 3, 3}, {3, 3, 3},
                  [](const Value &, const Value &) -> std::complex<double> { return 1.0; });
  expectEncodesAt(
      program("@w{$a} * @vel[$a] * @vel[$b]", R"("3")", R"("3")"), {{"N", 1}}, {3}, {3},
      [&](const Value &a, const Value &b) -> std::complex<double> { return w[a[0]] * vel[a[0]] * vel[b[0]]; });
  expectEncodesAt(program("@vel[$a] * 3", R"("3")", R"("N")"), {{"N", 3}}, {3}, {3},
                  [&](const Value &a, const Value &) -> std::complex<double> { return 3 * vel[a[0]]; });
  expectEncodesAt(program("(1 - 2 * $b) * ($a + 1)", R"("2")", R"("5")"), {{"N", 1}}, {2}, {5},
                  [](const Value &a, const Value &b) -> std::complex<double> {
                    return (1.0 - 2.0 * static_cast<double>(b[0])) * (static_cast<double>(a[0]) + 1.0);
                  });
  // the expected numbers: J on (Range 3)³ at α 27; the momentum digit at α 1/2
  Request request;
  request.lower = false;
  request.targets = {{{"N", "1"}}};
  for (const auto &[weight, shape, alpha] :
       {std::tuple{"1", R"("3", "3", "3")", "27"}, std::tuple{"@w{$a} * @vel[$a] * @vel[$b]", R"("3")", "1/2"}}) {
    std::optional<std::unique_ptr<Compiled>> c = compile(program(weight, shape, shape), request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    EXPECT_EQ((*c)->report().frontier[0].alpha.at, std::vector<std::string>{alpha}) << weight;
  }
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// ⊕ over a family whose size is no power of 2: the index's padding codes are zero, whether the body reads the index or
// not (a body that does not read it acted on them), over Range 3, Range N and Range 3 × Range N.
TEST_F(CompileTest, SelectPadding) {
  const auto body = [](const std::string &weight) {
    return R"mb(%1 = marble.comp "i", "j" (#marble.scalar<")mb" + weight + R"mb(">) : !marble.matrix<["2"], ["2"]>
      marble.yield %1 : !marble.matrix<["2"], ["2"]>)mb";
  };
  const auto program = [&](const std::string &index, const std::string &weight, const std::string &shape) {
    return R"mb(marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<[)mb" +
           index + R"mb(]> {
      )mb" +
           body(weight) + R"mb(
    } : !marble.matrix<[)mb" +
           shape + R"mb(], [)mb" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
           shape + R"mb(], [)mb" + shape + R"mb(]>
  })mb";
  };
  const auto blockDiagonal = [](const std::function<double(std::int64_t, std::int64_t, std::int64_t)> &f) {
    return [f](const Value &r, const Value &c) -> std::complex<double> {
      const std::size_t k = r.size() - 1; // the index's components first, then the body's row
      for (std::size_t m = 0; m < k; ++m) {
        if (r[m] != c[m]) {
          return 0.0;
        }
      }
      return f(r[0], r[k], c[k]);
    };
  };
  for (const std::int64_t n : {1, 3, 5}) {
    expectEncodesAt(program(R"("N")", "[$i == $j] * ($i + 1)", R"("N", "2")"), {{"N", n}}, {n, 2}, {n, 2},
                    blockDiagonal([](std::int64_t, std::int64_t i, std::int64_t j) {
                      return i == j ? static_cast<double>(i) + 1.0 : 0.0;
                    }));
    expectEncodesAt(program(R"("3", "N")", "[$i <= $j] * ($i + 1)", R"("3", "N", "2")"), {{"N", n}}, {3, n, 2},
                    {3, n, 2}, blockDiagonal([](std::int64_t, std::int64_t i, std::int64_t j) {
                      return i <= j ? static_cast<double>(i) + 1.0 : 0.0;
                    }));
  }
  expectEncodesAt(program(R"("3")", "[$i == $j] * ($a + 1) + [$i < $j]", R"("3", "2")"), {{"N", 1}}, {3, 2}, {3, 2},
                  blockDiagonal([](std::int64_t a, std::int64_t i, std::int64_t j) {
                    return (i == j ? static_cast<double>(a) + 1.0 : 0.0) + (i < j ? 1.0 : 0.0);
                  }));
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// A Value table's entries may be complex (im, pi, consts): loaded with their phases, on a parametric shape (the
// per-value loader) and a fixed one (the table class). A loader taking them real would simulate i to 0.
TEST_F(CompileTest, ComplexTableEntries) {
  const auto program = [](const std::string &shape) {
    return R"mb(marble.program "N >= 1" {
    marble.table @w : scalar ["3"] = ["im", "1", "-1 - pi * im"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * @w{$i mod 4}">) : !marble.matrix<[)mb" +
           shape + R"mb(], [)mb" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
           shape + R"mb(], [)mb" + shape + R"mb(]>
  })mb";
  };
  const std::vector<std::complex<double>> w{{0, 1}, {1, 0}, {-1, -M_PI}};
  const auto diagonal = [&](const Value &i, const Value &j) -> std::complex<double> {
    return i == j && i[0] % 4 < 3 ? w[i[0] % 4] : 0.0; // a lookup outside the table (index 3) is 0
  };
  for (const std::int64_t n : {2, 3, 5}) {
    expectEncodesAt(program(R"("N")"), {{"N", n}}, {n}, {n}, diagonal);
  }
  expectEncodesAt(program(R"("5")"), {{"N", 1}}, {5}, {5}, diagonal);
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// A scale whose factor reads a family's index: Σa (a + 1)·⟦[i = j + a]⟧ and ⊕a (a − 1)·⟦[i ≤ j]⟧, built as diag⟨s·[x =
// y]⟩
// @ p with the diagonal under the family (the scale combinator's α read a, and the compile failed).
TEST_F(CompileTest, ScalesReadingAFamilysIndex) {
  const std::string sum = R"mb(marble.program "N >= 1" {
    %0 = marble.sum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j + $a]">) : !marble.matrix<["N"], ["N"]>
      %2 = marble.scale (#marble.scalar<"$a + 1">) %1 : !marble.matrix<["N"], ["N"]>
      marble.yield %2 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  const std::string select = R"mb(marble.program "N >= 1" {
    %0 = marble.dsum "a" : !marble.shape<["3"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !marble.matrix<["N"], ["N"]>
      %2 = marble.scale (#marble.scalar<"$a - 1">) %1 : !marble.matrix<["N"], ["N"]>
      marble.yield %2 : !marble.matrix<["N"], ["N"]>
    } : !marble.matrix<["3", "N"], ["3", "N"]>
    marble.return %0 : !marble.matrix<["3", "N"], ["3", "N"]>
  })mb";
  expectEncodes(sum, {2, 3, 5}, {"N"}, {"N"}, [](const Value &i, const Value &j) -> std::complex<double> {
    const std::int64_t a = i[0] - j[0];
    return a >= 0 && a < 3 ? static_cast<double>(a) + 1.0 : 0.0;
  });
  expectEncodes(select, {2, 3}, {"3", "N"}, {"3", "N"}, [](const Value &r, const Value &c) -> std::complex<double> {
    return r[0] == c[0] && r[1] <= c[1] ? static_cast<double>(r[0]) - 1.0 : 0.0;
  });
}

} // namespace
} // namespace marble::compile::testing
