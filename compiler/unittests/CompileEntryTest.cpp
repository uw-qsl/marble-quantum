// compiler::compile (Entry.h): the request turned into target sizes (the Cartesian product, the parameters in name
// order, the last varying fastest, a value once), the files' names, the malformed requests, and the program that does
// not parse; a compilation through it (the pipeline's own tests are CompileTest.cpp's); and normalize's refusals.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/JSON.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/compiler/Entry.h"
#include "marble/compiler/Report.h"

namespace marble::compiler {
namespace {

constexpr const char *kDiagonal = R"(!m = !marble.matrix<["n"], ["n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
)";
constexpr const char *kTwoParameters = R"(!m = !marble.matrix<["n"], ["m"]>
module {
  marble.program "n >= 1, m >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
)";
constexpr const char *kNoParameter = R"(!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !m
    marble.return %0 : !m
  }
}
)";

// The front end gives a minimum and a distinct upper bound per fixed parameter. Verifying the program visits what it
// reads of them (MarbleDialect::verificationVisits: the domain's text and the fixed sizes', each name looked up among
// the declared ones and among those read before it, the minima sorted when the names come out of order), the same in
// every run and on every platform. 1,024 to 8,192 fixed parameters, the names in order and reversed: over the upper
// half of the ladder each doubling allows 2.5 times the visits (linear work is 2 times, the sort of names out of order
// a little more; a scan of the names read before each, 4 times), and each parameter is read at least three times (its
// minimum, its two fixed bounds).
TEST(CompileEntry, VerificationWorkScalesWithTheFixedParameters) {
  mlir::DialectRegistry registry;
  registerMarbleDialect(registry);
  constexpr std::array kCounts = {1024U, 2048U, 4096U, 8192U};
  for (const bool reverse : {false, true}) {
    std::vector<std::uint64_t> work;
    for (const unsigned count : kCounts) {
      std::string domain;
      std::string given;
      for (unsigned i = 0; i < count; ++i) {
        const std::string name = std::format("P{:05}", reverse ? count - i : i);
        const unsigned value = 10000 + i;
        domain += std::format("{}{} >= 1", i ? ", " : "", name);
        given += std::format("{0}{1} >= {2}, {2} - {1} >= 0", i ? ", " : "", name, value);
      }
      std::string core(kNoParameter);
      core.replace(core.find("\"\""), 2, std::format(R"("{}" attributes {{given = "{}"}})", domain, given));
      mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
      const MarbleDialect &dialect = *context.getOrLoadDialect<MarbleDialect>();
      const mlir::ParserConfig config(&context, /*verifyAfterParse=*/false);
      const mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(core, config);
      ASSERT_TRUE(module) << count << " fixed parameters";
      const std::uint64_t before = dialect.verificationVisits();
      ASSERT_TRUE(mlir::succeeded(mlir::verify(*module))) << count << " fixed parameters";
      work.push_back(dialect.verificationVisits() - before);
      EXPECT_GE(work.back(), 3U * count) << count << " fixed parameters";
    }
    for (std::size_t k = kCounts.size() / 2; k < kCounts.size(); ++k) {
      EXPECT_LE(work[k], work[k - 1] * 5 / 2) << kCounts[k] << " fixed parameters" << (reverse ? ", reversed" : "");
    }
  }
}

// The counted files' names and texts, each beside its unitary file.
std::vector<std::string> names(const CompileResult &r) {
  std::vector<std::string> out;
  for (const auto &[name, text] : r.files) {
    if (!name.ends_with(".unitary.qasm")) {
      out.push_back(name);
    }
  }
  return out;
}
std::vector<std::string> texts(const CompileResult &r) {
  std::vector<std::string> out;
  for (const auto &[name, text] : r.files) {
    if (!name.ends_with(".unitary.qasm")) {
      out.push_back(text);
    }
  }
  return out;
}

TEST(CompileEntry, TheTargetSizesAreTheProductWithTheLastParameterFastest) {
  const auto result = compile(kTwoParameters, {.targets = {{"n", {"5", "6"}}, {"m", {"2", "3"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(names(*result), (std::vector<std::string>{"m=2,n=5.qasm", "m=2,n=6.qasm", "m=3,n=5.qasm", "m=3,n=6.qasm"}));
  EXPECT_EQ(result->files.size(), 8U); // each with its unitary file
  EXPECT_FALSE(result->failed);
}

// A size is its value: 05 is 5, written so, and 5 after it is the same size (2, 02 and
// 002 were three sizes, three files).
TEST(CompileEntry, AValueGivenTwiceIsOneTargetSizeAndTheOrderIsTheGivenOne) {
  const auto result = compile(kDiagonal, {.targets = {{"n", {"8", "2", "8", "05", "2", "5", "002"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(names(*result), (std::vector<std::string>{"n=8.qasm", "n=2.qasm", "n=5.qasm"}));
}

TEST(CompileEntry, AProgramWithNoParameterHasTheOneEmptyTarget) {
  const auto result = compile(kNoParameter, {});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(names(*result), (std::vector<std::string>{"program.qasm"}));
}

// A size given as a long integer (2^1000: 302 digits) would make a name past the file system's limit ("File name too
// long"), so the name is bounded: its long value short, then its full name's digest, so
// 2^1000 and 2^1000 + 1, alike to 15 digits, are two files; a short name is as before, and the report names the same.
TEST(CompileEntry, ANamePastTheFileSystemsLimitIsShortAndStillOneFileATarget) {
  const std::string big =
      "1071508607186267320948425049060001810561404811705533607443750388370351051124936122493198378815695858127594672917"
      "5531468251871452856923140435984577574698574803934567774824230985421074605062371141877954182153046474983581941267"
      "398767559165543946077062914571196477686542167660429831652624386837205668069376";
  const std::string next =
      "1071508607186267320948425049060001810561404811705533607443750388370351051124936122493198378815695858127594672917"
      "5531468251871452856923140435984577574698574803934567774824230985421074605062371141877954182153046474983581941267"
      "398767559165543946077062914571196477686542167660429831652624386837205668069377";
  const auto result = compile(kDiagonal, {.targets = {{"n", {big, next, "5"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  const std::vector<std::string> got = names(*result);
  ASSERT_EQ(got.size(), 3U);
  EXPECT_TRUE(got[0].starts_with("n=1.07150860718626e301-")) << got[0];
  EXPECT_TRUE(got[1].starts_with("n=1.07150860718626e301-")) << got[1];
  EXPECT_NE(got[0], got[1]);
  EXPECT_EQ(got[2], "n=5.qasm");
  for (const auto &[name, text] : result->files) {
    EXPECT_LE(name.size(), 255U) << name; // NAME_MAX on Linux and macOS
  }
  EXPECT_NE(result->report.find("\"file\": \"" + got[0] + "\""), std::string::npos);
  const auto again = compile(kDiagonal, {.targets = {{"n", {big}}}});
  ASSERT_TRUE(again.has_value()) << again.error();
  EXPECT_EQ(names(*again), std::vector<std::string>{got[0]});
}

TEST(CompileEntry, TheReportNamesEachTargetAndIsTheSameBytesTwice) {
  const CompileRequest request{.targets = {{"n", {"5", "6"}}}};
  const auto first = compile(kDiagonal, request);
  const auto second = compile(kDiagonal, request);
  ASSERT_TRUE(first.has_value() && second.has_value());
  EXPECT_EQ(first->report, second->report);
  EXPECT_NE(first->report.find("\"n\": \"5\""), std::string::npos) << first->report;
  EXPECT_NE(first->report.find("\"n\": \"6\""), std::string::npos);
}

TEST(CompileEntry, AMalformedRequestIsRefusedWithItsReason) {
  for (const auto &[request, message] : std::vector<std::pair<CompileRequest, std::string>>{
           {{.targets = {{"n", {"6/2"}}}}, "the target n = 6/2: a size is a natural number, in decimal digits"},
           {{.targets = {{"n", {"-0"}}}}, "the target n = -0"},
           {{.targets = {{"n", {""}}}}, "the target n = : a size is a natural number"},
           {{.targets = {{"n", {"5", "x"}}}}, "the target n = x"},
           {{.targets = {{"n", {}}}}, "the parameter n has no target size"},
       }) {
    const auto result = compile(kDiagonal, request);
    ASSERT_FALSE(result.has_value()) << message;
    EXPECT_NE(result.error().find(message), std::string::npos) << result.error();
  }
}

TEST(CompileEntry, AProgramThatDoesNotParseGivesItsDiagnostics) {
  const auto result = compile("module { this is not a program", {});
  ASSERT_FALSE(result.has_value());
  EXPECT_NE(result.error().find("error"), std::string::npos) << result.error();
}

TEST(CompileEntry, WritesACircuitAndAReportPerTargetSize) {
  const auto result = compile(kDiagonal, {.targets = {{"n", {"2", "4"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  ASSERT_EQ(result->files.size(), 4U);
  for (const auto &[name, text] : result->files) {
    EXPECT_EQ(text.rfind("OPENQASM 3.0;", 0), 0U) << name;
  }
  EXPECT_NE(result->report.find("\"file\": \"n=2.qasm\""), std::string::npos);
  EXPECT_NE(result->report.find("\"unitaryFile\": \"n=2.unitary.qasm\""), std::string::npos);
}

// X + Z written as one block: the least α, dense at √2 with 2 T, and the least α·(T + R), the
// LCU of a map and a diagonal at α = 2 with no T or R, two results, each lowered and written: n=2.qasm and
// n=2.cost.qasm, each beside its unitary file, the report's circuits marked by headline in that order.
constexpr const char *kTwoHeadlines = R"(!m = !marble.matrix<["2"], ["2"]>
module {
  marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == 1 - $j] + (1 - 2 * $i) * [$i == $j]">) : !m
    marble.return %0 : !m
  }
}
)";

TEST(CompileEntry, EachHeadlineIsWritten) {
  const auto result = compile(kTwoHeadlines, {});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(names(*result), (std::vector<std::string>{"program.qasm", "program.cost.qasm"}));
  ASSERT_EQ(result->files.size(), 4U);
  EXPECT_EQ(result->files[3].first, "program.cost.unitary.qasm");
  llvm::Expected<llvm::json::Value> json = llvm::json::parse(result->report);
  ASSERT_TRUE(static_cast<bool>(json)) << llvm::toString(json.takeError());
  const llvm::json::Array &frontier = *json->getAsObject()->getArray("frontier");
  EXPECT_EQ(frontier[0].getAsObject()->getString("headline").value_or(""), std::string(kLeastAlpha));
  EXPECT_EQ(frontier[1].getAsObject()->getString("headline").value_or(""), std::string(kLeastCost));
  const llvm::json::Array &circuits = *json->getAsObject()->getArray("circuits");
  ASSERT_EQ(circuits.size(), 2U);
  EXPECT_EQ(circuits[0].getAsObject()->getString("headline").value_or(""), std::string(kLeastAlpha));
  EXPECT_EQ(circuits[0].getAsObject()->getString("file").value_or(""), "program.qasm");
  EXPECT_EQ(circuits[1].getAsObject()->getString("headline").value_or(""), std::string(kLeastCost));
  EXPECT_EQ(circuits[1].getAsObject()->getString("file").value_or(""), "program.cost.qasm");
  EXPECT_EQ(circuits[1].getAsObject()->getInteger("t"), std::optional<std::int64_t>(0));
}

// Where one result is both headlines, one file a size, marked "both".
TEST(CompileEntry, OneFileWhereTheHeadlinesCoincide) {
  const auto result = compile(kDiagonal, {.targets = {{"n", {"2", "4"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(names(*result), (std::vector<std::string>{"n=2.qasm", "n=4.qasm"}));
  EXPECT_NE(result->report.find("\"headline\": \"both\""), std::string::npos);
  EXPECT_EQ(result->report.find("least α·(T + R)"), std::string::npos);
}

// A size past the lowering budget has no circuit: its report entry names no file, the refusal its own.
TEST(CompileEntry, ARefusedSizeNamesNoFile) {
  constexpr const char *kFallback = R"mb(!m = !marble.matrix<["2 ^ n"], ["2 ^ n"]>
module {
  marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 1 / ($i + 1)">) : !m
    marble.return %0 : !m
  }
}
)mb";
  const auto result = compile(kFallback, {.targets = {{"n", {"3", "64"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(names(*result), std::vector<std::string>{"n=3.qasm"}); // none for the size past the budget
  EXPECT_FALSE(texts(*result).front().empty());
  EXPECT_NE(result->report.find("\"file\": \"n=3.qasm\""), std::string::npos) << result->report;
  EXPECT_EQ(result->report.find("\"file\": \"n=64.qasm\""), std::string::npos) << result->report;
  EXPECT_NE(result->report.find("\"file\": null"), std::string::npos) << result->report;
}

TEST(CompileEntry, WithoutLoweringWritesNoCircuit) {
  const auto result = compile(kDiagonal, {.targets = {{"n", {"2"}}}, .lower = false});
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_TRUE(result->files.empty());
  EXPECT_NE(result->report.find("\"frontier\": [\n"), std::string::npos);
}

// The identity on Range n: the block holds the same value on its n diagonal entries, and 0 elsewhere (the padding, off
// the diagonal), at each of three sizes (a register of ceil(log2 n) qubits, so 1, 2 and 4 rows).
TEST(CompileEntry, SimulateGivesTheBlockOfEachCircuit) {
  const auto result = simulate(kDiagonal, {.targets = {{"n", {"1", "2", "3"}}}});
  ASSERT_TRUE(result.has_value()) << result.error();
  ASSERT_EQ(result->blocks.size(), 3U);
  std::size_t filePosition = 0;
  for (const auto file : {R"("file": "n=1.qasm")", R"("file": "n=2.qasm")", R"("file": "n=3.qasm")"}) {
    filePosition = result->report.find(file, filePosition);
    ASSERT_NE(filePosition, std::string::npos);
  }
  const std::array<std::uint64_t, 3> sides{1, 2, 4};
  const std::array<std::uint64_t, 3> sizes{1, 2, 3};
  for (std::size_t k = 0; k < 3; ++k) {
    const SimulatedBlock &block = result->blocks[k];
    ASSERT_TRUE(block.error.empty()) << block.error;
    ASSERT_EQ(block.rows, sides[k]);
    ASSERT_EQ(block.cols, sides[k]);
    ASSERT_EQ(block.entries.size(), block.rows * block.cols);
    const std::complex<double> diagonal = block.entries[0];
    EXPECT_GT(std::abs(diagonal), 0.0);
    for (std::uint64_t r = 0; r < block.rows; ++r) {
      for (std::uint64_t c = 0; c < block.cols; ++c) {
        const std::complex<double> want = r == c && r < sizes[k] ? diagonal : 0.0;
        EXPECT_LT(std::abs(block.entries[r * block.cols + c] - want), 1e-9)
            << "n = " << sizes[k] << " at " << r << "," << c;
      }
    }
  }
}

TEST(CompileEntry, SimulateRefusesTheRequestsCompileDoes) {
  const auto result = simulate(kDiagonal, {.targets = {{"n", {"x"}}}});
  ASSERT_FALSE(result.has_value());
  EXPECT_NE(result.error().find("the target n = x"), std::string::npos);
}

// A budget that ends a match ends it as it ends any question: with the budget's refusal, never with a failure that no
// error explains (the stage's internal fault). The program squares A ⊗ ⟦i + j⟧ four times over, whose normal form is a
// sum of 2^16 products that no budget tried here reaches, so each one ends the work somewhere among the rules: in the
// work of a match (the refusal then names the rule as the work's site) at some of them, wherever a build's charges
// fall.
TEST(CompileEntry, ABudgetThatEndsAMatchIsReportedAsTheBudgetsRefusal) {
  constexpr const char *kSquares = R"(!m = !marble.matrix<["N"], ["N"]>
!m1 = !marble.matrix<["2"], ["2"]>
!m2 = !marble.matrix<["N", "2"], ["N", "2"]>
module {
  marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i <= $j]">) : !m
    %1 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !m1
    %2 = marble.kron %0, %1 : (!m, !m1) -> !m2
    %3 = marble.matmul %2, %2 : (!m2, !m2) -> !m2
    %4 = marble.matmul %3, %3 : (!m2, !m2) -> !m2
    %5 = marble.matmul %4, %4 : (!m2, !m2) -> !m2
    %6 = marble.matmul %5, %5 : (!m2, !m2) -> !m2
    marble.return %6 : !m2
  }
}
)";
  const std::vector<std::string> ruleNames = rules();
  bool endedInARule = false;
  for (std::uint64_t steps = 100; steps <= 1600; steps += 100) {
    const auto result = normalize(kSquares, {}, math::Budget{.compilation_steps = steps});
    ASSERT_FALSE(result.has_value()) << steps;
    EXPECT_NE(result.error().find("compilation_steps"), std::string::npos) << steps << ": " << result.error();
    EXPECT_EQ(result.error().find("error.internal"), std::string::npos) << steps << ": " << result.error();
    // inside a rule's match: a charge of the rule's own, or one made while its match runs (the storage it keeps,
    // located at the work in force)
    endedInARule = endedInARule || std::ranges::any_of(ruleNames, [&](const std::string &rule) {
                     return result.error().find(std::format("charged steps at {},", rule)) != std::string::npos ||
                            result.error().find(std::format("(`{}`)", rule)) != std::string::npos;
                   });
  }
  EXPECT_TRUE(endedInARule) << "no budget tried ended the work inside a rule's match";
}

} // namespace
} // namespace marble::compiler
