// What compile decides besides the circuits (Compile.h): the obligations under compile's policy, the
// request read against the program, the report, and the program left as it was.

#include "CompileFixture.h"
#include "marble/Support/InternalDiagnostic.h"

#include "mlir/IR/AsmState.h"

#include <format>
#include <string>

namespace marble::compile::testing {
namespace {

using CompilePolicyTest = CompileFixture;

// A division by c − 1: witnessed only where c = 1 is given.
constexpr const char *kConstDivision = R"mb(marble.program "N >= 1" {
    marble.const @c
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] / (@c - 1)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";

// A division by i − j with no guard: witnessed without any data, so check rejects it.
constexpr const char *kUnguarded = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"1 / ($i - $j)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";

constexpr const char *kIdentity = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";

// A weight no class of S1 builds on a parametric shape: the per-value loader's, a fallback.
constexpr const char *kLoaded = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * 1 / ($i + 1)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";

Request withConst(const std::string &value) {
  Request out = at({2});
  out.consts = {{"c", value}};
  return out;
}

TEST_F(CompilePolicyTest, DataWitnessedIsAWarning) {
  std::optional<std::unique_ptr<Compiled>> c = compile(kConstDivision, withConst("1"));
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_FALSE((*c)->failed()) << diagnostics_;
  EXPECT_EQ((*c)->circuits().size(), 1U); // the encoding is still produced
  EXPECT_NE(diagnostics_.find("with the values given"), std::string::npos) << diagnostics_;
  EXPECT_NE((*c)->report().obligations.find("\"by_data\": true"), std::string::npos) << (*c)->report().obligations;
}

TEST_F(CompilePolicyTest, DataWitnessedUnderStrictIsAnErrorWithTheEncoding) {
  Request request = withConst("1");
  request.strict = true;
  std::optional<std::unique_ptr<Compiled>> c = compile(kConstDivision, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_TRUE((*c)->failed());
  EXPECT_EQ((*c)->circuits().size(), 1U);
}

TEST_F(CompilePolicyTest, DataThatAvoidsTheConventionIsSilent) {
  std::optional<std::unique_ptr<Compiled>> c = compile(kConstDivision, withConst("1/2"));
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_FALSE((*c)->failed());
  EXPECT_EQ((*c)->report().obligations.find("by_data"), std::string::npos);
  EXPECT_EQ(diagnostics_.find("with the values given"), std::string::npos) << diagnostics_;
}

TEST_F(CompilePolicyTest, WitnessedWithoutDataStops) {
  std::optional<std::unique_ptr<Compiled>> c = compile(kUnguarded, at({2}));
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_TRUE((*c)->failed());
  EXPECT_TRUE((*c)->circuits().empty());
  EXPECT_TRUE((*c)->report().frontier.empty());
  EXPECT_NE((*c)->report().obligations.find("\"witnessed\""), std::string::npos);
  EXPECT_EQ((*c)->report().obligations.find("by_data"), std::string::npos);
}

TEST_F(CompilePolicyTest, ExploratoryCompilesWhatCheckRejects) {
  Request request = at({2});
  request.exploratory = true;
  std::optional<std::unique_ptr<Compiled>> c = compile(kUnguarded, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_FALSE((*c)->failed()) << diagnostics_;
  EXPECT_EQ((*c)->circuits().size(), 1U);
}

TEST_F(CompilePolicyTest, Fallback) {
  std::optional<std::unique_ptr<Compiled>> c = compile(kLoaded, at({2, 3}));
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::Report &report = (*c)->report();
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_FALSE(report.frontier[0].efficient);
  ASSERT_EQ(report.frontier[0].blockers.size(), 1U);
  EXPECT_EQ(report.frontier[0].blockers[0].fallback, "per-value loader");
  ASSERT_EQ(report.warnings.size(), 1U);
  EXPECT_EQ(report.warnings[0].code, "fallback");
  EXPECT_FALSE((*c)->failed());
  EXPECT_EQ(report.targets.size(), 2U);
  EXPECT_EQ(report.targets[1].at("N"), "3");
  EXPECT_EQ(report.frontier[0].alpha.at, (std::vector<std::string>{"1", "1"})); // 1 / (i + 1) at most 1
  EXPECT_EQ(report.circuits.size(), 2U);
}

// The identity diagonal: certified efficient, no warning, α 1.
TEST_F(CompilePolicyTest, TheIdentityIsEfficient) {
  std::optional<std::unique_ptr<Compiled>> c = compile(kIdentity, at({2, 3, 100}));
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::Report &report = (*c)->report();
  EXPECT_TRUE(report.frontier[0].efficient);
  EXPECT_TRUE(report.frontier[0].blockers.empty());
  EXPECT_TRUE(report.warnings.empty());
  EXPECT_EQ(report.frontier[0].alpha.at, (std::vector<std::string>{"1", "1", "1"}));
  EXPECT_EQ(report.frontier[0].realization, "diagonal⟨identity⟩");
}

TEST_F(CompilePolicyTest, FallbackUnderStrictIsAnError) {
  Request request = at({2});
  request.strict = true;
  std::optional<std::unique_ptr<Compiled>> c = compile(kLoaded, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_TRUE((*c)->failed());
  EXPECT_EQ((*c)->circuits().size(), 1U);
}

TEST_F(CompilePolicyTest, LowerOff) {
  Request request = at({2});
  request.lower = false;
  std::optional<std::unique_ptr<Compiled>> c = compile(kIdentity, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_TRUE((*c)->circuits().empty());
  EXPECT_FALSE((*c)->report().frontier.empty());
  EXPECT_TRUE((*c)->report().circuits.empty());
}

TEST_F(CompilePolicyTest, TheProgramIsLeftAsItWas) {
  ASSERT_TRUE(mlir::succeeded(compile(kIdentity, at({5}))));
  std::string after;
  llvm::raw_string_ostream os(after);
  module_->print(os);
  EXPECT_NE(after.find("N >= 1"), std::string::npos) << after; // not cut to N >= 5
  EXPECT_EQ(after.find("circuit"), std::string::npos) << after;
}

// Each malformed request: failure, with the message.
TEST_F(CompilePolicyTest, Requests) {
  const auto refused = [&](const char *text, const Request &request, const std::string &message) {
    EXPECT_TRUE(mlir::failed(compile(text, request))) << message;
    EXPECT_NE(diagnostics_.find(message), std::string::npos) << diagnostics_;
  };
  refused(kIdentity, Request{}, "compile needs a target size");
  refused(kIdentity, Request{.targets = {{{"M", "2"}}}}, "the program has no parameter M");
  refused(kIdentity, Request{.targets = {{{"N", "2"}}, {}}}, "gives no value to the parameter N");
  refused(kIdentity, Request{.targets = {{{"N", "2.5"}}}}, "a size is a natural number");
  refused(kIdentity, Request{.targets = {{{"N", "-1"}}}}, "a size is a natural number");
  refused(kIdentity, Request{.targets = {{{"N", "0"}}}}, "the target N = 0 is outside the program's domain, N >= 1");
  Request named = at({2});
  named.consts = {{"d", "1"}};
  refused(kIdentity, named, "the program has no const d");
  refused(kConstDivision, at({2}), "the const c has no value");
  refused(kConstDivision, withConst("x"), "an exact decimal such as 0.3, not x");
  // malformed, or no closed number: a name, a const, a condition, an integer operation, `I` (the program writes im)
  for (const char *bad : {"", "-", ".", "1..2", "0x1", "n + 1", "@c", "[1 == 1]", "I", "1 div 2", "7 mod 3"}) {
    refused(kConstDivision, withConst(bad), "an exact decimal such as 0.3");
  }
  refused(kConstDivision, withConst("sqrt(2"), "an expression of numbers and the number functions");
  refused(kConstDivision, withConst("1/0"), "zero denominator");
  // a value that itself reaches a convention of the total arithmetic is refused as 1/0 is, by the obligations' own
  // check
  refused(kConstDivision, withConst("1/(1-1)"), "the value of c has a zero denominator");
  refused(kConstDivision, withConst("sqrt(2) / (sqrt(2) - sqrt(2))"), "the value of c has a zero denominator");
  refused(kConstDivision, withConst("log(1 - 1)"), "\"log 0 = 0\"");
  refused(kConstDivision, withConst("phase(1, 2 - 2)"), "\"phase(e, 0) = 1\"");
  refused(kConstDivision, withConst("(1 - 1)^(-1)"), "the value of c reaches");
  // a closed value is decided by its exact value: each of these is exactly 0 (Euler's formula, exp and log inverse
  // on positive reals, the principal root squared), reached in a denominator, a logarithm and a negative power alike
  for (const char *zero : {"phase(1, 2) + 1", "phase(1, 4)^2 + 1", "exp(log(3)) - 3", "log(exp(2)) - 2",
                           "sqrt(2.0)^2.0 - 2", "conj(im) + im"}) {
    refused(kConstDivision, withConst(std::format("1/({})", zero)), "the value of c has a zero denominator");
    refused(kConstDivision, withConst(std::format("log({})", zero)), "\"log 0 = 0\"");
    refused(kConstDivision, withConst(std::format("({})^(-1.0)", zero)), "the value of c reaches");
  }
  Request unlowered = at({2});
  unlowered.lower = false; // α reads c all the same
  refused(kConstDivision, unlowered, "the const c has no value");
}

// The neighbours of the exact zeros above, each 1: read, every site of the value decided exactly.
TEST_F(CompilePolicyTest, ConstValuesAwayFromAConventionAreRead) {
  for (const char *one : {"phase(1, 2) + 2", "exp(log(3)) - 2", "log(exp(2)) - 1", "sqrt(2.0)^2.0 - 1"}) {
    for (const std::string &value :
         {std::format("1/({})", one), std::format("log({})", one) + " + 1", std::format("({})^(-1.0)", one)}) {
      EXPECT_TRUE(mlir::succeeded(compile(kConstDivision, withConst(value)))) << value << ": " << diagnostics_;
    }
  }
}

// One decider of a closed value, for every question about it: an exponent that is exactly 0 is at least 0 (0^0 = 1,
// as the literal 0^0 reads), one that is exactly negative reaches 0's negative power, as -1 does.
TEST_F(CompilePolicyTest, ConstValuesDecideEveryQuestionByTheirExactValue) {
  for (const char *zero :
       {"0", "1 - 1", "phase(1, 2) + 1", "exp(log(3)) - 3", "log(4) - 2*log(2)", "sqrt(2.0)^2.0 - 2"}) {
    const std::string value = std::format("0^({})", zero);
    EXPECT_TRUE(mlir::succeeded(compile(kConstDivision, withConst(value)))) << value << ": " << diagnostics_;
  }
  for (const char *negative : {"-1", "phase(1, 2)", "exp(log(3)) - 4", "-sqrt(2)"}) {
    const std::string value = std::format("0^({})", negative);
    EXPECT_TRUE(mlir::failed(compile(kConstDivision, withConst(value)))) << value;
    EXPECT_NE(diagnostics_.find("the value of c reaches"), std::string::npos) << value << ": " << diagnostics_;
  }
}

// A const's value read exactly, as an integer, a fraction or a decimal: c − 1 at c = 0.5, 1/2 and 1.0 (zero: a
// warning).
TEST_F(CompilePolicyTest, ConstValues) {
  for (const char *value : {"0.5", "1/2", "-0.25", ".5", "3", "10/4"}) {
    ASSERT_TRUE(mlir::succeeded(compile(kConstDivision, withConst(value)))) << value << ": " << diagnostics_;
    EXPECT_EQ(diagnostics_.find("with the values given"), std::string::npos) << value;
  }
  for (const char *value : {"1.0", "1.", "2/2", "1.000"}) {
    ASSERT_TRUE(mlir::succeeded(compile(kConstDivision, withConst(value)))) << value << ": " << diagnostics_;
    EXPECT_NE(diagnostics_.find("with the values given"), std::string::npos) << value;
  }
}

// A const's value is an exact number as a program writes it, an expression of numbers and the number functions too
// (sqrt(2) / 3, 1/10 + 2 * im, phase(1, 8)), each read exactly: c − 1 is 0 at none of the first values, at each of
// the second (a warning, the case reached only with the value given).
TEST_F(CompilePolicyTest, ConstValuesAreExactExpressions) {
  for (const char *value : {"sqrt(2) / 3", "1/10 + 2 * im", "phase(1, 8)", "exp(1)", "log(2)", "conj(1 + im)", "pi",
                            "2^(1/2)", "(1 + im)^2", "-sqrt(3)", "1.2/3", "1/2.0", "1e3"}) {
    ASSERT_TRUE(mlir::succeeded(compile(kConstDivision, withConst(value)))) << value << ": " << diagnostics_;
    EXPECT_EQ(diagnostics_.find("with the values given"), std::string::npos) << value << ": " << diagnostics_;
  }
  for (const char *value : {"sqrt(1)", "exp(0)", "phase(0, 8)", "log(1) + 1", "2^0", "conj(1)", "1/2.0 + 0.5"}) {
    ASSERT_TRUE(mlir::succeeded(compile(kConstDivision, withConst(value)))) << value << ": " << diagnostics_;
    EXPECT_NE(diagnostics_.find("with the values given"), std::string::npos) << value << ": " << diagnostics_;
  }
}

// A target at least each minimum but past an irregular constraint: Range (5 − n) is empty from n = 5.
TEST_F(CompilePolicyTest, TargetsPastASize) {
  const char *upper = R"mb(marble.program "n >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * ($i + 1)">) : !marble.matrix<["5 - n"], ["5 - n"]>
    marble.return %0 : !marble.matrix<["5 - n"], ["5 - n"]>
  })mb";
  EXPECT_TRUE(mlir::succeeded(compile(upper, Request{.targets = {{{"n", "2"}}, {{"n", "4"}}}}))) << diagnostics_;
  for (const char *n : {"5", "7"}) {
    EXPECT_TRUE(mlir::failed(compile(upper, Request{.targets = {{{"n", "2"}}, {{"n", n}}}})));
    EXPECT_NE(
        diagnostics_.find(std::string("the target n = ") + n + " is outside the program's domain: the size 5 - n"),
        std::string::npos)
        << diagnostics_;
  }
}

TEST_F(CompilePolicyTest, NoParameters) {
  std::optional<std::unique_ptr<Compiled>> c = compile(R"mb(marble.program "" {
    %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["3"], ["2"]>
    marble.return %0 : !marble.matrix<["3"], ["2"]>
  })mb",
                                                       Request{});
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  EXPECT_EQ((*c)->circuits().size(), 1U);
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// One compilation a context (MarbleDialect::claimCompilation): a second in the same MLIR context is refused, the first
// gone or not, since what the first spent and memoized would decide what the second is allowed and selects (a test's
// earlier compilations would leave a later one's recipes no work: DenseTest's diagonal table for its bit product).
// A refusal handed to the fault reporter (a budget's, an undecided answer, a parse's) is emitted as the plain error it
// is, its advice kept and no fault's metadata, so that an optional scope absorbs it as any refusal; only an error of
// the implementation is the compiler's fault, worded as one.
TEST_F(CompilePolicyTest, OnlyAnImplementationErrorIsReportedAsAFault) {
  mlir::MLIRContext context(registry(), mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<MarbleDialect>();
  std::vector<std::pair<std::string, bool>> seen;
  const mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
    seen.emplace_back(d.str(), isCompilerFault(d));
    return mlir::success();
  });
  const mlir::Location here = mlir::FileLineColLoc::get(&context, "p.mb", 3, 5);
  const std::array refusals{math::fail(math::ErrorCode::budget_exceeded,
                                       "the work would pass 9 steps. Raise compilation_steps to at least 10")
                                .error(),
                            math::refuse_undecided("test.undecided", "the sign is not decided").error(),
                            math::fail(math::ErrorCode::parse, "expected a number").error()};
  for (const math::Error &refusal : refusals) {
    seen.clear();
    EXPECT_TRUE(mlir::failed(reportInternalError(here, "testing the reporter", refusal, "t+r")));
    ASSERT_EQ(seen.size(), 1U);
    EXPECT_FALSE(seen.front().second) << seen.front().first;
    EXPECT_EQ(seen.front().first.find("compiler fault"), std::string::npos) << seen.front().first;
    EXPECT_NE(seen.front().first.find(refusal.message), std::string::npos) << seen.front().first;
  }
  seen.clear();
  EXPECT_TRUE(mlir::failed(
      reportInternalError(here, "testing the reporter", math::internal_error("a check that failed").error(), "t+r")));
  ASSERT_EQ(seen.size(), 1U);
  EXPECT_TRUE(seen.front().second);
  EXPECT_NE(seen.front().first.find("compiler fault during testing the reporter"), std::string::npos)
      << seen.front().first;
}

// A context that already holds another exact arena (its compilation's) when a compilation claims one: the claim is a
// reported fault of the compiler, the other arena stays the dialect's, and the compilation holds none.
TEST_F(CompilePolicyTest, AnArenaAlreadySetIsAFaultAndStays) {
  mlir::MLIRContext context(registry(), mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<MarbleDialect, circuit::CircuitDialect>();
  std::string diagnostics;
  bool fault = false;
  const mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
    diagnostics += d.str() + "\n";
    fault = fault || isCompilerFault(d);
    return mlir::success();
  });
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(kIdentity, &context);
  ASSERT_TRUE(module);
  MarbleDialect &dialect = MarbleDialect::of(&context);
  math::Context other;
  math::Formulas formulas;
  math::ExactExprs another(other, formulas);
  ASSERT_EQ(dialect.setExact(&another), nullptr);
  EXPECT_TRUE(mlir::failed(compileCircuits(*module->getOps<ProgramOp>().begin(), at({2}))));
  EXPECT_TRUE(fault) << diagnostics;
  EXPECT_NE(diagnostics.find("compiler fault during claiming the compilation's exact arena"), std::string::npos)
      << diagnostics;
  EXPECT_NE(diagnostics.find("must hold 0 other exact arenas, found 1"), std::string::npos) << diagnostics;
  EXPECT_EQ(dialect.setExact(nullptr), &another);
}

TEST_F(CompilePolicyTest, OneCompilationAContext) {
  mlir::MLIRContext context(registry(), mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<MarbleDialect, circuit::CircuitDialect>();
  std::string diagnostics;
  const mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
    diagnostics += d.str() + "\n";
    return mlir::success();
  });
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(kIdentity, &context);
  ASSERT_TRUE(module);
  const ProgramOp program = *module->getOps<ProgramOp>().begin();
  {
    const mlir::FailureOr<std::unique_ptr<Compiled>> first = compileCircuits(program, at({2}));
    ASSERT_TRUE(mlir::succeeded(first)) << diagnostics;
  }
  EXPECT_TRUE(mlir::failed(compileCircuits(program, at({3}))));
  EXPECT_NE(diagnostics.find("a second compilation in one MLIR context"), std::string::npos) << diagnostics;
}

} // namespace
} // namespace marble::compile::testing

namespace marble::compile::testing {
namespace {

// A value whose phase no decision reaches (√(e^(2ij)) at j = 3, an angle of arctangents of cos(1) and sin(1), none
// of them algebraic) has a phase with no value: refused at lowering. (1 + ζ + ζ² + ζ³ + ζ⁴ at ζ = e^(2πi/5), a
// cyclotomic zero, was this example until an angle of algebraic values was decided exactly: its phase is arg 0 = 0.)
// 1 + ω + ω² is 0 by its parts, whose cosines fold: compiled, its diagonal 3, 0.
TEST_F(CompilePolicyTest, AnAngleWithNoValueIsRefused) {
  const auto sum = [](int k) {
    const std::string order = std::to_string(k);
    return R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"(sum $1 : Range )mb" +
           order + ". phase($1 * $i, " + order + R"mb()) * [$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  };
  const std::string root = R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sqrt(exp(im * $j)^2) * [$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  // refused at its size, its file not written: a warning, the compilation goes on (one such
  // angle failed it), and an error under --strict
  EXPECT_TRUE(mlir::succeeded(compile(root, at({4})))) << diagnostics_;
  EXPECT_NE(diagnostics_.find("cannot write an exact angle"), std::string::npos) << diagnostics_;
  {
    Request strict = at({4});
    strict.strict = true;
    const std::optional<std::unique_ptr<Compiled>> c = compile(root, strict); // one compilation alive at a time
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    EXPECT_TRUE((*c)->failed());
  }
  Request unlowered = at({4});
  unlowered.lower = false; // the costs and the verdict stand
  EXPECT_TRUE(mlir::succeeded(compile(root, unlowered))) << diagnostics_;
  expectEncodesAt(sum(3), {{"N", 2}}, {2}, {2}, [](const Value &row, const Value &col) -> std::complex<double> {
    return row == col && row[0] == 0 ? 3.0 : 0.0;
  });
}

} // namespace
} // namespace marble::compile::testing
