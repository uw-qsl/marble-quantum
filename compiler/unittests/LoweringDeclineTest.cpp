// What lowering does with a target value it cannot read (the readers every construction's lowering uses: countAt,
// valueAt), by one rule: a budget's refusal declines that circuit at that size, with no diagnostic and a reason that
// names the setting to raise (LowerContext::declined), so that the compilation goes on with its report and its other
// sizes; any other error is the compiler's own fault, reported as one, and never a decline. A parameter with no value
// at the target is such an error (a misuse: the compiler read its own names wrong). Declining on it
// would read as "no circuit at ...", where it is a fault to report.

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>

#include "Construct/Registers.h"
#include "Entry/Compilation.h"
#include "Normalize/Terms.h"
#include "Normalize/Transfer.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Context.h"

namespace marble::construct {
namespace {

constexpr std::string_view kProgram = R"mlir(module {
  marble.program "b >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["b"], ["b"]>
    marble.return %id : !marble.matrix<["b"], ["b"]>
  }
})mlir";

// One reading at a target: whether it declined (and why), and whether a compiler fault was reported.
struct Reading {
  bool succeeded = false;
  std::optional<std::string> declined;
  bool reportedFault = false;
  bool reportedAnyError = false;
};

class LoweringDeclineTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto read = compilation_.read(kProgram);
    ASSERT_TRUE(read.has_value()) << read.error();
    program_ = *read;
    program_->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    terms_.emplace(program_.getLoc());
    const mlir::Value matrix = mlir::cast<ReturnOp>(program_.getBody().front().getTerminator()).getValue();
    ASSERT_TRUE(mlir::succeeded(normalize::importTerm(*terms_, matrix)));
    std::optional<normalize::Queries> made = normalize::Queries::of(program_, *terms_, true);
    ASSERT_TRUE(made.has_value());
    queries_ = std::make_unique<normalize::Queries>(*std::move(made));
    exact_ = std::make_unique<math::ExactExprs>(queries_->context(), queries_->formulas());
  }

  math::XId size(std::string_view text) {
    const std::expected<math::PolyId, math::Error> p = queries_->context().parse(text, math::Sort::index);
    EXPECT_TRUE(p.has_value()) << text;
    return exact_->size(*p);
  }

  // `readAt` (countAt or valueAt) on a fresh circuit at the target `names`, in a circuit's own meter scope of `steps`.
  template <class Read>
  Reading at(const math::Names &names, Read &&readAt, std::uint64_t steps = math::Budget{}.compilation_steps) {
    Reading out;
    const mlir::ScopedDiagnosticHandler observe(program_->getContext(), [&](mlir::Diagnostic &diagnostic) {
      out.reportedFault = out.reportedFault || isCompilerFault(diagnostic);
      out.reportedAnyError = out.reportedAnyError || diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error;
      return mlir::success();
    });
    mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(program_->getParentOfType<mlir::ModuleOp>().getBody());
    circuit::CircuitBuilder b(builder, program_.getLoc(), "reading");
    LowerContext lx{.builder = b, .exact = *exact_, .queries = *queries_, .names = names, .model = "t+r"};
    {
      const math::MeterScope scope(queries_->context(), math::ScopeKind::circuit, steps);
      out.succeeded = std::forward<Read>(readAt)(lx);
    }
    out.declined = lx.declined;
    b.circuit().erase();
    return out;
  }

  compiler::detail::Compilation compilation_{math::Budget{}};
  ProgramOp program_;
  std::optional<normalize::Terms> terms_;
  std::unique_ptr<normalize::Queries> queries_; // made in SetUp
  std::unique_ptr<math::ExactExprs> exact_;
};

const math::Names kPastTheBitsBudget{.params = {{"b", math::power2(25)}}};
const math::Names kWithin{.params = {{"b", math::Integer(64)}}};
const math::Names kNoValueForB{}; // the compiler's own mistake: a target without the program's parameter

TEST_F(LoweringDeclineTest, ACountPastTheBitsBudgetDeclinesTheCircuit) {
  const math::XId count = size("2^b");
  const Reading past =
      at(kPastTheBitsBudget, [&](LowerContext &lx) { return mlir::succeeded(countAt(lx, count, "a count")); });
  EXPECT_FALSE(past.succeeded);
  ASSERT_TRUE(past.declined.has_value());
  EXPECT_NE(past.declined->find("number_bits"), std::string::npos) << *past.declined;
  EXPECT_NE(past.declined->find("cannot lower a count"), std::string::npos) << *past.declined;
  EXPECT_FALSE(past.reportedAnyError);
  const Reading within = at(kWithin, [&](LowerContext &lx) { return mlir::succeeded(countAt(lx, count, "a count")); });
  EXPECT_TRUE(within.succeeded);
  EXPECT_FALSE(within.declined.has_value());
}

// A value is kept open past the bits budget (ExactExprs::at), so its reading is refused by the work it costs: 3^(2^20),
// a number of 1.6 million bits, in a scope of one step.
TEST_F(LoweringDeclineTest, AValuePastTheWorkBudgetDeclinesTheCircuit) {
  const math::XId value = exact_->pow(exact_->number(math::Rational(3)), size("b"));
  const math::Names large{.params = {{"b", math::power2(20)}}};
  const Reading past = at(large, [&](LowerContext &lx) { return mlir::succeeded(valueAt(lx, value, "a value")); }, 1);
  EXPECT_FALSE(past.succeeded);
  ASSERT_TRUE(past.declined.has_value());
  EXPECT_NE(past.declined->find("cannot lower a value"), std::string::npos) << *past.declined;
  EXPECT_NE(past.declined->find("compilation_steps"), std::string::npos) << *past.declined;
  EXPECT_FALSE(past.reportedAnyError);
  const Reading within = at(kWithin, [&](LowerContext &lx) { return mlir::succeeded(valueAt(lx, value, "a value")); });
  EXPECT_TRUE(within.succeeded);
  EXPECT_FALSE(within.declined.has_value());
}

TEST_F(LoweringDeclineTest, ACountWithNoValueForAParameterIsTheCompilersFault) {
  const math::XId count = size("2^b");
  const Reading unread =
      at(kNoValueForB, [&](LowerContext &lx) { return mlir::succeeded(countAt(lx, count, "a count")); });
  EXPECT_FALSE(unread.succeeded);
  EXPECT_FALSE(unread.declined.has_value()) << *unread.declined;
  EXPECT_TRUE(unread.reportedFault);
}

TEST_F(LoweringDeclineTest, AValueWithNoValueForAParameterIsTheCompilersFault) {
  const math::XId value = exact_->pow(exact_->number(math::Rational(3)), size("b"));
  const Reading unread =
      at(kNoValueForB, [&](LowerContext &lx) { return mlir::succeeded(valueAt(lx, value, "a value")); });
  EXPECT_FALSE(unread.succeeded);
  EXPECT_FALSE(unread.declined.has_value()) << *unread.declined;
  EXPECT_TRUE(unread.reportedFault);
}

// A check of the construction's own that fails after the meter in force refused is the stop's, never the compiler's
// fault: nothing read after a refusal is an answer (Context::meter_refused), so what the check asks for was never
// promised. While lowering, the circuit is declined at this size with the meter's refusal and no diagnostic. The same
// check failing with work left is a fault. A budget that ran out inside a table state's angles must not
// read as "MARBLE found a compiler fault" (corpus L32 down its ladder of budgets).
TEST_F(LoweringDeclineTest, AFailedCheckAfterTheMeterRefusedDeclinesTheCircuit) {
  const auto failedCheck = [](LowerContext &lx, bool afterARefusal) {
    if (afterARefusal) {
      EXPECT_FALSE(lx.queries.context()
                       .spend_ops(math::SaturatingCount(2) * math::kStepOps, "work past the scope's")
                       .has_value());
    }
    return mlir::succeeded(lx.reportInternalError("checking a value it read", "The value must be decided"));
  };
  const Reading stopped = at(kWithin, [&](LowerContext &lx) { return failedCheck(lx, true); }, 1);
  EXPECT_FALSE(stopped.succeeded);
  EXPECT_FALSE(stopped.reportedFault);
  EXPECT_FALSE(stopped.reportedAnyError);
  ASSERT_TRUE(stopped.declined.has_value());
  EXPECT_NE(stopped.declined->find("checking a value it read"), std::string::npos) << *stopped.declined;
  EXPECT_NE(stopped.declined->find("compilation_steps"), std::string::npos) << *stopped.declined;
  const Reading withWorkLeft = at(kWithin, [&](LowerContext &lx) { return failedCheck(lx, false); });
  EXPECT_FALSE(withWorkLeft.succeeded);
  EXPECT_FALSE(withWorkLeft.declined.has_value());
  EXPECT_TRUE(withWorkLeft.reportedFault);
}

// The same rule while a construction matches: the refusal is reported as the plain error it is (the scope of an
// optional attempt absorbs it as it absorbs every refusal), naming what could not be finished.
TEST_F(LoweringDeclineTest, AFailedCheckAfterTheMeterRefusedWhileMatchingIsTheRefusal) {
  struct Seen {
    bool fault = false;
    std::string errors;
  };
  const auto failedCheck = [&](bool afterARefusal) {
    Seen seen;
    const mlir::ScopedDiagnosticHandler observe(program_->getContext(), [&](mlir::Diagnostic &diagnostic) {
      seen.fault = seen.fault || isCompilerFault(diagnostic);
      seen.errors += diagnostic.str();
      return mlir::success();
    });
    normalize::Build build(*queries_);
    const math::Names fixed;
    const MatchContext match{.queries = *queries_, .build = build, .exact = *exact_, .fixed = fixed};
    const math::MeterScope scope(queries_->context(), math::ScopeKind::circuit,
                                 afterARefusal ? 1 : math::Budget{}.compilation_steps);
    if (afterARefusal) {
      EXPECT_FALSE(queries_->context()
                       .spend_ops(math::SaturatingCount(2) * math::kStepOps, "work past the scope's")
                       .has_value());
    }
    EXPECT_TRUE(
        mlir::failed(match.reportInternalError("pricing a table state", "The state's angles must be prepared")));
    return seen;
  };
  const Seen stopped = failedCheck(true);
  EXPECT_FALSE(stopped.fault) << stopped.errors;
  EXPECT_EQ(stopped.errors.find("compiler fault"), std::string::npos) << stopped.errors;
  EXPECT_NE(stopped.errors.find("pricing a table state"), std::string::npos) << stopped.errors;
  EXPECT_NE(stopped.errors.find("compilation_steps"), std::string::npos) << stopped.errors;
  const Seen withWorkLeft = failedCheck(false);
  EXPECT_TRUE(withWorkLeft.fault) << withWorkLeft.errors;
}

} // namespace
} // namespace marble::construct
