// The exact angles of a per-value loader: the work of
// writing them is linear in the values loaded, counted in the nodes the compilation holds, never in seconds; and a size
// whose angles would cost more than the work budget has no circuit, a refusal of the kind the gates budget's is.

#include <bit>
#include <string>
#include <tuple>

#include "CompileFixture.h"
#include "Construct/Loader.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Integer.h"
#include "marble/math/WalshTransform.h"
#include "mlir/IR/Diagnostics.h"

namespace marble::compile::testing {
namespace {

// [i != j] / (i − j) on Range N × Range N: a Toeplitz loader of N² values, every entry a different angle's arccos.
std::string_view program() {
  return R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[not $i == $j] / ($i - $j)">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
}

class AngleWorkTest : public CompileFixture {
protected:
  // The least compilation_steps at which the compilation at `request` lowers the circuit of its entry `k`, found by
  // bisection on the build under test (no budget of these tests is a count measured on one build); one step less lowers
  // none there. The sizes are lowered fewest gates first, so the last one's circuit is lowered from a least budget on.
  std::uint64_t leastLowering(const Request &request, std::size_t k) {
    recountsThisCompile_ = false; // budget probes (CompileFixture.h)
    const auto lowers = [&](std::uint64_t steps) {
      budget_ = math::Budget{.compilation_steps = steps};
      std::optional<std::unique_ptr<Compiled>> c = compile(std::string(program()), request);
      return c.has_value() && (*c)->circuits().size() > k && static_cast<bool>((*c)->circuits()[k]);
    };
    std::uint64_t refused = 0;
    std::uint64_t lowered = math::Budget().compilation_steps;
    EXPECT_TRUE(lowers(lowered)) << diagnostics_;
    while (lowered - refused > 1) {
      const std::uint64_t middle = refused + ((lowered - refused) / 2);
      (lowers(middle) ? lowered : refused) = middle;
    }
    recountsThisCompile_ = true;
    return lowered;
  }
};

TEST(LoaderAngles, AnUnrepresentableCountReturnsAnErrorBeforeReadingValues) {
  math::Context ctx;
  math::Formulas formulas;
  math::ExactExprs x(ctx, formulas);
  const math::XId one = x.number(math::Rational(1));
  unsigned calls = 0;
  const auto read = [&](math::Denoter::Variables &) -> std::expected<math::XId, math::Error> {
    ++calls;
    return one;
  };
  for (const unsigned width : {64U, 65U, 128U}) {
    const auto angles = construct::loaderAngles(x, width, {}, one, false, read);
    ASSERT_FALSE(angles.has_value());
    EXPECT_EQ(angles.error().code, math::ErrorCode::internal);
    EXPECT_NE(angles.error().message.find(std::to_string(width)), std::string::npos);
    EXPECT_EQ(calls, 0U);
  }
  EXPECT_TRUE(construct::loaderAngles(x, 0, {}, one, false, read).has_value());
  EXPECT_EQ(calls, 1U);
}

TEST(StoredCodes, RejectsWideProductsBeforeListingTheirValues) {
  for (const unsigned high : {32U, 63U, 64U}) {
    const std::vector<math::Integer> extents{math::power2(high), math::power2(32)};
    const auto values = construct::storedValuesIfEncodable(extents);
    ASSERT_FALSE(values.has_value());
    EXPECT_EQ(values.error().code, math::ErrorCode::internal);
    EXPECT_NE(values.error().message.find("63 available"), std::string::npos);
  }
  const auto listed = construct::storedValuesIfEncodable({math::Integer(2), math::Integer(3)});
  ASSERT_TRUE(listed.has_value());
  const std::vector<construct::Stored> &small = *listed;
  ASSERT_EQ(small.size(), 6U);
  for (std::size_t n = 0; n < small.size(); ++n) {
    EXPECT_EQ(small[n].code, 4 * (n / 3) + n % 3);
    EXPECT_EQ(small[n].value, (std::vector<math::Integer>{math::Integer(static_cast<std::int64_t>(n / 3)),
                                                          math::Integer(static_cast<std::int64_t>(n % 3))}));
  }
}

// A caller that has checked its shape against its width limit reports a code past 64 bits as the compiler's own
// fault, at the place it names and with its stage, the check's facts in the message; the next call in the same MLIR
// context lists the values. The same for a width narrowed for a circuit, whose valid neighbour is the sum of widths.
TEST(StoredCodes, ACallerThatCheckedTheWidthReportsAWideCodeAsAFault) {
  mlir::MLIRContext context;
  context.loadDialect<MarbleDialect>();
  std::vector<std::string> seen;
  bool fault = false;
  const mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
    seen.push_back(d.str());
    fault = fault || isCompilerFault(d);
    return mlir::success();
  });
  const mlir::Location here = mlir::FileLineColLoc::get(&context, "table.mb", 4, 7);
  EXPECT_TRUE(mlir::failed(
      construct::storedValuesOrReportedFault(here, "reading a test table", {math::power2(40), math::power2(40)})));
  ASSERT_EQ(seen.size(), 1U);
  EXPECT_TRUE(fault);
  EXPECT_NE(seen.front().find("compiler fault during reading a test table"), std::string::npos) << seen.front();
  EXPECT_NE(seen.front().find("63 available"), std::string::npos) << seen.front();
  const auto small = construct::storedValuesOrReportedFault(here, "reading a test table", {math::Integer(2)});
  ASSERT_TRUE(mlir::succeeded(small));
  EXPECT_EQ(small->size(), 2U); // NOLINT(bugprone-unchecked-optional-access): asserted just above
  const auto width = construct::widthOrReportedFault(here, "sizing a test table", {math::Integer(5), math::Integer(2)});
  ASSERT_TRUE(mlir::succeeded(width));
  EXPECT_EQ(*width, 4U); // NOLINT(bugprone-unchecked-optional-access): asserted just above
  EXPECT_EQ(construct::unnarrowedWidthOf({math::power2(40), math::Integer(2)}),
            41U); // unnarrowed, past a table's limit
  EXPECT_EQ(seen.size(), 1U);
}

// Each fourfold of the values (N = 4, 8, 16: 16, 64, 256) holds at most four times the nodes. The angles that cancel by
// their form are numbers, those with few values their flat sums, and the rest the values' Walsh transform as one
// defined value, a node an angle (no angle reads the n values as leaves, which would take the nodes held up eightfold).
TEST_F(AngleWorkTest, TheNodesHeldGrowWithTheValuesLoaded) {
  std::vector<std::uint64_t> held;
  for (const std::int64_t n : {4, 8, 16}) {
    std::optional<std::unique_ptr<Compiled>> c = compile(std::string(program()), at({n}));
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    ASSERT_FALSE((*c)->report().circuits.empty());
    EXPECT_FALSE((*c)->report().circuits.front().refusal.has_value()) << n;
    held.push_back((*c)->work().held);
  }
  EXPECT_LE(held[1], 4 * held[0]);
  EXPECT_LE(held[2], 4 * held[1]);
}

// Why lowering refused a size's headline result: the size's refusal where no result could be written, else the first
// result its ladder passed over (the next result that can be written is written instead).
std::string refusedHeadline(const compiler::CircuitReport &circuit) {
  return circuit.refusal              ? *circuit.refusal
         : circuit.notWritten.empty() ? std::string()
                                      : circuit.notWritten.front().reason;
}

// A single allowance fits the smaller circuit and reports the larger's costs where the larger's work will not fit: one
// step below the least allowance that lowers N = 16, N = 8's circuit is lowered, and N = 16's headline result is
// refused (the next on its ladder is written, or none at all), its costs reported and the setting to raise named.
TEST_F(AngleWorkTest, ASizePastTheWorkBudgetWritesTheNextResultOrNone) {
  Request request = at({8, 16});
  const std::uint64_t least = leastLowering(request, 1);
  budget_ = math::Budget{.compilation_steps = least - 1};
  std::optional<std::unique_ptr<Compiled>> c = compile(std::string(program()), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::Report &report = (*c)->report();
  ASSERT_EQ(report.circuits.size(), 2U); // the one headline at the two sizes
  const compiler::CircuitReport &past = report.circuits[1];
  const std::string why = refusedHeadline(past);
  EXPECT_NE(why.find("compilation_steps"), std::string::npos) << why;
  EXPECT_NE(why.find("Raise compilation_steps to at least"), std::string::npos) << why;
  EXPECT_NE(why.find("at target N = 16"), std::string::npos) << why;
  EXPECT_NE(past.refusal.has_value(), past.writtenInstead.has_value()); // the next result written, or none at all
  EXPECT_TRUE((*c)->circuits()[0]);
  EXPECT_EQ(static_cast<bool>((*c)->circuits()[1]), past.writtenInstead.has_value());
  EXPECT_FALSE((*c)->failed());
  EXPECT_TRUE(std::ranges::any_of(report.warnings, [](const compiler::Warning &w) { return w.code == "lowering"; }));
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_EQ(report.frontier.front().realization, "entry loader⟨per-value loader⟩"); // the costs are reported
  EXPECT_EQ(report.frontier.front().alpha.at, (std::vector<std::string>{"8", "16"}));
  c->reset();
  request.strict = true;
  std::optional<std::unique_ptr<Compiled>> strict = compile(std::string(program()), request);
  ASSERT_TRUE(strict.has_value()) << diagnostics_;
  EXPECT_TRUE((*strict)->failed());
}

// A size's circuit does not depend on the other sizes asked for: N = 8's, alone and beside N = 16's refusal (one step
// below the least allowance that lowers N = 16), the same counts.
TEST_F(AngleWorkTest, ASizesCircuitIsTheSameBesideOthers) {
  const std::uint64_t least = leastLowering(at({8, 16}), 1);
  budget_ = math::Budget{};
  std::optional<std::unique_ptr<Compiled>> alone = compile(std::string(program()), at({8}));
  budget_ = math::Budget{.compilation_steps = least - 1};
  std::optional<std::unique_ptr<Compiled>> beside = compile(std::string(program()), at({8, 16}));
  ASSERT_TRUE(alone.has_value() && beside.has_value()) << diagnostics_;
  const compiler::CircuitReport &a = (*alone)->report().circuits.at(0);
  const compiler::CircuitReport &b = (*beside)->report().circuits.at(0);
  ASSERT_FALSE(a.refusal.has_value());
  ASSERT_TRUE((*beside)->circuits().at(0)); // lowered (its files share what is left of the allowance)
  EXPECT_EQ(std::tie(a.t, a.r, a.qubits, a.gates, a.depth), std::tie(b.t, b.r, b.qubits, b.gates, b.depth));
  EXPECT_FALSE(refusedHeadline((*beside)->report().circuits.at(1)).empty()); // N = 16's headline result refused
}

// At N = 512, merely visiting the codes and setting up the transform takes at least 5,376 steps. The per-value
// loader's refusal applies before it reads the values. N = 8 still has its circuit. The check uses the whole work
// budget, since resolveFound runs inside a candidate's share.
TEST_F(AngleWorkTest, ALoaderPastTheWholeBudgetIsRefusedBeforeItsValuesAreRead) {
  budget_ = math::Budget{.compilation_steps = 5'000};
  Request request = at({8, 512});
  request.cost = "clifford+t@1e-10"; // check Clifford counts under this same allowance
  std::optional<std::unique_ptr<Compiled>> c = compile(std::string(program()), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::Report &report = (*c)->report();
  ASSERT_EQ(report.circuits.size(), 2U);
  EXPECT_FALSE(report.circuits[0].refusal.has_value());
  const std::string why = refusedHeadline(report.circuits[1]);
  EXPECT_NE(why.find("compilation_steps limit (5000)"), std::string::npos) << why;
  EXPECT_NE(why.find("a loader of 262144 values"), std::string::npos) << why;
  EXPECT_FALSE((*c)->failed());
}

// The size keeps its prices when the work allowance runs out before its circuit is lowered: one step below the least
// allowance that lowers it. That step cuts the lowering only where the lowering is the last work to need it (a small
// size's angles can cost less than a step past its selection, and then the step below refuses the whole compile), so
// the size is the first of a ladder whose compile still selects there, found at test time.
TEST_F(AngleWorkTest, ASizePastTheWorkBudgetKeepsItsPrices) {
  for (const std::int64_t size : {8, 16, 32, 64}) {
    budget_ = math::Budget{};
    recountsThisCompile_ = true;
    std::optional<std::unique_ptr<Compiled>> roomy = compile(std::string(program()), at({size}));
    ASSERT_TRUE(roomy.has_value()) << size << ": " << diagnostics_;
    ASSERT_FALSE((*roomy)->report().frontier.empty()) << size;
    const std::vector<std::string> alpha = (*roomy)->report().frontier.front().alpha.at;
    const std::vector<std::string> gates = (*roomy)->report().frontier.front().gates.at;
    const std::uint64_t least = leastLowering(at({size}), 0);
    budget_ = math::Budget{.compilation_steps = least - 1};
    recountsThisCompile_ = false; // a budget probe
    std::optional<std::unique_ptr<Compiled>> c = compile(std::string(program()), at({size}));
    if (!c.has_value()) {
      continue; // the selection itself needs the last step here
    }
    const compiler::Report &report = (*c)->report();
    ASSERT_EQ(report.circuits.size(), 1U);
    EXPECT_NE(refusedHeadline(report.circuits[0]).find("compilation_steps"), std::string::npos)
        << refusedHeadline(report.circuits[0]);
    ASSERT_FALSE(report.frontier.empty());
    EXPECT_EQ(report.frontier.front().alpha.at, alpha) << size;
    EXPECT_EQ(report.frontier.front().gates.at, gates) << size;
    EXPECT_FALSE((*c)->failed());
    return;
  }
  FAIL() << "no size of the ladder lowers its circuit after its selection has finished";
}

TEST(LoaderAngles, TheWalshTransformChargesItsActualWork) {
  for (const std::size_t values : {128U, 256U, 512U}) {
    math::Context ctx;
    math::Formulas formulas;
    math::ExactExprs x(ctx, formulas);
    const std::vector<math::XId> input(values, x.number(math::Rational(1)));
    const auto before = ctx.work_spent();
    const auto angles = circuit::walshAngles(x, input);
    ASSERT_EQ(angles.size(), values);
    EXPECT_GE(ctx.work_spent() - before, values * std::bit_width(values) / math::kStepOps);
  }

  math::Context ctx(math::Domain(), math::Budget{.compilation_steps = 1});
  math::Formulas formulas;
  math::ExactExprs x(ctx, formulas);
  const std::vector<math::XId> input(256, x.number(math::Rational(1)));
  EXPECT_TRUE(circuit::walshAngles(x, input).empty());
  ASSERT_TRUE(ctx.meter_refusal());
  EXPECT_NE(ctx.meter_refusal()->message.find("preparing the Walsh transform's angles"), std::string::npos);
}

// The loader's estimate (angleWork: each code, and math::walsh_transform_ops for each multiplexed rotation) is what
// walshAngles charges before it reads an angle: with a step less than that charge's whole steps left it stops there,
// before reading any, and with two more than them it passes it (the rest of its work depends on the angles and is
// charged as done). The steps the test's own angles cost are measured first, in an arena of no limit.
TEST(LoaderAngles, TheEstimatesTransformTermIsTheChargeBeforeAnyAngleIsRead) {
  const auto angles = [](math::ExactExprs &x, std::uint64_t values) {
    std::vector<math::XId> input;
    input.reserve(values);
    for (std::uint64_t j = 0; j < values; ++j) {
      input.push_back(x.acos(
          x.number(*math::Rational::fraction(math::Integer(1), math::Integer(static_cast<std::int64_t>(j) + 2)))));
    }
    return input;
  };
  for (const std::uint64_t values : {256U, 4096U}) {
    const std::uint64_t charge = math::walsh_transform_ops(values).atMost(UINT64_MAX).value_or(0);
    ASSERT_GT(charge, math::kStepOps);
    math::Context measured;
    math::Formulas measuredFormulas;
    math::ExactExprs y(measured, measuredFormulas);
    static_cast<void>(angles(y, values));
    const std::uint64_t made = measured.work_spent();
    for (const bool room : {false, true}) {
      const std::uint64_t steps = made + (charge / math::kStepOps) + (room ? 2 : 0) - (room ? 0 : 1);
      math::Context ctx(math::Domain(), math::Budget{.compilation_steps = steps});
      math::Formulas formulas;
      math::ExactExprs x(ctx, formulas);
      const std::vector<math::XId> input = angles(x, values);
      ASSERT_FALSE(ctx.meter_refusal().has_value()) << values;
      static_cast<void>(circuit::walshAngles(x, input));
      const auto &refusal = ctx.meter_refusal();
      const bool stoppedBeforeReading =
          refusal && refusal->message.find("preparing the Walsh transform's angles") != std::string::npos;
      EXPECT_EQ(stoppedBeforeReading, !room) << values << " " << (refusal ? refusal->message : "");
    }
  }
}

// Check the estimate before shifting to obtain the number of stored codes, and against the remaining work.
TEST(AngleRefusal, AWideLoaderIsDeclinedAndTheWorkLeftDecides) {
  const math::Context ctx;
  for (const unsigned qubits : {63U, 64U, 65U, 100U, 4'000'000'000U}) {
    const std::optional<std::string> why = construct::angleRefusal(ctx, qubits, false);
    ASSERT_TRUE(why.has_value()) << qubits;
    EXPECT_NE(why->find("register of " + std::to_string(qubits) + " qubits"), std::string::npos) << *why;
  }
  const math::Budget budget{.compilation_steps = 4};
  const math::Context small(math::Domain(), budget);
  EXPECT_FALSE(construct::angleRefusal(small, 8, false).has_value());
  EXPECT_EQ(small.work_spent(), 0U);
  ASSERT_TRUE(small.spend_ops(math::SaturatingCount(3) * math::kStepOps, "earlier work"));
  const std::optional<std::string> second = construct::angleRefusal(small, 8, false);
  ASSERT_TRUE(second.has_value());
  EXPECT_NE(second->find("3 spent"), std::string::npos) << *second;
  EXPECT_EQ(small.work_spent(), 3U);
  EXPECT_TRUE(construct::angleRefusal(math::Context(math::Domain(), budget), 8, true).has_value());
}

// A whole-budget refusal shows the code visits and one or two rounds of transform setup. At 62 qubits
// the operations pass 64 bits while the steps still fit.
TEST(AngleRefusal, AWideLoadersRefusalStatesItsCountsInTheirUnits) {
  const auto states = [](const std::string &why, const math::Integer &ops) {
    return why.find("need at least " + ops.text() + " operations") != std::string::npos;
  };
  const math::Budget budget;
  for (const unsigned qubits : {40U, 47U, 48U, 62U}) {
    for (const bool complex : {false, true}) {
      const math::Integer perValue(1 + (qubits + 2) * (complex ? 2 : 1));
      const std::optional<std::string> why = construct::angleRefusalInBudget(budget, qubits, complex);
      ASSERT_TRUE(why.has_value()) << qubits;
      const math::Integer steps = math::power2(qubits - 10) * perValue;
      EXPECT_TRUE(states(*why, math::power2(qubits) * perValue)) << *why;
      EXPECT_NE(why->find("(at least " + steps.text() + " steps)"), std::string::npos) << *why;
      EXPECT_NE(why->find("Raise compilation_steps to at least " + steps.text()), std::string::npos) << *why;
    }
  }
  const std::optional<std::string> read = construct::angleRefusal(math::Context(), 47, true);
  ASSERT_TRUE(read.has_value());
  EXPECT_TRUE(states(*read, math::power2(47) * math::Integer(99))) << *read;
}

} // namespace
} // namespace marble::compile::testing
