// The exact Fourier transform on Z_N (Fourier.h, StepFormsTransformsBases.cpp, FourierOdd.cpp, FourierLemma.cpp):
// ⟦phase(i·j, N)/√N⟧ on Range N, every column simulated against the
// DFT; the odd transform alone against its matrix, and with wrong angles, which must not equal it; the lemma against
// the circuit; the costs at sizes no circuit is written for; the estimator's success probability against its sum; and
// what the construction leaves to others.

#include <numbers>

#include "CompileFixture.h"
#include "Construct/Fourier.h"
#include "ReportText.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Qasm.h"

namespace marble::compile::testing {
namespace {

std::string program(const std::string &weight, const std::string &size = "N") {
  const std::string type = "!marble.matrix<[\"" + size + "\"], [\"" + size + "\"]>";
  return "marble.program \"N >= 2\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + weight + "\">) : " + type +
         "\n  marble.return %0 : " + type + "\n}";
}

const std::string kTransform = "phase($i * $j, N) / sqrt(N)";

std::complex<double> dft(std::int64_t i, std::int64_t j, std::int64_t size) {
  const double turns = static_cast<double>((i * j) % size) / static_cast<double>(size);
  return std::polar(1.0 / std::sqrt(static_cast<double>(size)), 2 * std::numbers::pi * turns);
}

class FourierZnTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, std::int64_t n, bool lower = false) {
    Request request;
    request.lower = lower;
    request.targets.push_back({{"N", std::to_string(n)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier.front();
  }

  // The odd transform on n = w(K) qubits, written with `rotation` (the right one where absent): its block.
  circuit::Block oddBlock(std::int64_t k, std::optional<math::XId> rotation = std::nullopt) {
    math::ExactExprs &x = MarbleDialect::of(&context_).exact();
    const math::Integer big(k);
    const auto n = static_cast<unsigned>(math::register_width(big));
    mlir::OpBuilder builder(&context_);
    circuits_ = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context_));
    builder.setInsertionPointToEnd(circuits_->getBody());
    circuit::CircuitBuilder b(builder, mlir::UnknownLoc::get(&context_), "odd");
    const mlir::Value reg = b.input(n);
    construct::fourierOddCircuit(b, x, circuit::CircuitBuilder::qubits(reg), big,
                                 rotation.value_or(construct::fourierRotation(x, *construct::fourierSuccess(x, big))));
    b.output(reg);
    std::vector<std::uint64_t> stored;
    stored.reserve(static_cast<std::size_t>(k));
    for (std::int64_t c = 0; c < k; ++c) {
      stored.push_back(static_cast<std::uint64_t>(c));
    }
    std::expected<circuit::Block, std::string> block = circuit::simulate(b.circuit(), stored);
    EXPECT_TRUE(block.has_value()) << block.error();
    return block.value_or(circuit::Block{});
  }
  static double deviation(const circuit::Block &block, std::int64_t k) {
    double worst = 0;
    for (std::int64_t i = 0; i < k; ++i) {
      for (std::int64_t j = 0; j < k; ++j) {
        worst = std::max(
            worst, std::abs(block.at(static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(j)) - dft(i, j, k)));
      }
    }
    return worst;
  }

  mlir::OwningOpRef<mlir::ModuleOp> circuits_;
};

// α = 1 and every column equal to the DFT, the circuit's T + R and qubits within the lemma's: odd and even N, the odd
// part of two to four qubits.
class FourierSizes : public FourierZnTest, public ::testing::WithParamInterface<std::int64_t> {};

TEST_P(FourierSizes, TheTransformOnEveryColumn) {
  const std::int64_t n = GetParam();
  const compiler::ResultReport h = head(program(kTransform), n);
  EXPECT_EQ(h.realization, "fourier⟨Z_N⟩");
  EXPECT_EQ(h.alpha.decimal.front(), "1.000000000");
  EXPECT_TRUE(h.efficient);
  // N = 9 (four qubits of odd part, so its columns are sampled): the columns that cover each bit of x, a padding
  // code
  const std::vector<std::uint64_t> some =
      n == 9 ? std::vector<std::uint64_t>{0, 1, 2, 4, 8, 9, 15} : std::vector<std::uint64_t>{};
  expectEncodesAt(
      program(kTransform), {{"N", n}}, {n}, {n}, [&](const Value &i, const Value &j) { return dft(i[0], j[0], n); },
      some);
}

INSTANTIATE_TEST_SUITE_P(Sizes, FourierSizes, ::testing::Values(3, 5, 6, 7, 9, 10, 12));

// The lemma is the circuit: the report's T, R, qubits and gates equal the circuit's as built, and the leaf says it is
// exact (each gadget counted at its own constant). Odd and even N, a power of 2 in the odd part's way
// (2^a ≡ 1 mod K: N = 12, 4 mod 3), a product by a unit, K = 3 with a long even part, and a large odd part whose
// rotation is the sum of a thousand terms.
class FourierCounted : public FourierZnTest, public ::testing::WithParamInterface<std::int64_t> {};

TEST_P(FourierCounted, TheLemmaIsTheCircuit) {
  Request request;
  request.targets.push_back({{"N", std::to_string(GetParam())}});
  std::optional<std::unique_ptr<Compiled>> c = compile(program(kTransform), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::Report &report = (*c)->report();
  ASSERT_EQ(report.circuits.size(), 1U);
  ASSERT_FALSE(report.circuits[0].refusal.has_value()) << report.circuits[0].refusal.value_or("");
  const compiler::ResultReport &h = report.frontier.front();
  const compiler::CircuitReport &circuit = report.circuits[0];
  EXPECT_EQ(h.realization, "fourier⟨Z_N⟩");
  EXPECT_TRUE(countsExactAtEverySize(h));
  EXPECT_EQ(std::to_string(circuit.t), h.t.at.front());
  EXPECT_EQ(std::to_string(circuit.r), h.r.at.front());
  EXPECT_EQ(std::to_string(circuit.qubits), h.qubits.at.front());
  EXPECT_EQ(std::to_string(circuit.gates), h.gates.at.front());
}

INSTANTIATE_TEST_SUITE_P(Sizes, FourierCounted,
                         ::testing::Values(3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 20, 21, 24, 28, 33, 40, 48,
                                           63, 65, 96, 100, 255, 257, 340, 1001, 1501, 3072, 20480));

// Under a branch (F + I: every gate takes the sum's control; and a sum of three) the lemma is still the circuit's: an
// exact leaf's controlled forms are exact (the compilation checks every circuit against its lemma).
TEST_F(FourierZnTest, UnderABranchOfASum) {
  const std::string type = R"(!marble.matrix<["N"], ["N"]>)";
  const auto comp = [&](const std::string &weight, int id) {
    return "  %" + std::to_string(id) + R"( = marble.comp "i", "j" (#marble.scalar<")" + weight + R"(">) : )" + type +
           "\n";
  };
  const std::string three = "marble.program \"N >= 2\" {\n" + comp(kTransform, 0) + comp("[$i == $j]", 1) +
                            comp("[$i == $j] * ($i + 1)", 2) + "  %3 = marble.add %0, %1, %2 : (" + type + ", " + type +
                            ", " + type + ") -> " + type + "\n  marble.return %3 : " + type + "\n}";
  for (const std::int64_t n : {3, 5, 6, 7, 9, 10, 12, 20, 24, 100}) {
    for (const std::string &text : {sumOf(kTransform, "[$i == $j]", R"("N")", R"("N")", "N >= 2"), three}) {
      Request request;
      request.targets.push_back({{"N", std::to_string(n)}});
      std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
      ASSERT_TRUE(c.has_value()) << n << ": " << diagnostics_;
      const compiler::Report &report = (*c)->report();
      ASSERT_EQ(report.circuits.size(), 1U);
      ASSERT_FALSE(report.circuits[0].refusal.has_value()) << report.circuits[0].refusal.value_or("");
      EXPECT_TRUE(countsExactAtEverySize(report.frontier.front())) << n << ": " << report.frontier.front().realization;
      expectCounted(report);
    }
  }
}

// The odd transform alone, every column x < K, K = 3 and 5; with the estimator's rotation wrong (no reduction of the
// success probability to 1/4: a rotation by π; or p̄ taken as 1/2) the block is not the DFT.
TEST_F(FourierZnTest, TheOddTransformAndItsNegativeControls) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  for (const std::int64_t k : {3, 5}) {
    EXPECT_LT(deviation(oddBlock(k), k), 1e-9) << k;
    EXPECT_GT(deviation(oddBlock(k, x.pi()), k), 0.1) << "no reduction, K=" << k;
    const math::XId wrong = construct::fourierRotation(x, x.number(*math::Rational::fraction(1, 2)));
    EXPECT_GT(deviation(oddBlock(k, wrong), k), 1e-3) << "p̄ = 1/2, K=" << k;
  }
}

// p̄ ≥ 4/π² > 1/4 (the nearest outcome), so that the rotation is defined, K up to 31.
TEST_F(FourierZnTest, TheSuccessProbabilityIsAboveAQuarter) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const math::XId least = x.quotient(x.number(math::Rational(4)), x.mul(x.pi(), x.pi()));
  for (std::int64_t k = 3; k <= 31; k += 2) {
    const math::XId p = *construct::fourierSuccess(x, math::Integer(k));
    EXPECT_NE(x.less(p, least), math::Truth::yes) << k;
    EXPECT_NE(x.less(x.number(math::Rational(1)), p), math::Truth::yes) << k;
  }
}

// A power of 2 through the same leaf is the QFT, counted exactly as it counts it: 3(n − 1) T and 3(n − 1)(n − 2)/2 R.
TEST_F(FourierZnTest, APowerOfTwoIsTheQft) {
  for (const std::int64_t n : {2, 4, 8, 16}) {
    const compiler::ResultReport h = head(program(kTransform), n);
    const std::int64_t bits = std::countr_zero(static_cast<std::uint64_t>(n));
    EXPECT_EQ(h.t.at.front(), std::to_string(3 * (bits - 1))) << n;
    EXPECT_EQ(h.r.at.front(), std::to_string(3 * (bits - 1) * (bits - 2) / 2)) << n;
    EXPECT_EQ(h.alpha.decimal.front(), "1.000000000");
  }
  for (const std::int64_t n : {2, 4, 8}) {
    expectEncodesAt(program(kTransform), {{"N", n}}, {n}, {n},
                    [&](const Value &i, const Value &j) { return dft(i[0], j[0], n); });
  }
}

// A literal size is the same leaf: Range 6, no parameter.
TEST_F(FourierZnTest, ALiteralSize) {
  for (const std::int64_t n : {6}) {
    const std::string text =
        "marble.program \"N >= 1\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"phase($i * $j, " +
        std::to_string(n) + ") / sqrt(" + std::to_string(n) + ")\">) : !marble.matrix<[\"" + std::to_string(n) +
        "\"], [\"" + std::to_string(n) + "\"]>\n  marble.return %0 : !marble.matrix<[\"" + std::to_string(n) +
        "\"], [\"" + std::to_string(n) + "\"]>\n}";
    EXPECT_EQ(head(text, 1).realization, "fourier⟨Z_N⟩") << n;
    expectEncodesAt(text, {{"N", 1}}, {n}, {n}, [&](const Value &i, const Value &j) { return dft(i[0], j[0], n); });
  }
}

// What it leaves to others: a modulus other than the register's size, a phase that is not a·i·j (a multiplier past 1
// is built: FourierCharactersTest).
TEST_F(FourierZnTest, WhatItLeaves) {
  EXPECT_NE(head(program("phase($i * $j, 2 * N) / sqrt(N)"), 5).realization, "fourier⟨Z_N⟩");
  EXPECT_NE(head(program("phase($i + $j, N) / sqrt(N)"), 5).realization, "fourier⟨Z_N⟩");
}

// Its costs and its compile time are polylog in N: the compilation's steps at an N of 2^120 times an odd part past 2^60
// (200 bits) and at its square (400 bits) grow with the exact arithmetic on N's bits (charged by their sizes)
// at most as the cube of the bits from N = 15, as the costs do (T + R grows as the cube of the bits); no
// circuit written.
TEST_F(FourierZnTest, CostsAtHugeSizes) {
  const auto steps = [&](const std::string &n) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"N", n}});
    std::optional<std::unique_ptr<Compiled>> c = compile(program(kTransform), request);
    EXPECT_TRUE(c.has_value()) << diagnostics_;
    const compiler::ResultReport h = (*c)->report().frontier.front();
    EXPECT_TRUE(h.efficient);
    EXPECT_EQ(h.alpha.decimal.front(), "1.000000000");
    return std::pair((*c)->work().steps, reportInteger(h.t.at.front()) + reportInteger(h.r.at.front()));
  };
  const auto small = steps("15");
  const auto big =
      steps("1329227995784915872903807060280344576000000000000000000000001"); // 2^120 times 10^21 + 1, odd part
  const auto bigger =
      steps("17668470647783843295832975007429185158274838968756189581216088597486113458317458076141205606"
            "89152000000000000000000000001");                               // its square: 400 bits
  EXPECT_LE(bigger.first - small.first, 8 * (big.first - small.first) + 2); // twice the bits, at most 2^3 the steps
  EXPECT_GT(big.second, small.second);
  EXPECT_LT(big.second, 200000000ULL); // about 12 n^3 for n = 200 bits
}

// p̄ as the sum it is: over the M outcomes' residuals r, sin²(πr/K)/(M² sin²(πr/(KM))), against the enclosure that
// defines p̄ (FourierEstimator.cpp), at K = 3 … 1023: the same ball and the same nearest double, the direct sum's
// terms at small K and Euler–Maclaurin's above.
TEST_F(FourierZnTest, TheEstimatorsSuccessIsItsSum) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  const auto q = [&](std::int64_t a, std::int64_t b) { return x.number(*math::Rational::fraction(a, b)); };
  for (const std::int64_t k : {3, 5, 7, 9, 31, 129, 1023}) {
    const auto m = static_cast<std::int64_t>(std::uint64_t{1} << math::register_width(math::Integer(k)));
    std::vector<math::XId> terms{x.number(math::Rational(1))};
    for (std::int64_t r = 1 - (m / 2); r <= m / 2; ++r) {
      if (r != 0) {
        const math::XId top = x.pow(x.sin(x.mul(q(r, k), x.pi())), x.number(math::Rational(2)));
        const math::XId bottom = x.mul(x.number(math::Rational(m * m)),
                                       x.pow(x.sin(x.mul(q(r, k * m), x.pi())), x.number(math::Rational(2))));
        terms.push_back(x.quotient(top, bottom));
      }
    }
    const math::XId sum = x.mul(q(1, k), x.add(terms));
    const math::XId defined = *construct::fourierSuccess(x, math::Integer(k));
    EXPECT_FALSE(x.rational(defined).has_value()) << k;
    const std::optional<double> a = x.nearest(sum);
    const std::optional<double> b = x.nearest(defined);
    ASSERT_TRUE(a && b) << k;
    EXPECT_EQ(*a, *b) << k;
    const std::optional<math::RealBall> lo = x.real_ball(sum);
    const std::optional<math::RealBall> hi = x.real_ball(defined);
    ASSERT_TRUE(lo && hi) << k;
    EXPECT_TRUE(lo->overlaps(*hi)) << k;
  }
}

// An odd part past the sum's every reach: p̄ is one value (its text a few nodes, not a sum over the outcomes), its
// rotation writable, at K = 2^40 − 1, 3^60 and 2^100 − 1; a compilation at K = 16383 writes its circuit, counted as
// its lemma counts it.
TEST_F(FourierZnTest, ALargeOddPartHasItsRotation) {
  math::ExactExprs &x = MarbleDialect::of(&context_).exact();
  for (const std::string k : {"1099511627775", "42391158275216203514294433201", "1267650600228229401496703205375"}) {
    const math::XId success = *construct::fourierSuccess(x, *math::Integer::from_decimal(k));
    const math::XId least = x.quotient(x.number(math::Rational(4)), x.mul(x.pi(), x.pi()));
    EXPECT_EQ(x.less(least, success), math::Truth::yes) << k;
    EXPECT_EQ(x.less(success, x.number(math::Rational(1))), math::Truth::yes) << k;
    const math::XId rotation = construct::fourierRotation(x, success);
    EXPECT_TRUE(circuit::writable(x, rotation, true)) << k;
    EXPECT_LT(x.text_size(rotation).dag, 16U) << x.text(rotation);
  }
  Request request;
  request.targets.push_back({{"N", "16383"}});
  std::optional<std::unique_ptr<Compiled>> c = compile(program(kTransform), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::Report &report = (*c)->report();
  ASSERT_EQ(report.circuits.size(), 1U);
  EXPECT_FALSE(report.circuits[0].refusal.has_value()) << report.circuits[0].refusal.value_or("");
  expectCounted(report);
  EXPECT_EQ(report.frontier.front().alpha.decimal.front(), "1.000000000");
}

// K = 1501, whose rotation a writer of exact forms in doubles could not spell (a term at the argument π/(K·M) is a
// cosine at π/2 less it): the file writes the angle's nearest double, so the size has its circuit,
// and its angles are written.
TEST_F(FourierZnTest, ASizeWhoseAngleIsIllConditioned) {
  Request request;
  request.targets.push_back({{"N", "1501"}});
  std::optional<std::unique_ptr<Compiled>> c = compile(program(kTransform), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  ASSERT_EQ((*c)->report().circuits.size(), 1U);
  ASSERT_FALSE((*c)->report().circuits[0].refusal.has_value()) << (*c)->report().circuits[0].refusal.value_or("");
  EXPECT_FALSE((*c)->failed());
  const std::expected<circuit::Qasm, std::string> qasm = circuit::emitQasm((*c)->circuits()[0]);
  ASSERT_TRUE(qasm.has_value()) << qasm.error();
  EXPECT_FALSE(qasm->angles.empty());
}

} // namespace
} // namespace marble::compile::testing
