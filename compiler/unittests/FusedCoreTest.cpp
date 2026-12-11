// The fused sum's general case (FusedCore.h): rank-one summands whose lists are
// not orthogonal, or whose shapes differ, fused at σ₁ of the sum through per-component bases and a dense core. The
// D3Q27 quadratic tensor F2 at 81√10/8 = 32.018061 (the gate's σ₁) and F3 = F2 ⊗ 1ᵀ at √27 times it,
// simulated.

#include <functional>
#include <random>

#include "CompileFixture.h"
#include "Construct/FusedSupport.h"

namespace marble::compile::testing {
namespace {

const std::vector<double> kW{0.25, 0.25, 1};
const std::vector<double> kVel{1, -1, 0};
const std::vector<double> kP{1, 2, 3};
const std::vector<double> kQ{2, -1, 1};

std::string shape(std::size_t components) {
  std::string out;
  for (std::size_t k = 0; k < components; ++k) {
    out += std::string(k == 0 ? "" : ", ") + R"("3")";
  }
  return out;
}

std::string program(const std::string &weight, std::size_t rows, std::size_t cols) {
  const std::string type = "!marble.matrix<[" + shape(rows) + "], [" + shape(cols) + "]>";
  return R"mb(marble.program "" {
    marble.table @vel : index ["3"] = ["1", "-1", "0"]
    marble.table @w : scalar ["3"] = ["1 / 4", "1 / 4", "1"]
    marble.table @p : scalar ["3"] = ["1", "2", "3"]
    marble.table @q : scalar ["3"] = ["2", "-1", "1"]
    %0 = marble.comp "a", "b" (#marble.scalar<")mb" +
         weight + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

// The D3Q27 quadratic tensor F2 (s = −3, t = 1): w(a)·(−3·(c_a·c_b₁)(c_a·c_b₂) +
// c_b₁·c_b₂).
std::string f2Weight() {
  std::string dot1;
  std::string dot2;
  std::string dot12;
  for (int k = 1; k <= 3; ++k) {
    const std::string a = "@vel[$a." + std::to_string(k) + "]";
    const std::string sep = k == 1 ? "" : " + ";
    dot1 += sep + a + " * @vel[$b." + std::to_string(k) + "]";
    dot2 += sep + a + " * @vel[$b." + std::to_string(k + 3) + "]";
    dot12 += sep + "@vel[$b." + std::to_string(k) + "] * @vel[$b." + std::to_string(k + 3) + "]";
  }
  return "@w{$a.1} * @w{$a.2} * @w{$a.3} * (-3 * (" + dot1 + ") * (" + dot2 + ") + " + dot12 + ")";
}

std::complex<double> f2(const Value &a, const Value &b) {
  double first = 0;
  double second = 0;
  double cross = 0;
  for (std::size_t k = 0; k < 3; ++k) {
    first += kVel[a[k]] * kVel[b[k]];
    second += kVel[a[k]] * kVel[b[k + 3]];
    cross += kVel[b[k]] * kVel[b[k + 3]];
  }
  return kW[a[0]] * kW[a[1]] * kW[a[2]] * (-3 * first * second + cross);
}

class FusedCoreTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text) {
    Request request;
    request.lower = false;
    request.targets.emplace_back();
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier.front();
  }
};

// F2, 27 × 729: its twelve rank-one summands (nine s-terms, three t-terms sharing the s-terms' right vectors c_a ⊗ c_a)
// fused at σ₁ = 81√10/8 exactly, where the gate's merged route reaches 32.018 and its weights route 53.5765; every
// column simulated.
TEST_F(FusedCoreTest, TheD3Q27QuadraticTensor) {
  const std::string text = program(f2Weight(), 3, 6);
  const compiler::ResultReport h = head(text);
  EXPECT_EQ(h.realization, "fused sum⟨σ₁⟩");
  EXPECT_EQ(h.alpha.expression, "81/8 * sqrt(10)");
  EXPECT_EQ(h.alpha.decimal.front(), "32.01806131");
  EXPECT_TRUE(countsExactAtEverySize(h));
  EXPECT_TRUE(h.efficient);
  expectEncodesAt(text, {}, {3, 3, 3}, {3, 3, 3, 3, 3, 3}, f2);
}

// F3 = F2 ⊗ 1ᵀ (a third velocity the weight does not read): α = √27·σ₁(F2) = 243√30/8, columns simulated; the
// Kronecker split before distribution writes it so, F2's fused core beside the unread velocity's 1ᵀ.
TEST_F(FusedCoreTest, TheTiledD3Q27QuadraticTensor) {
  const std::string text = program(f2Weight(), 3, 9);
  const compiler::ResultReport h = head(text);
  EXPECT_EQ(h.realization, "(fused sum⟨σ₁⟩ ⊗ rank one⟨uniform ⊗ uniform⟩)");
  EXPECT_TRUE(countsExactAtEverySize(h));
  EXPECT_EQ(h.alpha.expression, "243/8 * sqrt(30)");
  EXPECT_EQ(h.alpha.decimal.front(), "166.3707268");
  std::vector<std::uint64_t> columns; // F2's column codes (12 bits) above the third velocity's (6), padding among them
  for (const std::uint64_t third : {0, 1, 2, 3, 21, 42}) {
    for (const std::uint64_t pair : {0, 5, 17, 1000, 2730, 4095}) {
      columns.push_back((pair << 6U) | third);
    }
  }
  expectEncodesAt(
      text, {}, {3, 3, 3}, {3, 3, 3, 3, 3, 3, 3, 3, 3},
      [](const Value &a, const Value &b) { return f2(a, Value(b.begin(), b.begin() + 6)); }, columns);
}

// Overlapping sides: w·(w + vel)ᵀ + q·wᵀ on a.1, 1 on a.2 and a.3, split before distribution into the core on a.1 and
// the unread rows' 1; and on 27 rows (past dense's registers), the rows coupled to the sides; σ₁² of
// degree 2, exact.
TEST_F(FusedCoreTest, OverlappingSides) {
  const std::string text = program("@w{$a.1} * (@w{$b} + @vel[$b]) + @q{$a.1} * @w{$b}", 3, 1);
  const compiler::ResultReport h = head(text);
  EXPECT_EQ(h.realization, "(fused sum⟨σ₁⟩ ⊗ rank one⟨uniform ⊗ uniform⟩)");
  EXPECT_TRUE(countsExactAtEverySize(h));
  expectEncodesAt(text, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return kW[a[0]] * (kW[b[0]] + kVel[b[0]]) + kQ[a[0]] * kW[b[0]];
  });
  // with @q's (2, −1, 1) in place of @p the dense core's reduction meets entries that are exactly 0 in a tower of
  // square roots: decided by the tower's zero test (ExactTower.cpp), so the core builds
  const std::string coupled = program("@w{$a.1} * @w{$a.2} * (@w{$b} + @vel[$b]) + @q{$a.1} * @w{$a.3} * @w{$b}", 3, 1);
  const compiler::ResultReport c = head(coupled);
  EXPECT_EQ(c.realization, "fused sum⟨σ₁⟩");
  EXPECT_TRUE(countsExactAtEverySize(c));
  expectEncodesAt(coupled, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return kW[a[0]] * kW[a[1]] * (kW[b[0]] + kVel[b[0]]) + kQ[a[0]] * kW[a[2]] * kW[b[0]];
  });
}

// Neighbours: other coupled sums whose core's reduction meets exact zeros in a tower of square roots;
// each is the fused sum at σ₁ (a certified A ≥ σ₁ where σ₁² has no exact degree), exact, and its circuit simulated.
TEST_F(FusedCoreTest, CoupledSidesWithTowersOfRoots) {
  const std::vector<std::pair<std::string, std::function<std::complex<double>(const Value &, const Value &)>>> cases{
      {"@q{$a.1} * @w{$a.2} * @w{$b} + @w{$a.1} * @q{$a.3} * (@w{$b} + @vel[$b])",
       [](const Value &a, const Value &b) -> std::complex<double> {
         return kQ[a[0]] * kW[a[1]] * kW[b[0]] + kW[a[0]] * kQ[a[2]] * (kW[b[0]] + kVel[b[0]]);
       }},
      {"@w{$a.1} * @q{$a.2} * (@w{$b} + @vel[$b]) + @q{$a.1} * @w{$a.2} * @vel[$b]",
       [](const Value &a, const Value &b) -> std::complex<double> {
         return kW[a[0]] * kQ[a[1]] * (kW[b[0]] + kVel[b[0]]) + kQ[a[0]] * kW[a[1]] * kVel[b[0]];
       }},
  };
  for (const auto &[weight, matrix] : cases) {
    const std::string text = program(weight, 3, 1);
    const compiler::ResultReport h = head(text);
    EXPECT_TRUE(countsExactAtEverySize(h)) << h.realization;
    EXPECT_NE(h.realization.find("fused sum"), std::string::npos) << h.realization;
    expectEncodesAt(text, {}, {3, 3, 3}, {3}, matrix);
  }
}

// Three summands in general position: σ₁² a root of an irreducible cubic, so α is a certified rational A ≥ σ₁
// (Spectral.h), and the circuit encodes the sum at that A exactly.
// Split before distribution, the 3 × 3 core is dense's at its bound beside the unread rows' 1; on 27 rows coupled to
// the sides, the fused core's.
TEST_F(FusedCoreTest, GeneralPositionBound) {
  const std::string text = program("@p{$a.1} * @w{$b} + @q{$a.1} * @p{$b} + @w{$a.1} * @q{$b}", 3, 1);
  const compiler::ResultReport h = head(text);
  EXPECT_EQ(h.realization, "(dense⟨A ≥ σ₁⟩ ⊗ rank one⟨uniform ⊗ uniform⟩)");
  EXPECT_TRUE(countsExactAtEverySize(h));
  expectEncodesAt(text, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return kP[a[0]] * kW[b[0]] + kQ[a[0]] * kP[b[0]] + kW[a[0]] * kQ[b[0]];
  });
  const std::string coupled =
      program("@p{$a.1} * @w{$a.2} * @w{$b} + @q{$a.1} * @p{$a.3} * @p{$b} + @w{$a.1} * @q{$a.2} * @q{$b}", 3, 1);
  const compiler::ResultReport c = head(coupled);
  EXPECT_EQ(c.realization, "fused sum⟨A ≥ σ₁⟩");
  EXPECT_TRUE(countsExactAtEverySize(c));
  expectEncodesAt(coupled, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return kP[a[0]] * kW[a[1]] * kW[b[0]] + kQ[a[0]] * kP[a[2]] * kP[b[0]] + kW[a[0]] * kQ[a[1]] * kQ[b[0]];
  });
}

// Rectangular with orthogonal lists (27 × 9 is not case (a), whose keys need one shape): w⊗w⊗w·1ᵀ and
// (w∘vel)⊗w⊗w·(vel ⊗ vel)ᵀ, at the larger summand's norm.
TEST_F(FusedCoreTest, RectangularOrthogonal) {
  const std::string text = program("@w{$a.1} * @w{$a.2} * @w{$a.3} * (1 + @vel[$a.1] * @vel[$b.1] * @vel[$b.2])", 3, 2);
  const compiler::ResultReport h = head(text);
  // split before distribution: the core on a.1, b.1, b.2 beside a.2's and a.3's weights
  EXPECT_EQ(h.realization, "((fused sum⟨σ₁⟩ ⊗ rank one⟨table ⊗ uniform⟩) ⊗ rank one⟨table ⊗ uniform⟩)");
  EXPECT_TRUE(countsExactAtEverySize(h));
  EXPECT_EQ(h.alpha.expression, "81/32 * sqrt(2)"); // ‖w‖³·‖1⊗1‖ = (3/(2√2))³·3
  expectEncodesAt(text, {}, {3, 3, 3}, {3, 3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return kW[a[0]] * kW[a[1]] * kW[a[2]] * (1 + kVel[a[0]] * kVel[b[0]] * kVel[b[1]]);
  });
}

// A scale that is not rational (im) keeps the general route out: the sum is still encoded, by another realization.
TEST_F(FusedCoreTest, ComplexScaleElsewhere) {
  const std::string text = program("@w{$a.1} * @vel[$b] + im * @q{$a.1} * @w{$b}", 3, 1);
  const compiler::ResultReport h = head(text);
  EXPECT_EQ(h.realization.find("fused sum⟨σ₁⟩"), std::string::npos) << h.realization;
  expectEncodesAt(text, {}, {3, 3, 3}, {3}, [](const Value &a, const Value &b) -> std::complex<double> {
    return kW[a[0]] * kVel[b[0]] + std::complex<double>(0, 1) * kQ[a[0]] * kW[b[0]];
  });
}

// The compression: on every register up to 8 bits and random supports, the flips are a permutation of the codes that
// takes the i-th support code to i, each flip moving no code already placed (every code it passes is above its target).
TEST(FusedCompression, PlacesEachCode) {
  std::mt19937_64 random(7); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  for (unsigned width = 0; width <= 8; ++width) {
    const std::uint64_t size = std::uint64_t{1} << width;
    for (int trial = 0; trial < 20; ++trial) {
      std::vector<std::uint64_t> codes;
      for (std::uint64_t c = 0; c < size; ++c) {
        if (random() % 3 == 0 || (trial == 0 && c + 1 == size)) {
          codes.push_back(c);
        }
      }
      std::vector<std::uint64_t> where(size); // where each code's amplitude now sits
      std::ranges::iota(where, 0);
      std::vector<std::uint64_t> at(size); // the code now at each place
      std::ranges::iota(at, 0);
      std::size_t placed = 0;
      for (const construct::Flip &f : construct::compression(codes, width)) {
        const std::uint64_t other = f.at ^ (std::uint64_t{1} << f.bit);
        ASSERT_LT(f.bit, width);
        EXPECT_GE(std::min(f.at, other), placed) << "a placed code moved";
        std::swap(at[f.at], at[other]);
        where[at[f.at]] = f.at;
        where[at[other]] = other;
        while (placed < codes.size() && where[codes[placed]] == placed) {
          ++placed;
        }
      }
      for (std::size_t i = 0; i < codes.size(); ++i) {
        EXPECT_EQ(where[codes[i]], i) << "width " << width << " trial " << trial;
      }
    }
  }
}

} // namespace
} // namespace marble::compile::testing
