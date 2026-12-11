// Weights that depend on the index on an anchored family: Σ_p w(p)·P_p with w a periodic table read at the index, a
// modular hash of it, a sign or an indicator, or a weight of two indices, each circuit simulated against the operator
// written by hand, α = Σ|w|, and the work the same at every size.

#include <bit>

#include "AnchoredFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

constexpr std::array<double, 10> kField{0.31, -0.72, 0.15, 0.94, -0.48, 0.66, -0.09, 0.53, -0.87, 0.24};
const char *const kTable =
    "  marble.table @hz : scalar [\"10\"] = [\"0.31\", \"-0.72\", \"0.15\", \"0.94\", \"-0.48\", \"0.66\", \"-0.09\", "
    "\"0.53\", \"-0.87\", \"0.24\"]\n";

double hash(std::int64_t p) { return (static_cast<double>((137 * p * p + 59 * p + 11) % 101) / 101.0) - 0.5; }

// Σ_p w(p) Z_p
std::string field(const std::string &weight, const std::string &decls) {
  Program p("n >= 1", "2 ^ n", decls);
  return p.finish(p.sum("p", "n", [&] { return p.scale(weight, p.comp(pauliZ("$p"))); }));
}

Matrix diagonal(const std::function<double(std::int64_t)> &w, std::int64_t n) {
  return [=](const Value &row, const Value &col) -> std::complex<double> {
    if (row[0] != col[0]) {
      return 0.0;
    }
    double total = 0;
    for (std::int64_t p = 0; p < n; ++p) {
      total += w(p) * zOf(col[0], p);
    }
    return total;
  };
}

double total(const std::function<double(std::int64_t)> &w, std::int64_t n) {
  double sum = 0;
  for (std::int64_t p = 0; p < n; ++p) {
    sum += std::abs(w(p));
  }
  return sum;
}

// hz[p mod 10] Z_p: α = Σ|hz|, the circuit the operator, on the words route
TEST_F(AnchoredTest, APeriodicTableOnTheSites) {
  const auto w = [](std::int64_t p) { return kField[static_cast<std::size_t>(p % 10)]; };
  const std::string text = field("@hz{$p mod 10}", kTable);
  for (const std::int64_t n : {1, 2, 3, 4, 5}) {
    const std::optional<compiler::ResultReport> r = expectOperator(text, {{"n", n}}, pow2(n), diagonal(w, n));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), total(w, n), 1e-8) << "n = " << n;
    EXPECT_NE(r->realization.find("Pauli words"), std::string::npos) << r->realization;
  }
}

// an extent is at least 1 at every target (Range (n − 1) at n = 1 is outside the domain), so the sign pass's
// Π e − 1 ANDs and the tables' 2^W entries are never those of an empty family: the program is refused before the leaf
TEST_F(AnchoredTest, AnExtentOfZeroIsOutsideTheDomain) {
  for (const bool weighted : {true, false}) {
    Program p("n >= 1", "2 ^ n", kTable);
    const std::string text = p.finish(p.sum("k", "n - 1", [&] {
      return weighted ? p.scale("@hz{$k mod 10}", p.comp(pauliZ("$k"))) : p.comp(pauliZ("$k"));
    }));
    Request request;
    request.lower = false;
    request.targets.push_back({{"n", "1"}});
    EXPECT_TRUE(mlir::failed(compile(text, request))) << "weighted: " << weighted;
    EXPECT_NE(diagnostics_.find("a size is at least 1"), std::string::npos) << diagnostics_;
  }
}

// past one period of the table: α = Σ|hz| over the 100 index values, and the weight at every value is its own
TEST_F(AnchoredTest, AWeightOverMoreIndexValuesThanTheTable) {
  const auto w = [](std::int64_t p) { return kField[static_cast<std::size_t>(p % 10)]; };
  const std::string text = field("@hz{$p mod 10}", kTable);
  expectAlpha(text, {{"n", "100"}}, 49.9);
  expectAlpha(text, {{"n", "13"}}, total(w, 13));
}

// the modular hash ((137p² + 59p + 11) mod 101)/101 − 1/2, a formula of the index: negative at some of its values
TEST_F(AnchoredTest, AModularHashOfTheIndex) {
  const std::string text = field("(((137 * $p * $p + 59 * $p + 11) mod 101) / 101 - 1/2)", "");
  for (const std::int64_t n : {2, 3, 5}) {
    const std::optional<compiler::ResultReport> r = expectOperator(text, {{"n", n}}, pow2(n), diagonal(hash, n));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NE(r->realization.find("Pauli words"), std::string::npos) << r->realization;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), total(hash, n), 1e-8) << "n = " << n;
  }
  expectAlpha(text, {{"n", "100"}}, total(hash, 100));
}

// a weight negative at no index value, a weight that is 0 at an index value, and one that is a polynomial (p + 1)
TEST_F(AnchoredTest, WeightsOfOneSign) {
  const auto w = [](std::int64_t p) { return static_cast<double>(p + 1); };
  const std::string text = field("($p + 1)", "");
  for (const std::int64_t n : {1, 3, 4}) {
    expectOperator(text, {{"n", n}}, pow2(n), diagonal(w, n));
  }
  expectAlpha(text, {{"n", "6"}}, 21.0);
  const auto zero = [](std::int64_t p) { return static_cast<double>(p % 2); };
  expectOperator(field("($p mod 2)", ""), {{"n", 3}}, pow2(3), diagonal(zero, 3));
}

// a weight periodic from a threshold on (AnchoredWeight.cpp's eventuallyPeriodic): the sign (−1)^p (period 2, threshold
// 0) on the words route, its circuit the operator at several sizes, α = Σ|w| = n exactly; at n = 1000 too, priced
// without visiting a value of p. (In one index a bracket is read into intervals before the family sees it; the
// indicator [x == 0] on two indices, and the sign (−1)^(x + y), are tests/test_anchored_complications.py's.)
TEST_F(AnchoredTest, ASignWeightPeriodicInItsIndex) {
  const auto w = [](std::int64_t q) { return q % 2 == 0 ? 1.0 : -1.0; };
  const std::string text = field("(-1) ^ $p", "");
  const Choose words =
      [](const std::vector<compiler::ResultReport> &frontier) -> std::optional<compiler::ResultReport> {
    for (const compiler::ResultReport &r : frontier) {
      if (r.realization == "anchored⟨Pauli words⟩") {
        return r;
      }
    }
    return std::nullopt;
  };
  for (const std::int64_t n : {2, 3, 4}) {
    const std::optional<compiler::ResultReport> r =
        expectMember(text, {{"n", n}}, "anchored⟨", words, pow2(n), diagonal(w, n));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), total(w, n), 1e-8) << "n = " << n;
  }
  const std::optional<compiler::ResultReport> large = words(frontierAt(text, {{"n", "1000"}}));
  ASSERT_TRUE(large.has_value());
  EXPECT_NEAR(reportDecimal(large->alpha.decimal.front()), 1000.0, 1e-6);
}

// A weighted words leaf on shifted registers as one summand of a sum, beside Z(0): the sum runs it under a branch
// control that is off on Z(0)'s branch, where the leaf must be the identity on every qubit it touches, its index
// registers included (they are prepared and unprepared there too). A table shift of entries of one sign, (0, 1), at
// extents that are a power of 2 (its cheap form) and that are not, a constant shift, and two shifted registers; each
// circuit, every column, the operator derived by hand.
namespace summand {
// γ0(p)|j⟩ = (−1)^parity(j below p) |j ⊕ 2^p⟩, γ1(p) the same times i where bit p of j is 0, −i where it is 1
std::pair<std::int64_t, std::complex<double>> gamma(std::int64_t j, std::int64_t p, bool one) {
  const auto bits = static_cast<std::uint64_t>(j);
  const std::uint64_t mode = std::uint64_t{1} << static_cast<std::uint64_t>(p);
  std::complex<double> phase = (std::popcount(bits & (mode - 1)) % 2 == 0) ? 1.0 : -1.0;
  if (one) {
    phase *= bitOf(j, p) ? std::complex<double>(0, -1) : std::complex<double>(0, 1);
  }
  return {static_cast<std::int64_t>(bits ^ mode), phase};
}
} // namespace summand

TEST_F(AnchoredTest, AWeightedShiftedLeafIsTheIdentityWhereItsControlIsOff) {
  const std::string zbelow = "(-1) ^ parity($j & (1 << MODE) - 1) * [$i == $j]";
  const auto at = [](const std::string &s, const std::string &p) {
    std::string out = s;
    for (std::size_t k = out.find("MODE"); k != std::string::npos; k = out.find("MODE")) {
      out.replace(k, 4, p);
    }
    return out;
  };
  // Σ_x Σ_d (x + 1) γ0((x + h[d]) mod n) + Z(0), h = (0, 1)
  Program table("n >= 2", "2 ^ n", "  marble.table @h : index [\"2\"] = [\"0\", \"1\"]\n");
  const std::string tableText = table.finish(table.add(
      {table.sum("x", "n",
                 [&] {
                   return table.sum("d", "2", [&] {
                     const std::string p = "(($x + @h[$d]) mod n)";
                     return table.scale("$x + 1", table.matmul({table.comp(at(zbelow, p)), table.comp(pauliX(p))}));
                   });
                 }),
       table.comp(pauliZ("0"))}));
  // Σ_x (x + 1) γ0((x + 1) mod n) + Z(0)
  Program constant("n >= 2", "2 ^ n");
  const std::string constantText = constant.finish(constant.add(
      {constant.sum("x", "n",
                    [&] {
                      const std::string p = "(($x + 1) mod n)";
                      return constant.scale("$x + 1",
                                            constant.matmul({constant.comp(at(zbelow, p)), constant.comp(pauliX(p))}));
                    }),
       constant.comp(pauliZ("0"))}));
  // Σ_x Σ_y (1 + [x == 0] + 2 [y == 0]) γ1((y + 1) mod 2) γ0((x + 1) mod n) + Z(0)
  Program two("n >= 2", "2 ^ n");
  const std::string twoText =
      two.finish(two.add({two.sum("x", "n",
                                  [&] {
                                    return two.sum("y", "2", [&] {
                                      const std::string p = "(($x + 1) mod n)";
                                      const std::string q = "(($y + 1) mod 2)";
                                      return two.scale("1 + [$x == 0] + 2 * [$y == 0]",
                                                       two.matmul({two.comp(at(zbelow, q)), two.comp(pauliY(q)),
                                                                   two.comp(at(zbelow, p)), two.comp(pauliX(p))}));
                                    });
                                  }),
                          two.comp(pauliZ("0"))}));
  const auto oracle = [](int kind, std::int64_t n) -> Matrix {
    return [=](const Value &row, const Value &col) -> std::complex<double> {
      std::complex<double> total = row[0] == col[0] ? zOf(col[0], 0) : 0.0;
      for (std::int64_t x = 0; x < n; ++x) {
        if (kind == 2) {
          for (std::int64_t y = 0; y < 2; ++y) {
            const auto [k, a] = summand::gamma(col[0], (x + 1) % n, false);
            const auto [i, b] = summand::gamma(k, (y + 1) % 2, true);
            const double w = 1.0 + (x == 0 ? 1.0 : 0.0) + (y == 0 ? 2.0 : 0.0);
            total += i == row[0] ? w * a * b : 0.0;
          }
          continue;
        }
        for (const std::int64_t shift : kind == 0 ? std::vector<std::int64_t>{0, 1} : std::vector<std::int64_t>{1}) {
          const auto [i, a] = summand::gamma(col[0], (x + shift) % n, false);
          total += i == row[0] ? static_cast<double>(x + 1) * a : 0.0;
        }
      }
      return total;
    };
  };
  for (const std::int64_t n : {2, 3, 4}) { // a table at extents 2 and 4 (its cheap form) and 3 (one iteration)
    expectOperator(tableText, {{"n", n}}, pow2(n), oracle(0, n));
  }
  for (const std::int64_t n : {2, 3}) {
    expectOperator(constantText, {{"n", n}}, pow2(n), oracle(1, n));
    expectOperator(twoText, {{"n", n}}, pow2(n), oracle(2, n));
  }
}

// two monomials of one weight: w(p)·(X_p + Z_p), the choice between them under the weights' state
TEST_F(AnchoredTest, TwoWordsOfOneWeight) {
  Program p("n >= 1", "2 ^ n", kTable);
  const std::string text = p.finish(p.sum("p", "n", [&] {
    return p.scale("@hz{$p mod 10}", p.add({p.scale("2", p.comp(pauliX("$p"))), p.comp(pauliZ("$p"))}));
  }));
  for (const std::int64_t n : {2, 3, 4}) {
    expectOperator(text, {{"n", n}}, pow2(n), [=](const Value &row, const Value &col) -> std::complex<double> {
      std::complex<double> sum = 0;
      for (std::int64_t q = 0; q < n; ++q) {
        const double w = kField[static_cast<std::size_t>(q % 10)];
        if (row[0] == bitxor(col[0], pow2(q))) {
          sum += 2 * w;
        }
        if (row[0] == col[0]) {
          sum += w * zOf(col[0], q);
        }
      }
      return sum;
    });
    // the weighted dense window takes the 2 × 2 core [[1, 2], [2, −1]]'s own α = √5 per unit weight, below the
    // two words' 3
    double alpha = 0;
    for (std::int64_t q = 0; q < n; ++q) {
      alpha += std::sqrt(5.0) * std::abs(kField[static_cast<std::size_t>(q % 10)]);
    }
    expectAlpha(text, {{"n", std::to_string(n)}}, alpha);
  }
}

// a weight of two indices over constant extents (a few terms whatever n is): Σ_(k < 2, l < 3) (k − l)·Z_k, the joint
// register of both
TEST_F(AnchoredTest, AWeightOfTwoIndicesOfConstantExtents) {
  Program p("n >= 3", "2 ^ n");
  const std::string text = p.finish(
      p.sum("k", "2", [&] { return p.sum("l", "3", [&] { return p.scale("($k - $l)", p.comp(pauliZ("$k"))); }); }));
  for (const std::int64_t n : {3, 4}) {
    const std::optional<compiler::ResultReport> r =
        expectOperator(text, {{"n", n}}, pow2(n), [=](const Value &row, const Value &col) -> std::complex<double> {
          if (row[0] != col[0]) {
            return 0.0;
          }
          double sum = 0;
          for (std::int64_t k = 0; k < 2; ++k) {
            for (std::int64_t l = 0; l < 3; ++l) {
              sum += static_cast<double>(k - l) * zOf(col[0], k);
            }
          }
          return sum;
        });
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), 5.0, 1e-8) << "n = " << n; // (0 + 1 + 2) + (1 + 0 + 1)
    EXPECT_NE(r->realization.find("Pauli words"), std::string::npos) << r->realization;
  }
}

// a weight of two indices over extents that grow with n has a total of n² terms: the leaf is not made (the loader's
// stays), where a polynomial of one index is a Faulhaber sum and a periodic one a period and a remainder
TEST_F(AnchoredTest, WidePlanLimitsKeepAnchoredWeights) {
  Program p("n >= 3", "2 ^ n");
  const std::string twoIndices = p.finish(
      p.sum("k", "2", [&] { return p.sum("l", "3", [&] { return p.scale("($k - $l)", p.comp(pauliZ("$k"))); }); }));
  const std::string periodic = field("(-1) ^ $p", "");
  const auto maximum = math::knob(math::Knob::construction_plan_size).maximum;
  for (const auto limit : {maximum - 1, maximum, std::uint64_t{1} << 63U, UINT64_MAX}) {
    SCOPED_TRACE(limit);
    budget_.construction_plan_size = limit;
    EXPECT_NEAR(alphaOf(frontierAt(periodic, {{"n", "4"}}), "anchored⟨Pauli words⟩"), 4.0, 1e-8);
    EXPECT_NEAR(alphaOf(frontierAt(twoIndices, {{"n", "4"}}), "anchored⟨Pauli words⟩"), 5.0, 1e-8);
  }
}

TEST_F(AnchoredTest, AWeightOfTwoGrowingIndicesIsDeclined) {
  Program p("n >= 1", "2 ^ n");
  const std::string text = p.finish(
      p.sum("k", "n", [&] { return p.sum("l", "n", [&] { return p.scale("($k - $l)", p.comp(pauliZ("$k"))); }); }));
  for (const compiler::ResultReport &r : frontierAt(text, {{"n", "4"}})) {
    EXPECT_EQ(r.realization.find("anchored"), std::string::npos) << r.realization;
  }
}

// a polynomial weight with a coefficient of no decided sign is no weight of this kind (Faulhaber needs the sign)
TEST_F(AnchoredTest, APolynomialOfNoDecidedSignIsDeclined) {
  const std::string text = field("(5 - $p)", "");
  for (const compiler::ResultReport &r : frontierAt(text, {{"n", "9"}})) {
    EXPECT_EQ(r.realization.find("anchored"), std::string::npos) << r.realization;
  }
}

// every weight 0 at the size: α = 0, the circuit still the (zero) operator
TEST_F(AnchoredTest, EveryWeightZero) {
  const std::string text = field("($p mod 2)", "");
  const std::optional<compiler::ResultReport> r =
      expectOperator(text, {{"n", 1}}, 2, [](const Value &, const Value &) -> std::complex<double> { return 0.0; });
  ASSERT_TRUE(r.has_value()) << diagnostics_;
  EXPECT_EQ(reportDecimal(r->alpha.decimal.front()), 0.0);
}

// past one period of the table (n = 11, 12: the (E div M) factor is 1): columns of the circuit against the operator
TEST_F(AnchoredTest, PastOnePeriodOfTheTable) {
  const auto w = [](std::int64_t p) { return kField[static_cast<std::size_t>(p % 10)]; };
  const std::string text = field("@hz{$p mod 10}", kTable);
  for (const std::int64_t n : {11, 12}) {
    const std::optional<compiler::ResultReport> r =
        expectOperator(text, {{"n", n}}, pow2(n), diagonal(w, n), {0, 1, 1025, 2047});
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), total(w, n), 1e-8) << "n = " << n;
  }
}

// the compile of a polynomial weight at 2^100 index values reads no value: α = Σ (p + 1) = E(E + 1)/2, and the work is
// the same
TEST_F(AnchoredTest, APolynomialWeightAtEverySize) {
  const std::string text = field("($p + 1)", "");
  ASSERT_TRUE(report(text, {{"n", "100"}}).has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  const std::optional<compiler::ResultReport> big = report(text, {{"n", "1267650600228229401496703205376"}});
  ASSERT_TRUE(big.has_value()) << diagnostics_;
  EXPECT_NEAR(reportDecimal(big->alpha.decimal.front()) / 8.0341e59, 1.0, 1e-4); // 2^100 (2^100 + 1)/2
  expectWorkAsSmall(smallWork);
}

// a const beside a weight (c·(p + 1), c a const, which may be complex) is the coefficient's and the weight p + 1 stays
// real: the words route, α = |c|·Σ (p + 1) = n(n + 1) at c = 2, the circuit the operator
TEST_F(AnchoredTest, AConstBesideAWeightIsTheCoefficients) {
  Program p("n >= 1", "2 ^ n", "  marble.const @c\n");
  const std::string text = p.finish(p.sum("p", "n", [&] { return p.scale("@c * ($p + 1)", p.comp(pauliZ("$p"))); }));
  consts_ = {{"c", "2"}};
  const auto w = [](std::int64_t q) { return 2.0 * static_cast<double>(q + 1); };
  for (const std::int64_t n : {1, 2, 3}) {
    const std::optional<compiler::ResultReport> r = expectOperator(text, {{"n", n}}, pow2(n), diagonal(w, n));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), static_cast<double>(n * (n + 1)), 1e-8) << "n = " << n;
    EXPECT_NE(r->realization.find("Pauli words"), std::string::npos) << r->realization;
  }
}

// the work of the compile is the same at 100 and 1000 index values
TEST_F(AnchoredTest, TheWeightedFamilysWorkIsTheSameAtEverySize) {
  const std::string text = field("@hz{$p mod 10}", kTable);
  ASSERT_TRUE(report(text, {{"n", "100"}}).has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  ASSERT_TRUE(report(text, {{"n", "1000"}}).has_value()) << diagnostics_;
  expectWorkAsSmall(smallWork);
}

} // namespace
} // namespace marble::compile::testing
