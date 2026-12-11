// Anchored families and local pieces (Construct/Anchored.h): the 1D TFIM ring at √(J² + h²)·n, the
// 2D TFIM torus, the TASEP ring's bond operator, each circuit simulated against the operator written by hand.

#include "AnchoredFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// −J Σ_k Z_k Z_(k+1 mod n) − h Σ_k X_k, as the program writes it: the sum of the two terms under one Σ.
std::string ring() {
  Program p("n >= 3", "2 ^ n", "  marble.const @J\n  marble.const @h\n");
  const std::string result = p.sum("k", "n", [&] {
    const std::string zz = p.matmul({p.comp(pauliZ("$k")), p.comp(pauliZ("($k + 1) mod n"))});
    return p.add({p.scale("-@J", zz), p.scale("-@h", p.comp(pauliX("$k")))});
  });
  return p.finish(result);
}

// the torus, spin x * L + y: −J Σ over the bonds Z Z − h Σ X
std::string torus() {
  Program p("L >= 2", "2 ^ (L * L)", "  marble.const @J\n  marble.const @h\n");
  const std::string s = "$x * L + $y";
  const std::string right = "(($x + 1) mod L * L) + $y";
  const std::string up = "$x * L + (($y + 1) mod L)";
  const std::string result = p.sum("x", "L", [&] {
    return p.sum("y", "L", [&] {
      const std::string bonds = p.add(
          {p.matmul({p.comp(pauliZ(s)), p.comp(pauliZ(right))}), p.matmul({p.comp(pauliZ(s)), p.comp(pauliZ(up))})});
      return p.add({p.scale("-@J", bonds), p.scale("-@h", p.comp(pauliX(s)))});
    });
  });
  return p.finish(result);
}

// the TASEP ring as the program writes it: one comprehension, the scalar sum over the bonds its body
std::string tasep() {
  Program p("L >= 3", "2 ^ L", "  marble.const @p\n");
  const std::string hop = "$j >> $1 & 1 == 1 and $j >> ($1 + 1) mod L & 1 == 0";
  const std::string flip = "[$i == $j xor 1 << $1 xor 1 << ($1 + 1) mod L] - [$i == $j]";
  return p.finish(p.comp("sum $1 : Range L. @p * [" + hop + "] * (" + flip + ")"));
}

// the same operator after normalization split it: the hops (a flip after the bond's predicate) and the outflow diagonal
// (a scalar sum times the identity) as separate summands; merged per bond again, the hops' sum and the outflow are one
// family
std::string tasepSplit() {
  Program p("L >= 3", "2 ^ L", "  marble.const @p\n");
  const std::string hop = "[$j >> $k & 1 == 1] * [$j >> ($k + 1) mod L & 1 == 0] * [$i == $j]";
  const std::string hops = p.sum(
      "k", "L", [&] { return p.matmul({p.comp("[$i == $j xor 1 << $k xor 1 << ($k + 1) mod L]"), p.comp(hop)}); });
  const std::string outflow =
      p.comp("(sum $1 : Range L. [$j >> $1 & 1 == 1] * [$j >> ($1 + 1) mod L & 1 == 0]) * [$i == $j]");
  return p.finish(p.add({p.scale("@p", hops), p.scale("-@p", outflow)}));
}

// Σ_(k, d) i·Z_k X_(k + δ_d) + ½ X_k Z_(k + δ_d), δ = (1, −1): two Pauli words over one tuple of indices (the choice
// between them under the sum's tree), a shift of the register by a table (the complex coefficient keeps the dense route
// out)
std::string twoWords() {
  Program p("n >= 3", "2 ^ n", "  marble.table @dx : index [\"2\"] = [\"1\", \"-1\"]\n");
  const std::string there = "($k + @dx[$d]) mod n";
  const std::string result = p.sum("k", "n", [&] {
    return p.sum("d", "2", [&] {
      return p.add({p.scale("im", p.matmul({p.comp(pauliZ("$k")), p.comp(pauliX(there))})),
                    p.scale("1/2", p.matmul({p.comp(pauliX("$k")), p.comp(pauliZ(there))}))});
    });
  });
  return p.finish(result);
}

TEST_F(AnchoredTest, TwoWordsAndATable) {
  for (const std::int64_t n : {3, 4, 5}) {
    const std::optional<compiler::ResultReport> r = expectOperator(
        twoWords(), {{"n", n}}, pow2(n), [=](const Value &row, const Value &col) -> std::complex<double> {
          std::complex<double> total = 0;
          for (std::int64_t k = 0; k < n; ++k) {
            for (const std::int64_t delta : {1, -1}) {
              const std::int64_t q = (k + delta + n) % n;
              const std::int64_t flipped = bitxor(col[0], pow2(q)); // X_q first, then Z_k
              if (row[0] == flipped) {
                total += std::complex<double>(0, 1) * zOf(flipped, k);
              }
              if (row[0] == bitxor(col[0], pow2(k))) { // Z_q first, then X_k
                total += 0.5 * zOf(col[0], q);
              }
            }
          }
          return total;
        });
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), 3.0 * static_cast<double>(n), 1e-8) << "n = " << n;
    EXPECT_NE(r->realization.find("Pauli words"), std::string::npos) << r->realization;
  }
}

// the earlier-qubit sign below each position, Σ_k (−1)^parity(j & (2^k − 1)): a tail with no gate at the anchor (the
// words route alone)
TEST_F(AnchoredTest, PrefixParities) {
  Program p("n >= 2", "2 ^ n");
  const std::string result = p.sum("k", "n", [&] { return p.comp("(-1) ^ parity($j & (1 << $k) - 1) * [$i == $j]"); });
  const std::string text = p.finish(result);
  for (const std::int64_t n : {2, 3, 5}) {
    const std::optional<compiler::ResultReport> r =
        expectOperator(text, {{"n", n}}, pow2(n), [=](const Value &row, const Value &col) -> std::complex<double> {
          if (row[0] != col[0]) {
            return 0.0;
          }
          double total = 0;
          for (std::int64_t k = 0; k < n; ++k) {
            total +=
                std::popcount(static_cast<std::uint64_t>(col[0]) & static_cast<std::uint64_t>(pow2(k) - 1)) % 2 == 0
                    ? 1.0
                    : -1.0;
          }
          return total;
        });
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), static_cast<double>(n), 1e-8);
  }
}

// a coupling that is 0 leaves the other term: α = n·|h| (J = 0) or n·|J| (h = 0), the circuit still the operator
TEST_F(AnchoredTest, ACouplingOfZero) {
  for (const auto &[j, h] : std::vector<std::pair<std::string, std::string>>{{"0", "2"}, {"3", "0"}}) {
    consts_ = {{"J", j}, {"h", h}};
    const double jv = reportDecimal(j);
    const double hv = reportDecimal(h);
    const std::optional<compiler::ResultReport> r =
        expectOperator(ring(), {{"n", 4}}, 16, [=](const Value &row, const Value &col) -> std::complex<double> {
          if (row[0] == col[0]) {
            double d = 0;
            for (std::int64_t k = 0; k < 4; ++k) {
              d -= jv * zOf(col[0], k) * zOf(col[0], (k + 1) % 4);
            }
            return d;
          }
          return std::popcount(static_cast<std::uint64_t>(bitxor(row[0], col[0]))) == 1 ? -hv : 0.0;
        });
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), 4 * std::max(std::abs(jv), std::abs(hv)), 1e-8);
  }
}

TEST_F(AnchoredTest, TfimRing) {
  for (const auto &[j, h] : std::vector<std::pair<std::string, std::string>>{{"1", "1"}, {"1", "2"}, {"3", "1/2"}}) {
    consts_ = {{"J", j}, {"h", h}};
    const double jv = reportDecimal(j);
    const double hv = h == "1/2" ? 0.5 : reportDecimal(h);
    for (const std::int64_t n : {3, 4}) {
      const std::optional<compiler::ResultReport> r =
          expectOperator(ring(), {{"n", n}}, pow2(n), [=](const Value &row, const Value &col) -> std::complex<double> {
            const std::int64_t c = col[0];
            double diagonal = 0;
            for (std::int64_t k = 0; k < n; ++k) {
              diagonal -= jv * zOf(c, k) * zOf(c, (k + 1) % n);
            }
            if (row[0] == c) {
              return diagonal;
            }
            return std::popcount(static_cast<std::uint64_t>(bitxor(row[0], c))) == 1 ? -hv : 0.0;
          });
      ASSERT_TRUE(r.has_value()) << diagnostics_;
      EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), static_cast<double>(n) * std::sqrt((jv * jv) + (hv * hv)),
                  1e-8)
          << "J = " << j << ", h = " << h << ", n = " << n;
    }
  }
}

TEST_F(AnchoredTest, TheRingsWorkIsTheSameAtEverySize) {
  consts_ = {{"J", "1"}, {"h", "1"}};
  const std::optional<compiler::ResultReport> small = report(ring(), {{"n", "100"}});
  ASSERT_TRUE(small.has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  const std::optional<compiler::ResultReport> big = report(ring(), {{"n", "1000"}});
  ASSERT_TRUE(big.has_value()) << diagnostics_;
  EXPECT_NEAR(reportDecimal(big->alpha.decimal.front()), 1000 * std::sqrt(2.0), 1e-6);
  expectWorkAsSmall(smallWork);
}

// 2L²·√(J² + h²/4): 35.7770876 at L = 4, J = h = 1 and 58.2809737 at h = 3.04438, the window of a site and two of its
// neighbours; the bonds shared by two windows (reindexed) are lower still, at more rotations
TEST_F(AnchoredTest, TfimTorus) {
  for (const auto &[h, plain] :
       std::vector<std::pair<std::string, double>>{{"1", 35.7770876400}, {"3.04438", 58.2809736844}}) {
    consts_ = {{"J", "1"}, {"h", h}};
    const std::vector<compiler::ResultReport> frontier = frontierAt(torus(), {{"L", "4"}});
    ASSERT_FALSE(frontier.empty()) << diagnostics_;
    EXPECT_NEAR(alphaOf(frontier, "anchored⟨dense window⟩"), plain, 1e-8) << "h = " << h;
    EXPECT_LT(reportDecimal(frontier.front().alpha.decimal.front()), plain);
  }
  consts_ = {{"J", "1"}, {"h", "1"}};
  for (const std::int64_t l : {2, 3}) {
    expectOperator(
        torus(), {{"L", l}}, pow2(l * l),
        [=](const Value &row, const Value &col) -> std::complex<double> {
          const std::int64_t c = col[0];
          if (row[0] == c) {
            double d = 0;
            for (std::int64_t x = 0; x < l; ++x) {
              for (std::int64_t y = 0; y < l; ++y) {
                d -= zOf(c, (x * l) + y) * (zOf(c, (((x + 1) % l) * l) + y) + zOf(c, (x * l) + ((y + 1) % l)));
              }
            }
            return d;
          }
          return std::popcount(static_cast<std::uint64_t>(bitxor(row[0], c))) == 1 ? -1.0 : 0.0;
        },
        l == 3 ? std::vector<std::uint64_t>{0, 1, 5, 77, 200, 300, 511} : std::vector<std::uint64_t>{});
  }
}

// √2·p·L at every L: one rank-one operator of norm √2 per bond, matched on the comprehension as written
TEST_F(AnchoredTest, TasepBonds) {
  consts_ = {{"p", "1"}};
  for (const std::int64_t l : {3, 4, 6}) {
    const std::optional<compiler::ResultReport> r = report(tasep(), {{"L", std::to_string(l)}});
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), std::sqrt(2.0) * static_cast<double>(l), 1e-8) << "L = " << l;
  }
  consts_ = {{"p", "3/2"}};
  for (const std::int64_t l : {3, 4}) {
    expectOperator(tasep(), {{"L", l}}, pow2(l), [=](const Value &row, const Value &col) -> std::complex<double> {
      double total = 0;
      for (std::int64_t k = 0; k < l; ++k) {
        const std::int64_t both = pow2(k) + pow2((k + 1) % l);
        if (bitOf(col[0], k) && !bitOf(col[0], (k + 1) % l)) {
          total += (row[0] == bitxor(col[0], both) ? 1.5 : 0.0) - (row[0] == col[0] ? 1.5 : 0.0);
        }
      }
      return total;
    });
  }
}

// the split form: the bond operator again (α = √2·p·L); the hops alone are at α = p·L
TEST_F(AnchoredTest, TasepAfterTheSplit) {
  consts_ = {{"p", "1"}};
  for (const std::int64_t l : {3, 4, 6}) {
    const std::optional<compiler::ResultReport> r = report(tasepSplit(), {{"L", std::to_string(l)}});
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), std::sqrt(2.0) * static_cast<double>(l), 1e-8) << "L = " << l;
  }
  expectOperator(tasepSplit(), {{"L", 3}}, 8, [](const Value &row, const Value &col) -> std::complex<double> {
    double total = 0;
    for (std::int64_t k = 0; k < 3; ++k) {
      const std::int64_t both = pow2(k) + pow2((k + 1) % 3);
      if (bitOf(col[0], k) && !bitOf(col[0], (k + 1) % 3)) {
        total += (row[0] == bitxor(col[0], both) ? 1.0 : 0.0) - (row[0] == col[0] ? 1.0 : 0.0);
      }
    }
    return total;
  });
}

} // namespace
} // namespace marble::compile::testing
