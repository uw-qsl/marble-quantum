// The pairing interaction on m doubly degenerate levels: Σ_(k, l) P_k†P_l, P_l = c_(2l+1)c_(2l), the earlier-qubit
// signs of a pair cancelling (physicists: Jordan–Wigner strings), as the diagonal and the unordered pairs by the order
// split: each circuit simulated against the operator by hand, the lemma's counts the circuit's, α = m(m + 1)/2 and the
// work the same at every m.

#include "AnchoredFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// the annihilation operator c_p on the basis state c: sign (−1)^(bits below p) and the bit cleared, nothing if it is 0
std::optional<std::pair<std::int64_t, double>> annihilate(std::int64_t c, std::int64_t p) {
  if (!bitOf(c, p)) {
    return std::nullopt;
  }
  return std::pair(
      bitxor(c, pow2(p)),
      std::popcount(static_cast<std::uint64_t>(c) & static_cast<std::uint64_t>(pow2(p) - 1)) % 2 == 0 ? 1.0 : -1.0);
}
std::optional<std::pair<std::int64_t, double>> create(std::int64_t c, std::int64_t p) {
  if (bitOf(c, p)) {
    return std::nullopt;
  }
  return std::pair(
      bitxor(c, pow2(p)),
      std::popcount(static_cast<std::uint64_t>(c) & static_cast<std::uint64_t>(pow2(p) - 1)) % 2 == 0 ? 1.0 : -1.0);
}

// Σ over (k, l) accepted by `take` of P_k† P_l, as the entry [row, col]
Matrix pairing(std::int64_t m, double sign, const std::function<bool(std::int64_t, std::int64_t)> &take) {
  return [=](const Value &row, const Value &col) -> std::complex<double> {
    double total = 0;
    for (std::int64_t l = 0; l < m; ++l) {
      const auto first = annihilate(col[0], 2 * l);
      const auto second = first ? annihilate(first->first, 2 * l + 1) : std::nullopt;
      if (!second) {
        continue;
      }
      for (std::int64_t k = 0; k < m; ++k) {
        if (!take(k, l)) {
          continue;
        }
        const auto third = create(second->first, 2 * k + 1);
        const auto fourth = third ? create(third->first, 2 * k) : std::nullopt;
        if (fourth && fourth->first == row[0]) {
          total += sign * first->second * second->second * third->second * fourth->second;
        }
      }
    }
    return total;
  };
}

// The program as the front end writes it (core MLIR): Σ k. Σ l. P_k† P_l, each c(p) one comprehension (the
// earlier-qubit sign, the bit, the flip). `negated`: times −1; `diagonalOnly`: Σ k. P_k† P_k; `odd`: Σ k. c(2k), one
// sign left.
std::string program(bool negated, bool diagonalOnly = false, bool odd = false) {
  const std::string type = R"t(!marble.matrix<["2^(2 * m)"], ["2^(2 * m)"]>)t";
  const auto c = [&](const std::string &name, const std::string &p) {
    return "    %" + name + R"t( = marble.comp "i", "j" (#marble.scalar<"(-1) ^ parity($j & (1 << )t" + p +
           R"t() - 1) * ($j >> )t" + p + R"t( & 1) * [$i == $j xor 1 << )t" + p + R"t(]">) : )t" + type + "\n";
  };
  const auto mul = [&](const std::string &name, const std::vector<std::string> &operands) {
    std::string args;
    std::string types;
    for (std::size_t i = 0; i < operands.size(); ++i) {
      args += (i == 0 ? "%" : ", %") + operands[i];
      types += (i == 0 ? "" : ", ") + type;
    }
    return "    %" + name + " = marble.matmul " + args + " : (" + types + ") -> " + type + "\n";
  };
  const auto family = [&](const std::string &name, const std::string &var, const std::string &body,
                          const std::string &result) {
    return "    %" + name + " = marble.sum \"" + var + "\" : !marble.shape<[\"m\"]> {\n" + body + "    marble.yield %" +
           result + " : " + type + "\n    } : " + type + "\n";
  };
  std::string text = "marble.program \"m >= 1\" {\n";
  const std::string pk = c("a", "2 * $k + 1") + c("b", "2 * $k") + mul("p", {"a", "b"}) +
                         "    %pp = marble.adjoint %p : " + type + " -> " + type + "\n";
  const std::string pl = c("e", "2 * $l + 1") + c("f", "2 * $l");
  std::string result = "0";
  if (odd) {
    text += family("0", "k", c("a", "2 * $k"), "a");
  } else if (diagonalOnly) {
    text += family("0", "k", pk + c("e", "2 * $k + 1") + c("f", "2 * $k") + mul("body", {"pp", "e", "f"}), "body");
  } else {
    text += family("0", "k", pk + family("1", "l", pl + mul("body", {"pp", "e", "f"}), "body"), "1");
  }
  if (negated) {
    text += "    %s = marble.scale (#marble.scalar<\"-1\">) %0 : " + type + "\n";
    result = "s";
  }
  return text + "    marble.return %" + result + " : " + type + "\n}";
}

const auto everything = [](std::int64_t, std::int64_t) { return true; };
const auto diagonal = [](std::int64_t k, std::int64_t l) { return k == l; };

// α = m(m + 1)/2 (1, 3, 6), the circuit the operator, on the frontier the target's realization
TEST_F(AnchoredTest, ThePairingInteraction) {
  for (const std::int64_t m : {1, 2, 3}) {
    const std::optional<compiler::ResultReport> r =
        expectOperator(program(false), {{"m", m}}, pow2(2 * m), pairing(m, 1.0, everything));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), static_cast<double>(m * (m + 1)) / 2.0, 1e-8) << "m = " << m;
    EXPECT_NE(r->realization.find("anchored"), std::string::npos) << r->realization;
  }
}

// the sign flipped: the same α, the negated operator
TEST_F(AnchoredTest, ThePairingInteractionNegated) {
  for (const std::int64_t m : {2, 3}) {
    const std::optional<compiler::ResultReport> r =
        expectOperator(program(true), {{"m", m}}, pow2(2 * m), pairing(m, -1.0, everything));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), static_cast<double>(m * (m + 1)) / 2.0, 1e-8) << "m = " << m;
  }
}

// k = l only: the occupied pairs, α = m on windows of two qubits
TEST_F(AnchoredTest, TheOccupiedPairsAlone) {
  for (const std::int64_t m : {1, 2, 3}) {
    const std::optional<compiler::ResultReport> r =
        expectOperator(program(false, true), {{"m", m}}, pow2(2 * m), pairing(m, 1.0, diagonal));
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), static_cast<double>(m), 1e-8) << "m = " << m;
  }
}

// one earlier-qubit sign left (Σ k. c(2k)) is no window: the anchored realizations decline it, the loaders' stay
TEST_F(AnchoredTest, AnEarlierQubitSignThatDoesNotCancelIsDeclined) {
  for (const compiler::ResultReport &r : frontierAt(program(false, false, true), {{"m", "3"}})) {
    EXPECT_EQ(r.realization.find("anchored"), std::string::npos) << r.realization;
  }
}

// the compile does not read m: the same work at 50 and at 1,000 levels, and α = m(m + 1)/2 (the lemma's rotations
// 2·4^w(m) are the weights' state on the levels' registers, the compile's expressions of m)
TEST_F(AnchoredTest, ThePairingsWorkIsTheSameAtEveryM) {
  ASSERT_TRUE(report(program(false), {{"m", "50"}}).has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  const std::optional<compiler::ResultReport> big = report(program(false), {{"m", "1000"}});
  ASSERT_TRUE(big.has_value()) << diagnostics_;
  expectWorkAsSmall(smallWork);
  // m = 2^100: the same e-graph, the numbers longer, α = m(m + 1)/2 and the realization the order split's
  const std::optional<compiler::ResultReport> huge = report(program(false), {{"m", "1267650600228229401496703205376"}});
  ASSERT_TRUE(huge.has_value()) << diagnostics_;
  expectWorkAsSmall(smallWork);
  EXPECT_NE(huge->realization.find("anchored"), std::string::npos) << huge->realization;
  EXPECT_EQ(huge->alpha.decimal.front().substr(0, 5), "8.034") << huge->alpha.decimal.front(); // 2^199 + 2^99 = 8.03e59
}

} // namespace
} // namespace marble::compile::testing
