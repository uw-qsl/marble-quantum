// Term by term (eval/programs/hubbard_torus_majorana.mb): the Hubbard model on an L × L torus in Majorana form as an
// anchored family of Pauli words with earlier-qubit signs (physicists: Jordan–Wigner strings), α = 4tL² + uL²/4, each
// circuit simulated against the column oracle (eval/oracles.py's hubbard_column, ported).

#include "HubbardProgram.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class HubbardTest : public AnchoredTest {
protected:
  static Matrix oracle(std::int64_t l, double t, double u) {
    return [=](const Value &row, const Value &col) -> std::complex<double> {
      const auto c = column(l, t, u, col[0]);
      const auto at = c.find(row[0]);
      return at == c.end() ? 0.0 : at->second;
    };
  }
  void check(std::int64_t l, const std::vector<std::uint64_t> &columns = {}) {
    consts_ = {{"t", "1"}, {"u", "4"}};
    const std::optional<compiler::ResultReport> r =
        expectOperator(hubbard(), {{"L", l}}, pow2(2 * l * l), oracle(l, 1.0, 4.0), columns);
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    // the headline (its circuit simulated above) is the least α: at most the term-by-term route's 5L² (the
    // diagonalization's 12 at L = 2, from L = 2 where it applies)
    EXPECT_LE(reportDecimal(r->alpha.decimal.front()), 5.0 * static_cast<double>(l * l) + 1e-8);
    // the term-by-term member itself, lowered and simulated against the oracle: α = 4tL² + uL²/4 = 5L²
    const std::optional<compiler::ResultReport> term =
        expectMember(hubbard(), {{"L", l}}, "anchored⟨", termByTerm, pow2(2 * l * l), oracle(l, 1.0, 4.0), columns);
    ASSERT_TRUE(term.has_value()) << "L = " << l;
    EXPECT_NEAR(reportDecimal(term->alpha.decimal.front()), 5.0 * static_cast<double>(l * l), 1e-8) << "L = " << l;
  }
};

TEST_F(HubbardTest, OneSite) { check(1); }

TEST_F(HubbardTest, TwoByTwo) { check(2); }

// L = 3 (not a power of 2: the generic shifts) and L = 4 (the structured ones), columns spread over the register
TEST_F(HubbardTest, ByColumns) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  for (const std::int64_t l : {3, 4}) {
    const std::vector<std::uint64_t> columns =
        l == 3 ? std::vector<std::uint64_t>{0, 1, 5, 77, 1000, 12345, 100000, 262143}
               : std::vector<std::uint64_t>{0, 1, 3, 4095, 1234567, 268435455};
    expectColumns(hubbard(), {{"L", l}}, [=](std::int64_t c) { return column(l, 1.0, 4.0, c); }, columns);
    // the headline at L = 4 is the stars or the diagonalization: the term-by-term member's circuit (the structured
    // shifts) is simulated too, lowered beside it
    EXPECT_TRUE(expectMemberColumns(
        hubbard(), {{"L", l}}, "anchored⟨", termByTerm, [=](std::int64_t c) { return column(l, 1.0, 4.0, c); },
        columns))
        << "L = " << l;
  }
}

// the same program with t → −t, and u → −u, differs by far more than the rounding
TEST_F(HubbardTest, NegativeControls) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  EXPECT_LT(deviation(hubbard(), {{"L", 1}}, 4, oracle(1, 1.0, 4.0)), 1e-9);
  EXPECT_GT(deviation(hubbard(), {{"L", 1}}, 4, oracle(1, -1.0, 4.0)), 1.0);
  EXPECT_GT(deviation(hubbard(), {{"L", 1}}, 4, oracle(1, 1.0, -4.0)), 1.0);
}

// 5L² + 4b − 7 ANDs and 2 R at L = 2^b (the lemma's, and the circuits' at 2 to 8), α = 4tL² + uL²/4: the term-by-term
// member of the frontier (the diagonalization is the headline from L = 2 and the stars from L = 4, which dominate it
// from L = 16: DiagonalizationTest, AnchoredStarsTest)
TEST_F(HubbardTest, Gates) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  for (const std::int64_t l : {4, 8}) {
    const std::optional<compiler::ResultReport> r = termByTerm(frontierAt(hubbard(), {{"L", std::to_string(l)}}));
    ASSERT_TRUE(r.has_value()) << "L = " << l;
    const std::int64_t b = std::bit_width(static_cast<std::uint64_t>(l)) - 1;
    EXPECT_EQ(reportInteger<std::int64_t>(r->t.at.front()), 4 * ((5 * l * l) + (4 * b) - 7)) << "L = " << l;
    EXPECT_EQ(reportInteger<std::int64_t>(r->r.at.front()), 2) << "L = " << l;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), 5.0 * static_cast<double>(l * l), 1e-8);
  }
  // The term-by-term member's circuit at 2, 3, 4 and 8 against its lemma, though the headline there is the
  // diagonalization or the stars (Request::frontier lowers the members whose description has the text too): for each
  // size the member termByTerm names has an unrefused circuit, and where the report says its costs are exact they are
  // the circuit's (the text "anchored⟨" lowers every member that holds an anchored part, the diagonalization's
  // (diagonalization⟨4 terms⟩ + anchored⟨Pauli words⟩) among them, whose α reads the diagonalization's found bound:
  // lowered at names without it, its angles could not be written and the compile failed)
  for (const std::int64_t l : {2, 3, 4, 8}) {
    const std::optional<Lowered> lowered = lowerMember(hubbard(), {{"L", l}}, "anchored⟨", termByTerm);
    ASSERT_TRUE(lowered.has_value()) << "L = " << l;
    EXPECT_EQ(lowered->member.realization, "(anchored⟨Pauli words⟩ + anchored⟨Pauli words⟩)") << "L = " << l;
    const compiler::CircuitReport &circuit = held_->report().circuits[lowered->circuit];
    EXPECT_FALSE(circuit.refusal.has_value()) << "L = " << l;
    // the lemma's T + R bounds the circuit's (a rotation priced R may be written as a T or a Clifford); the exact T and
    // R at L = 4 and 8 are the loop above's
    EXPECT_LE(circuit.t + circuit.r,
              reportInteger(lowered->member.t.at.front()) + reportInteger(lowered->member.r.at.front()))
        << "L = " << l;
    EXPECT_LE(circuit.qubits, reportInteger(lowered->member.qubits.at.front())) << "L = " << l;
  }
}

// Nothing enumerates the lattice: the e-graph, the steps and the expressions at L = 64 are those at L = 8 within a
// factor of 4 (work, not time); and the ring's, at n = 100 and 1000.
TEST_F(HubbardTest, TheWorkIsTheSameAtEverySize) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  const std::optional<compiler::ResultReport> small = report(hubbard(), {{"L", "8"}});
  ASSERT_TRUE(small.has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  const std::optional<compiler::ResultReport> big = report(hubbard(), {{"L", "64"}});
  ASSERT_TRUE(big.has_value()) << diagnostics_;
  EXPECT_TRUE(big->efficient);
  // the diagonalization's sum is in closed form (the nearest neighbours): the work is that of L = 8 within a factor of
  // 4 at L = 64
  expectWorkAsSmall(smallWork);
}

} // namespace
} // namespace marble::compile::testing
