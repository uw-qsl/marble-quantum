// The third route, stars: the Hubbard model's stars, each the head's
// −iγ0 times its members' anticommuting sum, α = 2L²·√(t² + u²/64); the network's ANDs 134 at L = 4 and
// 4L² + 6 log₂ L + 56 from L = 8, the cascade's 6 T and 2 R (u = 4) or 8 T (u = 8); the block simulated by columns
// against the oracle at L = 4 (L = 8 on columns past 64 bits: tests/test_stars.py); and no values where the network
// does not apply (L not a power of 2, or below 4), the headline then term by term.

#include <set>

#include "Construct/StarsNetwork.h"
#include "HubbardProgram.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

TEST(StarsNetwork, RejectsSidesOutsideTheWindowLemma) {
  for (const unsigned side : {0U, 1U, 2U, 3U, 5U, 6U}) {
    const std::expected<construct::StarsNetwork, math::Error> network = construct::StarsNetwork::forSide(side, {});
    ASSERT_FALSE(network.has_value());
    EXPECT_EQ(network.error().code, math::ErrorCode::internal);
    EXPECT_NE(network.error().message.find(std::to_string(side)), std::string::npos);
  }
  const std::expected<construct::StarsNetwork, math::Error> valid = construct::StarsNetwork::forSide(4, {});
  EXPECT_TRUE(valid.has_value());
}

class StarsTest : public AnchoredTest {
protected:
  // the stars' member of the frontier at L
  std::optional<compiler::ResultReport> stars(std::int64_t l, const std::string &u) {
    consts_ = {{"t", "1"}, {"u", u}};
    const std::vector<compiler::ResultReport> frontier = frontierAt(hubbard(), {{"L", std::to_string(l)}});
    const auto r = std::ranges::find_if(
        frontier, [](const compiler::ResultReport &p) { return p.realization.starts_with("stars⟨"); });
    return r == frontier.end() ? std::nullopt : std::optional(*r);
  }
  static std::int64_t ands(std::int64_t l) {
    const std::int64_t b = std::bit_width(static_cast<std::uint64_t>(l)) - 1;
    return l == 4 ? 134 : (4 * l * l) + (6 * b) + 56;
  }
};

// the reference table of α at L = 4 to 32, u = 4 and 8; the T and R its counts give, the least α headline
TEST_F(StarsTest, TheModelsAlphaAndGates) {
  const std::map<std::int64_t, std::pair<double, double>> alpha{{4, {35.777087639997, 45.254833995939}},
                                                                {8, {143.10835055999, 181.01933598376}},
                                                                {16, {572.43340223995, 724.07734393502}},
                                                                {32, {2289.7336089598, 2896.3093757401}}};
  for (const auto &[l, want] : alpha) {
    for (const bool eight : {false, true}) {
      const std::optional<compiler::ResultReport> r = stars(l, eight ? "8" : "4");
      ASSERT_TRUE(r.has_value()) << "L = " << l;
      const double a = eight ? want.second : want.first; // the report's decimal: ten digits
      EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), a, a * 1e-9) << "L = " << l;
      EXPECT_EQ(reportInteger<std::int64_t>(r->t.at.front()), (4 * ands(l)) + (eight ? 8 : 6)) << "L = " << l;
      EXPECT_EQ(reportInteger<std::int64_t>(r->r.at.front()), eight ? 0 : 2) << "L = " << l;
      EXPECT_TRUE(r->headline == compiler::kLeastAlpha || r->headline == compiler::kBothHeadlines) << "L = " << l;
    }
  }
}

// from L = 16 the stars are better than term by term in every count (α 572 against 1280, T 4422 against 5156, R 2,
// qubits 533 against 545): term by term is off the frontier, and only the loader's members (fewer T, far more R) stay
TEST_F(StarsTest, TheStarsDominateTermByTermFrom16) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  for (const std::int64_t l : {16, 32}) {
    for (const compiler::ResultReport &r : frontierAt(hubbard(), {{"L", std::to_string(l)}})) {
      EXPECT_FALSE(r.realization == "(anchored⟨Pauli words⟩ + anchored⟨Pauli words⟩)") << "L = " << l;
    }
  }
}

// the circuits at L = 4 and 8: the lemma's T, R, qubits and gates exactly (checkCounted), u = 4 and 8. The least α
// headline is the stars, and where the least α·(T + R) one is another (the diagonalization's hopping with the anchored
// interaction) its circuit is written and counted too
TEST_F(StarsTest, TheCircuitsAreTheLemmas) {
  for (const char *u : {"4", "8"}) {
    consts_ = {{"t", "1"}, {"u", u}};
    Request request;
    request.targets.push_back({{"L", "4"}});
    request.targets.push_back({{"L", "8"}});
    const std::optional<std::unique_ptr<Compiled>> c = compile(hubbard(), request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const compiler::Report &report = (*c)->report();
    ASSERT_GE(report.circuits.size(), 2U) << u; // a circuit per headline and size
    expectCounted(report);
    const auto least = std::ranges::find_if(report.frontier, [](const compiler::ResultReport &r) {
      return r.headline == compiler::kLeastAlpha || r.headline == compiler::kBothHeadlines;
    });
    ASSERT_NE(least, report.frontier.end()) << u;
    EXPECT_TRUE(least->realization.starts_with("stars⟨")) << u << ": " << least->realization;
    std::set<std::size_t> starsAt;
    for (const compiler::CircuitReport &circuit : report.circuits) {
      EXPECT_FALSE(circuit.refusal.has_value()) << u;
      if (circuit.headline == compiler::kLeastAlpha || circuit.headline == compiler::kBothHeadlines) {
        starsAt.insert(circuit.target);
      }
    }
    EXPECT_EQ(starsAt, (std::set<std::size_t>{0, 1})) << "the stars' circuit at each size, u = " << u;
  }
}

// the block at L = 4 against the oracle on columns spread over the register, u = 4 and 8
TEST_F(StarsTest, ByColumns) {
  const std::vector<std::uint64_t> columns{0, 1, 3, 5, 6, 9, 12, 17, 33, 1234567, 268435455, 4294967295};
  for (const double u : {4.0, 8.0}) {
    consts_ = {{"t", "1"}, {"u", u == 4.0 ? "4" : "8"}};
    expectColumns(hubbard(), {{"L", 4}}, [=](std::int64_t c) { return column(4, 1.0, u, c); }, columns);
  }
}

// The network requires a power of two of at least four. At smaller sides the other constructions keep their prices.
TEST_F(StarsTest, WhereTheNetworkDoesNotApply) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  for (const std::int64_t l : {1, 2, 3}) {
    const std::vector<compiler::ResultReport> frontier = frontierAt(hubbard(), {{"L", std::to_string(l)}});
    EXPECT_TRUE(
        std::ranges::none_of(frontier, [](const auto &member) { return member.realization.contains("stars⟨"); }))
        << "L = " << l;
    const std::optional<compiler::ResultReport> term = termByTerm(frontier);
    ASSERT_TRUE(term.has_value()) << "L = " << l;
    EXPECT_NEAR(reportDecimal(term->alpha.decimal.front()), 5.0 * static_cast<double>(l * l), 1e-8) << "L = " << l;
    const auto head = std::ranges::find_if(frontier, [](const compiler::ResultReport &p) {
      return p.headline == compiler::kLeastAlpha || p.headline == compiler::kBothHeadlines;
    });
    ASSERT_NE(head, frontier.end()) << "L = " << l;
    if (l == 3) { // L is no power of 2: the diagonalization does not apply either, the headline is term by term
      EXPECT_EQ(head->realization, term->realization);
      EXPECT_FALSE(term->headline.empty());
    } else { // the diagonalization applies (its hopping, with the anchored interaction at L = 1; both at L = 2: α 12)
      EXPECT_TRUE(head->realization.contains("diagonalization⟨")) << "L = " << l << ": " << head->realization;
      EXPECT_NEAR(reportDecimal(head->alpha.decimal.front()), l == 1 ? 5.0 : 12.0, 1e-8) << "L = " << l;
    }
  }
}

// L = 16, the first size whose chains are past one step (γ_k for k ≥ 1, each move several bits): the circuit's T, R,
// qubits and gates its lemma's exactly (checkCounted; past the simulator's 512 qubits there)
TEST_F(StarsTest, TheCircuitIsTheLemmaAt16) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  Request request;
  request.targets.push_back({{"L", "16"}});
  const std::optional<std::unique_ptr<Compiled>> c = compile(hubbard(), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  ASSERT_EQ((*c)->report().circuits.size(), 1U);
  EXPECT_FALSE((*c)->report().circuits.front().refusal.has_value());
  expectCounted((*c)->report());
}

// what is no sum of stars has none: a word in another layout of the modes (the
// interleaved spin, mode = 2L·x + L·s + y, its tuple (x, s, y)), the same bond twice (two members that commute), a real
// hopping coefficient (an imaginary weight), a hop past the window, the modes past qubit 0, a word over the sites on
// one lane only (no lanes' symmetric product), a family over a part of the torus (its extents not the head's)
TEST_F(StarsTest, WhatIsNoSumOfStarsHasNone) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  std::vector<std::pair<std::string, HubbardForm>> forms;
  forms.emplace_back("another layout", HubbardForm{.mode = "MX * 2 * L + $s * L + MY"});
  forms.emplace_back("a bond twice", HubbardForm{.dx = R"("1", "1", "0", "0")", .dy = R"("0", "0", "1", "-1")"});
  forms.emplace_back("an imaginary weight", HubbardForm{.hop = "-@t / 2"});
  forms.emplace_back("past the window", HubbardForm{.dx = R"("3", "-1", "0", "0")"});
  forms.emplace_back("past qubit 0",
                     HubbardForm{.mode = "$s * L * L + MX * L + MY + 1", .size = "2 ^ (2 * L * L + 1)"});
  forms.emplace_back("one lane", HubbardForm{.bothLanes = false});
  forms.emplace_back("a part of the torus", HubbardForm{.sites = "L - 1"});
  for (const auto &[name, form] : forms) {
    for (const compiler::ResultReport &r : frontierAt(hubbardOf(form), {{"L", "4"}})) {
      EXPECT_FALSE(r.realization.starts_with("stars⟨")) << name << ": " << r.realization.substr(0, 80);
    }
  }
}

// one star's sign: the same program with t → −t differs by far more than the rounding (a wrong member sign or cascade
// angle would not)
TEST_F(StarsTest, NegativeControl) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  const std::vector<std::uint64_t> columns{1, 3, 12};
  Request request;
  request.targets.push_back({{"L", "4"}});
  const std::optional<std::unique_ptr<Compiled>> c = compile(hubbard(), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  std::vector<math::Integer> asked;
  asked.reserve(columns.size());
  for (const std::uint64_t col : columns) {
    asked.emplace_back(static_cast<std::int64_t>(col));
  }
  ASSERT_FALSE((*c)->circuits().empty());
  const std::expected<circuit::Columns, std::string> sim = circuit::simulateColumns((*c)->circuits()[0], asked);
  ASSERT_TRUE(sim.has_value()) << sim.error();
  const double alpha = reportDecimal((*c)->report().frontier[0].alpha.decimal[0]);
  double off = 0;
  for (std::size_t k = 0; k < columns.size(); ++k) {
    const auto wrong = column(4, -1.0, 4.0, static_cast<std::int64_t>(columns[k]));
    for (const auto &[row, amplitude] : sim->nonzeros[k]) {
      const auto at = wrong.find(row.as_int64_safe_to_add().value_or(-1)); // the 32 modes' rows fit
      off = std::max(off, std::abs((alpha * amplitude) - (at == wrong.end() ? 0.0 : at->second)));
    }
  }
  EXPECT_GT(off, 0.5);
}

} // namespace
} // namespace marble::compile::testing
