// The diagonalization: the Hubbard hopping as R(V)·(−½·Σ ε(k)·Z)·R(V)†, V the Fourier
// transform on each coordinate of the site register, α = Σ_k |ε(k)| + uL²/4 with the interaction its own summand. The
// found α given by lowering at L = 2 to 32 against the targets file and the closed form; the circuits by columns
// against the oracle (L = 2 whole, L = 4 on the sectors of at most 2 particles or 2 holes per spin); the lemma's counts
// at least the circuit's; the declines; the work at L = 8, 32 and 2^100. Work, not time.

#include <cmath>
#include <numbers>
#include <numeric>
#include <utility>

#include "Construct/Diagonalization.h"
#include "HubbardProgram.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// The hopping alone of a stencil (dx, dy) on `lanes` lanes of an L × L torus, column c on basis states:
// eval/oracles.py's hubbard_column's loop with the stencil and the lanes free
std::map<std::int64_t, std::complex<double>>
hopColumn(std::int64_t l, std::int64_t lanes, double t,
          const std::vector<std::pair<std::int64_t, std::int64_t>> &stencil, std::int64_t c) {
  std::map<std::int64_t, std::complex<double>> out;
  const auto below = [](std::int64_t v, std::int64_t p) {
    return std::popcount(static_cast<std::uint64_t>(v) & static_cast<std::uint64_t>(pow2(p) - 1)) % 2;
  };
  for (std::int64_t s = 0; s < lanes; ++s) {
    for (std::int64_t x = 0; x < l; ++x) {
      for (std::int64_t y = 0; y < l; ++y) {
        for (const auto &[dx, dy] : stencil) {
          const std::int64_t p = (s * l * l) + (x * l) + y;
          const std::int64_t q = (s * l * l) + ((((x + dx) % l) + l) % l * l) + ((((y + dy) % l) + l) % l);
          std::complex<double> phase(0, (bitOf(c, q) + below(c, q)) % 2 == 0 ? 1.0 : -1.0);
          const std::int64_t c1 = bitxor(c, pow2(q));
          phase *= below(c1, p) % 2 == 0 ? 1.0 : -1.0;
          out[bitxor(c1, pow2(p))] += std::complex<double>(0, -t / 2) * phase;
        }
      }
    }
  }
  return out;
}

class DiagonalizationTest : public AnchoredTest {
protected:
  // The frontier of the program at the sizes, lowering on (the diagonalization's α is found by lowering).
  std::vector<compiler::ResultReport> frontierLowered(const std::string &text, const std::vector<std::int64_t> &sizes,
                                                      std::vector<compiler::CircuitReport> *circuits = nullptr) {
    Request request;
    request.auditFrontier = true; // the frontier filter against the all-pairs one at every insertion
    for (const std::int64_t l : sizes) {
      request.targets.push_back({{"L", std::to_string(l)}});
    }
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c.has_value()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    work_ = (*c)->work();
    if (circuits != nullptr) {
      *circuits = (*c)->report().circuits;
    }
    return (*c)->report().frontier;
  }
  // The diagonalization's result with the least known α (the hopping's diagonalization with the interaction by its
  // Pauli words), else any
  static const compiler::ResultReport *diagonalizationIn(const std::vector<compiler::ResultReport> &frontier) {
    const compiler::ResultReport *out = nullptr;
    for (const compiler::ResultReport &r : frontier) {
      if (r.realization.find("diagonalization⟨") == std::string::npos) {
        continue;
      }
      const bool known = r.alpha.decimal.front() != compiler::kUnknown;
      if (out == nullptr ||
          (known && (out->alpha.decimal.front() == compiler::kUnknown ||
                     reportDecimal(r.alpha.decimal.front()) < reportDecimal(out->alpha.decimal.front())))) {
        out = &r;
      }
    }
    return out;
  }
  // The nearest neighbours and the diagonals together: three classes of offsets, ε = 0 on a curve, so the
  // diagonalization's sum has no closed form (DiagonalizationClosed.cpp) and is taken momentum by momentum
  static HubbardForm curved() {
    return HubbardForm{.dx = R"("1", "-1", "0", "0", "1", "-1", "1", "-1")",
                       .dy = R"("0", "0", "1", "-1", "1", "-1", "-1", "1")",
                       .terms = "8"};
  }
  // 8t(2csc²(π/L) − 1) + uL²/4, the closed form (a float, only to compare with)
  static double closed(std::int64_t l, double t, double u) {
    const double s = std::sin(std::numbers::pi / static_cast<double>(l));
    return (8 * t * ((2 / (s * s)) - 1)) + (u * static_cast<double>(l * l) / 4);
  }
  // the columns of a torus of lanes × L² modes with at most `most` particles, or at most `most` holes, in every lane
  static std::vector<std::uint64_t> sparse(std::int64_t l, std::int64_t lanes, int most, std::size_t count,
                                           std::uint64_t seed) {
    std::vector<std::uint64_t> out{0};
    const std::int64_t sites = l * l;
    std::uint64_t state = seed;
    const auto next = [&] {
      state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
      return state >> 33U;
    };
    while (out.size() < count) {
      std::uint64_t c = 0;
      for (std::int64_t lane = 0; lane < lanes; ++lane) {
        const bool holes = next() % 2 == 0;
        std::uint64_t bits = holes ? (std::uint64_t{1} << static_cast<unsigned>(sites)) - 1 : 0;
        for (int k = 0; std::cmp_less(k, next() % static_cast<std::uint64_t>(most + 1)); ++k) {
          bits ^= std::uint64_t{1} << (next() % static_cast<std::uint64_t>(sites));
        }
        c |= bits << static_cast<unsigned>(lane * sites);
      }
      out.push_back(c);
    }
    return out;
  }
};

// The targets file's values for the diagonalization (u = 4 and 8), found by lowering at each size; and the closed form.
// From L = 16 the interaction is on one lane (the same α), where the stars decline: lowering the stars' 830,000 gates
// at L = 32 would be the test's work, not the diagonalization's
TEST_F(DiagonalizationTest, TheAlphaAtEachSize) {
  struct Case {
    std::int64_t l;
    bool eight;
    double alpha;
  };
  const std::vector<Case> cases{{.l = 2, .eight = false, .alpha = 12},
                                {.l = 2, .eight = true, .alpha = 16},
                                {.l = 4, .eight = false, .alpha = 40},
                                {.l = 4, .eight = true, .alpha = 56},
                                {.l = 8, .eight = false, .alpha = 165.25483399594},
                                {.l = 8, .eight = true, .alpha = 229.25483399594}};
  for (const Case &c : cases) {
    consts_ = {{"t", "1"}, {"u", c.eight ? "8" : "4"}};
    const std::vector<compiler::ResultReport> frontier = frontierLowered(hubbard(), {c.l});
    const compiler::ResultReport *r = diagonalizationIn(frontier);
    ASSERT_NE(r, nullptr) << "L = " << c.l;
    ASSERT_NE(r->alpha.decimal.front(), compiler::kUnknown) << "L = " << c.l;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), c.alpha, c.alpha * 1e-9) << "L = " << c.l; // ten digits
    EXPECT_NEAR(c.alpha, closed(c.l, 1, c.eight ? 8 : 4), c.alpha * 1e-9) << "the closed form, L = " << c.l;
  }
}

// L = 16 and 32, u = 4, lowering off: the diagonalization's sum over the momenta is given by its construction (the L²
// cosines within the expressions' budget), no circuit written
TEST_F(DiagonalizationTest, TheAlphaAtL16And32WithLoweringOff) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  for (const auto &[l, alpha] : std::map<std::int64_t, double>{{16, 668.38627790541}, {32, 2681.3899027171}}) {
    const std::vector<compiler::ResultReport> frontier = frontierAt(hubbard(), {{"L", std::to_string(l)}});
    const compiler::ResultReport *r = diagonalizationIn(frontier);
    ASSERT_NE(r, nullptr) << "L = " << l;
    ASSERT_NE(r->alpha.decimal.front(), compiler::kUnknown) << "L = " << l;
    EXPECT_TRUE(r->alphaFound) << "L = " << l; // found by the construction's sum, as the report says
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), alpha, alpha * 1e-9) << "L = " << l;
    EXPECT_NEAR(alpha, closed(l, 1, 4), alpha * 1e-9) << "the closed form, L = " << l;
  }
}

// Two targets, one whose sum fits the expressions' budget and one that does not (L = 512), for a stencil whose sum has
// no closed form: the diagonalization's α is open at the second only, and the first size's order is the one it has
// alone. (The nearest neighbours' is given at any size: AtTwoToTheHundred.)
TEST_F(DiagonalizationTest, OpenPerSize) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  const std::string text = hubbardOf(curved());
  const auto compileAt = [&](const std::vector<std::string> &sizes) {
    Request request;
    request.lower = false;
    request.auditFrontier = true;
    for (const std::string &l : sizes) {
      request.targets.push_back({{"L", l}});
    }
    return compile(text, request);
  };
  std::optional<std::unique_ptr<Compiled>> both = compileAt({"8", "512"}); // 512: 2M cosines, past the budget of nodes
  ASSERT_TRUE(both.has_value()) << diagnostics_;
  const compiler::ResultReport *r = diagonalizationIn((*both)->report().frontier);
  ASSERT_NE(r, nullptr);
  EXPECT_NE(r->alpha.decimal[0], compiler::kUnknown);
  EXPECT_EQ(r->alpha.decimal[1], compiler::kUnknown);
  const std::string headlineBoth = (*both)->report().frontier.front().realization;
  const std::string markBoth = (*both)->report().frontier.front().headline;
  both.reset(); // one compilation lives at a time
  // the order at the size that is given is the one it has alone: the open size does not move the diagonalization
  std::optional<std::unique_ptr<Compiled>> alone = compileAt({"8"});
  ASSERT_TRUE(alone.has_value()) << diagnostics_;
  EXPECT_EQ((*alone)->report().frontier.front().realization, headlineBoth);
  EXPECT_EQ((*alone)->report().frontier.front().headline, markBoth);
}

// The nearest neighbours' sum is in closed form: α is given at L = 2^100 and 2^200 (no circuit: the report only), equal
// to 16t·L²/π² (+ uL²/4) to 9 digits, and the compilation's work is the same as at L = 8
TEST_F(DiagonalizationTest, TheAlphaIsGivenAtTwoToTheHundred) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  Request request;
  request.lower = false;
  request.targets.push_back({{"L", std::to_string(8)}});
  request.targets.push_back({{"L", "1267650600228229401496703205376"}}); // 2^100
  std::optional<std::unique_ptr<Compiled>> c = compile(hubbard(), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::ResultReport *r = diagonalizationIn((*c)->report().frontier);
  ASSERT_NE(r, nullptr);
  ASSERT_NE(r->alpha.decimal[1], compiler::kUnknown);
  const double side = std::ldexp(1.0, 100);
  const double want = (16 * side * side / (std::numbers::pi * std::numbers::pi)) + (4 * side * side / 4);
  EXPECT_NEAR(reportDecimal(r->alpha.decimal[1]) / want, 1.0, 1e-9);
  EXPECT_TRUE(r->alphaFound);
}

// The energies of a size are made once, by the first that asks (the refusal, the found bound, the circuit), however
// many results hold the diagonalization and however many headlines lower it
TEST_F(DiagonalizationTest, TheEnergiesAreMadeOncePerSize) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  const std::uint64_t before = marble::construct::energiesMade();
  const std::vector<compiler::ResultReport> frontier = frontierLowered(hubbard(), {4, 8});
  ASSERT_FALSE(frontier.empty());
  EXPECT_EQ(marble::construct::energiesMade() - before, 2U); // sizes 4 and 8, the diagonalization's one leaf
}

// Find a budget that reaches the diagonalization without being able to complete its energy sum.
TEST_F(DiagonalizationTest, AReducedWorkBudgetDeclinesTheSum) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  Request request;
  request.lower = false;
  request.targets.push_back({{"L", "32"}});
  const std::string text = hubbardOf(curved());
  const auto atBudget = [&](std::uint64_t steps) {
    budget_.compilation_steps = steps;
    return compile(text, request);
  };
  const auto reached = [&](std::uint64_t steps) {
    const auto result = atBudget(steps);
    return mlir::succeeded(result) && diagonalizationIn((*result)->report().frontier) != nullptr;
  };
  std::uint64_t low = 0;
  std::uint64_t high = budget_.compilation_steps;
  ASSERT_TRUE(reached(high)) << diagnostics_;
  while (low + 1 < high) {
    const auto middle = std::midpoint(low, high);
    if (reached(middle)) {
      high = middle;
    } else {
      low = middle;
    }
  }
  const std::optional<std::unique_ptr<Compiled>> c = atBudget(high);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const compiler::ResultReport *r = diagonalizationIn((*c)->report().frontier);
  ASSERT_NE(r, nullptr) << "the diagonalization is a candidate under the reduced budget";
  EXPECT_EQ(r->alpha.decimal.front(), compiler::kUnknown);
  // The cut is told, and no result prices the diagonalization as known: a `found` warning where the bound's own work
  // was cut (the size declined once, for every result), or an unfinished attempt that names the setting where a
  // candidate's was. Which of the two the least budget meets depends on what the work before it costs.
  std::string told;
  for (const compiler::Warning &w : (*c)->report().warnings) {
    told += "[" + w.code + "] " + w.message + "\n";
  }
  for (const compiler::UnfinishedAttempt &attempt : (*c)->report().selectionNotFinished) {
    told += attempt.attempt + " / " + attempt.reason + " / " + attempt.advice + "\n";
  }
  const bool warned =
      std::ranges::any_of((*c)->report().warnings, [](const compiler::Warning &w) { return w.code == "found"; });
  const bool unfinished =
      std::ranges::any_of((*c)->report().selectionNotFinished, [](const compiler::UnfinishedAttempt &attempt) {
        return attempt.advice.find("compilation_steps") != std::string::npos;
      });
  EXPECT_TRUE(warned || unfinished) << "at " << high << " steps, " << r->realization << ":\n" << told;
  for (const compiler::ResultReport &each : (*c)->report().frontier) {
    if (each.realization.find("diagonalization⟨") != std::string::npos) {
      EXPECT_EQ(each.alpha.decimal.front(), compiler::kUnknown) << each.realization;
    }
  }
}

// L = 2 whole, both u: the diagonalization is the least α (12 / 16 against 20 / 24) and its circuit is the oracle's
// matrix
TEST_F(DiagonalizationTest, TheCircuitAtL2Whole) {
  std::vector<std::uint64_t> all(256);
  std::ranges::iota(all, 0);
  for (const double u : {4.0, 8.0}) {
    consts_ = {{"t", "1"}, {"u", u == 4.0 ? "4" : "8"}};
    const std::vector<compiler::ResultReport> frontier = frontierLowered(hubbard(), {2});
    ASSERT_FALSE(frontier.empty());
    EXPECT_NE(frontier.front().realization.find("diagonalization⟨"), std::string::npos) << frontier.front().realization;
    expectColumns(hubbard(), {{"L", 2}}, [=](std::int64_t c) { return column(2, 1.0, u, c); }, all);
  }
}

// The hopping alone is the diagonalization at every L = 2^b (α Σ|ε| against the stars' 2L²): L = 4 by columns on the
// sectors with at most 2 particles or 2 holes per spin, against the oracle at u = 0
TEST_F(DiagonalizationTest, TheHoppingAtL4ByColumns) {
  consts_ = {{"t", "1"}, {"u", "0"}};
  const std::string text = hubbardOf(HubbardForm{.interaction = false});
  const std::vector<compiler::ResultReport> frontier = frontierLowered(text, {4});
  ASSERT_FALSE(frontier.empty());
  EXPECT_NE(frontier.front().realization.find("diagonalization⟨"), std::string::npos) << frontier.front().realization;
  EXPECT_NEAR(reportDecimal(frontier.front().alpha.decimal.front()), 24.0, 1e-9); // 8t(2csc²(π/4) − 1)
  expectColumns(text, {{"L", 4}}, [](std::int64_t c) { return column(4, 1.0, 0.0, c); }, sparse(4, 2, 2, 5, 7));
}

// One spin only: the diagonalization on lanes = 1 (the digit of the lane dropped), L = 2 whole and L = 4 by columns
TEST_F(DiagonalizationTest, OneSpinOnly) {
  consts_ = {{"t", "1"}, {"u", "0"}};
  const std::string text = hubbardOf(HubbardForm{.size = "2 ^ (L * L)", .interaction = false, .lanes = "1"});
  const auto oneLane = [](std::int64_t l) {
    return [l](std::int64_t c) {
      std::map<std::int64_t, std::complex<double>> out;
      for (const auto &[row, v] : column(l, 1.0, 0.0, c)) { // the lane-0 hops only: the oracle's both lanes, lane 1 off
        if (shr(row, static_cast<unsigned>(l * l)) == 0 && shr(c, static_cast<unsigned>(l * l)) == 0) {
          out[row] = v;
        }
      }
      return out;
    };
  };
  std::vector<std::uint64_t> all(16);
  std::ranges::iota(all, 0);
  const std::vector<compiler::ResultReport> frontier = frontierLowered(text, {2});
  ASSERT_FALSE(frontier.empty());
  EXPECT_NE(frontier.front().realization.find("diagonalization⟨"), std::string::npos);
  expectColumns(text, {{"L", 2}}, oneLane(2), all);
  expectColumns(text, {{"L", 4}}, oneLane(4), sparse(4, 1, 2, 5, 11));
}

// The interaction a summand of its own with the diagonalization controlled by the branch: L = 4 with the interaction on
// one lane, where the stars decline and the diagonalization is the least α
TEST_F(DiagonalizationTest, TheDiagonalizationUnderABranchAtL4) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  const std::string text = hubbardOf(HubbardForm{.bothLanes = false});
  const std::vector<compiler::ResultReport> frontier = frontierLowered(text, {4});
  ASSERT_FALSE(frontier.empty());
  EXPECT_NE(frontier.front().realization.find("diagonalization⟨"), std::string::npos) << frontier.front().realization;
  EXPECT_NEAR(reportDecimal(frontier.front().alpha.decimal.front()), 24.0 + 16.0 * 4 / 4, 1e-9); // Σ|ε| + uL²/4
  const auto oracle = [](std::int64_t c) { // the hopping of the oracle, and u/4·Z(↑) on every site
    std::map<std::int64_t, std::complex<double>> out = column(4, 1.0, 0.0, c);
    for (std::int64_t site = 0; site < 16; ++site) {
      out[c] += zOf(c, site);
    }
    return out;
  };
  expectColumns(text, {{"L", 4}}, oracle, sparse(4, 2, 2, 5, 3));
}

// L = 1 whole (the sites' digits of extent 1, no transform), both routes' headline, u = 4 and 8
TEST_F(DiagonalizationTest, TheCircuitAtL1Whole) {
  std::vector<std::uint64_t> all(4);
  std::ranges::iota(all, 0);
  for (const double u : {4.0, 8.0}) {
    consts_ = {{"t", "1"}, {"u", u == 4.0 ? "4" : "8"}};
    expectColumns(hubbard(), {{"L", 1}}, [=](std::int64_t c) { return column(1, 1.0, u, c); }, all);
  }
}

// Other stencils, the hopping alone, each against the loop on basis states: the diagonal hops, range 2 (past the stars'
// window), an anisotropic one (different weights along the axes cannot be written by the program's one weight: the
// weights are the table's, so the stencil here is the axis hops 1 and 2 together), and three lanes
TEST_F(DiagonalizationTest, OtherStencilsAndLanes) {
  consts_ = {{"t", "1"}, {"u", "0"}};
  struct Case {
    std::string name;
    HubbardForm form;
    std::vector<std::pair<std::int64_t, std::int64_t>> stencil;
    std::int64_t lanes;
    std::vector<std::uint64_t> columns;
  };
  const std::vector<std::pair<std::int64_t, std::int64_t>> diagonal{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  const std::vector<std::pair<std::int64_t, std::int64_t>> range2{{2, 0}, {-2, 0}, {0, 1}, {0, -1}};
  std::vector<Case> cases;
  cases.push_back(
      {.name = "diagonal",
       .form = HubbardForm{.dx = R"("1", "1", "-1", "-1")", .dy = R"("1", "-1", "1", "-1")", .interaction = false},
       .stencil = diagonal,
       .lanes = 2,
       .columns = sparse(4, 2, 1, 4, 5)});
  cases.push_back({.name = "range 2",
                   .form = HubbardForm{.dx = R"("2", "-2", "0", "0")", .interaction = false},
                   .stencil = range2,
                   .lanes = 2,
                   .columns = sparse(4, 2, 1, 4, 9)});
  cases.push_back({.name = "three lanes",
                   .form = HubbardForm{.size = "2 ^ (3 * L * L)", .interaction = false, .lanes = "3"},
                   .stencil = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}},
                   .lanes = 3,
                   .columns = sparse(2, 3, 2, 6, 2)});
  for (const Case &c : cases) {
    const std::int64_t l = c.lanes == 3 ? 2 : 4;
    const std::string text = hubbardOf(c.form);
    const std::vector<compiler::ResultReport> frontier = frontierLowered(text, {l});
    ASSERT_FALSE(frontier.empty()) << c.name;
    EXPECT_NE(frontier.front().realization.find("diagonalization⟨"), std::string::npos)
        << c.name << ": " << frontier.front().realization;
    expectColumns(
        text, {{"L", l}}, [&](std::int64_t col) { return hopColumn(l, c.lanes, 1.0, c.stencil, col); }, c.columns);
  }
}

// The lemma's counts are at least the circuit's (T + R, qubits) at L = 2 to 16, T exact: the ANDs, the Hadamard pairs
// and the T phases
TEST_F(DiagonalizationTest, TheLemmaCountsAtLeastTheCircuit) {
  consts_ = {{"t", "1"}, {"u", "0"}};
  const std::string text = hubbardOf(HubbardForm{.interaction = false});
  Request request;
  for (const std::int64_t l : {2, 4, 8}) {
    request.targets.push_back({{"L", std::to_string(l)}});
  }
  const std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  expectCounted((*c)->report());
  ASSERT_EQ((*c)->report().circuits.size(), 3U);
  for (std::size_t k = 0; k < 3; ++k) {
    const compiler::CircuitReport &circuit = (*c)->report().circuits[k];
    // the lemma's gates (Cliffords too) are at least the written ones: the diagonalization's own check, as checkCounted
    // does not ask it of a bound (the anchored words' lemmas undercount their gates)
    EXPECT_LE(circuit.gates, reportInteger((*c)->report().frontier.front().gates.at[k])) << "target " << k;
    EXPECT_TRUE((*c)->report().frontier.front().efficient);
    const auto l = static_cast<std::int64_t>(std::uint64_t{2} << k);
    const std::int64_t b = static_cast<std::int64_t>(k) + 1;
    const std::int64_t n = 2 * l * l;
    // 4 T an AND (n − 1 of the iteration), 2 T a Hadamard pair (b·n pairs, twice), and the T phases (2 passes, 4 lines
    // of L / 2 − 2 a lane): the lemma's T, and the circuit's
    const std::int64_t phases = std::int64_t{8} * l * std::max<std::int64_t>(0, (l / 2) - 2);
    EXPECT_GE(static_cast<std::int64_t>(circuit.t), (4 * (n - 1)) + (4 * b * n) + phases) << "L = " << l;
  }
}

// What is no diagonalization: L = 3 and 6 (no power of 2: no values, the headline term by term or the stars), and the
// hopping that is not a real symmetric one-body operator
TEST_F(DiagonalizationTest, WhatIsNoDiagonalizationHasNone) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  for (const std::int64_t l : {3, 6}) {
    const std::vector<compiler::ResultReport> frontier = frontierAt(hubbard(), {{"L", std::to_string(l)}});
    const compiler::ResultReport *r = diagonalizationIn(frontier);
    EXPECT_EQ(r, nullptr) << "L = " << l;
  }
  std::vector<std::pair<std::string, HubbardForm>> forms;
  forms.emplace_back("another layout", HubbardForm{.mode = "MX * 2 * L + $s * L + MY"});
  forms.emplace_back("a bond twice", HubbardForm{.dx = R"("1", "1", "0", "0")", .dy = R"("0", "0", "1", "-1")"});
  forms.emplace_back("an imaginary weight", HubbardForm{.hop = "-@t / 2"});
  forms.emplace_back("an odd stencil", HubbardForm{.dx = R"("3", "-1", "0", "0")"});
  forms.emplace_back("past qubit 0",
                     HubbardForm{.mode = "$s * L * L + MX * L + MY + 1", .size = "2 ^ (2 * L * L + 1)"});
  forms.emplace_back("a part of the torus", HubbardForm{.sites = "L - 1"});
  forms.emplace_back("a weight that reads L", HubbardForm{.hop = "-@t / 2 * im * L"});
  for (const auto &[name, form] : forms) {
    for (const compiler::ResultReport &r : frontierAt(hubbardOf(form), {{"L", "4"}})) {
      EXPECT_EQ(r.realization.find("diagonalization⟨"), std::string::npos)
          << name << ": " << r.realization.substr(0, 80);
    }
  }
}

// A stencil of n terms, (+1, 0) and (−1, 0) alternating: symmetric, so only its length can decline it
HubbardForm longStencil(std::size_t n) {
  std::string dx;
  std::string dy;
  for (std::size_t k = 0; k < n; ++k) {
    dx += std::string(k == 0 ? "" : ", ") + (k % 2 == 0 ? "\"1\"" : "\"-1\"");
    dy += std::string(k == 0 ? "" : ", ") + "\"0\"";
  }
  return HubbardForm{.dx = dx, .dy = dy, .interaction = false, .terms = std::to_string(n)};
}

// What the reader declines, each a compile that succeeds with no diagonalization on its frontier (the diagonalization
// is asked for at the term and declines silently): a lane that is shifted, the hop written γ1(q)·γ0(p), a lane extent
// that is no constant, a stencil of more than kMostDiagonalizationTerms terms; and the neighbours that are
// diagonalizations (64 terms, the lane of 3 values)
TEST_F(DiagonalizationTest, TheUntestedDeclinesDeclineAndTheirNeighboursDoNot) {
  consts_ = {{"t", "1"}, {"u", "0"}};
  struct Case {
    std::string name;
    HubbardForm form;
    bool diagonalization;
  };
  const std::vector<Case> cases{
      {.name = "a shifted lane",
       .form = HubbardForm{.mode = "(($s + 1) mod 2) * L * L + MX * L + MY", .interaction = false},
       .diagonalization = false},
      {.name = "γ1γ0", .form = HubbardForm{.interaction = false, .reversed = true}, .diagonalization = false},
      {.name = "a lane extent that is no constant",
       .form = HubbardForm{.size = "2 ^ (L * L * L)", .interaction = false, .lanes = "L"},
       .diagonalization = false},
      {.name = "65 terms", .form = longStencil(65), .diagonalization = false},
      {.name = "66 terms", .form = longStencil(66), .diagonalization = false},
      {.name = "64 terms", .form = longStencil(64), .diagonalization = true},
      {.name = "the plain stencil", .form = HubbardForm{.interaction = false}, .diagonalization = true},
  };
  for (const Case &c : cases) {
    const std::vector<compiler::ResultReport> frontier = frontierAt(hubbardOf(c.form), {{"L", "4"}});
    ASSERT_FALSE(frontier.empty()) << c.name << ": " << diagnostics_;
    EXPECT_EQ(diagonalizationIn(frontier) != nullptr, c.diagonalization) << c.name;
  }
}

// t = 0 has no hopping (no diagonalization, the interaction alone), and u = 0 no interaction (the diagonalization
// alone, a zero summand)
TEST_F(DiagonalizationTest, TheNeighbours) {
  consts_ = {{"t", "0"}, {"u", "4"}};
  for (const compiler::ResultReport &r : frontierAt(hubbard(), {{"L", "4"}})) {
    EXPECT_EQ(r.realization.find("diagonalization⟨"), std::string::npos) << r.realization.substr(0, 80);
  }
  consts_ = {{"t", "1"}, {"u", "0"}};
  std::vector<std::uint64_t> all(256);
  std::ranges::iota(all, 0);
  expectColumns(hubbard(), {{"L", 2}}, [](std::int64_t c) { return column(2, 1.0, 0.0, c); }, all);
}

// The work: selection's e-graph is the same at L = 8 and 32 (it reads no size; 2^100: tests/test_diagonalization.py),
// its steps and expressions within a factor of 4; the lowering at 4 and 8 makes expressions in the momenta (L² of them:
// log N), at most the square of the side's ratio, again within a factor of 4
TEST_F(DiagonalizationTest, TheWorkIsPolylog) {
  consts_ = {{"t", "1"}, {"u", "4"}};
  const std::string text =
      hubbardOf(HubbardForm{.bothLanes = false}); // the stars decline: the diagonalization is lowered alone
  ASSERT_TRUE(report(text, {{"L", "8"}}).has_value()) << diagnostics_;
  const Compiled::Work small = work_;
  ASSERT_TRUE(report(text, {{"L", "32"}}).has_value()) << diagnostics_;
  expectWorkAsSmall(small);
  frontierLowered(text, {4});
  const Compiled::Work lowered4 = work_;
  frontierLowered(text, {8});
  EXPECT_EQ(work_.classes, lowered4.classes);
  EXPECT_LE(work_.expressions, std::uint64_t{16} * lowered4.expressions); // (8 / 4)² momenta, and slack
}

} // namespace
} // namespace marble::compile::testing
