// Two-phase assembly (Phases.h; SelectionAssembly.cpp): L @ (Φ ⊗ k) @ R with Φ a phase
// field over the elements, `if B then E₁ else E₀`, B a box; the middle the select over the phases, each core of
// E_p·k + Z at the common A, one Z for both. The box's bracket forms (an equality, the column variable, a parametric
// threshold, a literal true everywhere), the moduli (either sign, fractional, a zero phase, a block past double's range
// where the zero summand is undecided), each simulated against the assembled matrix; the fields it declines; the work
// independent of the size. Its placements: PhasesPlacementTest.cpp.

#include "PhasesFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// Every bracket form of a one-literal box, and two-literal boxes (an AND into q): each read, its α 2·A with A =
// max_p ‖E_p·k‖ = 3·2 here (no zero summand lowers the Laplacian's), the uniform modulus 3's σ₁ 12, simulated at m = 3
// (the element register padded), 4, 5. The moduli 3 and −1 differ in sign, so the phases' α is the least
// (PhasesFixture.h).
TEST_F(PhasesTest, EveryBracketForm) {
  const std::vector<std::pair<std::string, std::function<bool(std::int64_t)>>> boxes{
      {"$i.1 < 2", [](std::int64_t e) { return e < 2; }},
      {"$i.1 <= 1", [](std::int64_t e) { return e <= 1; }},
      {"$i.1 >= 2", [](std::int64_t e) { return e >= 2; }},
      {"$i.1 > 1", [](std::int64_t e) { return e > 1; }},
      {"2 > $i.1", [](std::int64_t e) { return e < 2; }},
      {"1 < $i.1", [](std::int64_t e) { return e > 1; }},
      {"not ($i.1 <= 1)", [](std::int64_t e) { return e > 1; }},
      {"$i.1 + 1 < 3", [](std::int64_t e) { return e < 2; }},
      {"$j.1 < 2", [](std::int64_t e) { return e < 2; }},   // the column variable (the diagonal's other side)
      {"$i.1 == 1", [](std::int64_t e) { return e == 1; }}, // two literals, [e ≥ 1] and ¬[e ≥ 2]
      {"$i.1 >= 0 and $i.1 < 2", [](std::int64_t e) { return e < 2; }}, // [e ≥ 0] true everywhere: left out
      {"$i.1 > 0 and $i.1 < 2", [](std::int64_t e) { return e == 1; }},
      {"$i.1 >= 1 and not ($i.1 >= 2)", [](std::int64_t e) { return e == 1; }},
  };
  for (const auto &[box, inside] : boxes) {
    const std::string text = line(std::format("if {} then 3 else -1", box), kLaplacian);
    const compiler::ResultReport h = head(text, {{"m", "4"}});
    EXPECT_TRUE(hasPhases(h)) << box << ": " << h.realization;
    EXPECT_TRUE(h.efficient) << box << ": " << h.realization;
    EXPECT_EQ(h.alpha.decimal.front(), "12.00000000") << box << ": " << h.realization;
    for (const std::int64_t m : {3, 4, 5}) {
      const auto modulus = [&](std::int64_t e) { return inside(e) ? 3.0 : -1.0; };
      expectEncodesAt(text, {{"m", m}}, {m}, {m}, assembled1D(m, modulus, {1, -1, -1, 1}));
    }
  }
}

// Moduli of one sign, 3 and 1: the field is also the sum 1 + 2·[box] (a conditional is the sum of its branches under
// its condition), built from brackets at α (1 + 2)·4 = 12, the phases' 2·A. The two tie on α and the sum is the
// cheaper, so it is the head; where the frontier keeps the phases' result, its α is the head's. It is the matrix.
TEST_F(PhasesTest, TiesWithTheSumWhereTheModuliShareASign) {
  const std::string text = line("if $i.1 < 2 then 3 else 1", kLaplacian);
  const std::vector<compiler::ResultReport> results = frontier(text, {{"m", "4"}});
  ASSERT_FALSE(results.empty());
  const compiler::ResultReport &h = results.front();
  EXPECT_FALSE(hasPhases(h)) << h.realization;
  EXPECT_TRUE(h.efficient) << h.realization;
  EXPECT_EQ(h.alpha.decimal.front(), "12.00000000") << h.realization;
  for (const compiler::ResultReport &r : results) {
    if (hasPhases(r)) {
      EXPECT_EQ(r.alpha.decimal.front(), h.alpha.decimal.front()) << r.realization;
    }
  }
  for (const std::int64_t m : {3, 4, 5}) {
    const auto modulus = [](std::int64_t e) { return e < 2 ? 3.0 : 1.0; };
    expectEncodesAt(text, {{"m", m}}, {m}, {m}, assembled1D(m, modulus, {1, -1, -1, 1}));
  }
}

// A threshold in the parameter, m − 2 (1 ≤ m − 2 ≤ m − 1 on m ≥ 3): its comparator's constant at each size.
TEST_F(PhasesTest, AParametricThreshold) {
  const std::string text = line("if $i.1 >= m - 2 then 3 else -1", kLaplacian);
  const compiler::ResultReport h = headAt(text, {{{"m", "3"}}, {{"m", "6"}}});
  EXPECT_TRUE(hasPhases(h)) << h.realization;
  for (const std::int64_t m : {3, 4, 6}) {
    const auto modulus = [&](std::int64_t e) { return e >= m - 2 ? 3.0 : -1.0; };
    expectEncodesAt(text, {{"m", m}}, {m}, {m}, assembled1D(m, modulus, {1, -1, -1, 1}));
  }
}

// Moduli of either sign, fractional, a zero phase, and a lumped element (k = diag(1, 0), whose zero summand is
// diag(t, −t)). A zero phase, written 0 or 1 − 1, makes the field the box's bracket times the other modulus (a
// conditional is the sum of its branches under its condition, and the zero branch's summand is 0), which is read more
// cheaply at the phases' α: no phase field is the head there, and the two spellings agree.
TEST_F(PhasesTest, Moduli) {
  const std::vector<std::tuple<std::string, double, std::string, double, std::string, std::vector<double>>> cases{
      {"-2", -2, "1 / 2", 0.5, kLaplacian, {1, -1, -1, 1}},
      {"1 / 3", 1.0 / 3, "5", 5, kLaplacian, {1, -1, -1, 1}},
      {"3", 3, "1 - 1", 0, kLaplacian, {1, -1, -1, 1}},
      {"1 - 1", 0, "2", 2, kLaplacian, {1, -1, -1, 1}},
      {"3", 3, "0", 0, kLaplacian, {1, -1, -1, 1}},
      {"0", 0, "2", 2, kLaplacian, {1, -1, -1, 1}},
      {"3", 3, "1", 1, R"("1", "0", "0", "0")", {1, 0, 0, 0}},
  };
  std::map<std::pair<double, double>, std::string> alphaOfModuli; // the head's α, by the two moduli's values
  for (const auto &[in, inValue, outText, outValue, k, entries] : cases) {
    const std::string text = line(std::format("if $i.1 < 2 then {} else {}", in, outText), k);
    const compiler::ResultReport h = head(text, {{"m", "5"}});
    // A zero phase, however it is spelled, is the box's bracket times the other modulus: no phase field is the head,
    // and the two spellings of one field have one α.
    const bool zeroPhase = inValue == 0 || outValue == 0;
    EXPECT_EQ(hasPhases(h), !zeroPhase) << in << ", " << outText << ": " << h.realization;
    const auto known = alphaOfModuli.try_emplace({inValue, outValue}, h.alpha.decimal.front()).first;
    EXPECT_EQ(known->second, h.alpha.decimal.front()) << in << ", " << outText << ": " << h.realization;
    EXPECT_TRUE(h.efficient) << in << ", " << outText << ": " << h.realization;
    for (const std::int64_t m : {3, 5}) {
      const auto modulus = [&](std::int64_t e) { return e < 2 ? inValue : outValue; };
      expectEncodesAt(text, {{"m", m}}, {m}, {m}, assembled1D(m, modulus, entries));
    }
  }
}

// The lumped mass assembles diag(E(i) over its node's two elements): with Z = diag(t, −t) the common A is
// min_t max(|3 + t|, |1 + t|, |t|) = 3/2 (t = −3/2), α = 2·3/2 = 3, its σ₁ where every node meets a modulus-3 element.
TEST_F(PhasesTest, ALumpedMassAtItsSigma1) {
  const std::string text = line("if $i.1 < 2 then 3 else 1", R"("1", "0", "0", "0")");
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_TRUE(hasPhases(h)) << h.realization;
  EXPECT_LE(reportDecimal(h.alpha.decimal.front()), 3.0 + 1e-6) << h.realization;
}

// A block past double's range (10^400·the Laplacian): the zero summand's SDP is undecided, and the select is made at
// Z = 0 and its certified bound (ZeroSummand.h's plain_bound), its circuit the lemma's.
TEST_F(PhasesTest, AtZEqualToZeroWhereTheZeroSummandIsUndecided) {
  const std::string big = "1" + std::string(400, '0');
  const std::string k = std::format(R"("{}", "-{}", "-{}", "{}")", big, big, big, big);
  const std::string text = line("if $i.1 < 2 then 3 else -1", k);
  Request request;
  request.targets.push_back({{"m", "3"}});
  std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  ASSERT_FALSE((*c)->failed()) << diagnostics_;
  EXPECT_TRUE(hasPhases((*c)->report().frontier.front())) << (*c)->report().frontier.front().realization;
  expectCounted((*c)->report());
}

// What is no two-phase field: a disjunction, a nested field (three phases), a value that reads a parameter, a box
// that is empty everywhere (a literal false at every size), and a threshold constant at some sizes of the domain only
// (m − 3: 0 at m = 3, where [e ≥ 0] is true, 1 at m = 4): each left to the other candidates. At the targets m = 4, 5
// that threshold is a literal (1 ≤ m − 3 ≤ m − 1 there).
TEST_F(PhasesTest, WhatIsNoPhaseField) {
  for (const std::string &field :
       {std::string("if $i.1 < 1 or $i.1 > 2 then 3 else -1"),
        std::string("if $i.1 < 1 then 3 else (if $i.1 < 2 then 2 else -1)"), std::string("if $i.1 < 2 then m else -1"),
        std::string("if $i.1 < 2 and $i.1 >= m then 3 else -1")}) {
    const std::string text = line(field, kLaplacian);
    EXPECT_FALSE(hasPhases(head(text, {{"m", "4"}}))) << field;
  }
  const std::string text = line("if $i.1 < m - 3 then 3 else -1", kLaplacian);
  EXPECT_FALSE(hasPhases(headAt(text, {{{"m", "3"}}, {{"m", "4"}}, {{"m", "5"}}})));
  EXPECT_TRUE(hasPhases(headAt(text, {{{"m", "4"}}, {{"m", "5"}}})));
}

// Selection enumerates no element: at m = 8 and 2^40 the same e-graph, steps and expressions within a factor of 4,
// one α. Work, not time.
TEST_F(PhasesTest, DoesNotDependOnM) {
  const std::string text = line("if $i.1 < 2 then 3 else -1", kLaplacian);
  const auto at = [&](const std::string &m) -> std::pair<Compiled::Work, std::string> {
    Request request;
    request.lower = false;
    request.targets.push_back({{"m", m}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    EXPECT_TRUE(hasPhases((*c)->report().frontier.front())) << (*c)->report().frontier.front().realization;
    return {(*c)->work(), (*c)->report().frontier.front().alpha.decimal.front()};
  };
  const auto [small, smallAlpha] = at("8");
  const auto [large, largeAlpha] = at(std::to_string(pow2(40)));
  EXPECT_EQ(smallAlpha, largeAlpha);
  EXPECT_EQ(large.classes, small.classes);
  EXPECT_EQ(large.nodes, small.nodes);
  EXPECT_LE(large.steps, 4 * std::max<std::uint64_t>(small.steps, 1));
  EXPECT_LE(large.expressions, 4 * std::max<std::uint64_t>(small.expressions, 1));
}

} // namespace
} // namespace marble::compile::testing
