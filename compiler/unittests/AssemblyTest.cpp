// The assembly with a zero summand (SelectionAssembly.cpp, SelectionAssembled.cpp): L @ (I ⊗ k) @ R
// with L and R translation maps (gathers), the middle I ⊗ dense(k + Z) where Z's entries sum to 0 over every set of
// corner pairs meeting at one entry. Elasticity's Q4 element at 4·100/91, a 1D lumped mass at α = 1 (the
// identity it assembles to; 2 without Z), a non-symmetric element, each simulated against the assembled matrix.

#include <array>
#include <format>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class AssemblyTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, const std::map<std::string, std::string> &target) {
    Request request;
    request.lower = false;
    request.targets.push_back(target);
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier.front();
  }
};

// The 1D periodic assembly of k = diag(1, 0): every node gets k₀₀ from its element and k₁₁ from the one before, so
// G·Q·Gᵀ = I. Without Z, α = 2·‖k‖ = 2; Z = diag(−1/2, 1/2) (the two diagonal entries meet at one node) gives
// ‖k + Z‖ = 1/2, α = 1.
TEST_F(AssemblyTest, ALumpedMassIsTheIdentity) {
  const std::string text = R"mb(marble.program "m >= 3" {
    marble.table @k : scalar ["2", "2"] = ["1", "0", "0", "0"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j.1 + $j.2) mod m]">) : !marble.matrix<["m"], ["m", "2"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * @k{$i.2, $j.2}">) : !marble.matrix<["m", "2"], ["m", "2"]>
    %2 = marble.adjoint %0 : !marble.matrix<["m"], ["m", "2"]> -> !marble.matrix<["m", "2"], ["m"]>
    %3 = marble.matmul %0, %1, %2 : (!marble.matrix<["m"], ["m", "2"]>, !marble.matrix<["m", "2"], ["m", "2"]>, !marble.matrix<["m", "2"], ["m"]>) -> !marble.matrix<["m"], ["m"]>
    marble.return %3 : !marble.matrix<["m"], ["m"]>
  })mb";
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_EQ(h.alpha.decimal.front(), "1.000000000") << h.realization;
  EXPECT_NE(h.realization.find("k + Z"), std::string::npos) << h.realization;
  for (const std::int64_t m : {3, 4, 5}) {
    expectEncodesAt(text, {{"m", m}}, {m}, {m},
                    [&](const Value &i, const Value &j) -> std::complex<double> { return i[0] == j[0] ? 1.0 : 0.0; });
  }
}

// A non-symmetric element, k = [[1, 1], [0, 0]], assembles I + S (S the cyclic shift): Z = diag(t, −t) by the general
// cone ([[tI, M], [Mᵀ, tI]] ⪰ 0), below 2·‖k‖ = 2√2 (at t = −1/2 already 1 + √2).
TEST_F(AssemblyTest, ANonSymmetricElement) {
  const std::string text = R"mb(marble.program "m >= 3" {
    marble.table @k : scalar ["2", "2"] = ["1", "1", "0", "0"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j.1 + $j.2) mod m]">) : !marble.matrix<["m"], ["m", "2"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * @k{$i.2, $j.2}">) : !marble.matrix<["m", "2"], ["m", "2"]>
    %2 = marble.adjoint %0 : !marble.matrix<["m"], ["m", "2"]> -> !marble.matrix<["m", "2"], ["m"]>
    %3 = marble.matmul %0, %1, %2 : (!marble.matrix<["m"], ["m", "2"]>, !marble.matrix<["m", "2"], ["m", "2"]>, !marble.matrix<["m", "2"], ["m"]>) -> !marble.matrix<["m"], ["m"]>
    marble.return %3 : !marble.matrix<["m"], ["m"]>
  })mb";
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_LE(reportDecimal(h.alpha.decimal.front()), 1 + std::sqrt(2.0) + 1e-9) << h.realization;
  EXPECT_NE(h.realization.find("k + Z"), std::string::npos) << h.realization;
  for (const std::int64_t m : {3, 4, 5}) {
    expectEncodesAt(text, {{"m", m}}, {m}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
      return (i[0] == j[0] ? 1.0 : 0.0) + (j[0] == (i[0] + 1) % m ? 1.0 : 0.0);
    });
  }
}

// An inner map that narrows (a bare component into a smaller extent) drops (element, corner) pairs
// before the gather merges the rest, so Z's group sums no longer cancel (0.5·I where I is meant): a map that is not
// total is no translation map, and the product is left as it is. Both programs, simulated.
TEST_F(AssemblyTest, ANarrowingMapIsNoTranslation) {
  const auto program = [](const std::string &narrow, const std::string &dGamma) {
    const std::string g = "!marble.matrix<[\"m\"], [" + narrow + "]>";
    const std::string d = "!marble.matrix<[" + narrow + R"(], ["m", "2"]>)";
    const std::string q = R"(!marble.matrix<["m", "2"], ["m", "2"]>)";
    const std::string h = R"(!marble.matrix<["m"], ["m", "2"]>)";
    const std::string ht = R"(!marble.matrix<["m", "2"], ["m"]>)";
    const std::string out = R"(!marble.matrix<["m"], ["m"]>)";
    return R"mb(marble.program "m >= 3" {
    marble.table @k : scalar ["2", "2"] = ["1", "0", "0", "0"]
    %g = marble.comp "i", "j" (#marble.scalar<"[$i == ($j.1 + $j.2) mod m]">) : )mb" +
           g + R"mb(
    %d = marble.comp "i", "j" (#marble.scalar<")mb" +
           dGamma + R"mb(">) : )mb" + d + R"mb(
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * @k{$i.2, $j.2}">) : )mb" +
           q + R"mb(
    %h = marble.comp "i", "j" (#marble.scalar<"[$i == ($j.1 + $j.2) mod m]">) : )mb" +
           h + R"mb(
    %2 = marble.adjoint %h : )mb" +
           h + " -> " + ht + R"mb(
    %3 = marble.matmul %g, %d, %1, %2 : ()mb" +
           g + ", " + d + ", " + q + ", " + ht + ") -> " + out + R"mb(
    marble.return %3 : )mb" +
           out + R"mb(
  })mb";
  };
  const std::string corner = program(R"("1", "m")", "[$i.1 == $j.2] * [$i.2 == $j.1]");   // the corner into Range 1
  const std::string swap = program(R"("2", "m - 1")", "[$i.1 == $j.2] * [$i.2 == $j.1]"); // the element into m − 1
  for (const std::string &text : {corner, swap}) {
    EXPECT_EQ(head(text, {{"m", "4"}}).realization.find("k + Z"), std::string::npos) << text;
  }
  for (const std::int64_t m : {3, 4}) {
    expectEncodesAt(corner, {{"m", m}}, {m}, {m},
                    [&](const Value &i, const Value &j) -> std::complex<double> { return i[0] == j[0] ? 1.0 : 0.0; });
    expectEncodesAt(swap, {{"m", m}}, {m}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
      return i[0] == j[0] && i[0] < m - 1 ? 1.0 : 0.0;
    });
  }
}

// K past what dense builds (n³ above Budget::value_size) is skipped before anything of it is enumerated; the
// zero summand's refusals leave the product as it is, never an error.
TEST_F(AssemblyTest, ALargeElementIsSkipped) {
  for (const std::string k : {"128", "4096"}) {
    const std::string g = std::format(R"(!marble.matrix<["m"], ["m", "{}"]>)", k);
    const std::string q = std::format(R"(!marble.matrix<["m", "{0}"], ["m", "{0}"]>)", k);
    const std::string gt = std::format(R"(!marble.matrix<["m", "{}"], ["m"]>)", k);
    const std::string text = std::format(R"mb(marble.program "m >= 3" {{
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j.1 + $j.2) mod m]">) : {0}
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.2] * ($i.2 + 1)">) : {1}
    %2 = marble.adjoint %0 : {0} -> {2}
    %3 = marble.matmul %0, %1, %2 : ({0}, {1}, {2}) -> !marble.matrix<["m"], ["m"]>
    marble.return %3 : !marble.matrix<["m"], ["m"]>
  }})mb",
                                         g, q, gt);
    const compiler::ResultReport h = head(text, {{"m", "8"}});
    EXPECT_FALSE(h.realization.empty()) << k;
    EXPECT_EQ(h.realization.find("k + Z"), std::string::npos) << k;
  }
}

// Plane-stress elasticity (ν = 3/10) on the periodic unit-square grid, Q4 elements: the element block k (8 × 8, by
// (z₁, z₂, dof)) assembled by two modular gathers. α = 4·A, A ≥ 100/91 within 2^−τ (ZeroSummandTest's), efficient.
constexpr std::array<std::array<std::int64_t, 2>, 64> kElasticity = {{
    {45, 91},   {-5, 28},   {5, 91},    {-5, 364},  {-55, 182}, {5, 364},   {-45, 182}, {5, 28},
    {-5, 28},   {45, 91},   {5, 364},   {-55, 182}, {-5, 364},  {5, 91},    {5, 28},    {-45, 182},
    {5, 91},    {5, 364},   {45, 91},   {5, 28},    {-45, 182}, {-5, 28},   {-55, 182}, {-5, 364},
    {-5, 364},  {-55, 182}, {5, 28},    {45, 91},   {-5, 28},   {-45, 182}, {5, 364},   {5, 91},
    {-55, 182}, {-5, 364},  {-45, 182}, {-5, 28},   {45, 91},   {5, 28},    {5, 91},    {5, 364},
    {5, 364},   {5, 91},    {-5, 28},   {-45, 182}, {5, 28},    {45, 91},   {-5, 364},  {-55, 182},
    {-45, 182}, {5, 28},    {-55, 182}, {5, 364},   {5, 91},    {-5, 364},  {45, 91},   {-5, 28},
    {5, 28},    {-45, 182}, {-5, 364},  {5, 91},    {5, 364},   {-55, 182}, {-5, 28},   {45, 91},
}};

std::string elasticity() {
  std::string entries;
  for (const auto &[p, q] : kElasticity) {
    entries += (entries.empty() ? "\"" : ", \"") + std::to_string(p) + " / " + std::to_string(q) + "\"";
  }
  const std::string g = R"(!marble.matrix<["m", "m", "2"], ["m", "m", "2", "2", "2"]>)";
  const std::string q = R"(!marble.matrix<["m", "m", "2", "2", "2"], ["m", "m", "2", "2", "2"]>)";
  const std::string gt = R"(!marble.matrix<["m", "m", "2", "2", "2"], ["m", "m", "2"]>)";
  const std::string out = R"(!marble.matrix<["m", "m", "2"], ["m", "m", "2"]>)";
  const std::string text = R"mb(marble.program "m >= 2" {
    marble.table @k : scalar ["2", "2", "2", "2", "2", "2"] = [)mb" +
                           entries + R"mb(]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == ($j.1 + $j.3) mod m] * [$i.2 == ($j.2 + $j.4) mod m] * [$i.3 == $j.5]">) : )mb" +
                           g + R"mb(
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.2] * @k{$i.3, $i.4, $i.5, $j.3, $j.4, $j.5}">) : )mb" +
                           q + R"mb(
    %2 = marble.adjoint %0 : )mb" +
                           g + " -> " + gt + R"mb(
    %3 = marble.matmul %0, %1, %2 : ()mb" +
                           g + ", " + q + ", " + gt + ") -> " + out + R"mb(
    marble.return %3 : )mb" +
                           out + R"mb(
  })mb";
  return text;
}

TEST_F(AssemblyTest, Elasticity) {
  const std::string text = elasticity();
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_EQ(h.alpha.decimal.front(), "4.395604396") << h.realization;
  EXPECT_TRUE(h.efficient) << h.realization;
  EXPECT_NE(h.realization.find("k + Z"), std::string::npos) << h.realization;
  const auto kAt = [](std::int64_t a, std::int64_t b) { // a, b as (z₁, z₂, dof), z₁ the high bit
    const auto &[num, den] = kElasticity[static_cast<std::size_t>(a * 8 + b)];
    return static_cast<double>(num) / static_cast<double>(den);
  };
  for (const std::int64_t m : {2, 3}) {
    expectEncodesAt(text, {{"m", m}}, {m, m, 2}, {m, m, 2},
                    [&](const Value &i, const Value &j) -> std::complex<double> {
                      double sum = 0;
                      for (std::int64_t e1 = 0; e1 < m; ++e1) {
                        for (std::int64_t e2 = 0; e2 < m; ++e2) {
                          for (std::int64_t a = 0; a < 4; ++a) { // the element's corners (z₁, z₂)
                            for (std::int64_t b = 0; b < 4; ++b) {
                              const bool row = i[0] == (e1 + a / 2) % m && i[1] == (e2 + a % 2) % m;
                              const bool col = j[0] == (e1 + b / 2) % m && j[1] == (e2 + b % 2) % m;
                              if (row && col) {
                                sum += kAt(a * 2 + i[2], b * 2 + j[2]);
                              }
                            }
                          }
                        }
                      }
                      return sum;
                    });
  }
}

// Selection enumerates no grid: the groups come from the maps' forms, not from reading every element at the target.
// At m = 8 and 2^40: the same
// e-graph, steps and expressions within a factor of 4 (the numbers at m are longer), α 4.395604396 at both. Work, not
// time.
TEST_F(AssemblyTest, DoesNotDependOnM) {
  const std::string text = elasticity();
  const auto at = [&](const std::string &m) -> std::pair<Compiled::Work, std::string> {
    Request request;
    request.lower = false;
    request.targets.push_back({{"m", m}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return {(*c)->work(), (*c)->report().frontier.front().alpha.decimal.front()};
  };
  const auto [small, smallAlpha] = at("8");
  const auto [large, largeAlpha] = at(std::to_string(pow2(40)));
  EXPECT_EQ(smallAlpha, "4.395604396");
  EXPECT_EQ(largeAlpha, "4.395604396");
  EXPECT_EQ(large.classes, small.classes);
  EXPECT_EQ(large.nodes, small.nodes);
  EXPECT_LE(large.steps, 4 * std::max<std::uint64_t>(small.steps, 1));
  EXPECT_LE(large.expressions, 4 * std::max<std::uint64_t>(small.expressions, 1));
}

} // namespace
} // namespace marble::compile::testing
