// Plain and modular gathers and their mirrors are simulated at α = √c. The table offsets also exercise
// free-boundary and periodic finite-element assemblies. The periodic Q1 Poisson assembly has α = 4.

#include <array>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::string comp(const std::string &weight, const std::string &rows, const std::string &cols,
                 const std::string &domain) {
  const std::string type = "!marble.matrix<[" + rows + "], [" + cols + "]>";
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         weight + R"mb(">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

class GatherTest : public CompileFixture {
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

// Forward and mirror, modular and plain, c = 2, 3, 4: α = √c, simulated.
TEST_F(GatherTest, BothWays) {
  for (const std::int64_t c : {2, 3, 4}) {
    const std::string cs = std::to_string(c);
    const std::string modular = comp("[$i == ($j.1 + $j.2) mod m]", R"("m")", R"("m", ")" + cs + R"(")", "m >= 4");
    const std::string mirror = comp("[($i.1 + $i.2) mod m == $j]", R"("m", ")" + cs + R"(")", R"("m")", "m >= 4");
    const std::string plain =
        comp("[$i == $j.1 + $j.2]", R"("m + )" + std::to_string(c - 1) + R"(")", R"("m", ")" + cs + R"(")", "m >= 1");
    const std::string plainMirror =
        comp("[$i.1 + $i.2 == $j]", R"("m", ")" + cs + R"(")", R"("m + )" + std::to_string(c - 1) + R"(")", "m >= 1");
    for (const std::string &text : {modular, mirror, plain, plainMirror}) {
      const compiler::ResultReport h = head(text, {{"m", "5"}});
      EXPECT_EQ(h.realization.rfind("gather", 0), 0U) << text;
      EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), std::sqrt(static_cast<double>(c)), 1e-9);
      EXPECT_TRUE(h.efficient);
    }
    for (const std::int64_t m : {4, 5, 7}) {
      expectEncodesAt(modular, {{"m", m}}, {m}, {m, c}, [&](const Value &i, const Value &j) -> std::complex<double> {
        return i[0] == (j[0] + j[1]) % m ? 1.0 : 0.0;
      });
      expectEncodesAt(mirror, {{"m", m}}, {m, c}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
        return (i[0] + i[1]) % m == j[0] ? 1.0 : 0.0;
      });
      expectEncodesAt(
          plain, {{"m", m}}, {m + c - 1}, {m, c},
          [&](const Value &i, const Value &j) -> std::complex<double> { return i[0] == j[0] + j[1] ? 1.0 : 0.0; });
      expectEncodesAt(
          plainMirror, {{"m", m}}, {m, c}, {m + c - 1},
          [&](const Value &i, const Value &j) -> std::complex<double> { return i[0] + i[1] == j[0] ? 1.0 : 0.0; });
    }
  }
}

// The lemma's T and R are the circuit's exactly (only its qubits are a bound, the adds' control laddered as a
// combinator's): forward and mirror, modular and plain, c = 2 to 5, at several m.
TEST_F(GatherTest, TAndRAreExact) {
  for (const std::int64_t c : {2, 3, 4, 5}) {
    const std::string cs = std::to_string(c);
    const std::vector<std::string> texts{
        comp("[$i == ($j.1 + $j.2) mod m]", R"("m")", R"("m", ")" + cs + R"(")", "m >= 5"),
        comp("[($i.1 + $i.2) mod m == $j]", R"("m", ")" + cs + R"(")", R"("m")", "m >= 5"),
        comp("[$i == $j.1 + $j.2]", R"("m + )" + std::to_string(c - 1) + R"(")", R"("m", ")" + cs + R"(")", "m >= 1"),
        comp("[$i.1 + $i.2 == $j]", R"("m", ")" + cs + R"(")", R"("m + )" + std::to_string(c - 1) + R"(")", "m >= 1")};
    for (const std::string &text : texts) {
      Request request;
      for (const std::int64_t m : {5, 6, 8, 13}) {
        request.targets.push_back({{"m", std::to_string(m)}});
      }
      std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
      ASSERT_TRUE(compiled.has_value()) << diagnostics_;
      const compiler::Report &report = (*compiled)->report();
      const compiler::ResultReport &h = report.frontier.front();
      ASSERT_EQ(h.realization.rfind("gather", 0), 0U) << h.realization;
      for (const compiler::CircuitReport &circuit : report.circuits) {
        EXPECT_EQ(circuit.t, reportInteger(h.t.at[circuit.target])) << text << " at target " << circuit.target;
        EXPECT_EQ(circuit.r, reportInteger(h.r.at[circuit.target])) << text << " at target " << circuit.target;
        EXPECT_LE(circuit.qubits, reportInteger(h.qubits.at[circuit.target])) << text;
      }
    }
  }
}

// L16, the 1D FEM stiffness matrix G @ Q @ G′ (kel = [[1, −1], [−1, 1]]): α = 4 = 2·‖kel‖, efficient, simulated.
TEST_F(GatherTest, OneDimensionalAssembly) {
  const std::string text = R"mb(marble.program "N >= 1" {
    marble.table @kel : scalar ["2", "2"] = ["1", "-1", "-1", "1"]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j.1 + $j.2]">) : !marble.matrix<["N + 1"], ["N", "2"]>
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * @kel{$i.2, $j.2}">) : !marble.matrix<["N", "2"], ["N", "2"]>
    %2 = marble.adjoint %0 : !marble.matrix<["N + 1"], ["N", "2"]> -> !marble.matrix<["N", "2"], ["N + 1"]>
    %3 = marble.matmul %0, %1, %2 : (!marble.matrix<["N + 1"], ["N", "2"]>, !marble.matrix<["N", "2"], ["N", "2"]>, !marble.matrix<["N", "2"], ["N + 1"]>) -> !marble.matrix<["N + 1"], ["N + 1"]>
    marble.return %3 : !marble.matrix<["N + 1"], ["N + 1"]>
  })mb";
  const compiler::ResultReport h = head(text, {{"N", "3"}});
  EXPECT_EQ(h.alpha.decimal.front(), "4.000000000");
  EXPECT_TRUE(h.efficient) << h.realization;
  for (const std::int64_t n : {1, 2, 3, 5}) {
    expectEncodesAt(text, {{"N", n}}, {n + 1}, {n + 1}, [&](const Value &i, const Value &j) -> std::complex<double> {
      const auto ends = [&](std::int64_t k) { return k == 0 || k == n ? 1.0 : 2.0; };
      if (i[0] == j[0]) {
        return ends(i[0]);
      }
      return std::abs(i[0] - j[0]) == 1 ? -1.0 : 0.0;
    });
  }
}

// A plain gather of two dimensions with table offsets (free boundaries: the Q4 element's corners on an
// (m + 1) × (m + 1) node grid, no modulus): forward, every node a row; the mirror, a node's corners past the mesh
// flagged in each dimension. α = 2 = √4, efficient, simulated at m = 1, 2, 3, 5, T and R the circuit's.
std::string boardGather(bool mirror, const std::string &ox = R"("0", "1", "1", "0")") {
  const std::string nodes = R"("m + 1", "m + 1")";
  const std::string elements = R"("m", "m", "4")";
  const std::string type =
      "!marble.matrix<[" + (mirror ? elements : nodes) + "], [" + (mirror ? nodes : elements) + "]>";
  return R"mb(marble.program "m >= 1" {
    marble.table @ox : index ["4"] = [)mb" +
         ox + R"mb(]
    marble.table @oy : index ["4"] = ["1", "1", "0", "0"]
    %0 = marble.comp )mb" +
         std::string(mirror ? R"("e", "x")" : R"("x", "e")") +
         R"mb( (#marble.scalar<"[$x.1 == $e.1 + @ox[$e.3]] * [$x.2 == $e.2 + @oy[$e.3]]">) : )mb" + type + R"mb(
    marble.return %0 : )mb" +
         type + R"mb(
  })mb";
}

TEST_F(GatherTest, FreeBoundariesInTwoDimensions) {
  const std::array<std::int64_t, 4> ox{0, 1, 1, 0};
  const std::array<std::int64_t, 4> oy{1, 1, 0, 0};
  const auto hit = [&](const Value &node, const Value &element) -> std::complex<double> {
    return node[0] == element[0] + ox[element[2]] && node[1] == element[1] + oy[element[2]] ? 1.0 : 0.0;
  };
  for (const bool mirror : {false, true}) {
    const std::string text = boardGather(mirror);
    const compiler::ResultReport h = head(text, {{"m", "3"}});
    EXPECT_EQ(h.realization.rfind("gather", 0), 0U) << h.realization;
    EXPECT_EQ(h.alpha.decimal.front(), "2.000000000");
    EXPECT_TRUE(h.efficient);
    for (const std::int64_t m : {1, 2, 3, 5}) {
      const std::vector<std::int64_t> nodes{m + 1, m + 1};
      const std::vector<std::int64_t> elements{m, m, 4};
      if (mirror) {
        expectEncodesAt(text, {{"m", m}}, elements, nodes, [&](const Value &i, const Value &j) { return hit(j, i); });
      } else {
        expectEncodesAt(text, {{"m", m}}, nodes, elements, hit);
      }
    }
    Request request;
    for (const std::int64_t m : {1, 3, 6}) {
      request.targets.push_back({{"m", std::to_string(m)}});
    }
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(compiled.has_value()) << diagnostics_;
    const compiler::Report &report = (*compiled)->report();
    for (const compiler::CircuitReport &circuit : report.circuits) {
      EXPECT_EQ(circuit.t, reportInteger(report.frontier.front().t.at[circuit.target])) << mirror;
      EXPECT_EQ(circuit.r, reportInteger(report.frontier.front().r.at[circuit.target])) << mirror;
    }
  }
  // left to others: an offset below 0 (forward and mirror), and a table reaching past the rows (ox up to 2 on m + 1)
  for (const bool mirror : {false, true}) {
    EXPECT_NE(head(boardGather(mirror, R"("0", "1", "1", "-1")"), {{"m", "3"}}).realization.rfind("gather", 0), 0U);
  }
  EXPECT_NE(head(boardGather(false, R"("0", "2", "1", "0")"), {{"m", "3"}}).realization.rfind("gather", 0), 0U);
}

// What the gather leaves: a sum past the rows (R < m + c − 1), a modulus not at least c (decided on the domain and the
// targets: m = 3 < 4), three operands.
TEST_F(GatherTest, WhatItLeaves) {
  EXPECT_NE(
      head(comp("[$i == $j.1 + $j.2]", R"("m")", R"("m", "2")", "m >= 1"), {{"m", "4"}}).realization.rfind("gather", 0),
      0U);
  EXPECT_NE(head(comp("[$i == ($j.1 + $j.2) mod m]", R"("m")", R"("m", "4")", "m >= 1"), {{"m", "3"}})
                .realization.rfind("gather", 0),
            0U);
  EXPECT_NE(head(comp("[$i == $j.1 + $j.2 + $j.3]", R"("m + 2")", R"("m", "2", "2")", "m >= 1"), {{"m", "4"}})
                .realization.rfind("gather", 0),
            0U);
}

} // namespace
} // namespace marble::compile::testing
