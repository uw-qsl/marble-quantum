// The gather and the translation maps on the eval forms (Gather.h, Assembly.h):
// x_d = (e_d + T_d[z]) mod M over several components d with one z, the tables beside z itself. Every column
// simulated (the matrix compared entry by entry), the lemma's T and R the circuit's, α = √c, the assembly at the unit
// forms' α, and the work at n = 100 the work at n = 3. A table's adds grouped by value, a subcube under its literals.

#include <algorithm>
#include <array>
#include <format>

#include "CompileFixture.h"
#include "Construct/Gather.h"
#include "Construct/StepFormsArithmeticMaps.h"
#include "ReportText.h"
#include "marble/Circuit/Gadgets.h"

namespace marble::compile::testing {
namespace {

using Table = std::vector<std::int64_t>;

std::string tableDecl(const std::string &name, const Table &values) {
  std::string entries;
  for (const std::int64_t v : values) {
    entries += (entries.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
  }
  return std::format("    marble.table @{} : index [\"{}\"] = [{}]\n", name, values.size(), entries);
}

std::string matrixType(const std::vector<std::string> &rows, const std::vector<std::string> &cols) {
  const auto list = [](const std::vector<std::string> &sizes) {
    std::string out;
    for (const std::string &s : sizes) {
      out += (out.empty() ? "\"" : ", \"") + s + "\"";
    }
    return out;
  };
  return "!marble.matrix<[" + list(rows) + "], [" + list(cols) + "]>";
}

// One comprehension returned: tables, then the weight over rows × cols.
std::string program(const std::string &domain, const std::string &tables, const std::string &weight,
                    const std::vector<std::string> &rows, const std::vector<std::string> &cols) {
  const std::string type = matrixType(rows, cols);
  return R"mb(marble.program ")mb" + domain + R"mb(" {
)mb" + tables +
         R"mb(    %0 = marble.comp "i", "j" (#marble.scalar<")mb" + weight + R"mb(">) : )mb" + type +
         "\n    marble.return %0 : " + type + "\n  }";
}

class TableGatherTest : public CompileFixture {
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

// A table's adds (steps::equalValueGroups, Construct/StepFormsArithmeticMaps.cpp): a value's members that are exactly a
// subcube of z's values, one add under the literals of the bits they agree on (Q4's corners: one literal a dimension; a
// 3D element's eight corners; a value on every z: no literal); any other group, one add a member under all of z's
// literals (two values on z ∈ {0, 3} and {1, 2}; c not a power of 2, whose values past c offset 0, so that {1, 2} of
// Range 3 is no subcube); the zero offsets none.
TEST(OffsetAddsTest, SubcubesAndTheRest) {
  using Literals = std::vector<std::pair<unsigned, bool>>;
  using Adds = std::vector<std::pair<std::int64_t, Literals>>;
  const auto adds = [](const Table &table, unsigned bits) {
    std::vector<math::Integer> offsets;
    offsets.reserve(table.size());
    for (const std::int64_t v : table) {
      offsets.emplace_back(v);
    }
    Adds out;
    for (const construct::steps::GroupedAdd &a : construct::steps::equalValueGroups(offsets, bits)) {
      out.emplace_back(*a.value.as_int64_safe_to_add(), a.literals);
    }
    return out;
  };
  EXPECT_EQ(adds({0, 1, 0, 1}, 2), (Adds{{1, {{0, true}}}}));
  EXPECT_EQ(adds({0, 0, 1, 1}, 2), (Adds{{1, {{1, true}}}}));
  EXPECT_EQ(adds({0, 1, 0, 1, 0, 1, 0, 1}, 3), (Adds{{1, {{0, true}}}}));
  EXPECT_EQ(adds({0, 0, 0, 0, 1, 1, 1, 1}, 3), (Adds{{1, {{2, true}}}}));
  EXPECT_EQ(adds({0, 0, 1, 0, 0, 0, 1, 0}, 3), (Adds{{1, {{0, false}, {1, true}}}}));
  EXPECT_EQ(adds({2, 2, 2, 2}, 2), (Adds{{2, {}}}));
  EXPECT_EQ(adds({0, 1}, 1), (Adds{{1, {{0, true}}}}));
  EXPECT_EQ(adds({1, 2, 2, 1}, 2), (Adds{{1, {{0, false}, {1, false}}},
                                         {1, {{0, true}, {1, true}}},
                                         {2, {{0, true}, {1, false}}},
                                         {2, {{0, false}, {1, true}}}}));
  EXPECT_EQ(adds({0, 1, 1}, 2), (Adds{{1, {{0, true}, {1, false}}}, {1, {{0, false}, {1, true}}}}));
  EXPECT_EQ(adds({1, 1, 0}, 2), (Adds{{1, {{1, false}}}}));
  EXPECT_EQ(adds({1, 1, 1}, 2),
            (Adds{{1, {{0, false}, {1, false}}}, {1, {{0, true}, {1, false}}}, {1, {{0, false}, {1, true}}}}));
  EXPECT_TRUE(adds({0, 0, 0}, 2).empty());
}

// The adds are the table: every table in {0, 1, 2}^c for c ≤ 8, and for every z < 2^w(c) the offsets of the adds whose
// literals z satisfies sum to T[z] (0 past the table).
TEST(OffsetAddsTest, TheAddsSumToTheTableAtEveryZ) {
  for (std::size_t c = 1; c <= 8; ++c) {
    const auto bits = static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(c))));
    std::vector<std::int64_t> table(c, 0);
    while (true) {
      std::vector<math::Integer> offsets(table.begin(), table.end());
      const std::vector<construct::steps::GroupedAdd> adds = construct::steps::equalValueGroups(offsets, bits);
      for (std::uint64_t z = 0; z < (std::uint64_t{1} << bits); ++z) {
        math::Integer sum(0);
        for (const construct::steps::GroupedAdd &a : adds) {
          if (std::ranges::all_of(a.literals,
                                  [&](const auto &l) { return (((z >> l.first) & 1U) != 0) == l.second; })) {
            sum += a.value;
          }
        }
        EXPECT_EQ(sum, math::Integer(z < c ? table[z] : 0)) << "c=" << c << " z=" << z;
      }
      std::size_t d = 0; // the next table, as a number in base 3
      while (d < c && table[d] == 2) {
        table[d++] = 0;
      }
      if (d == c) {
        break;
      }
      ++table[d];
    }
  }
}

// The tables of a z on Range c: entries below 4 (so below every modulus here), not injective for c = 3 (1, 3, 1).
Table offsets(std::int64_t c, std::int64_t shift) {
  Table t;
  for (std::int64_t u = 0; u < c; ++u) {
    t.push_back((u * u + shift + (c == 3 ? 1 : 0)) % 4);
  }
  return t;
}

// Forward and mirror, one dimension and two, tables and z itself mixed, c = 2, 3, 4: α = √c, efficient, the gather
// realized, every column simulated.
TEST_F(TableGatherTest, BothWays) {
  for (const std::int64_t c : {2, 3, 4}) {
    const std::string cs = std::to_string(c);
    const Table t1 = offsets(c, 1);
    const Table t2 = offsets(c, 2);
    const std::string tables = tableDecl("t1", t1) + tableDecl("t2", t2);
    const std::vector<std::string> narrow2{"m", "m"};
    const std::vector<std::string> wide2{"m", "m", cs};
    const std::string one =
        program("m >= 4", tableDecl("t1", t1), "[$i == ($j.1 + @t1[$j.2]) mod m]", {"m"}, {"m", cs});
    const std::string oneMirror =
        program("m >= 4", tableDecl("t1", t1), "[($i.1 + @t1[$i.2]) mod m == $j]", {"m", cs}, {"m"});
    const std::string two = program(
        "m >= 4", tables, "[$i.1 == ($j.1 + @t1[$j.3]) mod m and $i.2 == ($j.2 + @t2[$j.3]) mod m]", narrow2, wide2);
    const std::string twoMirror = program(
        "m >= 4", tables, "[($i.1 + @t1[$i.3]) mod m == $j.1] * [($i.2 + @t2[$i.3]) mod m == $j.2]", wide2, narrow2);
    const std::string mixed =
        program("m >= 4", tableDecl("t2", t2), "[$i.1 == ($j.1 + $j.3) mod m and $i.2 == (@t2[$j.3] + $j.2) mod m]",
                narrow2, wide2);
    for (const std::string &text : {one, oneMirror, two, twoMirror, mixed}) {
      const compiler::ResultReport h = head(text, {{"m", "5"}});
      EXPECT_EQ(h.realization.rfind("gather", 0), 0U) << text << "\n" << h.realization;
      EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), std::sqrt(static_cast<double>(c)), 1e-9) << text;
      EXPECT_TRUE(h.efficient) << text;
    }
    for (const std::int64_t m : {4, 5, 7}) {
      const auto mod = [m](std::int64_t v) { return v % m; };
      expectEncodesAt(one, {{"m", m}}, {m}, {m, c}, [&](const Value &i, const Value &j) -> std::complex<double> {
        return i[0] == mod(j[0] + t1[static_cast<std::size_t>(j[1])]) ? 1.0 : 0.0;
      });
      expectEncodesAt(oneMirror, {{"m", m}}, {m, c}, {m}, [&](const Value &i, const Value &j) -> std::complex<double> {
        return mod(i[0] + t1[static_cast<std::size_t>(i[1])]) == j[0] ? 1.0 : 0.0;
      });
      expectEncodesAt(two, {{"m", m}}, {m, m}, {m, m, c}, [&](const Value &i, const Value &j) -> std::complex<double> {
        const auto u = static_cast<std::size_t>(j[2]);
        return i[0] == mod(j[0] + t1[u]) && i[1] == mod(j[1] + t2[u]) ? 1.0 : 0.0;
      });
      expectEncodesAt(twoMirror, {{"m", m}}, {m, m, c}, {m, m},
                      [&](const Value &i, const Value &j) -> std::complex<double> {
                        const auto u = static_cast<std::size_t>(i[2]);
                        return mod(i[0] + t1[u]) == j[0] && mod(i[1] + t2[u]) == j[1] ? 1.0 : 0.0;
                      });
      expectEncodesAt(mixed, {{"m", m}}, {m, m}, {m, m, c},
                      [&](const Value &i, const Value &j) -> std::complex<double> {
                        const auto u = static_cast<std::size_t>(j[2]);
                        return i[0] == mod(j[0] + j[2]) && i[1] == mod(j[1] + t2[u]) ? 1.0 : 0.0;
                      });
    }
  }
}

// The lemma's T and R are the circuit's exactly (only its qubits a bound): the table forms, forward and mirror, c = 2
// to 5 (a non-power-of-2 modulus, the modular adder under w(c) controls, and 8, a power of 2).
TEST_F(TableGatherTest, TAndRAreExact) {
  for (const std::int64_t c : {2, 3, 4, 5}) {
    const std::string cs = std::to_string(c);
    const std::string tables = tableDecl("t1", offsets(c, 1)) + tableDecl("t2", offsets(c, 3));
    const std::vector<std::string> narrow{"m", "m"};
    const std::vector<std::string> wide{"m", "m", cs};
    const std::vector<std::string> texts{
        program("m >= 5", tables, "[$i.1 == ($j.1 + @t1[$j.3]) mod m and $i.2 == ($j.2 + @t2[$j.3]) mod m]", narrow,
                wide),
        program("m >= 5", tables, "[($i.1 + @t1[$i.3]) mod m == $j.1 and ($i.2 + @t2[$i.3]) mod m == $j.2]", wide,
                narrow)};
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

// What it leaves, each to another realization: an entry at or past the modulus (decided at the targets), a negative
// entry, a table read at a component that is not z, a conjunction with a bare component, a z offset past the modulus
// (M < c), a dimension without a modulus beside one with.
TEST_F(TableGatherTest, WhatItLeaves) {
  const std::vector<std::string> narrow{"m", "m"};
  const std::vector<std::string> wide{"m", "m", "4"};
  const std::string both = "[$i.1 == ($j.1 + @t[$j.3]) mod m and $i.2 == ($j.2 + @t[$j.3]) mod m]";
  const auto gathers = [&](const std::string &text, std::int64_t m) {
    return head(text, {{"m", std::to_string(m)}}).realization.starts_with("gather");
  };
  EXPECT_TRUE(gathers(program("m >= 1", tableDecl("t", {0, 1, 2, 3}), both, narrow, wide), 4));
  EXPECT_FALSE(gathers(program("m >= 1", tableDecl("t", {0, 1, 2, 4}), both, narrow, wide), 4)); // 4 = m
  EXPECT_FALSE(gathers(program("m >= 1", tableDecl("t", {0, 1, 2, 3}), both, narrow, wide), 3)); // 3 = m
  EXPECT_FALSE(gathers(program("m >= 1", tableDecl("t", {0, -1, 2, 3}), both, narrow, wide), 5));
  EXPECT_FALSE(gathers(program("m >= 1", tableDecl("t", {0, 1, 2, 3}),
                               "[$i.1 == ($j.1 + @t[$j.2]) mod m and $i.2 == ($j.2 + @t[$j.3]) mod m]", narrow, wide),
                       5));
  EXPECT_FALSE(gathers(program("m >= 1", tableDecl("t", {0, 1, 2, 3}),
                               "[$i.1 == ($j.1 + @t[$j.3]) mod m and $i.2 == $j.2]", narrow, wide),
                       5));
  EXPECT_FALSE(gathers(program("m >= 1", tableDecl("t", {0, 1, 2, 3}),
                               "[$i.1 == ($j.1 + @t[$j.3]) mod m and $i.2 == $j.2 + @t[$j.3]]", narrow, wide),
                       5));
  EXPECT_FALSE(
      gathers(program("m >= 1", "", "[$i.1 == ($j.1 + $j.3) mod m and $i.2 == ($j.2 + $j.3) mod m]", narrow, wide),
              3)); // z itself past the modulus
}

// The eval programs' own sizes: the gather with M = 2^n, the report at n = 3 and 2^100 with the same work, polylog T,
// and the circuit written at n = 100 having the lemma's counts.
TEST_F(TableGatherTest, AtAHugeN) {
  const std::string huge = "100";
  const std::string tables = tableDecl("ox", {0, 1, 0, 1}) + tableDecl("oy", {0, 0, 1, 1});
  const std::vector<std::string> narrow{"2 ^ n", "2 ^ n"};
  const std::vector<std::string> wide{"2 ^ n", "2 ^ n", "4"};
  const std::string forward =
      program("n >= 1", tables, "[$i.1 == ($j.1 + @ox[$j.3]) mod 2 ^ n and $i.2 == ($j.2 + @oy[$j.3]) mod 2 ^ n]",
              narrow, wide);
  const std::string mirror =
      program("n >= 1", tables, "[($i.1 + @ox[$i.3]) mod 2 ^ n == $j.1 and ($i.2 + @oy[$i.3]) mod 2 ^ n == $j.2]", wide,
              narrow);
  for (const std::string &text : {forward, mirror}) {
    const std::optional<compiler::ResultReport> small = report(text, {{"n", "3"}});
    const Compiled::Work smallWork = work_;
    const std::optional<compiler::ResultReport> big = report(text, {{"n", huge}});
    ASSERT_TRUE(small && big) << diagnostics_;
    EXPECT_EQ(big->realization.rfind("gather", 0), 0U) << big->realization;
    EXPECT_EQ(big->alpha.decimal.front(), "2.000000000");
    EXPECT_TRUE(big->efficient) << big->realization;
    expectWorkAsSmall(smallWork);
    Request request; // lowering on: the file's counts against the lemma's
    request.targets.push_back({{"n", huge}});
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(compiled.has_value()) << diagnostics_;
    ASSERT_FALSE((*compiled)->failed()) << diagnostics_;
    const compiler::Report &r = (*compiled)->report();
    ASSERT_FALSE(r.circuits.empty());
    EXPECT_EQ(r.circuits.front().t, reportInteger(r.frontier.front().t.at.front()));
    EXPECT_EQ(r.circuits.front().r, reportInteger(r.frontier.front().r.at.front()));
  }
}

// The translation maps on the table forms: L @ (I ⊗ k) @ R with L the gather by T[z], the zero summand found where the
// unit forms' is, at their α, simulated (the assembled matrix entry by entry): a 1D lumped mass, the corners swapped
// or both at one node (T not injective: all four pairs meet, simulated), and Q1's two dimensions with the unit form's
// own α.
std::string assembled(const std::string &tables, const std::string &gather, const std::string &elementWeight,
                      const std::vector<std::string> &node, const std::vector<std::string> &element,
                      const std::string &domain) {
  const std::string g = matrixType(node, element);
  const std::string gt = matrixType(element, node);
  const std::string q = matrixType(element, element);
  const std::string out = matrixType(node, node);
  return R"mb(marble.program ")mb" + domain + R"mb(" {
)mb" + tables +
         R"mb(    %0 = marble.comp "i", "j" (#marble.scalar<")mb" + gather + R"mb(">) : )mb" + g + R"mb(
    %1 = marble.comp "i", "j" (#marble.scalar<")mb" +
         elementWeight + R"mb(">) : )mb" + q + "\n    %2 = marble.adjoint %0 : " + g + " -> " + gt +
         "\n    %3 = marble.matmul %0, %1, %2 : (" + g + ", " + q + ", " + gt + ") -> " + out +
         "\n    marble.return %3 : " + out + "\n  }";
}

TEST_F(TableGatherTest, OneDimensionalAssembly) {
  const std::string kTable = "    marble.table @k : scalar [\"2\", \"2\"] = [\"1\", \"0\", \"0\", \"0\"]\n";
  const std::string weight = "[$i.1 == $j.1] * @k{$i.2, $j.2}";
  const std::string unit = assembled(kTable, "[$i == ($j.1 + $j.2) mod m]", weight, {"m"}, {"m", "2"}, "m >= 3");
  const std::string unitAlpha = head(unit, {{"m", "4"}}).alpha.decimal.front();
  EXPECT_EQ(unitAlpha, "1.000000000");
  for (const Table &t : {Table{0, 1}, Table{1, 0}, Table{0, 0}}) {
    const std::string text =
        assembled(kTable + tableDecl("t", t), "[$i == ($j.1 + @t[$j.2]) mod m]", weight, {"m"}, {"m", "2"}, "m >= 3");
    const compiler::ResultReport h = head(text, {{"m", "4"}});
    if (t[0] != t[1]) { // both corners at one node: another realization stands (the map's), no worse than 2
      EXPECT_NE(h.realization.find("k + Z"), std::string::npos) << t[0] << t[1] << " " << h.realization;
      EXPECT_EQ(h.alpha.decimal.front(), unitAlpha) << h.realization;
    } else {
      EXPECT_LE(reportDecimal(h.alpha.decimal.front()), 2.0 + kTolerance) << h.realization;
    }
    for (const std::int64_t m : {3, 4, 5}) {
      // k = diag(1, 0): the corner 0 of each element, at e + t₀; the matrix is the identity whichever node it lands on
      expectEncodesAt(text, {{"m", m}}, {m}, {m},
                      [&](const Value &i, const Value &j) -> std::complex<double> { return i[0] == j[0] ? 1.0 : 0.0; });
    }
  }
}

TEST_F(TableGatherTest, TwoDimensionalAssembly) {
  // k over the corners (z₁, z₂) / z = 2 z₁ + z₂: a non-symmetric element, 16 entries
  const std::array<std::int64_t, 16> k{3, -1, 0, 2, 1, 4, -2, 0, 0, 5, 1, -1, 2, 0, 1, 3};
  std::string entries;
  for (const std::int64_t v : k) {
    entries += (entries.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
  }
  const std::string flat = R"(    marble.table @k : scalar ["4", "4"] = [)" + entries + "]\n";
  const std::string unitK = R"(    marble.table @k : scalar ["2", "2", "2", "2"] = [)" + entries + "]\n";
  const std::string unit = assembled(unitK, "[$i.1 == ($j.1 + $j.3) mod m] * [$i.2 == ($j.2 + $j.4) mod m]",
                                     "[$i.1 == $j.1] * [$i.2 == $j.2] * @k{$i.3, $i.4, $j.3, $j.4}", {"m", "m"},
                                     {"m", "m", "2", "2"}, "m >= 3");
  const std::string tables = flat + tableDecl("ox", {0, 0, 1, 1}) + tableDecl("oy", {0, 1, 0, 1});
  const std::string text =
      assembled(tables, "[$i.1 == ($j.1 + @ox[$j.3]) mod m and $i.2 == ($j.2 + @oy[$j.3]) mod m]",
                "[$i.1 == $j.1 and $i.2 == $j.2] * @k{$i.3, $j.3}", {"m", "m"}, {"m", "m", "4"}, "m >= 3");
  const compiler::ResultReport want = head(unit, {{"m", "4"}});
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_NE(h.realization.find("k + Z"), std::string::npos) << h.realization;
  EXPECT_EQ(h.alpha.decimal.front(), want.alpha.decimal.front()) << h.realization << "\n" << want.realization;
  for (const std::int64_t m : {3, 4}) {
    expectEncodesAt(text, {{"m", m}}, {m, m}, {m, m}, [&](const Value &i, const Value &j) -> std::complex<double> {
      double sum = 0;
      for (std::int64_t e1 = 0; e1 < m; ++e1) {
        for (std::int64_t e2 = 0; e2 < m; ++e2) {
          for (std::int64_t a = 0; a < 4; ++a) {
            for (std::int64_t b = 0; b < 4; ++b) {
              const bool row = i[0] == (e1 + a / 2) % m && i[1] == (e2 + a % 2) % m;
              const bool col = j[0] == (e1 + b / 2) % m && j[1] == (e2 + b % 2) % m;
              sum += row && col ? static_cast<double>(k[static_cast<std::size_t>(a * 4 + b)]) : 0.0;
            }
          }
        }
      }
      return sum;
    });
  }
}

} // namespace
} // namespace marble::compile::testing
