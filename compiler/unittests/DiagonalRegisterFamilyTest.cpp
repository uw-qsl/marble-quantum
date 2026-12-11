// The register diagonal's whole components (DiagonalRegisterRead.cpp): a family's index read in its body's weight,
// beside a few bits of x or alone, under ⊕ and under Σ (a map beside it), and x's parameter-free component beside its
// parametric one's bits. Every circuit simulated against its matrix and its lemma counted against it, gates too.

#include <complex>
#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::string matrix(const std::string &shape) { return "!marble.matrix<[" + shape + "], [" + shape + "]>"; }

// `op` "t" over Range `extent` of `body` (its ops, %1 on, the last yielded) on `shape` ← `shape`.
std::string family(const std::string &op, const std::string &extent, const std::vector<std::string> &body,
                   const std::string &shape, const std::string &domain) {
  const std::string outer = matrix(op == "dsum" ? "\"" + extent + "\", " + shape : shape);
  std::string text =
      "marble.program \"" + domain + "\" {\n  %0 = marble." + op + R"( "t" : !marble.shape<[")" + extent + "\"]> {\n";
  for (std::size_t k = 0; k < body.size(); ++k) {
    text += "    %" + std::to_string(k + 1) + " = " + body[k] + " : " + matrix(shape) + "\n";
  }
  return text + "    marble.yield %" + std::to_string(body.size()) + " : " + matrix(shape) + "\n  } : " + outer +
         "\n  marble.return %0 : " + outer + "\n}";
}

std::string comp(const std::string &weight) { return R"(marble.comp "i", "j" (#marble.scalar<")" + weight + "\">)"; }
std::string scale(const std::string &factor) { return "marble.scale (#marble.scalar<\"" + factor + "\">) %1"; }

double bit(std::int64_t x, int k) { return static_cast<double>(shr(x, static_cast<unsigned>(k)) % 2); }
std::complex<double> phase(double k, double m) { return std::polar(1.0, 2 * std::numbers::pi * k / m); }
std::complex<double> on(const Value &a, const Value &b, std::complex<double> v) { return a == b ? v : 0.0; }

struct Case {
  std::string text;
  std::string param;
  std::vector<std::int64_t> sizes;
  std::function<std::vector<std::int64_t>(std::int64_t)> shape; // rows (= cols) at a size
  std::function<std::complex<double>(const Value &, const Value &, std::int64_t)> entry;
  std::string word; // in the headline
};

// ⊕ t. ⟦(−1)^(t·x₀)⟧ and ⊕ t. ⟦phase(t·x₀ + x₁, 3)⟧ (t beside bits), ⊕ t. (t + 1)·I (t alone), Σ t. phase(t, 3)·⟦[x =
// y + t mod N]⟧ (t beside a map), and ⟦phase(x.1·x.2₀, 3)⟧ on Range 3 × Range N (x.1 whole beside x.2's bit).
std::vector<Case> cases() {
  const std::string q = R"("2 ^ n")";
  const std::string r = R"("N")";
  const auto over = [](std::int64_t e, bool qubits) {
    return [=](std::int64_t k) { return std::vector<std::int64_t>{e, qubits ? pow2(k) : k}; };
  };
  return {
      {.text = family("dsum", "2", {comp("[$i == $j] * (-1) ^ ($t * ($i & 1))")}, q, "n >= 2"),
       .param = "n",
       .sizes = {2, 3},
       .shape = over(2, true),
       .entry = [](const Value &a, const Value &b,
                   std::int64_t) { return on(a, b, a[0] == 1 && bit(a[1], 0) == 1 ? -1.0 : 1.0); },
       .word = "diagonal⟨bits⟨"},
      {.text = family("dsum", "3", {comp("[$i == $j] * phase($t * ($i & 1) + ($i >> 1 & 1), 3)")}, r, "N >= 5"),
       .param = "N",
       .sizes = {5, 8},
       .shape = over(3, false),
       .entry =
           [](const Value &a, const Value &b, std::int64_t) {
             return on(a, b, phase((static_cast<double>(a[0]) * bit(a[1], 0)) + bit(a[1], 1), 3));
           },
       .word = "bits⟨"},
      {.text = family("dsum", "3", {comp("[$i == $j]"), scale("$t + 1")}, r, "N >= 2"),
       .param = "N",
       .sizes = {2, 5},
       .shape = over(3, false),
       .entry = [](const Value &a, const Value &b, std::int64_t) { return on(a, b, static_cast<double>(a[0]) + 1); },
       .word = "diagonal⟨family⟨"},
      {.text = family("sum", "3", {comp("[$i == ($j + $t) mod N]"), scale("phase($t, 3)")}, r, "N >= 3"),
       .param = "N",
       .sizes = {3, 5, 7},
       .shape = [](std::int64_t k) { return std::vector<std::int64_t>{k}; },
       .entry = [](const Value &a, const Value &b, std::int64_t n) -> std::complex<double> {
         std::complex<double> v = 0.0;
         for (std::int64_t t = 0; t < 3; ++t) {
           v += a[0] == (b[0] + t) % n ? phase(static_cast<double>(t), 3) : 0.0;
         }
         return v;
       },
       .word = "diagonal⟨family⟨"},
      {.text = "marble.program \"N >= 2\" {\n  %0 = " +
               comp("[$i.1 == $j.1] * [$i.2 == $j.2] * phase($i.1 * ($i.2 & 1), 3)") + " : " + matrix(R"("3", "N")") +
               "\n  marble.return %0 : " + matrix(R"("3", "N")") + "\n}",
       .param = "N",
       .sizes = {2, 5},
       .shape = over(3, false),
       .entry = [](const Value &a, const Value &b,
                   std::int64_t) { return on(a, b, phase(static_cast<double>(a[0]) * bit(a[1], 0), 3)); },
       .word = "diagonal⟨bits⟨"},
  };
}

class DiagonalRegisterFamilyTest : public CompileFixture {};

// Each case simulated at its sizes, efficient and exact, its headline the register diagonal's.
TEST_F(DiagonalRegisterFamilyTest, Encodes) {
  for (const Case &c : cases()) {
    for (const std::int64_t n : c.sizes) {
      expectEncodesAt(c.text, {{c.param, n}}, c.shape(n), c.shape(n),
                      [&](const Value &a, const Value &b) { return c.entry(a, b, n); });
      const std::optional<compiler::ResultReport> head = report(c.text, {{c.param, std::to_string(n)}});
      ASSERT_TRUE(head.has_value()) << diagnostics_;
      EXPECT_NE(head->realization.find(c.word), std::string::npos) << c.text << ": " << head->realization;
      EXPECT_TRUE(head->efficient && countsExactAtEverySize(*head)) << head->realization;
    }
  }
}

// The lemma is the circuit, gates too, across sizes (padded registers among them).
TEST_F(DiagonalRegisterFamilyTest, TheLemmaIsTheCircuit) {
  for (const Case &c : cases()) {
    for (const std::int64_t n :
         c.param == "n" ? std::vector<std::int64_t>{2, 3, 5} : std::vector<std::int64_t>{5, 7, 8, 13, 33}) {
      Request request;
      request.targets.push_back({{c.param, std::to_string(n)}});
      std::optional<std::unique_ptr<Compiled>> compiled = compile(c.text, request);
      ASSERT_TRUE(compiled.has_value()) << diagnostics_;
      const compiler::Report &report = (*compiled)->report();
      ASSERT_EQ(report.circuits.size(), 1U);
      const compiler::ResultReport &h = report.frontier.front();
      const compiler::CircuitReport &circuit = report.circuits[0];
      const std::string where = h.realization + " at " + std::to_string(n);
      EXPECT_EQ(std::to_string(circuit.t), h.t.at.front()) << where;
      EXPECT_EQ(std::to_string(circuit.r), h.r.at.front()) << where;
      EXPECT_EQ(std::to_string(circuit.qubits), h.qubits.at.front()) << where;
      EXPECT_EQ(std::to_string(circuit.gates), h.gates.at.front()) << where;
    }
  }
}

// What it leaves, still simulated right: a family's index over a parametric extent (⊕ t : Range n).
TEST_F(DiagonalRegisterFamilyTest, WhatItLeaves) {
  const std::string q = R"("2 ^ n")";
  const std::string text = family("dsum", "n", {comp("[$i == $j] * (-1) ^ ($t * ($i & 1))")}, q, "n >= 2");
  for (const std::int64_t n : {2, 3}) {
    const std::string realization = headline(text, {{"n", n}});
    EXPECT_TRUE(realization.find("bits⟨") == std::string::npos && realization.find("family⟨") == std::string::npos)
        << realization;
    expectEncodesAt(text, {{"n", n}}, {n, pow2(n)}, {n, pow2(n)}, [](const Value &a, const Value &b) {
      return on(a, b, a[0] % 2 == 1 && bit(a[1], 0) == 1 ? -1.0 : 1.0);
    });
  }
}

// Efficient at sizes no circuit is written for: N = 2^100 and n = 100.
TEST_F(DiagonalRegisterFamilyTest, Large) {
  for (const Case &c : cases()) {
    const std::string size = c.param == "n" ? "100" : "1267650600228229401496703205376";
    const std::optional<compiler::ResultReport> head = report(c.text, {{c.param, size}});
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_TRUE(head->efficient) << head->realization;
    EXPECT_NE(head->realization.find(c.word), std::string::npos) << head->realization;
  }
}

} // namespace
} // namespace marble::compile::testing
