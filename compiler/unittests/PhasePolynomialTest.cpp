// The phase polynomial class of the diagonal (PhasePolynomial.h): phase(P(x), M) and (−1)^P(x), P a polynomial in
// x's components, as phases on its bits under their products' others. Each circuit simulated against its diagonal
// (padded registers too), its lemma counted against it (CompileFixture::expectCounted, T, R and qubits exact), at
// several sizes.

#include <cmath>
#include <complex>
#include <numbers>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

std::string program(const std::string &weight, const std::string &shape, const std::string &domain) {
  const std::string type = "!marble.matrix<[" + shape + "], [" + shape + "]>";
  return "marble.program \"" + domain + "\" {\n    %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j] * " +
         weight + "\">) : " + type + "\n    marble.return %0 : " + type + "\n  }";
}

class PhasePolynomialTest : public CompileFixture {
protected:
  // diag(c·e^(2πi·(q·x² + a·x + b)/M)) at each size, the headline the class
  void expectChirp(const std::string &weight, const std::string &shape, const std::string &domain, const char *param,
                   const std::vector<std::int64_t> &sizes, const std::function<std::int64_t(std::int64_t)> &extent,
                   const std::function<std::complex<double>(std::int64_t, std::int64_t)> &value) {
    const std::string text = program(weight, shape, domain);
    for (const std::int64_t n : sizes) {
      EXPECT_EQ(headline(text, {{param, n}}), "diagonal⟨phase polynomial⟩") << weight << " at " << n;
      const std::int64_t m = extent(n);
      expectEncodesAt(text, {{param, n}}, {m}, {m}, [&](const Value &row, const Value &col) -> std::complex<double> {
        return row == col ? value(row[0], n) : 0.0;
      });
    }
  }
};

std::complex<double> turns(double t) { return std::polar(1.0, 2 * std::numbers::pi * t); }

// A chirp on Range N (padded) and on 2^n, its modulus a parameter, a literal not a power of 2, and 2·N.
TEST_F(PhasePolynomialTest, Chirps) {
  const auto same = [](std::int64_t n) { return n; };
  expectChirp("phase($i * $i, N)", R"("N")", "N >= 2", "N", {2, 3, 5, 8}, same, [](std::int64_t x, std::int64_t n) {
    return turns(static_cast<double>(x * x) / static_cast<double>(n));
  });
  expectChirp("phase($i * $i, 7)", R"("N")", "N >= 2", "N", {3, 6}, same,
              [](std::int64_t x, std::int64_t) { return turns(static_cast<double>(x * x) / 7); });
  expectChirp("phase($i * ($i + 1), 2 * N)", R"("N")", "N >= 2", "N", {3, 4, 6}, same,
              [](std::int64_t x, std::int64_t n) {
                return turns(static_cast<double>(x * (x + 1)) / (2.0 * static_cast<double>(n)));
              });
  const auto power = [](std::int64_t n) {
    return static_cast<std::int64_t>(std::uint64_t{1} << static_cast<std::uint64_t>(n));
  };
  expectChirp("phase($i * $i, 2 ^ n)", R"("2^n")", "n >= 1", "n", {1, 2, 3, 4}, power,
              [&](std::int64_t x, std::int64_t n) {
                return turns(static_cast<double>(x * x) / static_cast<double>(power(n)));
              });
}

// Every coefficient: a negative q beside a linear term, half-integers (x·(x + 1)/2), a constant (a global phase), a
// scale, a modulus below 0.
TEST_F(PhasePolynomialTest, Coefficients) {
  const auto same = [](std::int64_t n) { return n; };
  expectChirp("phase(-3 * $i * $i + $i, N)", R"("N")", "N >= 2", "N", {3, 5}, same, [](std::int64_t x, std::int64_t n) {
    return turns(static_cast<double>(-3 * x * x + x) / static_cast<double>(n));
  });
  expectChirp("phase($i * ($i + 1) / 2, N)", R"("N")", "N >= 2", "N", {3, 5, 6}, same,
              [](std::int64_t x, std::int64_t n) {
                return turns(static_cast<double>(x * (x + 1)) / (2.0 * static_cast<double>(n)));
              });
  expectChirp(
      "2 * phase(3 * $i * $i + 5 * $i + 1, 12)", R"("N")", "N >= 2", "N", {4, 5}, same,
      [](std::int64_t x, std::int64_t) { return 2.0 * turns(static_cast<double>(3 * x * x + 5 * x + 1) / 12); });
  expectChirp("phase($i * $i, -5)", R"("N")", "N >= 2", "N", {4}, same,
              [](std::int64_t x, std::int64_t) { return turns(static_cast<double>(x * x) / -5.0); });
}

// A cubic, its triples under two controls; a coefficient that is a parameter.
TEST_F(PhasePolynomialTest, Degrees) {
  const auto same = [](std::int64_t n) { return n; };
  expectChirp("phase($i * $i * $i, N)", R"("N")", "N >= 2", "N", {3, 5, 8}, same, [](std::int64_t x, std::int64_t n) {
    return turns(static_cast<double>(x * x * x) / static_cast<double>(n));
  });
  expectChirp("phase(-2 * $i * $i * $i + $i * $i, 9)", R"("N")", "N >= 2", "N", {4, 6}, same,
              [](std::int64_t x, std::int64_t) { return turns(static_cast<double>(-2 * x * x * x + x * x) / 9); });
  const std::string text = program("phase(n * $i * $i + $i, N)", R"("N")", "N >= 2, n >= 1");
  for (const auto &[N, n] : std::vector<std::pair<std::int64_t, std::int64_t>>{{3, 1}, {5, 3}, {6, 4}}) {
    EXPECT_EQ(headline(text, {{"N", N}, {"n", n}}), "diagonal⟨phase polynomial⟩");
    expectEncodesAt(
        text, {{"N", N}, {"n", n}}, {N}, {N}, [&](const Value &row, const Value &col) -> std::complex<double> {
          return row == col ? turns(static_cast<double>(n * row[0] * row[0] + row[0]) / static_cast<double>(N)) : 0.0;
        });
  }
}

// Two components: a product across them (the pairs of their bits), a sign, the components padded apart.
TEST_F(PhasePolynomialTest, Components) {
  const auto pair = [&](const std::string &weight, std::int64_t n, const std::function<double(Value)> &turnsAt) {
    const std::string type = R"(!marble.matrix<["N", "N"], ["N", "N"]>)";
    const std::string text = "marble.program \"N >= 2\" {\n    %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"[($i.1, "
                             "$i.2) == ($j.1, $j.2)] * " +
                             weight + "\">) : " + type + "\n    marble.return %0 : " + type + "\n  }";
    EXPECT_EQ(headline(text, {{"N", n}}), "diagonal⟨phase polynomial⟩") << weight << " at " << n;
    expectEncodesAt(text, {{"N", n}}, {n, n}, {n, n}, [&](const Value &row, const Value &col) -> std::complex<double> {
      return row == col ? turns(turnsAt(row)) : 0.0;
    });
  };
  for (const std::int64_t n : {2, 3, 5}) {
    const auto d = static_cast<double>(n);
    pair("phase($i.1 * $i.2, N)", n, [&](const Value &v) { return static_cast<double>(v[0] * v[1]) / d; });
    pair("(-1) ^ ($i.1 * $i.2 + $i.1)", n, [&](const Value &v) { return static_cast<double>(v[0] * v[1] + v[0]) / 2; });
    pair("phase($i.1 * $i.1 * $i.2 - 3 * $i.2, N)", n,
         [&](const Value &v) { return static_cast<double>(v[0] * v[0] * v[1] - 3 * v[1]) / d; });
  }
}

// The class of wrong signs (a register of two components listed the last component first, and the
// phases were put on the bits in that order): a generated family over two components of different extents (so that a
// swapped order cannot hide in equal widths, padded and unpadded), each polynomial in x and y simulated against its
// diagonal. Every polynomial reads both components, or one of them with its own power.
TEST_F(PhasePolynomialTest, TwoComponentsOfDifferentExtents) {
  struct Case {
    const char *weight;
    std::int64_t modulus;
    std::function<std::int64_t(std::int64_t, std::int64_t)> numerator;
  };
  const std::vector<Case> cases{
      {.weight = "$i.1 * $i.2", .modulus = 0, .numerator = [](std::int64_t x, std::int64_t y) { return x * y; }},
      {.weight = "$i.1 * $i.1 * $i.2",
       .modulus = 7,
       .numerator = [](std::int64_t x, std::int64_t y) { return x * x * y; }},
      {.weight = "$i.1 * $i.2 * $i.2 + $i.1",
       .modulus = 8,
       .numerator = [](std::int64_t x, std::int64_t y) { return x * y * y + x; }},
      {.weight = "$i.1 * $i.1 + 3 * $i.2",
       .modulus = 5,
       .numerator = [](std::int64_t x, std::int64_t y) { return x * x + 3 * y; }},
      {.weight = "3 * $i.1 * $i.2 - $i.2 + 2",
       .modulus = 6,
       .numerator = [](std::int64_t x, std::int64_t y) { return 3 * x * y - y + 2; }},
  };
  const std::string type = R"(!marble.matrix<["A", "B"], ["A", "B"]>)";
  for (const Case &c : cases) {
    const std::string modulus = c.modulus == 0 ? "A" : std::to_string(c.modulus);
    std::string text =
        "marble.program \"A >= 2, B >= 2\" {\n    %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"[($i.1, $i.2) == "
        "($j.1, $j.2)] * phase(";
    text += c.weight;
    text += ", " + modulus;
    text += ")\">) : " + type;
    text += "\n    marble.return %0 : " + type;
    text += "\n  }";
    for (const auto &[a, b] :
         std::vector<std::pair<std::int64_t, std::int64_t>>{{2, 3}, {3, 2}, {3, 5}, {5, 3}, {4, 3}, {2, 5}}) {
      const double m = c.modulus == 0 ? static_cast<double>(a) : static_cast<double>(c.modulus);
      EXPECT_EQ(headline(text, {{"A", a}, {"B", b}}), "diagonal⟨phase polynomial⟩")
          << c.weight << " at " << a << "," << b;
      expectEncodesAt(text, {{"A", a}, {"B", b}}, {a, b}, {a, b},
                      [&](const Value &row, const Value &col) -> std::complex<double> {
                        return row == col ? turns(static_cast<double>(c.numerator(row[0], row[1])) / m) : 0.0;
                      });
    }
  }
}

// What it leaves: a phase reading x through an operation (x div 2 is no polynomial in x), a phase of no integer.
TEST_F(PhasePolynomialTest, WhatItLeaves) {
  EXPECT_NE(headline(program("phase(($i div 2) * $i, N)", R"("N")", "N >= 2"), {{"N", 5}}),
            "diagonal⟨phase polynomial⟩");
  EXPECT_NE(headline(program("exp($i * $i / N)", R"("N")", "N >= 2"), {{"N", 5}}), "diagonal⟨phase polynomial⟩");
}

} // namespace
} // namespace marble::compile::testing
