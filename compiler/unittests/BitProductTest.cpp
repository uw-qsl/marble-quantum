// The bit-product class of the diagonal (BitExponential.h and the product over bits in DiagonalBitProduct.h):
// each circuit simulated against its diagonal and its lemma counted, α = Π_b A_b checked, the cases among them.

#include <bit>
#include <cmath>
#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;

std::string program(const std::string &weight, const std::string &shape, const std::string &decls = "",
                    const std::string &domain = "N >= 1") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    )mb" +
         decls + R"mb(
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * )mb" +
         weight + R"mb(">) : !marble.matrix<[)mb" + shape + "], [" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
         shape + "], [" + shape + R"mb(]>
  })mb";
}

class BitProductTest : public CompileFixture {
protected:
  void expectBits(const std::string &text, const Point &point, std::int64_t m,
                  const std::function<double(std::int64_t)> &t, double alpha) {
    expectEncodesAt(text, point, {m}, {m}, [t](const Value &row, const Value &col) -> std::complex<double> {
      return row == col ? t(row[0]) : 0.0;
    });
    Request request;
    request.lower = false;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const std::unique_ptr<Compiled> &compiled = *c;
    ASSERT_FALSE(compiled->report().frontier.empty()) << diagnostics_;
    const auto &head = compiled->report().frontier.front();
    EXPECT_EQ(head.realization, "diagonal⟨bit product⟩") << text;
    EXPECT_NEAR(reportDecimal(head.alpha.decimal.front()), alpha, 1e-9 * std::max(1.0, alpha)) << head.realization;
  }
};

// 2^(−x) on Range 3, 6, 8, 11 and 16, at α = 1, and 2^x on Range 5 at α = 128 (a bound: the maximum over every
// code, 2^7, its stored maximum 16). On a parametric shape: on a fixed one the table class builds these, at the exact
// maximum.
TEST_F(BitProductTest, Powers) {
  for (const std::int64_t m : {3, 6, 8, 11, 16}) {
    expectBits(
        program("0.5 ^ $i", R"("N")"), {{"N", m}}, m,
        [](std::int64_t x) { return std::pow(0.5, static_cast<double>(x)); }, 1.0);
  }
  expectBits(
      program("2.0 ^ $i", R"("N")"), {{"N", 5}}, 5,
      [](std::int64_t x) { return std::pow(2.0, static_cast<double>(x)); }, 128.0);
  expectBits(
      program("(-0.5) ^ $i", R"("N")"), {{"N", 6}}, 6,
      [](std::int64_t x) { return std::pow(-0.5, static_cast<double>(x)); }, 1.0);
  for (const std::int64_t n : {1, 2, 3, 5, 9}) { // a parametric shape: R each, exactly, for s = 1/2
    expectBits(
        program("0.5 ^ $i", R"("N")"), {{"N", n}}, n,
        [](std::int64_t x) { return std::pow(0.5, static_cast<double>(x)); }, 1.0);
  }
}

// s^(2^b) kept open past the enclosures' bits (ExactExprs::pow_open): each circuit is written, with its lemma's
// counts, at N = 2^24, 2^30 and 2^100, each power kept as an
// expression of 2^b bits rather than a number. −3's even powers are
// 3's, so a branch's ratio s^(2^b) / |s^(2^b)| is 1 as written.
TEST_F(BitProductTest, PowersOfManyBitsAreWrittenAtAnySize) {
  for (const std::string s : {"0.5", "1.5", "(-3.0)", "(-0.5)", "2.0"}) {
    for (const std::string n : {"16777216", "1073741824", "1267650600228229401496703205376"}) {
      Request request;
      request.targets.push_back({{"N", n}});
      std::optional<std::unique_ptr<Compiled>> compiled = compile(program(s + " ^ $i", R"("N")"), request);
      ASSERT_TRUE(compiled.has_value()) << diagnostics_;
      ASSERT_FALSE((*compiled)->failed()) << diagnostics_;
      const compiler::Report &report = (*compiled)->report();
      ASSERT_EQ(report.circuits.size(), 1U) << s << " at N = " << n;
      EXPECT_FALSE(report.circuits.front().refusal.has_value())
          << s << " at N = " << n << ": " << report.circuits.front().refusal.value_or("");
      expectCounted(report);
    }
  }
}

// (−1/2)^popcount(x) on Range 7, and the popcount over fewer or more bits than the register's.
TEST_F(BitProductTest, Popcounts) {
  const auto popcount = [](double s, std::int64_t bits) {
    return [s, bits](std::int64_t x) {
      return std::pow(s, static_cast<double>(std::popcount(static_cast<std::uint64_t>(x) &
                                                           (static_cast<std::uint64_t>(pow2(bits)) - 1))));
    };
  };
  expectBits(program("(-0.5) ^ (sum $1 : Range 3. ($i >> $1) & 1)", R"("N")"), {{"N", 7}}, 7, popcount(-0.5, 3), 1.0);
  expectBits(program("3.0 ^ (sum $1 : Range 2. ($i >> $1) & 1)", R"("N")"), {{"N", 7}}, 7, popcount(3.0, 2), 9.0);
  expectBits(program("(-2.0) ^ (sum $1 : Range 5. ($i >> $1) & 1)", R"("N")"), {{"N", 6}}, 6, popcount(-2.0, 5), 8.0);
  for (const std::int64_t n : {2, 3, 4}) {
    const std::int64_t m = pow2(n);
    expectBits(program("(-1.0) ^ (sum $1 : Range n. ($i >> $1) & 1)", R"("2 ^ n")", "", "n >= 1"), {{"n", n}}, m,
               popcount(-1.0, n), 1.0);
  }
}

// A factor of each bit written as a product over the bits, its values real or complex, read from x or from y (the
// same under [x = y]), with (−1)^parity(x) and a sum in a phase's exponent: on Qubits n, α = Π_b A_b. Where the two
// values of a bit have one modulus it is a phase on the bit alone (Z, S, T: (−1)^popcount no rotation,
// e^(iπ/4·popcount) a T a bit), else a scaling qubit's two rotations.
TEST_F(BitProductTest, PerBit) {
  const std::string bi = "($i >> $1 & 1)";
  const std::string bj = "($j >> $1 & 1)";
  consts_ = {{"c", "3"}};
  const auto popcount = [](std::int64_t x) { return std::popcount(static_cast<std::uint64_t>(x)); };
  struct Case {
    std::string weight;
    std::function<std::complex<double>(std::int64_t)> t;
    double alpha;
    std::int64_t tPerBit;
    std::int64_t rPerBit;
  };
  const std::vector<Case> cases{
      {.weight = "(prod $1 : Range n. (-1) ^ " + bi + ")",
       .t = [&](std::int64_t x) { return std::pow(-1.0, popcount(x)); },
       .alpha = 1,
       .tPerBit = 0,
       .rPerBit = 0},
      {.weight = "(prod $1 : Range n. 0.5 ^ " + bj + ")",
       .t = [&](std::int64_t x) { return std::pow(0.5, popcount(x)); },
       .alpha = 1,
       .tPerBit = 0,
       .rPerBit = 2},
      {.weight = "(prod $1 : Range n. (if " + bi + " == 1 then @c else 1))",
       .t = [&](std::int64_t x) { return std::pow(3.0, popcount(x)); },
       .alpha = 3,
       .tPerBit = 0,
       .rPerBit = 2},
      {.weight = "(prod $1 : Range n. im ^ " + bi + ")",
       .t = [&](std::int64_t x) { return std::pow(std::complex<double>(0, 1), popcount(x)); },
       .alpha = 1,
       .tPerBit = 0,
       .rPerBit = 0},
      {.weight = "(-1) ^ parity($i)",
       .t = [&](std::int64_t x) { return std::pow(-1.0, popcount(x)); },
       .alpha = 1,
       .tPerBit = 0,
       .rPerBit = 0},
      {.weight = "phase(sum $1 : Range n. " + bi + ", 8)",
       .t = [&](std::int64_t x) { return std::polar(1.0, std::numbers::pi / 4 * popcount(x)); },
       .alpha = 1,
       .tPerBit = 1,
       .rPerBit = 0},
      {.weight = "(-1) ^ parity($i) * (prod $1 : Range n. 2 ^ " + bj + ")",
       .t = [&](std::int64_t x) { return std::pow(-2.0, popcount(x)); },
       .alpha = 2,
       .tPerBit = 0,
       .rPerBit = 2},
  };
  for (const Case &c : cases) {
    for (const std::int64_t n : {1, 2, 3}) {
      const std::int64_t m = pow2(n);
      const std::string text = program(c.weight, R"("2 ^ n")", "marble.const @c", "n >= 1");
      expectEncodesAt(text, {{"n", n}}, {m}, {m}, [&](const Value &row, const Value &col) -> std::complex<double> {
        return row == col ? c.t(row[0]) : 0.0;
      });
      const std::optional<compiler::ResultReport> head = report(text, {{"n", std::to_string(n)}});
      ASSERT_TRUE(head.has_value()) << c.weight << diagnostics_;
      EXPECT_EQ(head->realization, "diagonal⟨bit product⟩") << c.weight;
      EXPECT_TRUE(head->efficient && countsExactAtEverySize(*head)) << c.weight;
      const double alpha = std::pow(c.alpha, static_cast<double>(n));
      EXPECT_NEAR(reportDecimal(head->alpha.decimal.front()), alpha, 1e-9 * alpha) << c.weight;
      EXPECT_EQ(head->t.at.front(), std::to_string(c.tPerBit * n)) << c.weight;
      EXPECT_EQ(head->r.at.front(), std::to_string(c.rPerBit * n)) << c.weight;
    }
  }
}

// A bracket in a product's body that reads no k, out of it where the product is over a bit at least (Π_k c = c for c
// 0 or 1): the pin [x = y] beside each bit's factor, last or first, over n bits and n − 1 (a size, so at least 1).
TEST_F(BitProductTest, APinInTheProduct) {
  const std::string bi = "($i >> $1 & 1)";
  const auto alone = [](std::string text) { return text.erase(text.find("[$i == $j] * "), 13); };
  const auto sign = [](std::int64_t x, std::int64_t bits) {
    return std::popcount(static_cast<std::uint64_t>(x % pow2(bits))) % 2 != 0 ? -1.0 : 1.0;
  };
  const std::string shorter = "(prod $1 : Range (n - 1). [$i == $j] * (-1) ^ " + bi + ")";
  for (const std::int64_t n : {2, 3}) {
    for (const std::string &weight : {"(prod $1 : Range n. (if " + bi + " == 1 then -1 else 1) * [$i == $j])",
                                      "(prod $1 : Range n. [$i == $j] * (-1) ^ " + bi + ")"}) {
      expectBits(
          alone(program(weight, R"("2 ^ n")", "", "n >= 1")), {{"n", n}}, pow2(n),
          [&](std::int64_t x) { return sign(x, n); }, 1.0);
    }
    expectBits(
        alone(program(shorter, R"("2 ^ n")", "", "n >= 2")), {{"n", n}}, pow2(n),
        [&](std::int64_t x) { return sign(x, n - 1); }, 1.0);
  }
  expectBits(
      alone(program(shorter, R"("2 ^ n")", "", "n >= 1")), {{"n", 2}}, 4, [&](std::int64_t x) { return sign(x, 1); },
      1.0); // n - 1 ≥ 1: a size is at least 1
}

// exp(a·x) as (exp a)^x and s^(a·x) as (s^a)^x, a closed and real: a literal, a fraction of the size, a const; s^a for
// a positive s, or an integer a. α = 1 where s^a < 1; e^(x/2) on Range 4 at its maximum e^(3/2), no padding code.
TEST_F(BitProductTest, Exponentials) {
  for (const std::int64_t m : {3, 5, 8}) {
    expectBits(
        program("exp(-$i)", R"("N")"), {{"N", m}}, m, [](std::int64_t x) { return std::exp(-static_cast<double>(x)); },
        1.0);
    expectBits(
        program("exp(-2 * $i)", R"("N")"), {{"N", m}}, m,
        [](std::int64_t x) { return std::exp(-2.0 * static_cast<double>(x)); }, 1.0);
    expectBits(
        program("exp(-$i / N)", R"("N")"), {{"N", m}}, m,
        [m](std::int64_t x) { return std::exp(-static_cast<double>(x) / static_cast<double>(m)); }, 1.0);
  }
  expectBits(
      program("exp($i / 2)", R"("N")"), {{"N", 4}}, 4,
      [](std::int64_t x) { return std::exp(static_cast<double>(x) / 2); }, std::exp(1.5));
  expectBits(
      program("(-0.5) ^ (2 * $i)", R"("N")"), {{"N", 5}}, 5,
      [](std::int64_t x) { return std::pow(0.25, static_cast<double>(x)); }, 1.0);
  consts_ = {{"b", "1/3"}};
  expectBits(
      program("exp(-@b * $i)", R"("N")", "marble.const @b"), {{"N", 6}}, 6,
      [](std::int64_t x) { return std::exp(-static_cast<double>(x) / 3); }, 1.0);
}

// c·t: α = |c|·Π_b A_b, arg c a global phase; a const base.
TEST_F(BitProductTest, Weights) {
  expectBits(
      program("-2 * 0.5 ^ $i", R"("N")"), {{"N", 5}}, 5,
      [](std::int64_t x) { return -2.0 * std::pow(0.5, static_cast<double>(x)); }, 2.0);
  consts_ = {{"s", "1/3"}};
  expectBits(
      program("@s ^ $i", R"("N")", "marble.const @s"), {{"N", 6}}, 6,
      [](std::int64_t x) { return std::pow(1.0 / 3, static_cast<double>(x)); }, 1.0);
}

} // namespace
} // namespace marble::compile::testing
