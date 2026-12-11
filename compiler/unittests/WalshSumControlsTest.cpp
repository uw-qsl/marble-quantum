// The Walsh-sum class under the combinators and at its edges (WalshSumDiagonal.h): every gate controlled by the sums
// and selections around it, what is not a Walsh sum, a register that is no power of 2, the work independent of the
// size.

#include "WalshSumFixture.h"

namespace marble::compile::testing {
namespace {

// Under a sum every gate takes one more control, and one more under each selection of a direct sum around it (the
// lemma's counts are the circuit's, 1 to 4 controls).
TEST_F(WalshSumTest, UnderSums) {
  const std::vector<std::string> weights{"(($j >> 1) & 1)", "(($j mod 2 ^ 2) ^ 2)", "[(($j >> 2) & 1) == 0]",
                                         "(sum $1 : Range 3. ($j >> $1) & 1)"};
  const auto each = [](std::int64_t x) {
    return std::vector<double>{kBit(x, 1), field(x, 0, 2) * field(x, 0, 2), 1.0 - kBit(x, 2),
                               static_cast<double>(std::popcount(static_cast<std::uint64_t>(shr(x, 0) % 8)))};
  };
  for (std::size_t count = 2; count <= weights.size(); ++count) {
    const std::vector<std::string> some(weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(count));
    for (const std::int64_t n : {3, 4}) {
      expectEncodesAt(chainOf(some, R"("2 ^ n")", "n >= 3"), {{"n", n}}, {pow2(n)}, {pow2(n)},
                      [&](const Value &row, const Value &col) -> std::complex<double> {
                        double total = 0;
                        for (std::size_t k = 0; k < count; ++k) {
                          total += each(row[0])[k];
                        }
                        return row == col ? total : 0.0;
                      });
    }
  }
}

TEST_F(WalshSumTest, UnderSelections) {
  for (unsigned depth = 1; depth <= 3; ++depth) {
    const std::vector<std::pair<std::string, std::function<double(std::int64_t)>>> weights{
        {"(($j mod 2 ^ 2) ^ 2)", [](std::int64_t x) { return field(x, 0, 2) * field(x, 0, 2); }},
        {"[(($j >> 1) & 1) == 0]", [](std::int64_t x) { return 1.0 - kBit(x, 1); }}};
    for (const auto &[weight, value] : weights) {
      const std::int64_t n = 3;
      std::vector<std::int64_t> shape(depth, 2);
      shape.push_back(pow2(n));
      expectEncodesAt(blocksOf(weight, depth, "n >= 3"), {{"n", n}}, shape, shape,
                      [&](const Value &row, const Value &col) -> std::complex<double> {
                        if (row != col) {
                          return 0.0;
                        }
                        const std::int64_t x = row.back();
                        double total = 1;
                        for (unsigned k = 0; k < depth; ++k) {
                          total += static_cast<double>(row[k]);
                        }
                        return total + value(x);
                      });
    }
  }
}

// What compiling reads does not grow with the size: the same e-graph, the steps within a factor of 4 (the number of
// Walsh terms is read as an expression, never counted).
TEST_F(WalshSumTest, WorkDoesNotDependOnTheSize) {
  const std::string text = program(kKinetic, R"mb("2 ^ (2 * n)")mb", "", "n >= 2");
  ASSERT_TRUE(report(text, {{"n", "3"}}).has_value()) << diagnostics_;
  const Compiled::Work small = work_;
  for (const char *n : {"17", "100", "1000"}) {
    const std::optional<compiler::ResultReport> r = report(text, {{"n", n}});
    ASSERT_TRUE(r.has_value()) << n << ": " << diagnostics_;
    EXPECT_EQ(r->realization, kWalsh) << n;
    expectWorkAsSmall(small);
  }
}

// Not Walsh sums: a cubic in the bits, an exponential, a bit-dependent coefficient, a window past the register.
TEST_F(WalshSumTest, NotWalshSums) {
  for (const std::string weight : {"(($j >> 0) & 1) * (($j >> 1) & 1) * (($j >> 2) & 1)", "(($j mod 2 ^ 2) ^ 3)",
                                   "exp(($j mod 2 ^ 2))", "(sum $1 : Range 3. $1 * (($j >> $1) & 1))"}) {
    EXPECT_NE(headline(program(weight, R"("2 ^ n")", "", "n >= 3"), {{"n", 4}}), kWalsh) << weight;
  }
  EXPECT_NE(headline(program("(($j >> 5) & 1) * 2", R"("2 ^ n")", "", "n >= 3"), {{"n", 4}}), kWalsh);
}

// A register that is no power of 2: the padding codes are 0, and the window inside it.
TEST_F(WalshSumTest, Padding) {
  for (const std::int64_t m : {5, 6, 7}) {
    expectWalsh(
        program("(($j mod 2 ^ 2) ^ 2)", R"("N")", "", "N >= 4"), {{"N", m}}, m,
        [](std::int64_t x) { return field(x, 0, 2) * field(x, 0, 2); }, 9.0);
  }
}

// Random polynomials of degree 2 in the bits of a 5-bit register: sums of products of bits, predicates, windows and
// popcounts with small coefficients (the weight and its value written together), each circuit simulated on every
// column. Whatever class takes a weight, it encodes it; the Walsh sums among them are exact at their lemmas.
TEST_F(WalshSumTest, RandomPolynomials) {
  struct Atom {
    std::string text;
    std::function<double(std::int64_t)> value;
  };
  std::vector<Atom> factors;
  for (std::int64_t k = 0; k < 5; ++k) {
    const std::string at = "(($j >> " + std::to_string(k) + ") & 1)";
    factors.push_back({.text = at, .value = [k](std::int64_t x) { return kBit(x, k); }});
    factors.push_back({.text = "[" + at + " == 0]", .value = [k](std::int64_t x) { return 1.0 - kBit(x, k); }});
  }
  for (std::int64_t a = 0; a < 3; ++a) {
    for (std::int64_t n = 1; n <= 5 - a; ++n) {
      factors.push_back({.text = "(($j div 2 ^ " + std::to_string(a) + ") mod 2 ^ " + std::to_string(n) + ")",
                         .value = [a, n](std::int64_t x) { return field(x, a, n); }});
      factors.push_back(
          {.text = "(sum $1 : Range " + std::to_string(n) + ". ($j >> ($1 + " + std::to_string(a) + ")) & 1)",
           .value = [a, n](std::int64_t x) {
             return static_cast<double>(
                 std::popcount(static_cast<std::uint64_t>(shr(x, static_cast<unsigned>(a)) % pow2(n))));
           }});
    }
  }
  std::uint64_t state = 0x9e3779b97f4a7c15ULL; // a fixed sequence
  const auto next = [&](std::uint64_t below) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (state >> 33U) % below;
  };
  int walsh = 0;
  for (int round = 0; round < 16; ++round) {
    std::string weight = "(";
    std::vector<std::function<double(std::int64_t)>> terms;
    const std::uint64_t count = 1 + next(3);
    for (std::uint64_t t = 0; t < count; ++t) {
      const Atom &a = factors[next(factors.size())];
      const Atom &b = factors[next(factors.size())];
      const std::int64_t coef = static_cast<std::int64_t>(next(7)) - 3;
      const std::uint64_t kind = next(3); // a, a·b, a²
      weight += (t > 0 ? " + " : "") + std::string("(") + std::to_string(coef) + ") * " + a.text +
                (kind == 1   ? " * " + b.text
                 : kind == 2 ? " * " + a.text
                             : "");
      terms.push_back([coef, a, b, kind](std::int64_t x) {
        const double first = a.value(x);
        return static_cast<double>(coef) * first * (kind == 0 ? 1.0 : kind == 1 ? b.value(x) : first);
      });
    }
    const std::int64_t constant = static_cast<std::int64_t>(next(5)) - 2;
    weight += " + (" + std::to_string(constant) + "))";
    expectEncodesAt(program(weight, R"("2 ^ n")", "", "n >= 5"), {{"n", 5}}, {32}, {32},
                    [&](const Value &row, const Value &col) -> std::complex<double> {
                      auto total = static_cast<double>(constant);
                      for (const auto &term : terms) {
                        total += term(row[0]);
                      }
                      return row == col ? total : 0.0;
                    });
    if (HasFailure()) {
      ADD_FAILURE() << weight;
      return;
    }
    walsh += headline(program(weight, R"("2 ^ n")", "", "n >= 5"), {{"n", 5}}).find("Walsh") != std::string::npos;
  }
  EXPECT_GE(walsh, 8) << "the Walsh sum takes most of these weights";
}

} // namespace
} // namespace marble::compile::testing
