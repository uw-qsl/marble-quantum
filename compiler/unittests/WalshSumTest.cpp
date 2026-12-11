// The Walsh-sum class of the diagonal (WalshSumDiagonal.h): each circuit simulated
// against its diagonal and its lemma counted, α checked against the transform of the weight.

#include "WalshSumFixture.h"

namespace marble::compile::testing {
namespace {

// (x div 2^a) mod 2^n squared: α = (2^n − 1)², one product group of two equal windows.
TEST_F(WalshSumTest, SquareOfAWindow) {
  for (const std::int64_t n : {3, 4}) {
    expectWalsh(
        program("(($j div 2 ^ 1) mod 2 ^ 2) ^ 2", R"("2 ^ n")", "", "n >= 3"), {{"n", n}}, pow2(n),
        [](std::int64_t x) { return field(x, 1, 2) * field(x, 1, 2); }, 9.0);
  }
}

// The first-quantized kinetic energy's form: ½ Σ_k (the n − 1 low bits of component k)², at α = ½·K·(2^(n−1) − 1)².
TEST_F(WalshSumTest, Kinetic) {
  for (const std::int64_t n : {2, 3}) {
    const auto most = static_cast<double>(pow2(n - 1) - 1);
    expectWalsh(
        program(kKinetic, R"mb("2 ^ (2 * n)")mb", "", "n >= 2"), {{"n", n}}, pow2(2 * n),
        [n](std::int64_t x) {
          return 0.5 * (component(x, 0, n) * component(x, 0, n) + component(x, 1, n) * component(x, 1, n));
        },
        most * most);
  }
}

// The eval program R28 (six momentum components of n_p bits, the top one the sign's): 27 at n_p = 3 (σ₁), the circuit
// simulated at n_p = 2 on columns spread over the register.
TEST_F(WalshSumTest, EvalKinetic) {
  const std::string weight = "0.5 * (sum $1 : Range 6. ($j div 2 ^ (np * $1) mod 2 ^ (np - 1)) ^ 2)";
  const auto energy = [](std::int64_t x, std::int64_t np) {
    double total = 0;
    for (std::int64_t k = 0; k < 6; ++k) {
      total += 0.5 * component(x, k, np) * component(x, k, np);
    }
    return total;
  };
  const std::string text = program(weight, R"mb("2 ^ (6 * np)")mb", "", "np >= 2");
  expectWalsh(text, {{"np", 2}}, pow2(12), [&](std::int64_t x) { return energy(x, 2); }, 3.0,
              {0, 1, 2, 5, 17, 100, 341, 1365, 2730, 4094, 4095});
  const auto report3 = report(text, {{"np", "3"}});
  ASSERT_TRUE(report3.has_value()) << diagnostics_;
  EXPECT_EQ(report3->alpha.decimal.front().substr(0, 2), "27");
  EXPECT_EQ(report3->alpha.expression.find("27"), std::string::npos); // an expression in np, not the number
}

// The eval program R34's outflow diagonal: L/2 at every ring size (L + ⌊L/2⌋ with the hops, even L).
TEST_F(WalshSumTest, EvalOutflow) {
  const std::string weight = "@p * (sum $1 : Range L. [(($j >> $1) & 1) == 1] * [(($j >> (($1 + 1) mod L)) & 1) == 0])";
  consts_ = {{"p", "1"}};
  for (const std::int64_t l : {3, 4, 6}) {
    const auto outflow = [l](std::int64_t x) {
      double total = 0;
      for (std::int64_t k = 0; k < l; ++k) {
        total += kBit(x, k) * (1.0 - kBit(x, (k + 1) % l));
      }
      return total;
    };
    expectWalsh(program(weight, R"("2 ^ L")", "marble.const @p", "L >= 3"), {{"L", l}}, pow2(l), outflow,
                static_cast<double>(l) / 2);
  }
}

// An extent that is no power of 2 (U_3 on the family register), three components.
TEST_F(WalshSumTest, ThreeComponents) {
  const std::string weight = "(sum $1 : Range 3. ($j div 2 ^ (n * $1) mod 2 ^ (n - 1)) ^ 2)";
  for (const std::int64_t n : {2, 3}) {
    const auto most = static_cast<double>(pow2(n - 1) - 1);
    expectWalsh(
        program(weight, R"mb("2 ^ (3 * n)")mb", "", "n >= 2"), {{"n", n}}, pow2(3 * n),
        [n](std::int64_t x) {
          return component(x, 0, n) * component(x, 0, n) + component(x, 1, n) * component(x, 1, n) +
                 component(x, 2, n) * component(x, 2, n);
        },
        3 * most * most, n == 2 ? std::vector<std::uint64_t>{} : std::vector<std::uint64_t>{0, 5, 77, 130, 511});
  }
}

// The bits' sums: a popcount (weights 1), a bit-weighted sum (weights 2^b), a bit and its complement.
TEST_F(WalshSumTest, LinearForms) {
  for (const std::int64_t n : {3, 4, 5}) {
    const auto popcount = [](std::int64_t x) {
      return static_cast<double>(std::popcount(static_cast<std::uint64_t>(x)));
    };
    const auto value = [](std::int64_t x) { return static_cast<double>(x); };
    const std::int64_t m = pow2(n);
    // the anchored family builds the popcount too (a bit at each position, α = n as the transform's): its circuit is
    // chosen
    expectWalsh(program("(sum $1 : Range n. ($j >> $1) & 1)", R"("2 ^ n")", "", "n >= 1"), {{"n", n}}, m, popcount,
                walshNorm(popcount, static_cast<unsigned>(n)), {}, false);
    expectWalsh(program("(sum $1 : Range n. 2 ^ $1 * (($j >> $1) & 1))", R"("2 ^ n")", "", "n >= 1"), {{"n", n}}, m,
                value, walshNorm(value, static_cast<unsigned>(n)));
    expectWalsh(
        program("(sum $1 : Range n. ($j >> $1) & 1) ^ 2", R"("2 ^ n")", "", "n >= 1"), {{"n", n}}, m,
        [&](std::int64_t x) { return popcount(x) * popcount(x); },
        walshNorm([&](std::int64_t x) { return popcount(x) * popcount(x); }, static_cast<unsigned>(n)));
  }
}

// A bit, a predicate on one, and their complement: one Z each, at α = 1 (an affine form in the bit, folded).
TEST_F(WalshSumTest, Bits) {
  for (const std::int64_t n : {3, 5}) {
    const std::int64_t m = pow2(n);
    const auto bits = static_cast<unsigned>(n);
    const auto bit1 = [](std::int64_t x) { return kBit(x, 1); };
    const auto not1 = [](std::int64_t x) { return 1.0 - kBit(x, 1); };
    const auto sign1 = [](std::int64_t x) { return 1.0 - 2.0 * kBit(x, 1); };
    // the register's diagonal of one bit builds these too: its circuit is chosen
    expectWalsh(program("(($j >> 1) & 1)", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, bit1, walshNorm(bit1, bits), {},
                false);
    expectWalsh(program("[(($j >> 1) & 1) == 0]", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, not1,
                walshNorm(not1, bits), {}, false);
    // the register's diagonal of one bit builds it by the same Walsh sum on that bit (a tie, asked first)
    expectWalsh(program("(1 - 2 * (($j >> 1) & 1))", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, sign1,
                walshNorm(sign1, bits), {}, false);
  }
}

// TASEP's outflow, Σ_k [bit k = 1]·[bit k+1 = 0] around a ring: the singles of the two bits cancel, α = L/2 (the
// product of the two forms as written is L).
TEST_F(WalshSumTest, Ring) {
  const std::string weight = "(sum $1 : Range L. [(($j >> $1) & 1) == 1] * [(($j >> (($1 + 1) mod L)) & 1) == 0])";
  for (const std::int64_t l : {3, 4, 5, 6}) {
    const auto outflow = [l](std::int64_t x) {
      double total = 0;
      for (std::int64_t k = 0; k < l; ++k) {
        total += kBit(x, k) * (1.0 - kBit(x, (k + 1) % l));
      }
      return total;
    };
    expectWalsh(program(weight, R"("2 ^ L")", "", "L >= 3"), {{"L", l}}, pow2(l), outflow,
                walshNorm(outflow, static_cast<unsigned>(l)));
  }
}

// Pairs at the distances d and K − d are one family only where both are a cycle's: Σ_{k<3}
// x_(k+3)·(x_((k+1) mod 3) − x_((k−1) mod 3)) + x_0 on 6 bits has pairs whose first window, k + 3, runs over no ring;
// merged, their ±1/4 would cancel and the circuit would be diag(x_0) at α 1 (below σ₁ = 2). Its neighbours: a first
// window of step 2, two second windows at different moduli, and the true ring's pair at d = K/2 (4 bits), its own
// mirror.
TEST_F(WalshSumTest, MirroredPairsOnlyOnARing) {
  const auto bit = [](const std::string &position) { return "(($j >> (" + position + ")) & 1)"; };
  struct Case {
    std::string weight;
    unsigned bits;
    std::function<double(std::int64_t)> t;
    std::optional<double> alpha; // the transform's Σ_T |ĝ_T| where none is given
  };
  const std::vector<Case> cases{
      {.weight = "((sum $1 : Range 3. " + bit("$1 + 3") + " * (" + bit("($1 + 1) mod 3") + " - " +
                 bit("($1 - 1) mod 3") + ")) + " + bit("0") + ")",
       .bits = 6,
       .t =
           [](std::int64_t x) {
             double total = kBit(x, 0);
             for (std::int64_t k = 0; k < 3; ++k) {
               total += kBit(x, k + 3) * (kBit(x, (k + 1) % 3) - kBit(x, (k + 2) % 3));
             }
             return total;
           },
       .alpha = std::nullopt},
      {.weight = "(sum $1 : Range 3. " + bit("2 * $1") + " * (" + bit("($1 + 1) mod 3") + " - " +
                 bit("($1 + 2) mod 3") + "))",
       .bits = 6,
       .t =
           [](std::int64_t x) {
             double total = 0;
             for (std::int64_t k = 0; k < 3; ++k) {
               total += kBit(x, 2 * k) * (kBit(x, (k + 1) % 3) - kBit(x, (k + 2) % 3));
             }
             return total;
           },
       .alpha = std::nullopt},
      {.weight =
           "(sum $1 : Range 3. " + bit("$1") + " * (" + bit("($1 + 1) mod 3") + " - " + bit("($1 + 2) mod 4") + "))",
       .bits = 6,
       .t =
           [](std::int64_t x) {
             double total = 0;
             for (std::int64_t k = 0; k < 3; ++k) {
               total += kBit(x, k) * (kBit(x, (k + 1) % 3) - kBit(x, (k + 2) % 4));
             }
             return total;
           },
       .alpha =
           3.0}, // the window (k + 2) mod 4 is no cycle, so its terms are not added to the cycles'
                 // overlapping ones (the singles 3/4 + 3/4 and the pairs 3/4 + 3/4, against the transform's 1/2 and 1)
      {.weight = "(sum $1 : Range 4. " + bit("$1") + " * " + bit("($1 + 2) mod 4") + ")",
       .bits = 4,
       .t =
           [](std::int64_t x) {
             double total = 0;
             for (std::int64_t k = 0; k < 4; ++k) {
               total += kBit(x, k) * kBit(x, (k + 2) % 4);
             }
             return total;
           },
       .alpha = std::nullopt},
  };
  for (const Case &c : cases) { // on Qubits n at n = bits: the Walsh sum the headline (no table on a parametric one)
    SCOPED_TRACE(c.weight);
    const auto bits = static_cast<std::int64_t>(c.bits);
    expectWalsh(program(c.weight, R"("2 ^ n")", "", "n >= " + std::to_string(bits)), {{"n", bits}}, pow2(c.bits), c.t,
                c.alpha.value_or(walshNorm(c.t, c.bits)));
  }
}

// SIS's rates, δ·x_k + λ·(1 − x_k)·(x_(k−1) + x_(k+1)) summed around a ring: both neighbours (k − 1 and k + 1 mod L are
// positions), the pairs at the distance 1 and L − 1 one family, the singles of the three bits merged.
TEST_F(WalshSumTest, NeighbourBits) {
  const std::string weight = "(sum $1 : Range L. @delta * ((($j >> $1) & 1)) + @lam * (1 - (($j >> $1) & 1)) * ((($j "
                             ">> (($1 - 1) mod L)) & 1) "
                             "+ (($j >> (($1 + 1) mod L)) & 1)))";
  consts_ = {{"delta", "1"}, {"lam", "7/10"}};
  for (const std::int64_t l : {3, 4, 5, 6}) {
    const auto rates = [l](std::int64_t x) {
      double total = 0;
      for (std::int64_t k = 0; k < l; ++k) {
        total += kBit(x, k) + 0.7 * (1.0 - kBit(x, k)) * (kBit(x, (k + l - 1) % l) + kBit(x, (k + 1) % l));
      }
      return total;
    };
    // the anchored family's window (k − 1, k, k + 1) is at σ₁ = 7/5 a site, below the Walsh norm from L = 4: the
    // least α is either's, the Walsh sum the headline where it is the least
    const double walsh = walshNorm(rates, static_cast<unsigned>(l));
    const double window = 1.4 * static_cast<double>(l);
    expectWalsh(program(weight, R"("2 ^ L")", "marble.const @delta\n marble.const @lam", "L >= 3"), {{"L", l}}, pow2(l),
                rates, std::min(walsh, window), {}, walsh <= window);
  }
  consts_.clear();
}

// A constant beside a square: two Walsh terms' groups, the constant and the window's; a negative coefficient.
TEST_F(WalshSumTest, Constants) {
  for (const std::int64_t n : {3, 4}) {
    const std::int64_t m = pow2(n);
    const auto plain = [](std::int64_t x) { return 3.0 + field(x, 0, 2) * field(x, 0, 2); };
    const auto negative = [](std::int64_t x) { return -2.0 * field(x, 0, 2) * field(x, 0, 2) - 1.0; };
    expectWalsh(program("(3 + ($j mod 2 ^ 2) ^ 2)", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, plain,
                walshNorm(plain, static_cast<unsigned>(n)));
    expectWalsh(program("(0 - 2 * ($j mod 2 ^ 2) ^ 2 - 1)", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, negative,
                walshNorm(negative, static_cast<unsigned>(n)));
  }
}

// A window at a position that is a parameter, a const, a difference squared, a coefficient that is complex.
TEST_F(WalshSumTest, Positions) {
  for (const std::int64_t n : {3, 4, 5}) {
    const std::int64_t m = pow2(n);
    const auto top = [n](std::int64_t x) { return field(x, n - 2, 2); };
    const auto high = [&](std::int64_t x) { return top(x) * top(x); };
    expectWalsh(program("(($j div 2 ^ (n - 2)) mod 2 ^ 2) ^ 2", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, high,
                walshNorm(high, static_cast<unsigned>(n)));
    consts_ = {{"s", "-3/2"}};
    const auto scaled = [&](std::int64_t x) { return -1.5 * field(x, 0, 2) * field(x, 0, 2) + 1.0; };
    expectWalsh(program("(@s * ($j mod 2 ^ 2) ^ 2 + 1)", R"("2 ^ n")", "marble.const @s", "n >= 2"), {{"n", n}}, m,
                scaled, walshNorm(scaled, static_cast<unsigned>(n)));
    consts_.clear();
    const auto difference = [](std::int64_t x) { return (field(x, 0, 2) - 2) * (field(x, 0, 2) - 2); };
    expectWalsh(program("(($j mod 2 ^ 2) - 2) ^ 2", R"("2 ^ n")", "", "n >= 2"), {{"n", n}}, m, difference,
                walshNorm(difference, static_cast<unsigned>(n)));
  }
  expectEncodesAt(program("im * ($j mod 2 ^ 2) ^ 2", R"("2 ^ n")", "", "n >= 2"), {{"n", 3}}, {8}, {8},
                  [](const Value &row, const Value &col) -> std::complex<double> {
                    return row == col ? std::complex<double>(0, field(row[0], 0, 2) * field(row[0], 0, 2)) : 0.0;
                  });
}

} // namespace
} // namespace marble::compile::testing
