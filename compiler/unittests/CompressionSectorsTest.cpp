// The symmetry split (CompressionPlan.cpp, Symmetry.cpp): sectors
// of unequal size, components with two cycles, a fixed point and padding, random sector structures, a symmetry in one
// digit only; every circuit simulated against its matrix and its lemma counted, α against σ₁ computed apart.

#include "CompressionFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

// Sectors of unequal size: three components of 3 values with the swap of values 0 and 1 on each. A₀ = x₁y₁ᵀ + x₂x₂ᵀ
// with x₁ and y₁ even everywhere and x₂ odd in the first: an even sector of dimension 2 and an odd one of 1.
TEST_F(CompressionFixture, SectorsOfUnequalSize) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 1, 3}, r{2, 2, 1}, s{1, 1, 1}, o{1, -1, 0};
  const std::vector<std::int64_t> x2 = kron(kron(o, q), p);
  const Table a0 = sum(outer(kron(kron(p, q), p), kron(kron(r, s), q)), outer(x2, x2));
  expectCompressed({.extents = {3, 3, 3}, .a0 = a0, .c = -1}, "split 2+1, c = -1, σ₁");
}

// Components of five values with two cycles and a fixed point ((0 1)(2 3), 4) and three padding codes: A₀ = x₁y₁ᵀ +
// x₂y₂ᵀ with x₁, y₁ even in both and x₂, y₂ odd in the first: an even sector and an odd one, each of dimension 2.
TEST_F(CompressionFixture, ManyCyclesAndFixedPoints) {
  const std::vector<std::int64_t> even{1, 1, 2, 2, 3}, even2{2, 2, 1, 1, 1}, odd{1, -1, 2, -2, 0},
      odd2{3, -3, 1, -1, 0};
  const Table a0 = sum(outer(kron(even, even2), kron(even2, even)), outer(kron(odd, even), kron(odd2, even2)));
  expectCompressed({.extents = {5, 5}, .a0 = a0, .c = -1}, "split 2+2, c = -1, σ₁");
}

// Random sector structure on (Range 3)³: A₀ a sum of products x_k·y_kᵀ of vectors each even or odd in each digit
// (even: (p, p, q), odd: (p, −p, 0)), c either sign; whatever sectors result, α is σ₁ and the circuit is the matrix.
TEST_F(CompressionFixture, RandomSectors) {
  std::size_t compressed = 0;
  for (std::uint32_t seed = 1; seed <= 6; ++seed) {
    std::uint32_t state = seed * 7919U;
    const auto next = [&](std::uint32_t m) {
      state = state * 1664525U + 1013904223U;
      return (state >> 16U) % m;
    };
    const auto digit = [&](bool odd) {
      const auto p = static_cast<std::int64_t>(next(3)) + 1;
      return odd ? std::vector<std::int64_t>{p, -p, 0}
                 : std::vector<std::int64_t>{p, p, static_cast<std::int64_t>(next(4)) - 1};
    };
    Table a0(27, std::vector<std::int64_t>(27, 0));
    const std::uint32_t summands = next(3) + 1;
    for (std::uint32_t k = 0; k < summands; ++k) {
      // x and y have the same parity in each digit, so A₀ is invariant: χ(x)·χ(y) = 1
      std::vector<std::int64_t> x{1};
      std::vector<std::int64_t> y{1};
      for (int d = 0; d < 3; ++d) {
        const bool odd = next(2) == 1;
        x = kron(x, digit(odd));
        y = kron(y, digit(odd));
      }
      a0 = sum(a0, outer(x, y));
    }
    const std::int64_t c = (next(2) == 0 ? -1 : 1) * static_cast<std::int64_t>(next(3) + 1);
    const Case k{.extents = {3, 3, 3}, .a0 = a0, .c = c};
    const compiler::ResultReport h = head(k.text());
    if (!h.realization.starts_with("compression⟨")) {
      continue; // S is all the valid space for this draw, or another construction is better
    }
    ++compressed;
    EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), k.sigma1(), 1e-8 * k.sigma1()) << "seed " << seed;
    expectEncodesAt(k.text(), {}, k.extents, k.extents,
                    [&](const Value &r, const Value &c2) -> std::complex<double> { return k.at(r, c2); });
  }
  EXPECT_GE(compressed, 3U);
}

// A matrix with no symmetry on the digits (x₁ has distinct values) is compressed without a split; one symmetric in
// only one digit splits there alone.
TEST_F(CompressionFixture, ASymmetryInOneDigitOnly) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 2, 3}, r{2, 2, 1}, s{1, 3, 1};
  const std::vector<std::int64_t> u = kron(kron(p, q), r);
  const std::vector<std::int64_t> v = kron(kron(r, q), s);
  expectCompressed({.extents = {3, 3, 3}, .a0 = outer(u, v), .c = -1}, "split 2, c = -1, σ₁");
  const std::vector<std::int64_t> w = kron(kron(q, q), q);
  expectCompressed({.extents = {3, 3, 3}, .a0 = outer(w, kron(kron(q, r), s)), .c = -1}, "2, c = -1, σ₁");
}

} // namespace
} // namespace marble::compile::testing
