// The phase class for any modulus (AffinePhase.h): c·phase(a·x + b, M)·[x = y] with M closed, a literal or a
// parameter's, prime to a or not, even, odd, negative or 0; each circuit simulated against its diagonal and its lemma
// counted against it, its R and T checked: with M' = M / gcd(a, M) = 2^t·K, every bit an R where K > 1, the classes of
// a power of 2 where K = 1.

#include <bit>
#include <numeric>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

std::string program(const std::string &weight, const std::string &domain = "N >= 1") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * )mb" +
         weight + R"mb(">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
}

// c·e^(2πi·(a·x + b) / M) on the diagonal, 1 for M = 0.
Matrix wave(std::int64_t a, std::int64_t b, std::int64_t m, std::complex<double> c = 1.0) {
  return [=](const Value &i, const Value &j) -> std::complex<double> {
    if (i != j) {
      return 0.0;
    }
    return m == 0 ? c : c * std::polar(1.0, 2 * M_PI * static_cast<double>(a * i[0] + b) / static_cast<double>(m));
  };
}

// The R and T the phases take on a register of w bits: every bit an R where M' = |M| / gcd(|a|, |M|) has an odd factor
// past 1; else bit i an odd multiple of 2π / 2^(t − i), M' = 2^t: R past 2^3, T at 2^3, none below.
std::pair<std::int64_t, std::int64_t> phaseCounts(std::int64_t a, std::int64_t m, std::int64_t w) {
  if (m == 0 || a == 0) {
    return {0, 0};
  }
  std::int64_t reduced = std::abs(m) / std::gcd(std::abs(a), std::abs(m));
  std::int64_t t = 0;
  while (reduced % 2 == 0) {
    reduced /= 2;
    ++t;
  }
  if (reduced > 1) {
    return {w, 0};
  }
  std::int64_t r = 0;
  std::int64_t tees = 0;
  for (std::int64_t i = 0; i < w; ++i) {
    r += t - i >= 4 ? 1 : 0;
    tees += t - i == 3 ? 1 : 0;
  }
  return {r, tees};
}

std::int64_t widthOf(std::int64_t n) { return n <= 1 ? 0 : std::bit_width(static_cast<std::uint64_t>(n - 1)); }

class PhaseModulusTest : public CompileFixture {
protected:
  // The program at N = n: its circuit against `matrix`, its headline the phase class's, its R and its T beside the
  // padding flag's (whose comparator is all T: the same program's T at a power of 2 has none).
  void expectPhase(const std::string &text, std::int64_t n, const Matrix &matrix, std::int64_t r, std::int64_t t) {
    expectEncodesAt(text, {{"N", n}}, {n}, {n}, matrix);
    const std::optional<compiler::ResultReport> head = report(text, {{"N", std::to_string(n)}});
    ASSERT_TRUE(head.has_value()) << text << diagnostics_;
    if (r + t > 0) { // with no gate, the constant's ties it
      EXPECT_EQ(head->realization, "diagonal⟨phase⟩") << text;
    }
    EXPECT_TRUE(head->efficient && countsExactAtEverySize(*head)) << text;
    EXPECT_EQ(head->r.at.front(), std::to_string(r)) << text << " at N = " << n;
    if (std::popcount(static_cast<std::uint64_t>(n)) == 1) {
      EXPECT_EQ(head->t.at.front(), std::to_string(t)) << text << " at N = " << n;
    }
  }
};

// phase(i, N) on Range N, Z_N's diagonal: N odd or with an odd factor every bit an R, a power of 2 the classes of its
// d; and phase(a·i + b, M) for literal M prime to a or not, a scale c.
TEST_F(PhaseModulusTest, Literals) {
  for (const std::int64_t n : {1, 2, 3, 5, 6, 7, 8, 12, 16, 17}) {
    const auto [r, t] = phaseCounts(1, n, widthOf(n));
    expectPhase(program("phase($i, N)"), n, wave(1, 0, n), r, t);
  }
  const std::vector<std::tuple<std::int64_t, std::int64_t, std::int64_t>> forms{
      {3, 9, 0}, {6, 12, 1}, {4, 12, 0}, {5, 10, 3}, {-2, 6, 1}, {7, 12, 5}, {12, 24, 0}, {0, 7, 2}, {9, 3, 1}};
  for (const auto &[a, m, b] : forms) {
    const std::string weight =
        "phase(" + std::to_string(a) + " * $i + " + std::to_string(b) + ", " + std::to_string(m) + ") * (-3)";
    for (const std::int64_t n : {5, 8, 11}) {
      const auto [r, t] = phaseCounts(a, m, widthOf(n));
      expectPhase(program(weight), n, wave(a, b, m, -3.0), r, t);
    }
  }
}

// A modulus that reads the parameter: N − 1, 3·N and N − 5 (0 at N = 5: phase(e, 0) = 1, a convention, so
// exploratory), and a negative one.
TEST_F(PhaseModulusTest, Parametric) {
  exploratory_ = true;
  for (const std::int64_t n : {5, 6, 7, 9, 16, 17}) {
    const std::int64_t w = widthOf(n);
    expectPhase(program("phase($i, N - 1)", "N >= 2"), n, wave(1, 0, n - 1), phaseCounts(1, n - 1, w).first,
                phaseCounts(1, n - 1, w).second);
    expectPhase(program("phase(2 * $i + 1, 3 * N)"), n, wave(2, 1, 3 * n), phaseCounts(2, 3 * n, w).first,
                phaseCounts(2, 3 * n, w).second);
    expectPhase(program("phase($i, N - 5)", "N >= 5"), n, wave(1, 0, n - 5), phaseCounts(1, n - 5, w).first,
                phaseCounts(1, n - 5, w).second);
    expectPhase(program("phase(3 * $i, -6)"), n, wave(3, 0, -6), phaseCounts(3, -6, w).first,
                phaseCounts(3, -6, w).second);
  }
}

// Under a sum's branch control (each phase one control more: three rotations at ±θ/2, which keep the class), and the
// lemma at 2^100 open for N, a number there.
TEST_F(PhaseModulusTest, UnderAControlAndLarge) {
  for (const std::int64_t n : {5, 6, 8, 12}) {
    const Matrix a = wave(1, 0, n);
    const Matrix b = wave(2, 1, 3 * n, 2.0);
    expectEncodesAt(sumOf("[$i == $j] * phase($i, N)", "[$i == $j] * phase(2 * $i + 1, 3 * N) * 2", R"("N")", R"("N")"),
                    {{"N", n}}, {n}, {n},
                    [&](const Value &row, const Value &col) { return a(row, col) + b(row, col); });
  }
  for (const std::string n : {"1267650600228229401496703205377", "1267650600228229401496703205376"}) {
    const std::optional<compiler::ResultReport> head = report(program("phase($i, N)"), {{"N", n}});
    ASSERT_TRUE(head.has_value()) << diagnostics_;
    EXPECT_TRUE(head->efficient) << head->realization;
    EXPECT_EQ(head->r.at.front(), n.back() == '7' ? "101" : "97"); // 2^100 + 1 odd: 101 bits; 2^100: d ≥ 4
  }
}

} // namespace
} // namespace marble::compile::testing
