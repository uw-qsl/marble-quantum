// The map with fibres (Fibres.h): each circuit simulated against its matrix on
// every stored column and its lemma counted (expectCounted), α checked against σ₁ = √|fibre|, both orientations, and
// the sizes where a flag appears or not.

#include <numbers>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;

std::string program(const std::string &formula, const std::string &rows, const std::string &cols,
                    const std::string &domain = "N >= 1") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         formula + R"mb(">) : !marble.matrix<[)mb" + rows + "], [" + cols + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
         rows + "], [" + cols + R"mb(]>
  })mb";
}

class FibresTest : public CompileFixture {
protected:
  // Encoded at `point`, built with fibres, α = `alpha`.
  void expectFibres(const std::string &text, const Point &point, const std::vector<std::int64_t> &rows,
                    const std::vector<std::int64_t> &cols, const Matrix &matrix, double alpha) {
    expectEncodesAt(text, point, rows, cols, matrix);
    Request request;
    request.lower = false;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    const auto &head = (*c)->report().frontier.front();
    EXPECT_EQ(head.realization.rfind("map with fibres⟨", 0), 0U) << head.realization;
    EXPECT_NEAR(reportDecimal(head.alpha.decimal.front()), alpha, 1e-9) << head.realization;
  }
};

Matrix pinned(const std::function<bool(std::int64_t, std::int64_t)> &on) {
  return [on](const Value &row, const Value &col) -> std::complex<double> { return on(row[0], col[0]) ? 1.0 : 0.0; };
}

// [x >> k = y]: z on k fresh low qubits under H, α = 2^(k/2); its adjoint [x = y >> k].
TEST_F(FibresTest, Shifts) {
  // The x >> 3 from Range 9 at 2√2, and Range 8 ← Range 3 at k = 1, where a padded column's fibre lies in the rows
  expectFibres(program("[$i >> 3 == $j]", R"("9")", R"("2")"), {{"N", 1}}, {9}, {2},
               pinned([](std::int64_t x, std::int64_t y) { return shr(x, 3) == y; }), 2 * std::numbers::sqrt2);
  expectFibres(program("[$i >> 1 == $j]", R"("8")", R"("3")"), {{"N", 1}}, {8}, {3},
               pinned([](std::int64_t x, std::int64_t y) { return shr(x, 1) == y; }), std::numbers::sqrt2);
  for (const std::int64_t n : {2, 3, 5, 6, 9}) {
    const Point at{{"N", n}};
    expectFibres(program("[$i >> 1 == $j]", R"("N")", R"("N")"), at, {n}, {n},
                 pinned([](std::int64_t x, std::int64_t y) { return shr(x, 1) == y; }), std::numbers::sqrt2);
    expectFibres(program("[$i div 2 == $j]", R"("N")", R"("N")"), at, {n}, {n},
                 pinned([](std::int64_t x, std::int64_t y) { return x / 2 == y; }), std::numbers::sqrt2);
    // the adjoint: [x = y >> 1], column y's low bit un-prepared
    expectFibres(program("[$i == $j >> 1]", R"("N")", R"("N")"), at, {n}, {n},
                 pinned([](std::int64_t x, std::int64_t y) { return x == shr(y, 1); }), std::numbers::sqrt2);
  }
  for (const std::int64_t n : {2, 3, 4}) { // [i = j >> 1] on Range 2^(n − 1) ← Range 2^n
    const std::int64_t m = pow2(n);
    expectFibres(program("[$i == $j >> 1]", "\"2 ^ (n - 1)\"", "\"2 ^ n\"", "n >= 1"), {{"n", n}}, {m / 2}, {m},
                 pinned([](std::int64_t x, std::int64_t y) { return x == shr(y, 1); }), std::numbers::sqrt2);
  }
  expectFibres(program("[$i == $j >> 2]", R"("3")", R"("16")"), {{"N", 1}}, {3}, {16},
               pinned([](std::int64_t x, std::int64_t y) { return x == shr(y, 2); }), 2.0);
}

// [x mod 2^k = y]: z = x >> k in U_Z, Z = ⌈m_x / 2^k⌉, α = √Z; and its adjoint.
TEST_F(FibresTest, LowBits) {
  expectFibres(program("[$i mod 4 == $j]", R"("20")", R"("4")"), {{"N", 1}}, {20}, {4},
               pinned([](std::int64_t x, std::int64_t y) { return x % 4 == y; }), std::sqrt(5.0));
  for (const std::int64_t n : {3, 5, 9, 12, 13}) {
    const Point at{{"N", n}};
    const std::int64_t groups = (n + 3) / 4; // ⌈n / 4⌉
    expectFibres(program("[$i mod 4 == $j]", R"("N")", R"("3")"), at, {n}, {3},
                 pinned([](std::int64_t x, std::int64_t y) { return x % 4 == y; }),
                 std::sqrt(static_cast<double>(groups)));
    expectFibres(program("[$i == $j mod 4]", R"("3")", R"("N")"), at, {3}, {n},
                 pinned([](std::int64_t x, std::int64_t y) { return x == y % 4; }),
                 std::sqrt(static_cast<double>(groups)));
  }
  expectFibres(program("[$i mod 2 ^ n == $j]", R"("3 * 2 ^ n")", R"("2 ^ n")", "n >= 1"), {{"n", 2}}, {12}, {4},
               pinned([](std::int64_t x, std::int64_t y) { return x % 4 == y; }), std::numbers::sqrt3);
}

// A projection: x = (y, z), z fresh in U on the free components, α = √ of their sizes; its adjoint.
TEST_F(FibresTest, Projections) {
  const auto first = [](const Value &row, const Value &col) -> std::complex<double> {
    return row[0] == col[0] ? 1.0 : 0.0;
  };
  for (const auto &[a, b] : std::vector<std::pair<std::int64_t, std::int64_t>>{{6, 6}, {3, 5}, {4, 3}, {5, 1}}) {
    const Point at{{"a", a}, {"b", b}};
    expectFibres(program("[$i.1 == $j]", R"("a", "b")", R"("a")", "a >= 1, b >= 1"), at, {a, b}, {a}, first,
                 std::sqrt(static_cast<double>(b)));
    expectFibres(
        program("[$i == $j.1]", R"("a")", R"("a", "b")", "a >= 1, b >= 1"), at, {a}, {a, b},
        [](const Value &row, const Value &col) -> std::complex<double> { return row[0] == col[0] ? 1.0 : 0.0; },
        std::sqrt(static_cast<double>(b)));
    expectFibres(
        program("[$i.2 == $j]", R"("a", "b")", R"("b")", "a >= 1, b >= 1"), at, {a, b}, {b},
        [](const Value &row, const Value &col) -> std::complex<double> { return row[1] == col[0] ? 1.0 : 0.0; },
        std::sqrt(static_cast<double>(a)));
  }
}

// Under a sum the generic controlled form controls every H, the flags' gates and the swaps onto `out`: the lemma's
// counts reach T, equal to the circuit's where both leaves are exact.
TEST_F(FibresTest, UnderASum) {
  const auto two = [](const std::function<bool(std::int64_t, std::int64_t)> &a,
                      const std::function<bool(std::int64_t, std::int64_t)> &b) {
    return [a, b](const Value &row, const Value &col) -> std::complex<double> {
      return (a(row[0], col[0]) ? 1.0 : 0.0) + (b(row[0], col[0]) ? 1.0 : 0.0);
    };
  };
  for (const std::int64_t n : {3, 5, 6, 9}) {
    const Point at{{"N", n}};
    expectEncodesAt(sumOf("[$i >> 1 == $j]", "[$i == $j >> 1]", R"("N")", R"("N")"), at, {n}, {n},
                    two([](std::int64_t x, std::int64_t y) { return shr(x, 1) == y; },
                        [](std::int64_t x, std::int64_t y) { return x == shr(y, 1); }));
    expectEncodesAt(sumOf("[$i mod 4 == $j]", "[$i >> 2 == $j]", R"("N + 4")", R"("4")"), at, {n + 4}, {4},
                    two([](std::int64_t x, std::int64_t y) { return x % 4 == y; },
                        [](std::int64_t x, std::int64_t y) { return shr(x, 2) == y; }));
    expectEncodesAt(sumOf("[$i == $j mod 4]", "[$i == $j >> 2]", R"("4")", R"("N + 4")"), at, {4}, {n + 4},
                    two([](std::int64_t x, std::int64_t y) { return x == y % 4; },
                        [](std::int64_t x, std::int64_t y) { return x == shr(y, 2); }));
  }
  const std::string projections =
      sumOf("[$i.1 == $j]", "[$i.2 == $j]", R"("a", "a")", R"("a")", "a >= 1"); // a bound: permuted components
  for (const std::int64_t a : {2, 3, 5}) {
    expectEncodesAt(projections, {{"a", a}}, {a, a}, {a},
                    [](const Value &row, const Value &col) -> std::complex<double> {
                      return (row[0] == col[0] ? 1.0 : 0.0) + (row[1] == col[0] ? 1.0 : 0.0);
                    });
  }
}

// Not fibres: a shift past the wide side (m < 2^k), a modulus that is no power of 2, a value side wider than 2^k.
TEST_F(FibresTest, NotFibres) {
  for (const std::string formula : {"[$i >> 3 == $j]", "[$i mod 3 == $j]"}) {
    EXPECT_EQ(headline(program(formula, R"("5")", R"("2")"), {{"N", 1}}).rfind("map with fibres⟨", 0),
              std::string::npos)
        << formula;
  }
  EXPECT_EQ(headline(program("[$i mod 2 == $j]", R"("8")", R"("3")"), {{"N", 1}}).rfind("map with fibres⟨", 0),
            std::string::npos);
}

} // namespace
} // namespace marble::compile::testing
