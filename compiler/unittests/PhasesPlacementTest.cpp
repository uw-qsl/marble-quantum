// Two-phase assembly's placements (PhasesFixture.h): a 2D box of three literals (a ladder of two ANDs), a strip (a
// field over one of the element's two components, I ⊗ Φ ⊗ k or Φ ⊗ I ⊗ k), the product under a square sum (the
// predicate under no control in force, the cores and the padding flags under the branch's), a 3-node element (k's
// block padded), each simulated against the assembled matrix.

#include "PhasesFixture.h"

namespace marble::compile::testing {
namespace {

const std::vector<double> kQ1{2.0 / 3,  -1.0 / 6, -1.0 / 6, -1.0 / 3, -1.0 / 6, 2.0 / 3,  -1.0 / 3, -1.0 / 6,
                              -1.0 / 6, -1.0 / 3, 2.0 / 3,  -1.0 / 6, -1.0 / 3, -1.0 / 6, -1.0 / 6, 2.0 / 3};

// The 2D periodic assembly of the 4-corner Q1 element on m × m elements, each scaled by `field` (in $i.1, $i.2).
std::string plane(const std::string &field) {
  const std::string k = R"("2 / 3", "-1 / 6", "-1 / 6", "-1 / 3", "-1 / 6", "2 / 3", "-1 / 3", "-1 / 6", )"
                        R"("-1 / 6", "-1 / 3", "2 / 3", "-1 / 6", "-1 / 3", "-1 / 6", "-1 / 6", "2 / 3")";
  const std::string g = R"(!marble.matrix<["m", "m"], ["m", "m", "2", "2"]>)";
  const std::string q = R"(!marble.matrix<["m", "m", "2", "2"], ["m", "m", "2", "2"]>)";
  const std::string gt = R"(!marble.matrix<["m", "m", "2", "2"], ["m", "m"]>)";
  const std::string out = R"(!marble.matrix<["m", "m"], ["m", "m"]>)";
  return std::format(R"mb(marble.program "m >= 3" {{
    marble.table @k : scalar ["2", "2", "2", "2"] = [{}]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == ($j.1 + $j.3) mod m] * [$i.2 == ($j.2 + $j.4) mod m]">) : {}
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.2] * ({}) * @k{{$i.3, $i.4, $j.3, $j.4}}">) : {}
    %2 = marble.adjoint %0 : {} -> {}
    %3 = marble.matmul %0, %1, %2 : ({}, {}, {}) -> {}
    marble.return %3 : {}
  }})mb",
                     k, g, field, q, g, gt, g, q, gt, out, out);
}

Matrix assembled2D(std::int64_t m, const std::function<double(std::int64_t, std::int64_t)> &modulus) {
  return [=](const Value &i, const Value &j) -> std::complex<double> {
    double sum = 0;
    for (std::int64_t e1 = 0; e1 < m; ++e1) {
      for (std::int64_t e2 = 0; e2 < m; ++e2) {
        for (std::int64_t a = 0; a < 4; ++a) { // the corners (z₁, z₂), z₁ the high bit
          for (std::int64_t b = 0; b < 4; ++b) {
            if (i[0] == (e1 + a / 2) % m && i[1] == (e2 + a % 2) % m && j[0] == (e1 + b / 2) % m &&
                j[1] == (e2 + b % 2) % m) {
              sum += modulus(e1, e2) * kQ1[static_cast<std::size_t>(a * 4 + b)];
            }
          }
        }
      }
    }
    return sum;
  };
}

// A box of three literals, and strips over either component (the e-graph's I ⊗ Φ ⊗ k and Φ ⊗ I ⊗ k: the literals
// numbered among the element's components).
TEST_F(PhasesTest, BoxesAndStrips) {
  const std::vector<std::pair<std::string, std::function<double(std::int64_t, std::int64_t)>>> fields{
      {"if $i.1 >= 1 and $i.1 < 3 and $i.2 < 2 then 4 else -1",
       [](std::int64_t e1, std::int64_t e2) { return e1 >= 1 && e1 < 3 && e2 < 2 ? 4.0 : -1.0; }},
      {"if $i.1 < 2 then 4 else -1", [](std::int64_t e1, std::int64_t /*e2*/) { return e1 < 2 ? 4.0 : -1.0; }},
      {"if $i.2 >= 1 then 4 else -1", [](std::int64_t /*e1*/, std::int64_t e2) { return e2 >= 1 ? 4.0 : -1.0; }},
  };
  for (const auto &[field, modulus] : fields) {
    const std::string text = plane(field);
    const compiler::ResultReport h = head(text, {{"m", "4"}});
    EXPECT_TRUE(hasPhases(h)) << field << ": " << h.realization;
    EXPECT_TRUE(h.efficient) << field << ": " << h.realization;
    for (const std::int64_t m : {3, 4}) {
      expectEncodesAt(text, {{"m", m}}, {m, m}, {m, m}, assembled2D(m, modulus));
    }
  }
}

// G·(Φ ⊗ k)·Gᵀ + S, S the cyclic shift: a square sum's branch over the phases' leaf (its predicate under no control
// in force, its padding flags tolerant of the branch, its cores under it).
TEST_F(PhasesTest, UnderASquareSum) {
  const std::string text = line("if $i.1 < 2 then 3 else -1", kLaplacian, 2, "[$i == ($j + 1) mod m]");
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_TRUE(hasPhases(h)) << h.realization;
  for (const std::int64_t m : {3, 4, 5}) {
    const Matrix a = assembled1D(m, [](std::int64_t e) { return e < 2 ? 3.0 : -1.0; }, {1, -1, -1, 1});
    expectEncodesAt(text, {{"m", m}}, {m}, {m},
                    [&](const Value &i, const Value &j) { return a(i, j) + (i[0] == (j[0] + 1) % m ? 1.0 : 0.0); });
  }
}

// A 3-node element: k's block on Range 3 (its padding row and column the cores' zeros).
TEST_F(PhasesTest, APaddedBlock) {
  const std::string text = line("if $i.1 < 2 then 3 else 1", R"("2", "-1", "0", "-1", "3", "-1", "0", "-1", "1")", 3);
  const compiler::ResultReport h = head(text, {{"m", "4"}});
  EXPECT_TRUE(hasPhases(h)) << h.realization;
  for (const std::int64_t m : {3, 4}) {
    expectEncodesAt(text, {{"m", m}}, {m}, {m},
                    assembled1D(m, [](std::int64_t e) { return e < 2 ? 3.0 : 1.0; }, {2, -1, 0, -1, 3, -1, 0, -1, 1}));
  }
}

} // namespace
} // namespace marble::compile::testing
