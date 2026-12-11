// The map: each program's circuit simulated against [x = B(y)] on every stored
// column, its lemma's counts the circuit's (expectCounted), at sizes whose maps leave the row shape at both ends (the
// width rule: y + 1 on Range 8 at w = 3 would wrap 7 to row 0, unflagged).

#include <tuple>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;
using Image = std::function<std::int64_t(std::int64_t)>;

// ⟦formula | i : rows, j : cols⟧ on the domain.
std::string program(const std::string &formula, const std::string &rows, const std::string &cols,
                    const std::string &domain = "N >= 1") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
         formula + R"mb(">) : !marble.matrix<[)mb" + rows + "], [" + cols + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
         rows + "], [" + cols + R"mb(]>
  })mb";
}

Matrix mapOf(const Image &b, std::complex<double> c = 1.0) {
  return [b, c](const Value &row, const Value &col) -> std::complex<double> { return row[0] == b(col[0]) ? c : 0.0; };
}

class MapTest : public CompileFixture {
protected:
  // The map on Range rows ← Range cols at N, encoded and built as a map.
  void expectMap(const std::string &formula, const std::string &rows, const std::string &cols, const Point &point,
                 std::int64_t r, std::int64_t c, const Image &b, std::complex<double> weight = 1.0) {
    const std::string text = program(formula, rows, cols);
    expectEncodesAt(text, point, {r}, {c}, mapOf(b, weight));
    EXPECT_EQ(headline(text, point).rfind("map⟨", 0), 0U)
        << formula << " at " << r << " ← " << c << ": " << headline(text, point);
  }
};

std::int64_t mod(std::int64_t a, std::int64_t m) { return ((a % m) + m) % m; }

TEST_F(MapTest, ModularSteps) {
  for (const std::int64_t n : {3, 5, 6, 7, 8, 12, 13}) {
    expectMap("[$i == ($j + 1) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n](std::int64_t y) { return mod(y + 1, n); });
    if (n > 3) { // k < M: at N = 3, (y + 3) mod 3 takes the fallback
      expectMap("[$i == ($j + 3) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
                [n](std::int64_t y) { return mod(y + 3, n); });
    }
  }
  expectEncodesAt(program("[$i == ($j + 3) mod N]", R"("N")", R"("N")"), {{"N", 3}}, {3}, {3},
                  mapOf([](std::int64_t y) { return y; }));
  // the mirror: [(x + 1) mod N = y] is x = (y + N − 1) mod N
  for (const std::int64_t n : {3, 4, 6}) {
    expectMap("[($i + 1) mod N == $j]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n](std::int64_t y) { return mod(y - 1, n); });
  }
}

// A shift by any constant k, k ≥ N or k < 0 too, either way round and either spelling, is a map: (x + k) mod N is
// one-to-one on 0 ≤ x < N for every k and adds k mod N. The mirror's injectivity check asked k < N, the forward
// pricing k in [0, N) or a residue within two moduli, and (y − k) mod N was read as y − k, then mod N, whose operand
// is no index of [0, N): [j = (i + 8) mod 2^n] went to the entry loader wherever n ≤ 3 was in the domain, a 2^100
// offset at every size.
TEST_F(MapTest, AShiftByAnyConstantIsAMap) {
  for (const std::int64_t n : {1, 2, 3, 4, 5, 8}) {
    for (const std::int64_t k : {5, 8, 9, 16, -7}) {
      const std::string plus = "($j + " + std::to_string(k) + ") mod N";
      expectMap("[$i == " + plus + "]", R"("N")", R"("N")", {{"N", n}}, n, n,
                [n, k](std::int64_t y) { return mod(y + k, n); }); // forward
      std::string mirror = plus;
      mirror.replace(1, 2, "$i");
      expectMap("[$j == " + mirror + "]", R"("N")", R"("N")", {{"N", n}}, n, n,
                [n, k](std::int64_t y) { return mod(y - k, n); });
    }
    expectMap("[$i == ($j - 7) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n](std::int64_t y) { return mod(y - 7, n); });
    expectMap("[$j == ($i - 7) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n](std::int64_t y) { return mod(y + 7, n); });
    // k in the parameter: N, 2N + 1 and −2N are 0, 1 and 0 mod N
    expectMap("[$j == ($i + N) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n, [](std::int64_t y) { return y; });
    expectMap("[$i == ($j + 2 * N + 1) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n](std::int64_t y) { return mod(y + 1, n); });
    expectMap("[$j == ($i - 2 * N) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n, [](std::int64_t y) { return y; });
  }
  for (const std::int64_t n : {1, 3, 4, 8}) {
    const std::int64_t r = n == 1 ? 0 : n == 3 ? 2 : 1; // 2^100 + 1 mod n
    expectMap("[$j == ($i + 1267650600228229401496703205377) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n, r](std::int64_t y) { return mod(y - r, n); });
    expectMap("[$i == ($j + 1267650600228229401496703205377) mod N]", R"("N")", R"("N")", {{"N", n}}, n, n,
              [n, r](std::int64_t y) { return mod(y + r, n); });
  }
}

TEST_F(MapTest, ShiftsLeaveTheShape) {
  for (const std::int64_t n : {4, 5, 6, 8}) {
    const Point at{{"N", n}};
    expectMap("[$i == $j + 1]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return y + 1; });
    expectMap("[$i == $j - 1]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return y - 1; });
    expectMap("[$j == $i + 1]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return y - 1; }); // mirror
    expectMap("[$j == $i - 2]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return y + 2; });
    expectMap("[$i == $j + 3]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return y + 3; });
  }
  // into a wider row shape, and out of a narrower one
  expectMap("[$i == $j + 2]", R"("N + 3")", R"("N")", {{"N", 5}}, 8, 5, [](std::int64_t y) { return y + 2; });
  expectMap("[$i == $j - 3]", R"("N")", R"("N + 4")", {{"N", 3}}, 3, 7, [](std::int64_t y) { return y - 3; });
}

TEST_F(MapTest, Reflections) {
  for (const std::int64_t n : {3, 4, 5, 8}) {
    const Point at{{"N", n}};
    expectMap("[$i == 5 - $j]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return 5 - y; });
    expectMap("[$i == N - 1 - $j]", R"("N")", R"("N")", at, n, n, [n](std::int64_t y) { return n - 1 - y; });
    expectMap("[$i == -$j + 2]", R"("N")", R"("N")", at, n, n, [](std::int64_t y) { return 2 - y; });
  }
}

TEST_F(MapTest, Xor) {
  for (const std::int64_t n : {2, 3, 4, 5, 6, 8}) {
    expectMap("[$i == $j xor 1]", R"("N")", R"("N")", {{"N", n}}, n, n, [](std::int64_t y) { return bitxor(y, 1); });
  }
  expectMap("[$i == $j xor 5]", R"("8")", R"("3")", {{"N", 1}}, 8, 3, [](std::int64_t y) { return bitxor(y, 5); });
  expectMap("[$i == $j xor 2]", R"("3")", R"("4")", {{"N", 1}}, 3, 4, [](std::int64_t y) { return bitxor(y, 2); });
  expectMap("[$i xor 3 == $j]", R"("N")", R"("N")", {{"N", 6}}, 6, 6, [](std::int64_t y) { return bitxor(y, 3); });
}

TEST_F(MapTest, Compositions) {
  for (const std::int64_t n : {4, 5, 7}) {
    expectMap("[$i == ($j xor 1) + 2]", R"("N + 3")", R"("N")", {{"N", n}}, n + 3, n,
              [](std::int64_t y) { return bitxor(y, 1) + 2; });
    expectMap("[$i == (($j + 3) mod N) xor 2]", R"("N + 2")", R"("N")", {{"N", n}}, n + 2, n,
              [n](std::int64_t y) { return bitxor(mod(y + 3, n), 2); });
  }
  expectMap("[$i == 7 - ($j + 2)]", R"("N")", R"("N")", {{"N", 6}}, 6, 6, [](std::int64_t y) { return 5 - y; });
}

// [j = 2·i] and a shift: the step renames qubits, no gate.
TEST_F(MapTest, ShiftLeft) {
  for (const std::int64_t n : {1, 3, 4, 5}) {
    expectMap("[$i == 2 * $j]", R"("2 * N")", R"("N")", {{"N", n}}, 2 * n, n, [](std::int64_t y) { return 2 * y; });
    expectMap("[$i == $j << 2]", R"("4 * N")", R"("N")", {{"N", n}}, 4 * n, n, [](std::int64_t y) { return 4 * y; });
    expectMap("[$i == 2 * $j + 1]", R"("2 * N")", R"("N")", {{"N", n}}, 2 * n, n,
              [](std::int64_t y) { return 2 * y + 1; });
  }
}

// A shift whose result passes the final image's width: 2·(y + 1) − 2 on Range 4 ← Range 2 puts y + 1
// = 2 in the top bit of 2 qubits, which the shift would drop. The width counts each shift's result.
TEST_F(MapTest, ShiftsFitTheirResults) {
  // On the fixed shapes dense is the headline since the reduction by minors (T 4, 4 qubits, 3 gates against the map's
  // T 4, 6 qubits, 10 gates): its circuit encodes the matrix. The map's widths are the shapes 2N ← N's, at N = 2 the
  // same y + 1 = 2 past the input's one bit, where dense does not apply.
  expectEncodesAt(program("[$i == 2 * ($j + 1) - 2]", R"("4")", R"("2")"), {{"N", 1}}, {4}, {2},
                  mapOf([](std::int64_t y) { return 2 * y; }));
  for (const std::int64_t n : {2, 3, 4}) {
    expectMap("[$i == 2 * ($j + 1) - 2]", R"("2 * N")", R"("N")", {{"N", n}}, 2 * n, n,
              [](std::int64_t y) { return 2 * y; });
  }
  for (const std::int64_t n : {2, 3}) {
    expectMap("[$i == (($j + 3) << 1) - 6]", R"("8")", R"("N")", {{"N", n}}, 8, n,
              [](std::int64_t y) { return 2 * y; });
    expectMap("[$i == 4 * ($j + 2) - 7]", R"("N + 8")", R"("N")", {{"N", n}}, n + 8, n,
              [](std::int64_t y) { return (4 * y) + 1; });
    expectMap("[$i == 2 * ($j + 5) - 9]", R"("N")", R"("N + 3")", {{"N", n}}, n, n + 3,
              [](std::int64_t y) { return (2 * y) + 1; });
  }
}

// The transpose of a product shape: each row component pinned to the other column component.
TEST_F(MapTest, PermutedComponents) {
  const std::string text = program("[$i.1 == $j.2] * [$i.2 == $j.1]", R"("a", "b")", R"("b", "a")", "a >= 1, b >= 1");
  for (const auto &[a, b] : std::vector<std::pair<std::int64_t, std::int64_t>>{{2, 3}, {3, 5}, {4, 2}, {1, 3}}) {
    const Point at{{"a", a}, {"b", b}};
    expectEncodesAt(text, at, {a, b}, {b, a}, [](const Value &row, const Value &col) -> std::complex<double> {
      return row[0] == col[1] && row[1] == col[0] ? 1.0 : 0.0;
    });
    EXPECT_EQ(headline(text, at), "map⟨y; y⟩");
  }
  const std::string shifted =
      program("[$i.1 == $j.2 + 1] * [$i.2 == $j.1]", R"("a", "b")", R"("b", "a")", "a >= 1, b >= 1");
  expectEncodesAt(shifted, {{"a", 3}, {"b", 2}}, {3, 2}, {2, 3},
                  [](const Value &row, const Value &col) -> std::complex<double> {
                    return row[0] == col[1] + 1 && row[1] == col[0] ? 1.0 : 0.0;
                  });
}

// c·[x = B(y)]: α = |c|, arg c a global phase.
TEST_F(MapTest, Weighted) {
  expectMap("-2 * [$i == $j + 1]", R"("N")", R"("N")", {{"N", 5}}, 5, 5, [](std::int64_t y) { return y + 1; }, -2.0);
  expectEncodesAt(program("im * [$i == ($j + 2) mod N]", R"("N")", R"("N")"), {{"N", 5}}, {5}, {5},
                  mapOf([](std::int64_t y) { return mod(y + 2, 5); }, std::complex<double>(0, 1)));
}

// A constant that reads an index table at a fixed index (xor 1 << @j[0]): a size whose lookup is evaluated at
// the target with the program's tables (ExactExprs::at's TableLookup).
TEST_F(MapTest, ConstantsFromTables) {
  const auto text = [](const std::string &formula) {
    return R"mb(marble.program "n >= 1" {
    marble.table @j : index ["2"] = ["n - 1", "2"]
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           formula + R"mb(">) : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
    marble.return %0 : !marble.matrix<["2 ^ n"], ["2 ^ n"]>
  })mb";
  };
  for (const std::int64_t n : {1, 2, 3, 4}) {
    const std::int64_t m = pow2(n);
    expectEncodesAt(text("[$i == $j xor 1 << @j[0]]"), {{"n", n}}, {m}, {m},
                    mapOf([n](std::int64_t y) { return bitxor(y, pow2(n - 1)); }));
    if (n >= 3) { // below, the domain cut at n ≥ 1 does not order the entries n − 1 and 2: no range, the fallback
      EXPECT_EQ(headline(text("[$i == $j xor 1 << @j[0]]"), {{"n", n}}), "map⟨⊕ k⟩");
    }
    expectEncodesAt(text("[$i == ($j + @j[1]) mod 2 ^ n]"), {{"n", n}}, {m}, {m},
                    mapOf([m](std::int64_t y) { return mod(y + 2, m); }));
  }
}

// Under a sum every gate takes the branch's control: a CNOT becomes an AND and an X a CNOT, so the
// lemma's X and CNOT counts reach the T count, which expectCounted compares with the circuit's: the adders' carries,
// the modular adder's four parts, xor's X, k − y's X on every bit.
TEST_F(MapTest, UnderASum) {
  const auto sum = [](const std::string &a, const std::string &b) {
    return R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<")mb" +
           a + R"mb(">) : !marble.matrix<["N"], ["N"]>
    %1 = marble.comp "i", "j" (#marble.scalar<")mb" +
           b + R"mb(">) : !marble.matrix<["N"], ["N"]>
    %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
    marble.return %2 : !marble.matrix<["N"], ["N"]>
  })mb";
  };
  const auto both = [](const Image &a, const Image &b) {
    return [a, b](const Value &row, const Value &col) -> std::complex<double> {
      return (row[0] == a(col[0]) ? 1.0 : 0.0) + (row[0] == b(col[0]) ? 1.0 : 0.0);
    };
  };
  // swaps under the branch's control: fresh qubits onto a wider row shape, and shifted bits
  for (const std::int64_t n : {3, 5, 6}) {
    const Point at{{"N", n}};
    expectEncodesAt(sumOf("[$i == $j + 2]", "[$i == $j xor 1]", R"("N + 3")", R"("N")"), at, {n + 3}, {n},
                    both([](std::int64_t y) { return y + 2; }, [](std::int64_t y) { return bitxor(y, 1); }));
    expectEncodesAt(sumOf("[$i == 2 * $j]", "[$i == 2 * $j + 1]", R"("2 * N")", R"("N")"), at, {2 * n}, {n},
                    both([](std::int64_t y) { return 2 * y; }, [](std::int64_t y) { return 2 * y + 1; }));
    expectEncodesAt(sumOf("[$i == $j - 1]", "[$i == 4 * $j]", R"("4 * N")", R"("N")"), at, {4 * n}, {n},
                    both([](std::int64_t y) { return y - 1; }, [](std::int64_t y) { return 4 * y; }));
  }
  for (const std::int64_t n : {5, 6, 7, 12}) {
    const Point at{{"N", n}};
    expectEncodesAt(sum("[$i == ($j + 3) mod N]", "[$i == $j + 5]"), at, {n}, {n},
                    both([n](std::int64_t y) { return mod(y + 3, n); }, [](std::int64_t y) { return y + 5; }));
    expectEncodesAt(sum("[$i == $j xor 5]", "[$i == 6 - $j]"), at, {n}, {n},
                    both([](std::int64_t y) { return bitxor(y, 5); }, [](std::int64_t y) { return 6 - y; }));
    expectEncodesAt(sum("[$j == $i + 2]", "[$i == ($j + 1) mod N]"), at, {n}, {n},
                    both([](std::int64_t y) { return y - 2; }, [n](std::int64_t y) { return mod(y + 1, n); }));
  }
}

// A mirror's A must be one-to-one on the rows for B = A⁻¹ (see FibresTest: x mod 4 on Range 20 ← Range 4 is not the
// identity map). Each is built otherwise (the map with fibres, the fallback) and encodes its matrix.
TEST_F(MapTest, MirrorsAreOneToOne) {
  for (const auto &[formula, rows, cols, image] :
       std::vector<std::tuple<std::string, std::int64_t, std::int64_t, std::function<std::int64_t(std::int64_t)>>>{
           {"[$i mod 4 == $j]", 20, 4, [](std::int64_t x) { return x % 4; }},
           {"[($i + 1) mod 4 == $j]", 8, 4, [](std::int64_t x) { return (x + 1) % 4; }},
           {"[($i + 3) mod 5 == $j]", 7, 5, [](std::int64_t x) { return (x + 3) % 5; }}}) {
    const std::string text = program(formula, "\"" + std::to_string(rows) + "\"", "\"" + std::to_string(cols) + "\"");
    EXPECT_EQ(headline(text, {{"N", 1}}).rfind("map⟨", 0), std::string::npos) << formula;
    const auto f = image;
    expectEncodesAt(text, {{"N", 1}}, {rows}, {cols}, [f](const Value &row, const Value &col) -> std::complex<double> {
      return f(row[0]) == col[0] ? 1.0 : 0.0;
    });
  }
  // one-to-one where the rows fit in [0, M): a map
  expectMap("[($i + 1) mod 4 == $j]", R"("4")", R"("4")", {{"N", 1}}, 4, 4,
            [](std::int64_t y) { return mod(y - 1, 4); });
}

// Not maps: a square, a many-to-one image, an image reading both sides, a mod whose operand range analysis does not
// place in [0, M).
TEST_F(MapTest, NotMaps) {
  for (const std::string formula :
       {"[$i == $j * $j]", "[$i == $j mod 2]", "[$i == $j + $i]", "[$i == ($j + 1) mod 3]"}) {
    EXPECT_EQ(headline(program(formula, R"("N")", R"("N")"), {{"N", 5}}).rfind("map⟨", 0), std::string::npos)
        << formula;
  }
}

} // namespace
} // namespace marble::compile::testing
