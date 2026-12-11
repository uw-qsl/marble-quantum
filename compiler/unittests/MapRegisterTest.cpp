// A register in a map's step: a shift by a table's value read at a component the map keeps, by
// that component itself, and by a family's index. Every case: the map at α = 1, the lemma's counts the circuit's
// (the lookup and the per-value routes alike), the circuit the matrix on every column.

#include "MapFormsFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class MapRegisterTest : public MapFormsTest {
protected:
  // a.1 = (b.1 ± t[b.2]) mod 2^n, a.2 = b.2, on Qubits n × Range |t|, the map or not.
  void shift(const std::vector<std::int64_t> &t, std::int64_t n, bool isMap, const std::string &sign = "+") {
    const std::int64_t m = pow2(n);
    std::string entries;
    for (const std::int64_t e : t) {
      entries += " " + std::to_string(e);
    }
    SCOPED_TRACE("n = " + std::to_string(n) + ", " + sign + " c =" + entries);
    const std::string text =
        program("[$a.2 == $b.2] * [$a.1 == ($b.1 " + sign + " @c[$b.2]) mod 2 ^ n]", {"2^n", std::to_string(t.size())},
                {"2^n", std::to_string(t.size())}, table("c", t));
    const std::int64_t s = sign == "+" ? 1 : -1;
    const Matrix matrix = [=](const Value &row, const Value &col) {
      return eq(row[1] == col[1] && row[0] == floorMod(col[0] + (s * t[static_cast<std::size_t>(col[1])]), m));
    };
    const std::vector<std::int64_t> shape{m, static_cast<std::int64_t>(t.size())};
    if (isMap) {
      expectMap(text, {{"n", n}}, shape, shape, matrix);
    } else {
      expectOtherwise(text, {{"n", n}}, shape, shape, matrix);
    }
  }
};

// The shift per coordinate, c = (1, −1, 0), at every n from 0.
TEST_F(MapRegisterTest, ShiftByATablesValue) {
  for (const std::int64_t n : {0, 1, 2, 3, 4}) {
    shift({1, -1, 0}, n, true);
  }
}

// Other tables: two nonzero entries of one sign, a zero entry, an entry past the modulus at small n, a table of one
// entry (no lookup), of two (a single qubit), of four, and of five (padding).
TEST_F(MapRegisterTest, OtherTables) {
  for (const std::int64_t n : {1, 2, 3, 4}) {
    shift({2, 0, -3}, n, true);
    shift({1, 1, 1}, n, true);
    shift({0, 0, 0}, n, true);
    shift({3}, n, true);
    shift({1, -1}, n, true);
    shift({1, 2, 3, -1}, n, true);
    shift({1, -1, 2, -2, 3}, n, true);
  }
  for (const std::int64_t n : {1, 2, 3}) {
    shift({1, -1, 0}, n, true, "-");
  }
}

// y + z, z kept: the ripple-carry adder of two registers, w − 1 ANDs. a.1 = (b.1 + b.2) mod 2^n (or without the
// modulus) and a.2 = b.2, on the shapes given.
TEST_F(MapRegisterTest, PlainRegisters) {
  const auto plain = [&](const std::string &r1, const std::string &r2, const std::string &c1, const std::string &c2,
                         std::int64_t n, bool modulus) {
    SCOPED_TRACE("rows " + r1 + " × " + r2 + ", cols " + c1 + " × " + c2 + ", n = " + std::to_string(n) +
                 (modulus ? ", mod 2^n" : ""));
    const auto size = [&](const std::string &e) { return e == "2^n" ? pow2(n) : reportInteger<std::int64_t>(e); };
    const std::int64_t m = pow2(n);
    expectMap(program(std::string("[$a.2 == $b.2] * [$a.1 == ($b.1 + $b.2)") + (modulus ? " mod 2 ^ n]" : "]"),
                      {r1, r2}, {c1, c2}),
              {{"n", n}}, {size(r1), size(r2)}, {size(c1), size(c2)}, [=](const Value &row, const Value &col) {
                return eq(row[1] == col[1] && row[0] == (modulus ? (col[0] + col[1]) % m : col[0] + col[1]));
              });
  };
  for (const std::int64_t n : {1, 2, 3, 4}) {
    plain("2^n", "2^n", "2^n", "2^n", n, true);
  }
  // z of another width, and padded: the addend zero-extended, or its low bits
  plain("2^n", "3", "2^n", "3", 3, true);
  plain("4", "2^n", "4", "2^n", 2, true);
  plain("2", "2^n", "2", "2^n", 3, true);
  // without a modulus: the sum in W bits, a row shape that holds it
  plain("13", "5", "8", "5", 1, false);
  plain("2^n", "2^n", "2^n", "2^n", 2, false);
}

// y + t[z] without a modulus: the entries as the adder takes them in W bits.
TEST_F(MapRegisterTest, TablesWithoutAModulus) {
  const std::vector<std::int64_t> t{3, 0, 2};
  expectMap(program("[$a.2 == $b.2] * [$a.1 == $b.1 + @c[$b.2]]", {"12", "3"}, {"8", "3"}, table("c", t)), {{"n", 1}},
            {12, 3}, {8, 3}, [=](const Value &row, const Value &col) {
              return eq(row[1] == col[1] && row[0] == col[0] + t[static_cast<std::size_t>(col[1])]);
            });
  const std::vector<std::int64_t> u{-3, 1, 0};
  expectMap(program("[$a.2 == $b.2] * [$a.1 == $b.1 + @c[$b.2]]", {"11", "3"}, {"8", "3"}, table("c", u)), {{"n", 1}},
            {11, 3}, {8, 3}, [=](const Value &row, const Value &col) {
              return eq(row[1] == col[1] && row[0] == col[0] + u[static_cast<std::size_t>(col[1])]);
            });
}

// Two tracks share one register, and a track that reads a register beside a constant step.
TEST_F(MapRegisterTest, SeveralTracks) {
  const std::vector<std::int64_t> t{1, -1, 0};
  for (const std::int64_t n : {1, 2, 3}) {
    const std::int64_t m = pow2(n);
    expectMap(program("[$a.3 == $b.3] * [$a.1 == ($b.1 + @c[$b.3]) mod 2 ^ n] * [$a.2 == ($b.2 + @c[$b.3]) mod 2 ^ n]",
                      {"2^n", "2^n", "3"}, {"2^n", "2^n", "3"}, table("c", t)),
              {{"n", n}}, {m, m, 3}, {m, m, 3}, [=](const Value &row, const Value &col) {
                const std::int64_t d = t[static_cast<std::size_t>(col[2])];
                return eq(row[2] == col[2] && row[0] == floorMod(col[0] + d, m) && row[1] == floorMod(col[1] + d, m));
              });
    // two tables, two registers, the second coordinate read through its own digit
    expectMap(program("[$a.3 == $b.3] * [$a.4 == $b.4] * [$a.1 == ($b.1 + @c[$b.3]) mod 2 ^ n] * [$a.2 == ($b.2 + "
                      "@c[$b.4]) mod 2 ^ n]",
                      {"2^n", "2^n", "3", "3"}, {"2^n", "2^n", "3", "3"}, table("c", t)),
              {{"n", n}}, {m, m, 3, 3}, {m, m, 3, 3}, [=](const Value &row, const Value &col) {
                return eq(row[2] == col[2] && row[3] == col[3] &&
                          row[0] == floorMod(col[0] + t[static_cast<std::size_t>(col[2])], m) &&
                          row[1] == floorMod(col[1] + t[static_cast<std::size_t>(col[3])], m));
              });
  }
}

// The shift by a table at a family's index, which lowering finds as a register: ⊕ over the index (a data register,
// padded for the three values), Σ over it (the uniform state), a plain index, an index of two components.
TEST_F(MapRegisterTest, FamilyIndex) {
  const std::vector<std::int64_t> vel{1, -1, 0};
  for (const std::int64_t n : {1, 2, 3}) {
    const std::int64_t m = pow2(n);
    SCOPED_TRACE("n = " + std::to_string(n));
    expectMapInside(family("dsum", {"3"}, "[$i == ($j + @vel[$a]) mod 2 ^ n]", table("vel", vel)), {{"n", n}}, {3, m},
                    {3, m}, [=](const Value &row, const Value &col) {
                      return eq(row[0] == col[0] &&
                                row[1] == floorMod(col[1] + vel[static_cast<std::size_t>(col[0])], m));
                    });
    expectMapInside(family("sum", {"3"}, "[$i == ($j + @vel[$a]) mod 2 ^ n]", table("vel", vel), true), {{"n", n}}, {m},
                    {m}, [=](const Value &row, const Value &col) {
                      double sum = 0;
                      for (const std::int64_t d : vel) {
                        sum += eq(row[0] == floorMod(col[0] + d, m));
                      }
                      return sum;
                    });
    expectMapInside(
        family("dsum", {"4"}, "[$i == ($j + $a) mod 2 ^ n]", ""), {{"n", n}}, {4, m}, {4, m},
        [=](const Value &row, const Value &col) { return eq(row[0] == col[0] && row[1] == (col[1] + col[0]) % m); });
    // the mirror: [(i + vel[a]) mod 2^n = j] is i = (j − vel[a]) mod 2^n, the table negated
    expectMapInside(family("dsum", {"3"}, "[($i + @vel[$a]) mod 2 ^ n == $j]", table("vel", vel)), {{"n", n}}, {3, m},
                    {3, m}, [=](const Value &row, const Value &col) {
                      return eq(row[0] == col[0] &&
                                col[1] == floorMod(row[1] + vel[static_cast<std::size_t>(row[0])], m));
                    });
    expectMapInside(family("dsum", {"3", "2"}, "[$i == ($j + @vel[$a.1]) mod 2 ^ n]", table("vel", vel)), {{"n", n}},
                    {3, 2, m}, {3, 2, m}, [=](const Value &row, const Value &col) {
                      return eq(row[0] == col[0] && row[1] == col[1] &&
                                row[2] == floorMod(col[2] + vel[static_cast<std::size_t>(col[0])], m));
                    });
  }
}

// The register adder and the lookups under a branch's control: the adder's CNOTs and ANDs take it, the lookups do not.
TEST_F(MapRegisterTest, UnderASum) {
  const std::vector<std::int64_t> t{1, -1, 0};
  for (const std::int64_t n : {1, 2, 3}) {
    const std::int64_t m = pow2(n);
    SCOPED_TRACE("n = " + std::to_string(n));
    expectEncodesAt(
        sumProgram("[$a.2 == $b.2] * [$a.1 == ($b.1 + @c[$b.2]) mod 2 ^ n]",
                   "[$a.2 == $b.2] * [$a.1 == ($b.1 + $b.2) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"}, table("c", t)),
        {{"n", n}}, {m, 3}, {m, 3}, [=](const Value &row, const Value &col) {
          return eq(row[1] == col[1] && row[0] == floorMod(col[0] + t[static_cast<std::size_t>(col[1])], m)) +
                 eq(row[1] == col[1] && row[0] == (col[0] + col[1]) % m);
        });
  }
}

// Not built: the register is written by the map (a table read of a component that changes), a register past the
// modulus's two multiples; the pieces are right, by other constructions (a table under a modulus that is not a power of
// 2 is built, as MapFunctionTest checks).
TEST_F(MapRegisterTest, NegativeControls) {
  const std::vector<std::int64_t> t{1, -1, 0};
  for (const std::int64_t n :
       {2}) { // an entry loader's circuit is simulated on every column: 2^(2n) of them, long beyond
    const std::int64_t m = pow2(n);
    const std::vector<std::int64_t> shape{m, 3};
    expectOtherwise(program("[$a.2 == $b.2 + 1] * [$a.1 == ($b.1 + @c[$b.2]) mod 2 ^ n]", {"2^n", "4"}, {"2^n", "3"},
                            table("c", t)),
                    {{"n", n}}, {m, 4}, shape, [=](const Value &row, const Value &col) {
                      return eq(row[1] == col[1] + 1 &&
                                row[0] == floorMod(col[0] + t[static_cast<std::size_t>(col[1])], m));
                    });
    // y − z is built by the offsets rule: the adder between the complements
    expectMap(program("[$a.2 == $b.2] * [$a.1 == ($b.1 - $b.2) mod 2 ^ n]", {"2^n", "2^n"}, {"2^n", "2^n"}), {{"n", n}},
              {m, m}, {m, m}, [=](const Value &row, const Value &col) {
                return eq(row[1] == col[1] && row[0] == floorMod(col[0] - col[1], m));
              });
  }
  // an entry of 5 against the modulus 2: past two moduli
  expectOtherwise(program("[$a.2 == $b.2] * [$a.1 == ($b.1 + @c[$b.2]) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"},
                          table("c", {5, 0, 0})),
                  {{"n", 1}}, {2, 3}, {2, 3}, [](const Value &row, const Value &col) {
                    return eq(row[1] == col[1] && row[0] == (col[0] + (col[1] == 0 ? 5 : 0)) % 2);
                  });
}

} // namespace
} // namespace marble::compile::testing
