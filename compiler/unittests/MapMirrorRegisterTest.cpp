// A map's mirror adding a register: the register read on the row, which a pin equates with a column's (the adjoint of a
// table-controlled shift), and the width of a mirror that adds a function of a family's index. Each the map at α = 1,
// its lemma's counts the circuit's, the circuit the matrix on every column.

#include "MapFormsFixture.h"

namespace marble::compile::testing {
namespace {

using MapMirrorRegisterTest = MapFormsTest;

// The adjoint's spelling: b.1 = (a.1 + t[a.2]) mod 2^n, a.2 = b.2, the register read on the row, which the pin equates
// with the column's. The map of its inverse, with or without a modulus, its lemma the circuit's at every n from 0.
TEST_F(MapMirrorRegisterTest, MirrorsReadARegisterOfTheRow) {
  const std::vector<std::int64_t> t{1, -1, 0};
  const auto entry = [=](const Value &col, std::size_t at) { return t[static_cast<std::size_t>(col[at])]; };
  for (const std::int64_t n : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE("n = " + std::to_string(n));
    const std::int64_t m = pow2(n);
    expectMap(
        program("[$a.2 == $b.2] * [$b.1 == ($a.1 + @c[$a.2]) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"}, table("c", t)),
        {{"n", n}}, {m, 3}, {m, 3}, [=](const Value &row, const Value &col) {
          return eq(row[1] == col[1] && col[0] == floorMod(row[0] + entry(col, 1), m));
        });
    expectMap(program("[$a.2 == $b.2] * [$b.1 == ($a.1 + $a.2) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"}), {{"n", n}},
              {m, 3}, {m, 3}, [=](const Value &row, const Value &col) {
                return eq(row[1] == col[1] && col[0] == floorMod(row[0] + col[1], m));
              });
    expectMap(program("[$a.2 == $b.2] * [$b.1 == $a.1 + @c[$a.2]]", {"2^n", "3"}, {"2^n", "3"}, table("c", t)),
              {{"n", n}}, {m, 3}, {m, 3}, [=](const Value &row, const Value &col) {
                return eq(row[1] == col[1] && col[0] == row[0] + entry(col, 1));
              });
  }
}

// The forward map's own: the register written on the row, a.2 equated with b.2.
TEST_F(MapMirrorRegisterTest, ForwardReadsARegisterOfTheRow) {
  const std::vector<std::int64_t> t{2, 0, -3};
  for (const std::int64_t n : {1, 2, 3}) {
    SCOPED_TRACE("n = " + std::to_string(n));
    const std::int64_t m = pow2(n);
    expectMap(
        program("[$a.2 == $b.2] * [$a.1 == ($b.1 + @c[$a.2]) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"}, table("c", t)),
        {{"n", n}}, {m, 3}, {m, 3}, [=](const Value &row, const Value &col) {
          return eq(row[1] == col[1] && row[0] == floorMod(col[0] + t[static_cast<std::size_t>(col[1])], m));
        });
  }
}

// Nothing equates the register with a column: no map reads it, and the matrix stays what is built.
TEST_F(MapMirrorRegisterTest, MirrorsDoNotReadARegisterTheyCannotKeep) {
  const std::vector<std::int64_t> t{1, -1, 0};
  expectOtherwise(program("[$b.1 == ($a.1 + @c[$a.2]) mod 2 ^ n]", {"2^n", "3"}, {"2^n", "3"}, table("c", t)),
                  {{"n", 2}}, {4, 3}, {4, 3}, [=](const Value &row, const Value &col) {
                    return eq(col[0] == floorMod(row[0] + t[static_cast<std::size_t>(row[1])], 4));
                  });
}

// A row's second track, a.1 = b.2 − t[b.3] beside a.1 = b.1: b.2 keeps its padding's flag unless the inverse y + t[b.3]
// stays inside its extent, read off that and not off y + b.3. With t = (0, 3) the padded column (0, 3, 1) had an entry.
TEST_F(MapMirrorRegisterTest, SecondTracksKeepTheFlagOfTheirPadding) {
  for (const std::vector<std::int64_t> &t : {std::vector<std::int64_t>{0, 3}, {0, 2}, {3, 0}, {0, 1}}) {
    SCOPED_TRACE("entries " + std::to_string(t[0]) + ", " + std::to_string(t[1]));
    expectMap(program("[$a.1 == $b.1] * [$a.1 == $b.2 - @c[$b.3]] * [$a.2 == $b.3]", {"2", "2"}, {"2", "3", "2"},
                      table("c", t)),
              {{"n", 1}}, {2, 2}, {2, 3, 2}, [=](const Value &row, const Value &col) {
                return eq(row[0] == col[0] && row[0] == col[1] - t[static_cast<std::size_t>(col[2])] &&
                          row[1] == col[2]);
              });
  }
}

// A forward image reading a row component equal to a column's: the column is its candidate.
TEST_F(MapMirrorRegisterTest, ForwardReadsARowEqualToAColumn) {
  for (const std::int64_t n : {1, 2, 3}) {
    SCOPED_TRACE("n = " + std::to_string(n));
    const std::int64_t m = pow2(n);
    expectMap(program("[$a.1 == $a.2 + 1] * [$a.2 == $b]", {"2^n", "2^n"}, {"2^n"}), {{"n", n}}, {m, m}, {m},
              [](const Value &row, const Value &col) { return eq(row[0] == col[0] + 1 && row[1] == col[0]); });
  }
}

// A mirror whose first candidate is not one-to-one (mod 4 on Range 8) goes on from the next.
TEST_F(MapMirrorRegisterTest, MirrorsGoOnFromACandidateNotOneToOne) {
  expectMap(program("[$b.1 == ($a.1 + $a.2) mod 4] * [$a.1 == $b.3] * [$a.2 == $b.2]", {"8", "4"}, {"4", "4", "8"}),
            {{"n", 0}}, {8, 4}, {4, 4, 8}, [](const Value &row, const Value &col) {
              return eq(col[0] == (row[0] + row[1]) % 4 && row[0] == col[2] && row[1] == col[1]);
            });
}

// A mirror adding a table's value of a family's index, no modulus: the register's width is read off y − T[t], not off
// y − t. At n = 1 with T = (3, 2) y − 3 at y = 0 wrapped in 2 bits to row 1, where the matrix is 0.
TEST_F(MapMirrorRegisterTest, MirrorsOfAFamilysFunctionHaveTheirWidth) {
  for (const std::vector<std::int64_t> &t : {std::vector<std::int64_t>{3, 2}, {0, 5}, {-3, -2}, {9, 0}, {5, -5}}) {
    for (const std::int64_t n : {1, 2, 3}) {
      SCOPED_TRACE("n = " + std::to_string(n) + ", first entry " + std::to_string(t[0]));
      const auto m = pow2(n);
      const auto values = static_cast<std::int64_t>(t.size());
      expectEncodesAt(family("dsum", {std::to_string(values)}, "[$j == $i + @c[$a]]", table("c", t)), {{"n", n}},
                      {values, m}, {values, m}, [=](const Value &row, const Value &col) {
                        return eq(row[0] == col[0] && col[1] == row[1] + t[static_cast<std::size_t>(row[0])]);
                      });
    }
  }
}

} // namespace
} // namespace marble::compile::testing
