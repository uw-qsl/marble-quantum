// The shared pieces: block matrices whose blocks are slot sums of a dense piece, encoded with
// each piece once at the same α as the unshared blocks, every circuit simulated on every column.

#include "SharedFixture.h"

namespace marble::compile::testing {
namespace {

// The case: Range 2 levels, three slots of Range 3, blocks P ⊗ I ⊗ I + I ⊗ P ⊗ I and P ⊗ I ⊗ I.
TEST_F(SharedTest, BlocksOnePiece) {
  setNodes(100);
  expectShared(3, {{0, 0, {"PII", "IPI"}}, {1, 1, {"PII"}}, {2, 2, {"IIP"}}}, 1);
}

// Every placement of the piece in a block, beside a block that is the piece alone in one slot, and an off-diagonal
// block.
TEST_F(SharedTest, ThreePlacementsAndAnOffDiagonalBlock) {
  setNodes(100);
  expectShared(2, {{0, 0, {"PII", "IPI", "IIP"}}, {0, 1, {"IPI"}}, {1, 1, {"IIP"}}}, 1);
}

// Two pieces, each shared by two subterms; scaled terms, one negative.
TEST_F(SharedTest, TwoPiecesAndScales) {
  setNodes(100);
  expectShared(2, {{0, 0, {"PII", "IPI"}, "3/2", 1.5}, {1, 1, {"QII", "IIQ"}, "-2", -2.0}, {0, 1, {"IPI"}}}, 2);
}

// Three levels in the Carleman matrix's pattern.
TEST_F(SharedTest, UpperTriangularThreeLevels) {
  setNodes(100);
  expectShared(
      3, {{0, 0, {"IIP"}}, {1, 1, {"IPI", "IIP"}}, {2, 2, {"PII", "IPI", "IIP"}}, {0, 1, {"PII"}}, {1, 2, {"IPI"}}}, 1);
}

// A piece of fewer row slots than column slots beside a residual that writes the slot it leaves: the
// Carleman matrix's z ⊗ (I ⊗ f2 + f2 ⊗ I), here with a 3 × 9 piece F, beside z ⊗ I ⊗ F on the diagonal. F leaves on its
// second column slot what it postselects, where the residual z ⊗ I puts z's row; the residual's maps build their rows
// in place on `out`'s qubits past `in`, which must hold |0⟩, so the piece's left-over slot is swapped onto fresh qubits
// first (D1Q3's Carleman matrix at n = 1 is the case that needs it).
TEST_F(SharedTest, ANarrowingPieceBesideAState) {
  const Block f = random(3, 9, 5);
  std::string values;
  for (const std::vector<std::int64_t> &row : f) {
    for (const std::int64_t v : row) {
      values += (values.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
    }
  }
  const std::string piece = R"(!marble.matrix<["3"], ["3", "3"]>)";
  const std::string slot = R"(!marble.matrix<["3"], ["3"]>)";
  const std::string two = R"(!marble.matrix<["3", "3"], ["3", "3", "3"]>)";
  const std::string whole = R"(!marble.matrix<["2", "3", "3", "3"], ["2", "3", "3", "3"]>)";
  const std::string text =
      "marble.program \"\" {\n  marble.table @tf : scalar [\"27\"] = [" + values + "]\n" +
      R"mb(  %f = marble.comp "i", "j" (#marble.scalar<"@tf{$i * 9 + $j.1 * 3 + $j.2}">) : )mb" + piece + "\n" +
      R"mb(  %i3 = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : )mb" + slot + "\n" +
      R"mb(  %z = marble.comp "a", "u" (#marble.scalar<"[$a == 0]">) : !marble.matrix<["3"], []>
  %if = marble.kron %i3, %f : ()mb" +
      slot + ", " + piece + ") -> " + two + "\n  %fi = marble.kron %f, %i3 : (" + piece + ", " + slot + ") -> " + two +
      "\n  %x = marble.add %if, %fi : (" + two + ", " + two + ") -> " + two + "\n" +
      R"mb(  %e = marble.comp "i", "j" (#marble.scalar<"[$i == 0] * [$j == 1]">) : !marble.matrix<["2"], ["2"]>
  %k = marble.kron %e, %z, %x : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["3"], []>, )mb" +
      two + ") -> " + whole + "\n" +
      R"mb(  %d = marble.comp "i", "j" (#marble.scalar<"[$i == 1] * [$j == 1]">) : !marble.matrix<["2"], ["2"]>
  %l = marble.kron %d, %z, %if : (!marble.matrix<["2"], ["2"]>, !marble.matrix<["3"], []>, )mb" +
      two + ") -> " + whole + "\n  %s = marble.add %k, %l : (" + whole + ", " + whole + ") -> " + whole +
      "\n  marble.return %s : " + whole + "\n}";
  Request request;
  request.targets.push_back({});
  std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
  ASSERT_TRUE(compiled.has_value() && !(*compiled)->failed()) << diagnostics_ << text;
  const Compiled &out = **compiled;
  expectCounted(out.report());
  const compiler::ResultReport &head = out.report().frontier.front();
  EXPECT_NE(head.realization.find("shared⟩"), std::string::npos) << head.realization;
  const auto at = [&](std::int64_t r, std::int64_t c1, std::int64_t c2) {
    return static_cast<double>(f[r][c1 * 3 + c2]);
  };
  expectBlock(
      out, 0, {2, 3, 3, 3}, {2, 3, 3, 3},
      [&](const Value &row, const Value &col) -> std::complex<double> {
        if (row[1] != 0 || col[0] != 1) { // both blocks read level 1: (0, 1) and (1, 1)
          return 0.0;
        }
        const double first = row[2] == col[1] ? at(row[3], col[2], col[3]) : 0.0; // I ⊗ F
        return row[0] == 1 ? first : first + (row[3] == col[3] ? at(row[2], col[1], col[2]) : 0.0);
      },
      "the target");
}

} // namespace
} // namespace marble::compile::testing
