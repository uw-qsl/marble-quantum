// A product's middle narrower than its columns and its rows: the right factor leaves what it postselects
// on the columns' qubits past the middle, among the product's rows; the left factor writes its rows with fresh qubits
// there, moved onto `out` by min(w_in, w_out) − w_mid swaps that the product counts. Each case
// simulated, its counts the circuit's (the compilation checks them too: Pipeline.cpp's checkCounted).

#include <array>
#include <cmath>
#include <numeric>

#include "CompileFixture.h"
#include "Select/Combinators.h"

namespace marble::compile::testing {
namespace {

class MovesTest : public CompileFixture {
protected:
  // The program's report, its headline's counts against its circuit, the circuit against `matrix`.
  void expectExact(const std::string &text, const std::vector<std::int64_t> &rows,
                   const std::vector<std::int64_t> &cols, const Matrix &matrix, const std::string &realization) {
    expectEncodesAt(text, {}, rows, cols, matrix);
    Request request;
    request.targets.push_back({});
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(compiled.has_value()) << diagnostics_;
    const compiler::Report &report = (*compiled)->report();
    ASSERT_FALSE(report.frontier.empty());
    EXPECT_EQ(report.frontier.front().realization, realization);
    EXPECT_TRUE(countsExactAtEverySize(report.frontier.front())) << realization;
    ASSERT_EQ(report.circuits.size(), 1U);
    EXPECT_EQ(std::to_string(report.circuits.front().gates), report.frontier.front().gates.at.front());
  }
};

constexpr std::string_view kStates = R"mb(
    %z = marble.comp "a", "u" (#marble.scalar<"[$a == 0]">) : !marble.matrix<["2"], []>
    %zt = marble.comp "u", "b" (#marble.scalar<"[$b == 0]">) : !marble.matrix<[], ["2"]>
    %i = marble.comp "a", "b" (#marble.scalar<"[$a == $b]">) : !marble.matrix<["2"], ["2"]>
    %r = marble.kron %zt, %i : (!marble.matrix<[], ["2"]>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["2"], ["2", "2"]>
)mb";

// (z ⊗ I₂) @ (z† ⊗ I₂) = |0⟩⟨0| ⊗ I₂: one fresh qubit, one swap; and beside a diagonal, the swap under the sum's
// branch.
TEST_F(MovesTest, AKroneckerProductAfterANarrowMiddle) {
  const std::string type = R"(!marble.matrix<["2", "2"], ["2", "2"]>)";
  const std::string product = "marble.program \"\" {" + std::string(kStates) + R"mb(
    %l = marble.kron %z, %i : (!marble.matrix<["2"], []>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["2", "2"], ["2"]>
    %p = marble.matmul %l, %r : (!marble.matrix<["2", "2"], ["2"]>, !marble.matrix<["2"], ["2", "2"]>) -> )mb" +
                              type + "\n";
  const auto projector = [](const Value &row, const Value &col) -> std::complex<double> {
    return row[0] == 0 && col[0] == 0 && row[1] == col[1] ? 1.0 : 0.0;
  };
  expectExact(product + "    marble.return %p : " + type + "\n}", {2, 2}, {2, 2}, projector,
              "((map⟨k⟩ ⊗ diagonal⟨identity⟩) @ (map⟨y = k⟩ ⊗ diagonal⟨identity⟩))");
  // The diagonal acts on the second factor alone. Under the sum's control,
  // keeping that tensor form saves four gates at the same α, T, R and qubits.
  expectExact(
      product +
          R"mb(    %d = marble.comp "a", "b" (#marble.scalar<"[$a.1 == $b.1] * [$a.2 == $b.2] * ($a.2 + 1)">) : )mb" +
          type + "\n    %s = marble.add %p, %d : (" + type + ", " + type + ") -> " + type +
          "\n    marble.return %s : " + type + "\n}",
      {2, 2}, {2, 2},
      [&](const Value &row, const Value &col) {
        return projector(row, col) + (row == col ? static_cast<double>(row[1] + 1) : 0.0);
      },
      "(((map⟨k⟩ ⊗ diagonal⟨identity⟩) @ (map⟨y = k⟩ ⊗ diagonal⟨identity⟩)) + (diagonal⟨identity⟩ ⊗ diagonal⟨table⟩))");
}

// Rows wider than the columns: (z ⊗ z ⊗ I₂) @ (z† ⊗ I₂), 3 qubits of rows from 2 of columns through 1, the swap of the
// one qubit the right factor left, the row past the columns the caller's |0⟩ one.
TEST_F(MovesTest, RowsWiderThanTheColumns) {
  const std::string rows = R"(!marble.matrix<["2", "2", "2"], ["2", "2"]>)";
  const std::string text = "marble.program \"\" {" + std::string(kStates) + R"mb(
    %l = marble.kron %z, %z, %i : (!marble.matrix<["2"], []>, !marble.matrix<["2"], []>, !marble.matrix<["2"], ["2"]>) -> !marble.matrix<["2", "2", "2"], ["2"]>
    %p = marble.matmul %l, %r : (!marble.matrix<["2", "2", "2"], ["2"]>, !marble.matrix<["2"], ["2", "2"]>) -> )mb" +
                           rows + "\n    marble.return %p : " + rows + "\n}";
  expectEncodesAt(text, {}, {2, 2, 2}, {2, 2}, [](const Value &row, const Value &col) -> std::complex<double> {
    return row[0] == 0 && row[1] == 0 && col[0] == 0 && row[2] == col[1] ? 1.0 : 0.0;
  });
}

// |0⟩⟨0| on Range 3 × Range 3 as z @ z† (the Carleman matrix's P), alone and beside a diagonal: the states' maps build
// their rows on `out`'s own qubits, the product's swaps the two its middle (Unit) leaves.
TEST_F(MovesTest, AProjectorAsAProductOfStates) {
  const std::string type = R"(!marble.matrix<["3", "3"], ["3", "3"]>)";
  const std::string product = R"mb(marble.program "" {
    %z = marble.comp "a", "u" (#marble.scalar<"[$a.1 == 0] * [$a.2 == 0]">) : !marble.matrix<["3", "3"], []>
    %zt = marble.comp "u", "b" (#marble.scalar<"[$b.1 == 0] * [$b.2 == 0]">) : !marble.matrix<[], ["3", "3"]>
    %p = marble.matmul %z, %zt : (!marble.matrix<["3", "3"], []>, !marble.matrix<[], ["3", "3"]>) -> )mb" +
                              type + "\n";
  const auto projector = [](const Value &row, const Value &col) -> std::complex<double> {
    return row == Value{0, 0} && col == Value{0, 0} ? 1.0 : 0.0;
  };
  expectExact(product + "    marble.return %p : " + type + "\n}", {3, 3}, {3, 3}, projector,
              "(map⟨k; k⟩ @ map⟨y = k; y = k⟩)");
  expectEncodesAt(
      product +
          R"mb(    %d = marble.comp "a", "b" (#marble.scalar<"[$a.1 == $b.1] * [$a.2 == $b.2] * ($a.2 + 1)">) : )mb" +
          type + "\n    %s = marble.add %p, %d : (" + type + ", " + type + ") -> " + type +
          "\n    marble.return %s : " + type + "\n}",
      {}, {3, 3}, {3, 3}, [&](const Value &row, const Value &col) {
        return projector(row, col) + (row == col ? static_cast<double>(row[1] + 1) : 0.0);
      });
}

// Replay the literal register transfer at small widths, including disjoint
// outputs, cropped rotations, and layouts with several growing factors.
TEST(TensorSwapTest, EverySmallRectangularLayoutAgreesWithLiteralTransfer) {
  for (const std::size_t factors : {2U, 3U, 4U}) {
    using Widths = std::pair<std::uint64_t, std::uint64_t>;
    std::vector<Widths> widths(factors);
    const unsigned layoutCount = 1U << (4 * factors);
    for (unsigned layout = 0; layout < layoutCount; ++layout) {
      unsigned digits = layout;
      std::uint64_t spare = 0;
      for (auto &[input, output] : widths) {
        input = digits % 4;
        output = (digits / 4) % 4;
        spare += input;
        digits /= 16;
      }
      std::vector<std::uint64_t> current;
      std::uint64_t low = 0;
      for (const auto &[input, output] : llvm::reverse(widths)) {
        for (std::uint64_t bit = 0; bit < output; ++bit) {
          current.push_back(bit < input ? low + bit : spare++);
        }
        low += input;
      }
      std::uint64_t transferred = 0;
      for (std::size_t position = 0; position < current.size(); ++position) {
        if (current[position] != position) {
          ++transferred;
          const auto remaining = llvm::MutableArrayRef(current).drop_front(position + 1);
          if (auto found = llvm::find(remaining, position); found != remaining.end()) {
            *found = current[position];
          }
        }
      }
      std::uint64_t work = 0;
      ASSERT_EQ(select::kronSwaps(widths, work), transferred) << factors << " factors, layout " << layout;
    }
  }
}

TEST(TensorSwapTest, RectangularWidthTakesAtMostLinearCountedWork) {
  llvm::SmallVector<std::uint64_t> work;
  for (const std::uint64_t width : {8U, 16U, 32U, 64U, 128U}) {
    const std::array widths{std::pair(width, std::uint64_t{0}), std::pair(std::uint64_t{0}, width)};
    work.push_back(0);
    EXPECT_EQ(select::kronSwaps(widths, work.back()), width);
  }
  ASSERT_GT(work[2], 0U);
  EXPECT_LE(std::log2(static_cast<double>(work.back()) / static_cast<double>(work[2])) / 2.0, 1.1);
}

TEST(TensorSwapTest, MixedDirectionsDoNotWalkWithinRanges) {
  for (const bool coprime : {false, true}) {
    llvm::SmallVector<std::uint64_t> work;
    for (const unsigned exponent : {8U, 12U, 16U, 20U, 24U}) {
      const std::uint64_t width = std::uint64_t{1} << exponent;
      const auto low = width - (coprime ? 1 : 0);
      const std::array widths{std::pair(std::uint64_t{0}, width + 3), std::pair(width, width),
                              std::pair(std::uint64_t{0}, low)};
      work.push_back(0);
      // The high output stays in place. The lower two ranges rotate the first width + low labels.
      EXPECT_EQ(select::kronSwaps(widths, work.back()), width + low - std::gcd(width, low));
    }
    ASSERT_GT(work[2], 0U);
    EXPECT_LE(work.back(), 4 * work[2]);
  }
}

} // namespace
} // namespace marble::compile::testing
