#pragma once

// The words of a construction with parts (a construction read at an e-graph class, whose circuit places circuits
// selection chose for other classes): its pattern over a sum's summands, their values, the matrices of those parts,
// their cost to build, the Schur test, and where a Kronecker product's factors sit. Declarations only; the framework
// reads them within the class match selection hands the construction (ClassMatch.h).

#include <cstdint>
#include <optional>
#include <vector>

#include "Construct/Declaration.h"
#include "Normalize/Declarations/MatrixLanguage.h"

namespace marble::declaration {

namespace detail {
struct MatchedSummandAccess;
} // namespace detail

// A sum each of whose summands matches `pattern`, with values of its own.
[[nodiscard]] Matrix sum_whose_every_summand_is(Matrix pattern, source_location source = source_location::current());
// The matrix with one 1, at row r and column c.
[[nodiscard]] Matrix unit_entry(Index r, Index c, source_location source = source_location::current());

// One summand of the matched sum, in the sum's order: the values its placeholders took.
class MatchedSummand {
public:
  [[nodiscard]] Formula value_of(const Matched<Formula> &placeholder) const;
  [[nodiscard]] Index value_of(const Matched<Index> &placeholder) const;
  [[nodiscard]] Matrix value_of(const Matched<Matrix> &placeholder) const;
  [[nodiscard]] std::vector<Matrix> values_of(const Each<Matrix> &placeholder) const;

private:
  friend struct detail::MatchedSummandAccess;
  explicit MatchedSummand(std::size_t position) : position_(position) {}
  std::size_t position_;
};
// The summands the pattern matched, in the sum's order.
[[nodiscard]] std::vector<MatchedSummand> matched_summands();

// The product of the matrices, in the order written (one matrix is itself).
[[nodiscard]] Matrix product_of(const std::vector<Matrix> &factors);
// The Kronecker product of the matrices, in order (one matrix is itself).
[[nodiscard]] Matrix kronecker_of(const std::vector<Matrix> &factors);
// Whether the two are one matrix: one class's circuit, or the same products of the same matrices and formulas.
[[nodiscard]] bool same(Matrix first, Matrix second);
// Whether the two lists are the same qubits of the class's registers, in the same order.
[[nodiscard]] bool same(Qubits first, Qubits second);
// Whether the two indices are one number.
[[nodiscard]] bool same(Index first, Index second);
// Whether the formula is exactly 1.
[[nodiscard]] bool is_one(Formula value);
// The qubits of the class's register that hold a block's position, and the others, which the blocks act on.
[[nodiscard]] Qubits block_register();
[[nodiscard]] Qubits data_register();
// How many positions the class's blocks are placed at along a side (the values of its block register); 0 where they
// read a parameter.
[[nodiscard]] Index block_positions();
// A part of a construction selection offers (OfferedBySelection) and composes around circuits it chose: the part at
// `index` (the only one, unless said). circuit_of(part, q) places the circuit selection chose for it on q, and
// subnormalization_of(part) is that circuit's.
[[nodiscard]] Matrix part_chosen_by_selection(const EntryRegisters &registers, unsigned index = 0);
// The subnormalization of the circuit selection chose or builds for the matrix; of a product of parts, the product
// of theirs.
[[nodiscard]] Formula subnormalization_of(Matrix matrix);
// The matrices in increasing cost to build (the cost model's cost of their circuits), equal ones in their order.
[[nodiscard]] std::vector<Matrix> in_order_of_cost_to_build(const std::vector<Matrix> &matrices);
// Whether the matrix's circuit costs nothing to build.
[[nodiscard]] bool costs_nothing_to_build(Matrix matrix);

// The Schur test of a nonnegative matrix W given by its entries weights[k] at (rows[k], columns[k]), at most one entry
// per position, rows below rowCount: the bound A ≥ ‖W‖₂, and per entry the row factor p_k and the column factor q_k
// of the test at its row and column, so that a_k² = w_k·q_k / (A·p_k) and b_k² = w_k·p_k / (A·q_k) give each row
// Σ a_k² ≤ 1 and each column Σ b_k² ≤ 1 with a_k·b_k·A = w_k.
struct SchurTest {
  Formula bound;
  std::vector<Formula> rowFactors;
  std::vector<Formula> columnFactors;
};
// None where a weight reads a parameter or the test does not hold.
[[nodiscard]] std::optional<SchurTest> schur_test(Index rowCount, const std::vector<Index> &rows,
                                                  const std::vector<Index> &columns,
                                                  const std::vector<Formula> &weights);

// Which side of a matrix: the columns it reads or the rows it writes.
enum class Side : std::uint8_t { columns, rows };
// Each factor's qubits of `qubits` for the Kronecker product of `factors` (the last factor lowest), on the given side;
// with `lowest` (none or one of the factors), each factor's qubits once that one is brought to the lowest qubits and
// the others keep their order above it. Empty where the factors do not cover `qubits` in whole equal pieces, or
// `lowest` writes more rows than it reads columns.
[[nodiscard]] std::vector<Qubits> places_in_kronecker_product(Qubits qubits, const std::vector<Matrix> &factors,
                                                              const std::vector<Matrix> &lowest, Side side);

} // namespace marble::declaration
