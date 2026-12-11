#pragma once

// The weighted blocks' fixture: a block matrix Σ_k E(r_k, s_k) ⊗ X_k of dense blocks X_k,
// compiled at several N, its headline's α against ‖M‖₂ and the LCU's Σ α_k, its lemma counted against its circuit,
// and the circuit simulated on every column against the matrix.

#include <cmath>
#include <random>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {

using Block = std::vector<std::vector<std::int64_t>>;

// The relative room the weights keep above the certified bound, 2^−τ, and the bound's own 2^−τ (τ = 32): A at most
// ‖M‖₂(1 + 2^−32)², within 2^−30.
constexpr double kCertificate = 1.0 / 1073741824.0;
constexpr double kDecimal = 1e-9; // the report's α to 10 significant digits

struct Term {
  Term(std::int64_t r, std::int64_t c, Block b, std::string s = "", double f = 1)
      : row(r), col(c), block(std::move(b)), scale(std::move(s)), factor(f) {}
  std::int64_t row;
  std::int64_t col;
  Block block;
  std::string scale; // a closed factor, or empty
  double factor;
};

inline std::string shapeOf(std::int64_t m) { return "\"" + std::to_string(m) + "\""; }

// Σ_k [scale ·] E(r_k, s_k) ⊗ (X_k ⊗ I_N) on Range `levels`, X_k a table-read block (which only dense builds), and an
// `extra` summand of the whole type if given (a table over the whole matrix, read at N = 1 only). The identity on
// Range N keeps the whole matrix parametric, so that no construction takes it whole: only the blocks' sum is left to
// combine them, and each block's α does not read N.
inline std::string program(std::int64_t levels, const std::vector<Term> &terms, bool extra = false) {
  const std::int64_t r = static_cast<std::int64_t>(terms.front().block.size());
  const std::int64_t c = static_cast<std::int64_t>(terms.front().block.front().size());
  const std::string level = "!marble.matrix<[" + shapeOf(levels) + "], [" + shapeOf(levels) + "]>";
  const std::string x = "!marble.matrix<[" + shapeOf(r) + "], [" + shapeOf(c) + "]>";
  const std::string id = "!marble.matrix<[\"N\"], [\"N\"]>";
  const std::string whole = "!marble.matrix<[" + shapeOf(levels) + ", " + shapeOf(r) + ", \"N\"], [" + shapeOf(levels) +
                            ", " + shapeOf(c) + ", \"N\"]>";
  std::string out = "marble.program \"N >= 1\" {\n";
  out += "  %id = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j]\">) : " + id + "\n";
  for (std::size_t k = 0; k < terms.size(); ++k) {
    std::string values;
    for (const std::vector<std::int64_t> &row : terms[k].block) {
      for (const std::int64_t v : row) {
        values += (values.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
      }
    }
    out +=
        "  marble.table @m" + std::to_string(k) + " : scalar [\"" + std::to_string(r * c) + "\"] = [" + values + "]\n";
  }
  std::vector<std::string> summands;
  for (std::size_t k = 0; k < terms.size(); ++k) {
    const std::string i = std::to_string(k);
    out += "  %e" + i + " = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == " + std::to_string(terms[k].row) +
           "] * [$j == " + std::to_string(terms[k].col) + "]\">) : " + level + "\n";
    out += "  %x" + i + " = marble.comp \"i\", \"j\" (#marble.scalar<\"@m" + i + "{$i * " + std::to_string(c) +
           " + $j}\">) : " + x + "\n";
    out += "  %k" + i + " = marble.kron %e" + i + ", %x" + i + ", %id : (" + level + ", " + x + ", " + id + ") -> " +
           whole + "\n";
    std::string name = "%k" + i;
    if (!terms[k].scale.empty()) {
      out += "  %t" + i + " = marble.scale (#marble.scalar<\"" + terms[k].scale + "\">) " + name + " : " + whole + "\n";
      name = "%t" + i;
    }
    summands.push_back(name);
  }
  if (extra) { // the whole matrix's diagonal 1/2·I, a summand of no block's form
    out += "  %w = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i.1 == $j.1] * [$i.2 == $j.2] * [$i.3 == $j.3] / 2\">) "
           ": " +
           whole + "\n";
    summands.emplace_back("%w");
  }
  std::string operands;
  std::string types;
  for (const std::string &name : summands) {
    operands += (operands.empty() ? "" : ", ") + name;
    types += (types.empty() ? "" : ", ") + whole;
  }
  out += "  %sum = marble.add " + operands + " : (" + types + ") -> " + whole + "\n";
  return out + "  marble.return %sum : " + whole + "\n}";
}

// σ₁ of a real matrix by the power method on MᵀM: the test's oracle. It starts from a vector of irrational entries,
// which no integer matrix's null space holds (from 1, …, 1, a block whose columns sum to 0 gave 0/0).
inline double sigma(const std::vector<std::vector<double>> &m) {
  const std::size_t c = m.front().size();
  std::vector<double> v(c);
  for (std::size_t j = 0; j < c; ++j) {
    v[j] = std::cos(1.0 + std::sqrt(2.0) * static_cast<double>(j));
  }
  double norm = 0;
  for (int it = 0; it < 20000; ++it) {
    std::vector<double> w(c, 0.0);
    for (const std::vector<double> &row : m) {
      double dot = 0;
      for (std::size_t j = 0; j < c; ++j) {
        dot += row[j] * v[j];
      }
      for (std::size_t j = 0; j < c; ++j) {
        w[j] += row[j] * dot;
      }
    }
    double size = 0;
    for (const double x : w) {
      size += x * x;
    }
    size = std::sqrt(size);
    for (std::size_t j = 0; j < c; ++j) {
      v[j] = w[j] / size;
    }
    norm = std::sqrt(size);
  }
  return norm;
}

inline double sigmaOf(const Block &b) {
  std::vector<std::vector<double>> m;
  for (const std::vector<std::int64_t> &row : b) {
    m.emplace_back(row.begin(), row.end());
  }
  return sigma(m);
}

inline Block random(std::size_t r, std::size_t c, std::uint32_t seed) {
  std::mt19937 gen(seed);
  Block out(r, std::vector<std::int64_t>(c));
  for (auto &row : out) {
    for (std::int64_t &v : row) {
      v = static_cast<std::int64_t>(gen() % 7) - 3;
    }
  }
  out[0][0] = 1 + static_cast<std::int64_t>(seed % 3); // not a zero block
  return out;
}

// The nodes one value may hold (Budget::value_size): below 4³ and 2³·3³ a 4 × 4 or a 6 × 6 or a 4 × 6 matrix is past
// what dense and the compression take whole (their N³ and 2^(3·d)), so that the blocks' sum is what combines the
// blocks; the 2 × 2 and 2 × 3 blocks, d = 1 and 2, fit.
constexpr std::uint64_t kNodes = 60;
// ... and for 2 × 3 blocks (d = 2: 2⁶ = 64) under 3 levels (a 6 × 9 whole, d = 4).
constexpr std::uint64_t kWideNodes = 100;
constexpr std::uint64_t kOtherNodes = 100'000; // the budgets that follow `nodes` unless set

class BlocksTest : public CompileFixture {
protected:
  BlocksTest() { setNodes(kNodes); }
  void setNodes(std::uint64_t nodes) {
    budget_ = math::Budget{.value_size = nodes,
                           .text_size = kOtherNodes,
                           .unfolded_program_size = kOtherNodes,
                           .exploration_nodes = kOtherNodes, // the exploration graph limit
                           .construction_plan_size = nodes};
  }

  // The sum compiled at N = 1, 2, 3 and simulated; the headline's α against ‖M‖₂ and the LCU's Σ α_k (where the
  // summands are the blocks alone). Returns the report entry.
  compiler::ResultReport expectBlocks(std::int64_t levels, const std::vector<Term> &terms, bool extra = false,
                                      bool exact = false) {
    const std::string text = program(levels, terms, extra);
    const std::vector<std::int64_t> sizes{1, 2, 3};
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, at(sizes));
    if (!compiled || (*compiled)->failed()) {
      ADD_FAILURE() << diagnostics_ << text;
      return noResult();
    }
    const Compiled &out = **compiled;
    expectCounted(out.report());
    const auto r = static_cast<std::int64_t>(terms.front().block.size());
    const auto c = static_cast<std::int64_t>(terms.front().block.front().size());
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const std::int64_t n = sizes[k];
      expectBlock(
          out, k, {levels, r, n}, {levels, c, n},
          [&](const Value &row, const Value &col) -> std::complex<double> {
            double v = extra && r == c && row[0] == col[0] && row[1] == col[1] ? 0.5 : 0.0;
            for (const Term &t : terms) {
              if (t.row == row[0] && t.col == col[0]) {
                v += t.factor * static_cast<double>(t.block[row[1]][col[1]]);
              }
            }
            return row[2] == col[2] ? v : 0.0;
          },
          "N = " + std::to_string(n));
    }
    // the blocks' result, on the frontier (a test's blocks are ones no other construction dominates: rectangular where
    // a square site block's compression would reach σ₁ below the Schur bound)
    const std::vector<compiler::ResultReport> &frontier = out.report().frontier;
    const auto found = std::ranges::find_if(frontier, [](const compiler::ResultReport &r) {
      return r.realization.find("blocks⟨Schur") != std::string::npos;
    });
    if (found == frontier.end()) {
      ADD_FAILURE() << "no blocks on the frontier: " << (frontier.empty() ? "none" : frontier.front().realization)
                    << "\n"
                    << text;
      return frontier.empty() ? noResult() : frontier.front();
    }
    const compiler::ResultReport head = *found;
    if (extra) {
      return head; // the extra summand is no block: α is not a norm of the blocks alone
    }
    std::vector<std::vector<double>> m(static_cast<std::size_t>(levels), std::vector<double>(levels, 0.0));
    double lcu = 0;
    for (const Term &t : terms) {
      const double a = std::abs(t.factor) * sigmaOf(t.block);
      m[t.row][t.col] = a;
      lcu += a;
    }
    const double norm = sigma(m);
    for (std::size_t k = 0; k < sizes.size(); ++k) { // α does not read N
      const double alpha = reportDecimal(head.alpha.decimal[k]);
      EXPECT_GE(alpha, norm * (1 - kDecimal)) << head.realization;
      EXPECT_LE(alpha, norm * (1 + kCertificate)) << head.realization;
      if (norm < lcu * (1 - 1e-6)) {
        EXPECT_LT(alpha, lcu) << head.realization;
      }
      EXPECT_EQ(head.alpha.at[k], head.alpha.at[0]);
    }
    if (exact) {
      EXPECT_EQ(head.alpha.at.front(), std::to_string(static_cast<std::int64_t>(std::llround(norm))))
          << head.realization;
    }
    return head;
  }
};

} // namespace marble::compile::testing
