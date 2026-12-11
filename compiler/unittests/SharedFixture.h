#pragma once

// The shared pieces' fixture: a block matrix Σ_k E(r_k, s_k) ⊗ X_k over three slots of Range
// 3, each X_k a sum of ⊗'s of a dense piece P (or Q) and the identity in the slots ("PII + IPI"), compiled at several
// N, its headline against the blocks' α, its lemma against its circuit, and the circuit simulated on every column.

#include "BlocksFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {

struct SharedTerm {
  SharedTerm(std::int64_t r, std::int64_t c, std::vector<std::string> s, std::string sc = "", double f = 1)
      : row(r), col(c), summands(std::move(s)), scale(std::move(sc)), factor(f) {}
  std::int64_t row;
  std::int64_t col;
  std::vector<std::string> summands; // each three letters of P, Q, I (the slots, the first highest)
  std::string scale;                 // a closed factor, or empty
  double factor;
};

constexpr int kSlots = 3;
constexpr std::int64_t kSlot = 3; // the slot's extent

inline std::string slotShape() { return "\"3\""; }

// The program: the pieces P (seed 1) and Q (seed 2), a table each, as 3 × 3 dense comprehensions.
inline std::string sharedProgram(std::int64_t levels, const std::vector<SharedTerm> &terms, const Block &p,
                                 const Block &q) {
  const std::string level = "!marble.matrix<[" + shapeOf(levels) + "], [" + shapeOf(levels) + "]>";
  const std::string slot = "!marble.matrix<[\"3\"], [\"3\"]>";
  const std::string three = "!marble.matrix<[\"3\", \"3\", \"3\"], [\"3\", \"3\", \"3\"]>";
  const std::string id = "!marble.matrix<[\"N\"], [\"N\"]>";
  const std::string whole = "!marble.matrix<[" + shapeOf(levels) + ", \"3\", \"3\", \"3\", \"N\"], [" +
                            shapeOf(levels) + ", \"3\", \"3\", \"3\", \"N\"]>";
  std::string out = "marble.program \"N >= 1\" {\n";
  out += "  %id = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j]\">) : " + id + "\n";
  out += "  %i3 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j]\">) : " + slot + "\n";
  for (const auto &[name, block] : {std::pair<std::string, const Block &>("p", p), {"q", q}}) {
    std::string values;
    for (const std::vector<std::int64_t> &row : block) {
      for (const std::int64_t v : row) {
        values += (values.empty() ? "\"" : ", \"") + std::to_string(v) + "\"";
      }
    }
    out += "  marble.table @t" + name + " : scalar [\"9\"] = [" + values + "]\n";
    out +=
        "  %" + name + " = marble.comp \"i\", \"j\" (#marble.scalar<\"@t" + name + "{$i * 3 + $j}\">) : " + slot + "\n";
  }
  std::vector<std::string> names;
  for (std::size_t k = 0; k < terms.size(); ++k) {
    const std::string i = std::to_string(k);
    out += "  %e" + i + " = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == " + std::to_string(terms[k].row) +
           "] * [$j == " + std::to_string(terms[k].col) + "]\">) : " + level + "\n";
    const auto operandsOf = [&](const std::string &summand) {
      std::string operands;
      for (const char f : summand) {
        operands += (operands.empty() ? "" : ", ") + std::string(f == 'P' ? "%p" : f == 'Q' ? "%q" : "%i3");
      }
      return operands;
    };
    const std::string slots = slot + ", " + slot + ", " + slot;
    if (terms[k].summands.size() == 1) { // a lone ⊗ is flattened into the block's
      out += "  %k" + i + " = marble.kron %e" + i + ", " + operandsOf(terms[k].summands.front()) + ", %id : (" + level +
             ", " + slots + ", " + id + ") -> " + whole + "\n";
    } else {
      std::string operands;
      std::string types;
      for (std::size_t j = 0; j < terms[k].summands.size(); ++j) {
        const std::string name = "%s" + i + "_" + std::to_string(j);
        out += "  " + name + " = marble.kron " + operandsOf(terms[k].summands[j]) + " : (" + slots + ") -> " + three +
               "\n";
        operands += (operands.empty() ? "" : ", ") + name;
        types += (types.empty() ? "" : ", ") + three;
      }
      out += "  %x" + i + " = marble.add " + operands + " : (" + types + ") -> " + three + "\n";
      out += "  %k" + i + " = marble.kron %e" + i + ", %x" + i + ", %id : (" + level + ", " + three + ", " + id +
             ") -> " + whole + "\n";
    }
    std::string name = "%k" + i;
    if (!terms[k].scale.empty()) {
      out += "  %t" + i + " = marble.scale (#marble.scalar<\"" + terms[k].scale + "\">) " + name + " : " + whole + "\n";
      name = "%t" + i;
    }
    names.push_back(name);
  }
  if (names.size() == 1) {
    return out + "  marble.return " + names.front() + " : " + whole + "\n}";
  }
  std::string operands;
  std::string types;
  for (const std::string &name : names) {
    operands += (operands.empty() ? "" : ", ") + name;
    types += (types.empty() ? "" : ", ") + whole;
  }
  out += "  %sum = marble.add " + operands + " : (" + types + ") -> " + whole + "\n";
  return out + "  marble.return %sum : " + whole + "\n}";
}

class SharedTest : public BlocksTest {
protected:
  // The sum compiled at N = 1, 2 and simulated on every column; the headline holds `pieces` shared pieces, α is the
  // blocks' ‖M‖₂ (M the sum over each term's summands of the product of its factors' σ₁; above it where Q is used).
  // Returns the headline.
  compiler::ResultReport expectShared(std::int64_t levels, const std::vector<SharedTerm> &terms, std::size_t pieces) {
    const Block p = random(3, 3, 7);
    const Block q = random(3, 3, 9);
    const std::string text = sharedProgram(levels, terms, p, q);
    const std::vector<std::int64_t> sizes{1, 2};
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, at(sizes));
    if (!compiled || (*compiled)->failed()) {
      ADD_FAILURE() << diagnostics_ << text;
      return noResult();
    }
    const Compiled &out = **compiled;
    expectCounted(out.report());
    const auto entry = [&](char f, std::int64_t a, std::int64_t b) {
      return f == 'I' ? (a == b ? 1.0 : 0.0) : static_cast<double>((f == 'P' ? p : q)[a][b]);
    };
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      expectBlock(
          out, k, {levels, kSlot, kSlot, kSlot, sizes[k]}, {levels, kSlot, kSlot, kSlot, sizes[k]},
          [&](const Value &row, const Value &col) -> std::complex<double> {
            double v = 0;
            for (const SharedTerm &t : terms) {
              if (t.row != row[0] || t.col != col[0]) {
                continue;
              }
              for (const std::string &s : t.summands) {
                double product = t.factor;
                for (int f = 0; f < kSlots; ++f) {
                  product *= entry(s[f], row[1 + f], col[1 + f]);
                }
                v += product;
              }
            }
            return row[4] == col[4] ? v : 0.0;
          },
          "N = " + std::to_string(sizes[k]));
    }
    const compiler::ResultReport head = out.report().frontier.empty() ? noResult() : out.report().frontier.front();
    EXPECT_FALSE(out.report().frontier.empty()) << text;
    EXPECT_NE(head.realization.find("shared⟩"), std::string::npos) << head.realization << "\n" << text;
    std::size_t found = 0;
    for (std::size_t at = head.realization.find("piece:"); at != std::string::npos;
         at = head.realization.find("piece:", at + 1)) {
      ++found;
    }
    EXPECT_EQ(found, pieces) << head.realization;
    // α: the norm of the matrix of the terms' α (a summand's: its factors' σ₁)
    const double sp = sigmaOf(p);
    const double sq = sigmaOf(q);
    std::vector<std::vector<double>> m(static_cast<std::size_t>(levels), std::vector<double>(levels, 0.0));
    for (const SharedTerm &t : terms) {
      for (const std::string &s : t.summands) {
        double a = std::abs(t.factor);
        for (const char f : s) {
          a *= f == 'P' ? sp : f == 'Q' ? sq : 1.0;
        }
        m[t.row][t.col] += a;
      }
    }
    const double norm = sigma(m);
    const bool usesQ = std::ranges::any_of(terms, [](const SharedTerm &t) {
      return std::ranges::any_of(t.summands, [](const std::string &s) { return s.find('Q') != std::string::npos; });
    });
    for (std::size_t k = 0; k < sizes.size(); ++k) {
      const double alpha = reportDecimal(head.alpha.decimal[k]);
      EXPECT_GE(alpha, norm * (1 - kDecimal)) << head.realization;
      if (!usesQ) { // Q's leaf is chosen by cost: its α is above σ₁
        EXPECT_LE(alpha, norm * (1 + kCertificate)) << head.realization;
      }
      EXPECT_EQ(head.alpha.at[k], head.alpha.at[0]);
    }
    // an unshared blocks candidate the frontier kept beside it, at the same α, costs no less
    const auto cost = [](const compiler::ResultReport &r) {
      return reportInteger(r.t.at[0]) + reportInteger(r.r.at[0]);
    };
    for (const compiler::ResultReport &other : out.report().frontier) {
      if (other.realization.find("blocks⟨Schur") == 0 && other.realization.find("shared⟩") == std::string::npos &&
          other.alpha.at[0] == head.alpha.at[0]) {
        EXPECT_LE(cost(head), cost(other)) << other.realization;
      }
    }
    return head;
  }
};

} // namespace marble::compile::testing
