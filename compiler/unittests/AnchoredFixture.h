#pragma once

// The anchored families' tests' fixture (Construct/Anchored.h): programs over a Qubits register
// written as the front end writes them (the Pauli library's comprehensions under sums), compiled, every circuit
// simulated against the operator written by hand.

#include <bit>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {

// The Pauli comprehensions of frontend/lib/pauli.mb on bit `p` (a position formula in the family's indices).
inline std::string pauliZ(const std::string &p) { return "(-1) ^ ($j >> " + p + " & 1) * [$i == $j]"; }
inline std::string pauliX(const std::string &p) { return "[$i == $j xor 1 << " + p + "]"; }
inline std::string pauliY(const std::string &p) {
  return "im * (-1) ^ ($j >> " + p + " & 1) * [$i == $j xor 1 << " + p + "]";
}

inline std::string typeOf(const std::string &size) { return "!marble.matrix<[\"" + size + "\"], [\"" + size + "\"]>"; }

// One comprehension of the register `size`, as the operation named %name.
inline std::string comp(const std::string &name, const std::string &entry, const std::string &size) {
  return "  %" + name + " = marble.comp \"i\", \"j\" (#marble.scalar<\"" + entry + "\">) : " + typeOf(size) + "\n";
}

inline bool bitOf(std::int64_t x, std::int64_t p) { return (shr(x, static_cast<unsigned>(p)) % 2) != 0; }
inline double zOf(std::int64_t x, std::int64_t p) { return bitOf(x, p) ? -1.0 : 1.0; }

// A program over one register, written op by op: every operation has the register's matrix type.
class Program {
public:
  Program(const std::string &domain, const std::string &size, const std::string &decls = "")
      : type_(typeOf(size)), text_("marble.program \"" + domain + "\" {\n" + decls) {}

  std::string comp(const std::string &entry) {
    const std::string name = fresh();
    text_ += "    " + name + " = marble.comp \"i\", \"j\" (#marble.scalar<\"" + entry + "\">) : " + type_ + "\n";
    return name;
  }
  std::string matmul(const std::vector<std::string> &operands) { return join("marble.matmul", operands); }
  std::string add(const std::vector<std::string> &operands) { return join("marble.add", operands); }
  std::string scale(const std::string &factor, const std::string &operand) {
    const std::string name = fresh();
    text_ += "    " + name + " = marble.scale (#marble.scalar<\"" + factor + "\">) " + operand + " : " + type_ + "\n";
    return name;
  }
  // Σ var : Range extent. body(), the body writing its operations and returning the result's name.
  std::string sum(const std::string &var, const std::string &extent, const std::function<std::string()> &body) {
    const std::string name = fresh();
    text_ += "    " + name + " = marble.sum \"" + var + "\" : !marble.shape<[\"" + extent + "\"]> {\n";
    const std::string inner = body();
    text_ += "    marble.yield " + inner + " : " + type_ + "\n    } : " + type_ + "\n";
    return name;
  }
  std::string finish(const std::string &result) { return text_ + "  marble.return " + result + " : " + type_ + "\n}"; }

private:
  std::string fresh() { return "%v" + std::to_string(next_++); }
  std::string join(const std::string &op, const std::vector<std::string> &operands) {
    const std::string name = fresh();
    std::string args;
    std::string types;
    for (std::size_t k = 0; k < operands.size(); ++k) {
      args += (k > 0 ? ", " : "") + operands[k];
      types += (k > 0 ? ", " : "") + type_;
    }
    text_ += "    " + name + " = " + op + " " + args + " : (" + types + ") -> " + type_ + "\n";
    return name;
  }

  std::string type_;
  std::string text_;
  int next_ = 0;
};

class AnchoredTest : public CompileFixture {
protected:
  // The least-α headline of the program at the point, simulated against `matrix` on every column, α and the realization
  // checked; returns the report.
  std::optional<compiler::ResultReport> expectOperator(const std::string &text,
                                                       const std::map<std::string, std::int64_t> &point,
                                                       std::int64_t dimension, const Matrix &matrix,
                                                       const std::vector<std::uint64_t> &columns = {}) {
    expectEncodesAt(text, point, {dimension}, {dimension}, matrix, columns);
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    return report(text, target);
  }

  // The headline's α of the program at the target (lowering off).
  void expectAlpha(const std::string &text, const std::map<std::string, std::string> &target, double alpha) {
    const std::optional<compiler::ResultReport> r = report(text, target);
    ASSERT_TRUE(r.has_value()) << diagnostics_;
    EXPECT_NEAR(reportDecimal(r->alpha.decimal.front()), alpha, 1e-8);
  }

  // The headline of the program at the target, the lemma's counts checked against its circuit (no matrix simulated).
  std::optional<compiler::ResultReport> reportCounted(const std::string &text,
                                                      const std::map<std::string, std::string> &target) {
    Request request;
    request.targets.push_back(target);
    mlir::FailureOr<std::unique_ptr<Compiled>> c = compile(text, request);
    if (mlir::failed(c) || (*c)->failed()) {
      ADD_FAILURE() << diagnostics_;
      return std::nullopt;
    }
    expectCounted((*c)->report());
    return (*c)->report().frontier[0];
  }

  // Every result of the frontier of the program at the point (lowering off).
  std::vector<compiler::ResultReport> frontierAt(const std::string &text,
                                                 const std::map<std::string, std::string> &target) {
    Request request;
    request.lower = false;
    request.targets.push_back(target);
    mlir::FailureOr<std::unique_ptr<Compiled>> c = compile(text, request);
    if (mlir::failed(c)) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier;
  }
  using Column = std::function<std::map<std::int64_t, std::complex<double>>(std::int64_t)>;
  using Choose = std::function<std::optional<compiler::ResultReport>(const std::vector<compiler::ResultReport> &)>;
  // A frontier member lowered beside the headlines: the member itself, its place in the report's frontier, and the
  // index of its circuit in the report's circuits.
  struct Lowered {
    compiler::ResultReport member;
    std::size_t place = 0;
    std::size_t circuit = 0;
  };
  // The member of the frontier at the point that `choose` picks, lowered too (Request::frontier = `needle`, which its
  // description has); a member that is a headline has the headline's circuit. Fails, with a message, if there is
  // none, its circuit is refused or absent, or the lemma's counts are not the circuit's (expectCounted: the report
  // and the Compiled live in `held_`).
  std::optional<Lowered> lowerMember(const std::string &text, const std::map<std::string, std::int64_t> &point,
                                     const std::string &needle, const Choose &choose) {
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    held_.reset(); // one compilation lives at a time
    Request request;
    request.frontier = needle;
    request.targets.push_back(target);
    mlir::FailureOr<std::unique_ptr<Compiled>> c = compile(text, request);
    if (mlir::failed(c) || (*c)->failed()) {
      ADD_FAILURE() << diagnostics_;
      return std::nullopt;
    }
    held_ = *std::move(c);
    const compiler::Report &report = held_->report();
    const std::optional<compiler::ResultReport> member = choose(report.frontier);
    if (!member) {
      ADD_FAILURE() << "no such member on the frontier";
      return std::nullopt;
    }
    expectCounted(report);
    for (std::size_t k = 0; k < report.circuits.size(); ++k) {
      const std::string &mark = report.circuits[k].headline;
      std::size_t place = 0;
      if (mark.starts_with("frontier ")) {
        place = reportInteger<std::size_t>(mark.substr(9));
        if (place >= report.frontier.size() || report.frontier[place].realization != member->realization) {
          continue;
        }
      } else { // a headline's circuit: the member that is that headline
        const auto at = std::ranges::find_if(report.frontier, [&](const compiler::ResultReport &r) {
          return r.realization == member->realization && !r.headline.empty() &&
                 (r.headline == mark || r.headline == compiler::kBothHeadlines);
        });
        if (at == report.frontier.end()) {
          continue;
        }
        place = static_cast<std::size_t>(at - report.frontier.begin());
      }
      if (report.circuits[k].refusal.has_value()) {
        ADD_FAILURE() << "the member's circuit is refused: " << *report.circuits[k].refusal;
        return std::nullopt;
      }
      return Lowered{.member = *member, .place = place, .circuit = k};
    }
    ADD_FAILURE() << "the member " << member->realization << " has no circuit";
    return std::nullopt;
  }
  // The member that `choose` picks, lowered and its circuit simulated against `matrix` on `columns` (every column if
  // empty), α the member's own, its lemma's counts against the circuit. The member's report.
  std::optional<compiler::ResultReport> expectMember(const std::string &text,
                                                     const std::map<std::string, std::int64_t> &point,
                                                     const std::string &needle, const Choose &choose,
                                                     std::int64_t dimension, const Matrix &matrix,
                                                     const std::vector<std::uint64_t> &columns = {}) {
    const std::optional<Lowered> lowered = lowerMember(text, point, needle, choose);
    if (!lowered) {
      return std::nullopt;
    }
    expectCircuit(held_->circuits()[lowered->circuit], reportDecimal(lowered->member.alpha.decimal.front()),
                  lowered->member.realization, {dimension}, {dimension}, matrix, "the member", columns);
    compiler::ResultReport member = lowered->member;
    held_.reset(); // the next compilation may start
    return member;
  }
  // The same by columns (a block past the simulator's 2^26 entries), the oracle a column's nonzero rows.
  bool expectMemberColumns(const std::string &text, const std::map<std::string, std::int64_t> &point,
                           const std::string &needle, const Choose &choose, const Column &oracle,
                           const std::vector<std::uint64_t> &columns) {
    const std::optional<Lowered> lowered = lowerMember(text, point, needle, choose);
    if (!lowered) {
      return false;
    }
    checkColumns(held_->circuits()[lowered->circuit], reportDecimal(lowered->member.alpha.decimal.front()), oracle,
                 columns);
    held_.reset();
    return true;
  }
  std::unique_ptr<Compiled> held_; // the compilation lowerMember made

  // The α of the result of the frontier whose realization is `realization`, or −1.
  double alphaOf(const std::vector<compiler::ResultReport> &frontier, const std::string &realization) {
    for (const compiler::ResultReport &r : frontier) {
      if (r.realization == realization) {
        return reportDecimal(r.alpha.decimal.front());
      }
    }
    return -1;
  }

  // The circuit simulated on the columns `columns` only, α times each column's nonzero entries against the oracle's.
  static void checkColumns(circuit::CircuitOp circuit, double alpha, const Column &oracle,
                           const std::vector<std::uint64_t> &columns) {
    std::vector<math::Integer> asked;
    asked.reserve(columns.size());
    for (const std::uint64_t col : columns) {
      asked.emplace_back(static_cast<std::int64_t>(col));
    }
    const std::expected<circuit::Columns, std::string> sim = circuit::simulateColumns(circuit, asked);
    ASSERT_TRUE(sim.has_value()) << sim.error();
    for (std::size_t k = 0; k < columns.size(); ++k) {
      std::map<std::int64_t, std::complex<double>> got;
      for (const auto &[row, amplitude] : sim->nonzeros[k]) {
        got[*row.as_int64_safe_to_add()] = alpha * amplitude;
      }
      const std::map<std::int64_t, std::complex<double>> want = oracle(static_cast<std::int64_t>(columns[k]));
      for (const auto &[row, value] : want) {
        EXPECT_LT(std::abs(got[row] - value), kTolerance * std::max(1.0, alpha))
            << "column " << columns[k] << " row " << row;
      }
      for (const auto &[row, value] : got) {
        EXPECT_LT(std::abs(want.contains(row) ? want.at(row) - value : value), kTolerance * std::max(1.0, alpha))
            << "column " << columns[k] << " row " << row;
      }
    }
  }

  // The headline's circuit at the point simulated on the columns `columns` only, each column's nonzero entries against
  // the oracle's, α·amplitude equal on every row of either; the lemma's counts the circuit's.
  void expectColumns(const std::string &text, const std::map<std::string, std::int64_t> &point, const Column &oracle,
                     const std::vector<std::uint64_t> &columns) {
    Request request;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    mlir::FailureOr<std::unique_ptr<Compiled>> c = compile(text, request);
    ASSERT_TRUE(mlir::succeeded(c)) << diagnostics_;
    ASSERT_FALSE((*c)->failed()) << diagnostics_;
    expectCounted((*c)->report());
    circuit::CircuitOp circuit;
    double alpha = 0;
    ASSERT_TRUE(headlineAt(**c, 0, circuit, alpha));
    checkColumns(circuit, alpha, oracle, columns);
  }

  // The largest |α·block − matrix| of the headline's circuit over every entry of the dimension × dimension block.
  double deviation(const std::string &text, const std::map<std::string, std::int64_t> &point, std::int64_t dimension,
                   const Matrix &matrix) {
    Request request;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    mlir::FailureOr<std::unique_ptr<Compiled>> c = compile(text, request);
    if (mlir::failed(c) || (*c)->failed()) {
      ADD_FAILURE() << diagnostics_;
      return 1e9;
    }
    circuit::CircuitOp circuit;
    double alpha = 0;
    if (const ::testing::AssertionResult found = headlineAt(**c, 0, circuit, alpha); !found) {
      ADD_FAILURE() << found.message();
      return 1e9;
    }
    const std::expected<circuit::Block, std::string> block = circuit::simulate(circuit, {});
    EXPECT_TRUE(block.has_value());
    if (!block) {
      return 1e9;
    }
    double worst = 0;
    for (std::int64_t i = 0; i < dimension; ++i) {
      for (std::int64_t j = 0; j < dimension; ++j) {
        worst =
            std::max(worst, std::abs((alpha * block->at(static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(j))) -
                                     matrix({i}, {j})));
      }
    }
    return worst;
  }
};

} // namespace marble::compile::testing
