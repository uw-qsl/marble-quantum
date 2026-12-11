#pragma once

// The pipeline's tests' fixture (Compile.h): a core program compiled at target sizes, with its diagnostics; and each
// circuit simulated (Simulate.h) and α·B compared with the program's matrix, written by hand, on every stored entry,
// and with 0 on padding.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "marble/Support/InternalDiagnostic.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include "ReportText.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/compiler/Compile.h"

namespace marble::compile::testing {

using Value = std::vector<std::int64_t>; // a shape's value, its components
using Matrix = std::function<std::complex<double>(const Value &row, const Value &col)>;

constexpr double kTolerance = 1e-9;

// A request for the targets N = each of `sizes`.
inline Request at(const std::vector<std::int64_t> &sizes) {
  Request out;
  for (const std::int64_t n : sizes) {
    out.targets.push_back({{"N", std::to_string(n)}});
  }
  return out;
}

// Whether a result's counts are its circuit's at every requested size (ResultReport::countsAre).
inline bool countsExactAtEverySize(const compiler::ResultReport &r) {
  return !r.countsAre.empty() &&
         std::ranges::all_of(r.countsAre, [](const std::string &claim) { return claim == compiler::kCountsExact; });
}

class CompileFixture : public ::testing::Test {
protected:
  CompileFixture() : context_(registry(), mlir::MLIRContext::Threading::DISABLED) {
    context_.loadDialect<MarbleDialect, circuit::CircuitDialect>();
  }
  static mlir::DialectRegistry registry() {
    mlir::DialectRegistry out;
    registerMarbleDialect(out);
    registerCircuitDialect(out);
    return out;
  }

  // The program read and compiled under `request`, with `consts_` too, exploratory under `exploratory_`, at `budget_`,
  // in an MLIR context of its own (one compilation a context: MarbleDialect::claimCompilation), kept while the test
  // lives, since the compilation's circuits are in it; the diagnostics in `diagnostics_`.
  mlir::FailureOr<std::unique_ptr<Compiled>> compile(const std::string &text, Request request) {
    request.consts.insert(consts_.begin(), consts_.end());
    request.withoutRules.insert(withoutRules_.begin(), withoutRules_.end());
    request.exploratory = request.exploratory || exploratory_;
    const std::optional<bool> recounted = request.lower && request.cost == "t+r" && recounts() && recountsThisCompile_
                                              ? expectCliffordsCounted(text, request)
                                              : std::nullopt;
    diagnostics_.clear();
    Compilation &compilation = *compilations_.emplace_back(std::make_unique<Compilation>(*this));
    module_ = mlir::parseSourceString<mlir::ModuleOp>(text, &compilation.context);
    if (!module_) {
      return mlir::failure();
    }
    mlir::FailureOr<std::unique_ptr<Compiled>> out = compileCircuits(*module_->getOps<ProgramOp>().begin(), request);
    if (recounted) { // the recount compiles where the compilation does (a request it refuses, it refuses too)
      EXPECT_EQ(*recounted, mlir::succeeded(out))
          << "under clifford+t@1e-10 the compilation " << (*recounted ? "succeeded" : "failed") << ": " << diagnostics_;
    }
    return out;
  }
  // A lowered compilation of the default model lowered once more under a model that counts Cliffords,
  // in a context of its own at the default budget (the test's context, its meter and its budget untouched):
  // the pipeline's checkCounted compares each circuit's Cliffords with its lemma's (equal where exact, at most where a
  // bound), so that every construction's test checks them; an internal error there fails the test.
  // Whether the Cliffords are recounted (above): not where MARBLE_NO_RECOUNT is set, as tools/check.sh sets it for the
  // unit tests under Apple's leaks, a check of memory, whose counts the dev and ASan runs check (a second lowering
  // would take those jobs past their limit).
  // Off while a test probes budgets: at the edge of what the work needs, one cost model's compile is refused where
  // the other's, a step cheaper, is not, so the recount and the compile need not agree there.
  bool recountsThisCompile_ = true;
  static bool recounts() {
    static const bool on = std::getenv("MARBLE_NO_RECOUNT") == nullptr; // NOLINT(concurrency-mt-unsafe): read once
    return on;
  }
  // A fault the compiler found in itself: the typed report (marble::isCompilerFault), or a dev build's check that still
  // words its own (`internal error (error.internal)`, Normalize/DriverModes.cpp).
  static bool isFault(mlir::Diagnostic &d) {
    return isCompilerFault(d) || d.str().find("error.internal") != std::string::npos;
  }
  // Whether the recount compiled (none where the text does not parse), no fault reported in it.
  static std::optional<bool> expectCliffordsCounted(const std::string &text, Request request) {
    request.cost = "clifford+t@1e-10";
    mlir::MLIRContext context(registry(), mlir::MLIRContext::Threading::DISABLED);
    context.loadDialect<MarbleDialect, circuit::CircuitDialect>();
    std::string diagnostics;
    bool fault = false;
    const mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
      diagnostics += d.str() + "\n";
      fault = fault || isFault(d);
      return mlir::success();
    });
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    if (module) {
      const mlir::FailureOr<std::unique_ptr<Compiled>> counted =
          compileCircuits(*module->getOps<ProgramOp>().begin(), request);
      EXPECT_FALSE(fault) << "under clifford+t@1e-10: " << diagnostics;
      return mlir::succeeded(counted);
    }
    return std::nullopt;
  }

  // The headline's realization (Frontier.h's text) of the program compiled at `params`, lowering off.
  std::string headline(const std::string &text, const std::map<std::string, std::int64_t> &params) {
    Request request;
    request.lower = false;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : params) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(text, request);
    if (mlir::failed(compiled) || (*compiled)->report().frontier.empty()) {
      return "<" + diagnostics_ + ">";
    }
    return (*compiled)->report().frontier[0].realization;
  }

  // The headline's whole report of the program compiled at the one target (lowering off), its work in `work_`; none
  // where it does not compile.
  std::optional<compiler::ResultReport> report(const std::string &text,
                                               const std::map<std::string, std::string> &target) {
    Request request;
    request.lower = false;
    request.targets.push_back(target);
    mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(text, request);
    if (mlir::failed(compiled) || (*compiled)->report().frontier.empty()) {
      return std::nullopt;
    }
    work_ = (*compiled)->work();
    return (*compiled)->report().frontier.front();
  }
  Compiled::Work work_;
  // Exploration rules left out of every compilation of the test (Request::withoutRules), to inspect a
  // construction a cheaper alternative would displace at a small size.
  std::set<std::string> withoutRules_;
  // work_ is the work of a compilation at a size whose numbers are longer: the e-graph the same, the steps and
  // expressions within a factor of 4 of `small`'s (work, not time).
  // `stepsRatio`: the steps' factor, where the steps follow the bits of the sizes (the diagonalization's exact sums
  // over a register of 2L² bits) rather than the program.
  void expectWorkAsSmall(const Compiled::Work &small, std::uint64_t stepsRatio = 4) const {
    EXPECT_EQ(work_.classes, small.classes);
    EXPECT_EQ(work_.nodes, small.nodes);
    EXPECT_LE(work_.steps, stepsRatio * std::max<std::uint64_t>(small.steps, 1));
    EXPECT_LE(work_.expressions, 4 * std::max<std::uint64_t>(small.expressions, 1));
  }

  // The program compiled at one target, the parameters' values `params`, and its circuit checked against `matrix` on
  // `rows` × `cols` (the shapes' extents there).
  void expectEncodesAt(const std::string &text, const std::map<std::string, std::int64_t> &params,
                       const std::vector<std::int64_t> &rows, const std::vector<std::int64_t> &cols,
                       const Matrix &matrix, const std::vector<std::uint64_t> &columns = {}) {
    Request request;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : params) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(text, request);
    ASSERT_TRUE(mlir::succeeded(compiled)) << diagnostics_;
    const Compiled &c = **compiled;
    ASSERT_FALSE(c.failed()) << diagnostics_;
    expectCounted(c.report());
    expectBlock(c, 0, rows, cols, matrix, "the target", columns);
  }

  // The program compiled at N = each of `sizes`, and each circuit's α·B checked against `matrix` on `rows` × `cols`
  // (each a shape's sizes, "N" read as the target's N): every headline's circuit at every size, each with its own
  // result's α there (one circuit a size where one result holds both headlines, two where they differ).
  void expectEncodes(const std::string &text, const std::vector<std::int64_t> &sizes,
                     const std::vector<std::string> &rows, const std::vector<std::string> &cols, const Matrix &matrix) {
    mlir::FailureOr<std::unique_ptr<Compiled>> compiled = compile(text, at(sizes));
    ASSERT_TRUE(mlir::succeeded(compiled)) << diagnostics_;
    const Compiled &c = **compiled;
    ASSERT_FALSE(c.failed()) << diagnostics_;
    const std::vector<compiler::ResultReport> &frontier = c.report().frontier;
    ASSERT_FALSE(frontier.empty());
    ASSERT_EQ(c.circuits().size(), c.report().circuits.size());
    expectCounted(c.report());
    std::set<std::size_t> targets;
    for (std::size_t i = 0; i < c.circuits().size(); ++i) {
      const compiler::CircuitReport &written = c.report().circuits[i];
      const auto result = std::ranges::find(frontier, written.headline, &compiler::ResultReport::headline);
      ASSERT_NE(result, frontier.end()) << written.headline;
      ASSERT_LT(written.target, sizes.size());
      ASSERT_TRUE(c.circuits()[i]) << "N = " << sizes[written.target] << "'s size was refused";
      targets.insert(written.target);
      const std::int64_t n = sizes[written.target];
      expectCircuit(c.circuits()[i], reportDecimal(result->alpha.decimal[written.target]), result->realization,
                    extents(rows, n), extents(cols, n), matrix, "N = " + std::to_string(n) + ", " + written.headline);
    }
    EXPECT_EQ(targets.size(), sizes.size());
  }

  // Target k's circuit and the headline's α there, or why there are none: a size refused has a null circuit and α
  // "unknown", a target past the circuits none (read unchecked, they crashed the run under a fault).
  static ::testing::AssertionResult headlineAt(const Compiled &c, std::size_t k, circuit::CircuitOp &circuit,
                                               double &alpha) {
    const std::vector<compiler::ResultReport> &frontier = c.report().frontier;
    if (k >= c.circuits().size() || frontier.empty() || k >= frontier.front().alpha.decimal.size()) {
      return ::testing::AssertionFailure() << "no circuit at target " << k << ": " << c.circuits().size()
                                           << " circuits, " << frontier.size() << " results";
    }
    if (!c.circuits()[k]) {
      return ::testing::AssertionFailure() << "target " << k << "'s size was refused";
    }
    circuit = c.circuits()[k];
    alpha = reportDecimal(frontier.front().alpha.decimal[k]);
    return ::testing::AssertionSuccess();
  }

  // What a fixture's helper gives where the compilation gave no result, its failure recorded: one target's values,
  // each "unknown", which a test's reads then fail on (reportDecimal), where an empty report's were out of bounds.
  static compiler::ResultReport noResult() {
    const std::vector<std::string> unknown{"unknown"};
    compiler::ResultReport out{.realization = "<no result>"};
    for (compiler::CostReport *cost : {&out.alpha, &out.t, &out.r, &out.qubits, &out.gates, &out.alphaCost}) {
      cost->at = cost->decimal = unknown;
    }
    out.countsAre = unknown;         // no counts, so no claim on them
    out.certificates.emplace_back(); // one size, every bound and ratio "unknown"
    return out;
  }

  // Target k's circuit simulated: α·B against `matrix` on every stored entry of r × s, and 0 on padding; on the columns
  // `columns` only, where given (a circuit whose simulation is long).
  static void expectBlock(const Compiled &c, std::size_t k, const std::vector<std::int64_t> &r,
                          const std::vector<std::int64_t> &s, const Matrix &matrix, const std::string &where,
                          const std::vector<std::uint64_t> &columns = {}) {
    circuit::CircuitOp circuit;
    double alpha = 0;
    ASSERT_TRUE(headlineAt(c, k, circuit, alpha)) << where;
    expectCircuit(circuit, alpha, c.report().frontier.front().realization, r, s, matrix, where, columns);
  }

  // The circuit `circuit` of the result `realization` (α given) simulated: α·B against `matrix` as expectBlock says.
  static void expectCircuit(circuit::CircuitOp circuit, double alpha, const std::string &realization,
                            const std::vector<std::int64_t> &r, const std::vector<std::int64_t> &s,
                            const Matrix &matrix, const std::string &where,
                            const std::vector<std::uint64_t> &columns = {}) {
    std::expected<circuit::Block, std::string> block = circuit::simulate(circuit, columns);
    ASSERT_TRUE(block.has_value()) << block.error();
    std::vector<std::uint64_t> checked = columns;
    if (checked.empty()) { // every column, when none are given
      for (std::uint64_t j = 0; j < block->cols; ++j) {
        checked.push_back(j);
      }
    }
    for (std::uint64_t i = 0; i < block->rows; ++i) {
      for (const std::uint64_t j : checked) {
        const std::optional<Value> row = decode(i, r);
        const std::optional<Value> col = decode(j, s);
        const std::complex<double> want = row && col ? matrix(*row, *col) : 0.0;
        EXPECT_LT(std::abs(alpha * block->at(i, j) - want), kTolerance * std::max(1.0, alpha))
            << where << ", entry (" << i << ", " << j << "): " << alpha * block->at(i, j) << ", not " << want << "\n"
            << realization;
      }
    }
  }

  // Each headline's lemma against its circuits as counted: T, R, qubits and gates equal where the report says its
  // counts are exact at that size; otherwise T + R, qubits and gates at most the lemma's (a fallback's rotations
  // counted R each, and register moves bounded). T and R are not bounded one by one there: a rotation the lemma prices
  // R (its angle not known by form, a table state's, a loader's) is written at its value at the target, where it may be
  // a Clifford (nothing), a T gate (an angle of π/4: one T) or a rotation (one R), so only their sum is at most the
  // lemma's.
  static void expectCounted(const compiler::Report &report) {
    for (const compiler::CircuitReport &circuit : report.circuits) {
      if (circuit.refusal.has_value()) {
        continue; // no circuit at this size (a budget, a route that does not apply there): nothing to count
      }
      // a headline's circuit, or that of the frontier member "frontier N" (Request::frontier) at place N of the report
      const std::string member = "frontier ";
      const auto own = [&]() -> std::vector<compiler::ResultReport>::const_iterator {
        if (circuit.writtenInstead) { // the headline's own result refused: the next on its ladder's lemma
          return std::ranges::find_if(report.frontier, [&](const compiler::ResultReport &r) {
            return r.realization == circuit.writtenInstead->realization && circuit.target < r.alpha.decimal.size() &&
                   r.alpha.decimal[circuit.target] == circuit.writtenInstead->alpha;
          });
        }
        if (circuit.headline.starts_with(member)) {
          const std::size_t place = reportInteger<std::size_t>(circuit.headline.substr(member.size()));
          return place < report.frontier.size() ? report.frontier.begin() + static_cast<std::ptrdiff_t>(place)
                                                : report.frontier.end();
        }
        return std::ranges::find_if(report.frontier, [&](const compiler::ResultReport &r) {
          return r.headline == circuit.headline ||
                 (r.headline == compiler::kBothHeadlines && !circuit.headline.empty());
        });
      }();
      if (circuit.writtenInstead && own == report.frontier.end()) {
        continue; // the result written in its place is no member of this size's reported frontier: no lemma here
      }
      ASSERT_NE(own, report.frontier.end()) << "no headline " << circuit.headline;
      const compiler::ResultReport &head = *own;
      const std::size_t k = circuit.target;
      const auto lemma = [&](const compiler::CostReport &cost) { return reportInteger(cost.at[k]); };
      const std::string where = "target " + std::to_string(k) + ": " + head.realization;
      ASSERT_LT(k, head.countsAre.size()) << where;
      if (head.countsAre[k] == compiler::kCountsExact) {
        EXPECT_EQ(circuit.t, lemma(head.t)) << where;
        EXPECT_EQ(circuit.r, lemma(head.r)) << where;
        EXPECT_EQ(circuit.qubits, lemma(head.qubits)) << where;
        EXPECT_EQ(circuit.gates, lemma(head.gates)) << where;
      } else {
        EXPECT_EQ(head.countsAre[k], compiler::kCountsUpperBounds) << where;
        EXPECT_LE(circuit.t + circuit.r, lemma(head.t) + lemma(head.r)) << where;
        EXPECT_LE(circuit.qubits, lemma(head.qubits)) << where;
        EXPECT_LE(circuit.gates, lemma(head.gates)) << where;
      }
    }
  }

  static std::vector<std::int64_t> extents(const std::vector<std::string> &shape, std::int64_t n) {
    std::vector<std::int64_t> out;
    for (const std::string &size : shape) {
      out.push_back(size == "N" ? n : reportInteger<std::int64_t>(size));
    }
    return out;
  }
  // A register's basis state as the shape's value (the first component highest), or nullopt on padding.
  static std::optional<Value> decode(std::uint64_t code, const std::vector<std::int64_t> &extents) {
    Value out(extents.size());
    for (std::size_t k = extents.size(); k-- > 0;) {
      const std::uint64_t w = math::register_width(math::Integer(extents[k]));
      out[k] = static_cast<std::int64_t>(code & ((std::uint64_t{1} << w) - 1));
      code >>= w;
      if (out[k] >= extents[k]) {
        return std::nullopt;
      }
    }
    return code == 0 ? std::optional(out) : std::nullopt;
  }

  // A compilation's MLIR context, at the fixture's budget, its diagnostics the fixture's.
  struct Compilation {
    explicit Compilation(CompileFixture &fixture)
        : context(registry(), mlir::MLIRContext::Threading::DISABLED),
          handler(&context, [&fixture](mlir::Diagnostic &d) {
            fixture.diagnostics_ += d.str() + "\n";
            return mlir::success();
          }) {
      context.loadDialect<MarbleDialect, circuit::CircuitDialect>();
      if (mlir::failed(context.getOrLoadDialect<MarbleDialect>()->setBudget(fixture.budget_))) {
        ADD_FAILURE() << "a fresh dialect holds no Context, so it takes a budget";
      }
    }
    mlir::MLIRContext context;
    mlir::ScopedDiagnosticHandler handler;
  };

  // A failed test prints what was reported since its last compilation began, which a check of the result alone does
  // not show.
  void TearDown() override {
    if (HasFailure() && !diagnostics_.empty()) {
      llvm::errs() << "Reported since the test's last compilation began:\n" << diagnostics_;
    }
  }

  mlir::MLIRContext context_;                 // the test's own: circuits and exact values built by hand
  math::Budget budget_;                       // every compilation's
  std::map<std::string, std::string> consts_; // given to every compilation
  bool exploratory_ = false;                  // every compilation exploratory (programs that reach a convention)
  std::string diagnostics_;
  mlir::ScopedDiagnosticHandler handler_{&context_, [this](mlir::Diagnostic &d) {
                                           diagnostics_ += d.str() + "\n";
                                           return mlir::success();
                                         }};
  std::deque<std::unique_ptr<Compilation>> compilations_;
  mlir::OwningOpRef<mlir::ModuleOp> module_; // the last compilation's program, in the last of compilations_
};

inline double eq(bool b) { return b ? 1.0 : 0.0; }

// The bit operations on non-negative values, through unsigned ones.
inline std::int64_t shr(std::int64_t x, unsigned k) {
  return static_cast<std::int64_t>(static_cast<std::uint64_t>(x) >> k);
}
inline std::int64_t bitxor(std::int64_t x, std::int64_t y) {
  return static_cast<std::int64_t>(static_cast<std::uint64_t>(x) ^ static_cast<std::uint64_t>(y));
}
inline std::int64_t pow2(std::int64_t n) {
  return static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(n));
}

// ⟦a⟧ + ⟦b⟧, two comprehensions on `rows` ← `cols` (each a quoted size list, `"N"`), on the domain.
inline std::string sumOf(const std::string &a, const std::string &b, const std::string &rows, const std::string &cols,
                         const std::string &domain = "N >= 1") {
  const std::string type = "!marble.matrix<[" + rows + "], [" + cols + "]>";
  return "marble.program \"" + domain + "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + a +
         "\">) : " + type + "\n  %1 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + b + "\">) : " + type +
         "\n  %2 = marble.add %0, %1 : (" + type + ", " + type + ") -> " + type + "\n  marble.return %2 : " + type +
         "\n}";
}

} // namespace marble::compile::testing
