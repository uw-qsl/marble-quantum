#pragma once

// The compiler's pipeline from a verified program to circuits: the obligations under compile's policy,
// --marble-unfold, the cut domain, exploration's seeds, selection, and lowering at each target size to a circuit
// emitted as OpenQASM 3, together with the report. The entry points (Entry.h: text in, text out) and marblec wrap it.

#include "marble/compiler/ExactSelectionMode.h"

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/compiler/Report.h"
#include "marble/math/ExactExpr.h"

namespace marble::circuit {
class PreparedAngles;
}

namespace marble::compile {

struct Request {
  // The target sizes: one map from every parameter to its value, in decimal, for each circuit to write.
  std::vector<std::map<std::string, std::string>> targets;
  // The consts' values, by name: exact numbers as a program writes them ("1/2", "0.3", "sqrt(2) / 3"; parseConst).
  std::map<std::string, std::string> consts;
  bool strict = false;      // every warning an error
  bool exploratory = false; // every error of the obligations a warning
  bool lower = true;        // off: the realization, its costs and its verdicts only, no circuit written
  // a test oracle: every other result of the frontier whose description has this text is lowered too, after the
  // headlines (empty: none)
  std::string frontier;
  // a test's: each insertion into a frontier is also decided by the all-pairs filter, a difference an internal error
  bool auditFrontier = false;
  // a test's: off, no partial sum is bounded by its class's complete candidates and every LCU of two priced parts is
  // priced (Selector::dominatedByBounds), so that a test can show the bounds lose nothing the frontier keeps
  bool boundSums = true;
  // The cost model (Select/CostModel.h): what the second headline ranks, dominance reads and
  // the report shows: "t+r" (the default), "t@ε" or "clifford+t@ε", ε an exact decimal (1e-10) or a fraction n/d in
  // (0, 1); another text is a malformed request.
  std::string cost = "t+r";
  // Exploration rules left out, by name (explorationRuleNames()), to measure what each adds.
  // A rule left out adds no node. An unknown name is an error.
  std::set<std::string> withoutRules;
  compiler::ExactSelection exactSelection = compiler::ExactSelection::off;
};

// Names of the exploration rules, in the order they run.
std::vector<std::string> explorationRuleNames();

// What the frontier filter did (Select/Skyline.h): insertions, the members and subtrees looked at, and the members the
// all-pairs filter would have looked at. Work, not time.
struct FilterWork {
  std::uint64_t insertions = 0;
  std::uint64_t looked = 0;
  std::uint64_t allPairs = 0;
  std::uint64_t ties = 0;    // members added with the lower end of one already in the set: the creation number decided
  std::uint64_t adopted = 0; // members indexed by adopting a set made outside the filter (a scan each)
};

// A compilation's result and the state it reads: the report, and the headline's circuit at each target size (null
// where the lowering budget stopped it, or with `lower` off), whose angles are exact expressions of the compilation's
// own arena, so they are read (simulated, emitted) while it lives. It is the marble dialect's exact arena meanwhile
// (MarbleDialect::setExact), and restores the earlier one when it goes. One compilation an MLIR context: a second is
// refused (MarbleDialect::claimCompilation), so that what one selects never depends on what compiled before it.
class Compiled {
public:
  Compiled(const Compiled &) = delete;
  Compiled &operator=(const Compiled &) = delete;
  Compiled(Compiled &&) = delete;
  Compiled &operator=(Compiled &&) = delete;
  ~Compiled();

  [[nodiscard]] const compiler::Report &report() const { return report_; }
  compiler::Report &report() { return report_; }
  // Each circuit, beside report().circuits' entry for it (a target size and a headline; null where none is written).
  [[nodiscard]] const std::vector<circuit::CircuitOp> &circuits() const { return circuits_; }
  // Each circuit's α, exact (for δ, the file's bound: Emit.cpp), beside it.
  [[nodiscard]] const std::vector<math::XId> &alphas() const { return alphas_; }
  [[nodiscard]] math::WorkSite circuitSite(std::size_t index) const { return circuitSites_[index]; }
  [[nodiscard]] circuit::PreparedAngles &angles(std::size_t index);
  [[nodiscard]] bool failed() const { return failed_; }
  [[nodiscard]] const FilterWork &filter() const { return filter_; }

  // What the compilation did so far (Report.h's Work: the report holds it at the end).
  using Work = compiler::Work;
  [[nodiscard]] Work work() const;

  struct State; // Pipeline.cpp: the seeds, the queries, the exact arena

private:
  friend mlir::FailureOr<std::unique_ptr<Compiled>>
  compileCircuits(ProgramOp program, const Request &request, llvm::function_ref<mlir::LogicalResult(Compiled &)> finish,
                  llvm::function_ref<mlir::LogicalResult(Compiled &)> finishReport);
  Compiled() = default;

  compiler::Report report_;
  mlir::OwningOpRef<mlir::ModuleOp> module_; // the circuits
  std::vector<circuit::CircuitOp> circuits_;
  std::vector<math::XId> alphas_;
  std::vector<math::WorkSite> circuitSites_;
  std::vector<circuit::PreparedAngles> angles_;
  FilterWork filter_;
  bool failed_ = false; // an error was reported (an obligation's, under the policy, or a refusal)
  std::unique_ptr<State> state_;
};

// The program compiled to its circuits and its report; failure() after a diagnostic that stops everything (a
// malformed request, a refusal before any result). An emitter can finish the circuits before optional certification.
mlir::FailureOr<std::unique_ptr<Compiled>>
compileCircuits(ProgramOp program, const Request &request,
                llvm::function_ref<mlir::LogicalResult(Compiled &)> finish = {},
                llvm::function_ref<mlir::LogicalResult(Compiled &)> finishReport = {});

struct Output {
  compiler::Report report;
  std::vector<std::string> qasm;    // each circuit of report.circuits, in its order ("" where none is written)
  std::vector<std::string> unitary; // beside each, its unitary file
  bool failed = false;
};

// compileCircuits, and each circuit emitted as OpenQASM 3 (Circuit/Qasm.h).
mlir::FailureOr<Output> compile(ProgramOp program, const Request &request);

} // namespace marble::compile
