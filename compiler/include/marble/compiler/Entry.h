#pragma once

// The entry points that the Python bindings call. Standard types only: the bindings are built with exceptions and
// RTTI and include no LLVM or MLIR header. Each takes a module of the marble dialect's
// text holding exactly one marble.program and gives the text it prints, or the diagnostics,
// under the compilation's budget (Budget.h): a formula whose text is past budget.text_size is refused at its operation.

#include "marble/compiler/ExactSelectionMode.h"

#include <complex>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Integer.h"

namespace marble::compiler {

// The compiler's version and the MLIR release it was built with, e.g. "0.1.0 (MLIR 23.1.2)".
std::string version();

// The program parsed and verified, printed back (MLIR's custom form); else its diagnostics, as MLIR renders them.
std::expected<std::string, std::string> verify(std::string_view text, const math::Budget &budget = {});

// The program after --marble-unfold.
std::expected<std::string, std::string> unfold(std::string_view text, const math::Budget &budget = {});

// The program normalized under its domain cut to `minima`, each parameter's least target size in decimal: its
// domain's minima raised to them; a parameter the domain does not name, or a size that is not a natural number, is an
// error. --marble-unfold, then --marble-normalize (the inner-sum product on, its default).
std::expected<std::string, std::string>
normalize(std::string_view text, const std::map<std::string, std::string> &minima, const math::Budget &budget = {});

// A normal form's checks: --marble-verify-normal, then --marble-pieces; the program printed back, or
// the diagnostics of a rule that still applies or of a comprehension that is not a piece.
std::expected<std::string, std::string> check_normal(std::string_view text, const math::Budget &budget = {});

// The obligations of the program as written (Transforms/Obligations.h): the JSON report of every
// site, the diagnostics under the policy as MLIR renders them (errors and warnings), and whether one is an error.
// `consts` gives the consts' values (eval and compile: "1/2"), `data` reads the scalar tables' entries.
struct ObligationsRequest {
  std::string consts; // "c=1/2, d=3", as the pass's option reads them
  bool data = false;
  bool strict = false;
  bool exploratory = false;
  bool compile = false; // compile's policy: a site only the given values witness is a warning (as compile decides)
};
struct ObligationsResult {
  std::string report;
  std::string diagnostics;
  bool failed = false;
};
std::expected<ObligationsResult, std::string> obligations(std::string_view text, const ObligationsRequest &request,
                                                          const math::Budget &budget = {});

// The normalization rules' names, in the table's order.
std::vector<std::string> rules();

// The names of the exploration rules, in scheduling priority order (CompileRequest::withoutRules).
std::vector<std::string> explorationRuleNames();

// The names of the circuit constructions, in alphabetical order.
std::vector<std::string> construction_names();

// The program after --marble-unfold and --marble-apply-rule: `rule` once wherever it matches, and how many terms
// it rewrote. `occurrence` is the zero-based index of the match at each term.
struct Applied {
  std::string text;
  std::uint64_t applied = 0;
};
std::expected<Applied, std::string> apply_rule(std::string_view text, std::string_view rule,
                                               const math::Budget &budget = {}, std::size_t occurrence = 0);

// The compilation (Compile.h): the program through the obligations with compile's policy,
// exploration, selection and lowering, to a report and OpenQASM 3 text at each target size.
struct CompileRequest {
  // Each parameter's target sizes, decimal naturals; the target sizes are the Cartesian product, one circuit each, in
  // the order of the parameters' names, the last varying fastest. A program with no parameter has the one empty target.
  std::map<std::string, std::vector<std::string>> targets;
  std::map<std::string, std::string> consts; // the consts' values, exact numbers ("0.3", "1/2", "sqrt(2) / 3")
  bool strict = false;                       // every warning an error
  bool exploratory = false;                  // every error of the obligations a warning
  bool lower = true;                         // off: the realization, its costs and its verdicts only, no circuit
  std::string frontier; // a test oracle: every other result of the frontier whose description has this text lowered too
  std::string cost = "t+r"; // the cost model (compile::Request::cost): "t+r", "t@ε" or "clifford+t@ε"
  // Exploration rules left out by name ("windows", "side cut", etc.) to measure what each adds. An
  // unknown name is an error.
  std::vector<std::string> withoutRules;
  // off: no sum candidate is left unpriced by its lower bounds (compile::Request::boundSums), a test's: the frontier is
  // the same, at more work
  bool boundSums = true;
  ExactSelection exactSelection = ExactSelection::off;
};
// The domain and the option to compile a size alone, for the command line and trace. Empty for a single target.
std::string familySizeNote(std::size_t targetCount, const std::map<std::string, std::string> &leastRequestedSizes);

struct CompileResult {
  std::string familySizeNote;
  std::string report; // the JSON report (Report.h, toJson)
  // Every file to write, by name: each circuit's, `m=2,n=5.qasm` (the parameters in name order; the second headline's
  // `m=2,n=5.cost.qasm`, a frontier result's `m=2,n=5.frontier-3.qasm`), and its unitary file beside it,
  // `m=2,n=5.unitary.qasm`; each circuit's names its own, none for a size with no circuit.
  std::vector<std::pair<std::string, std::string>> files;
  std::string diagnostics; // errors and warnings, as MLIR renders them
  bool failed = false;     // an error was reported; the report and the circuits that exist are still given
};
// A cost model as the compilation reads it (Select/CostModel.h): its name, ε exactly (none for t+r), its cost, the
// second headline's name, m (a rotation's T after its synthesis at ε, none for t+r) and m + 1 where it counts
// Cliffords; or why the name is no model's. What a front end checks a flag with before it compiles.
struct CostModelInfo {
  std::string name;
  std::optional<std::string> epsilon;
  std::string measure;
  std::string headline;
  std::optional<std::string> rotationT;
  std::optional<std::string> rotationCliffords;
};
std::expected<CostModelInfo, std::string> costModel(std::string_view name, const math::Budget &budget = {});

// The compilation, or the diagnostics of a program that does not parse or verify, or of a request that is malformed (a
// target that is not a natural number in decimal digits, a parameter with no target, a cost model no model's) or that
// stops everything.
std::expected<CompileResult, std::string> compile(std::string_view text, const CompileRequest &request,
                                                  const math::Budget &budget = {});

// The compilation, and each circuit simulated (Circuit/Simulate.h; test-only in spirit, the corpus test's oracle): the
// block B[r][c] = <r on the output, 0 elsewhere| U |c on the input, 0 elsewhere> of the headline's circuit at each
// target size, in the targets' order; the encoded matrix is alpha * B, alpha the report's headline. The circuits'
// angles live in the compilation, so the simulation is done inside this call. The report is the pipeline's, before
// emission (compile's adds each circuit's postselection count to it).
struct SimulatedBlock {
  std::uint64_t rows = 0;                    // 2^(the output's width); 0 if `error`
  std::uint64_t cols = 0;                    // 2^(the input's width)
  std::vector<std::complex<double>> entries; // row-major
  std::string error;                         // else: no circuit was written, or what the simulator refused or found
  std::uint64_t writes = 0;                  // the simulation's work: the amplitudes its gates wrote
};
struct Simulated {
  std::string report;
  std::vector<SimulatedBlock> blocks;
  std::string diagnostics;
  bool failed = false;
};
std::expected<Simulated, std::string> simulate(std::string_view text, const CompileRequest &request,
                                               const math::Budget &budget = {});
// The same, each circuit simulated at `columns` only (circuit::simulateColumns), for blocks too large to hold:
// `nonzeros` one list a column; a `support` other than 0 bounds the basis states a state holds.
struct SimulatedColumns {
  unsigned rowWidth = 0; // the output's qubits
  unsigned colWidth = 0;
  std::vector<std::vector<std::pair<math::Integer, std::complex<double>>>> nonzeros; // basis states of any width
  std::string error;
  std::uint64_t writes = 0;
};
std::expected<std::pair<Simulated, std::vector<SimulatedColumns>>, std::string>
simulateColumns(std::string_view text, const CompileRequest &request, const std::vector<math::Integer> &columns,
                const math::Budget &budget = {}, std::uint64_t support = 0);

} // namespace marble::compiler
