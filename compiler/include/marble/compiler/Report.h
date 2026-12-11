#pragma once

// The compilation's report: what the JSON report holds, per target size and as
// expressions in the parameters. Standard types only, so the bindings and marblec can hold one. The same program and
// targets give the same report, byte for byte (toJson writes every field in a fixed order, maps in key order).

#include "marble/compiler/ExactSelectionMode.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace marble::compiler {

// A cost: its expression in the parameters (exact text), and its value at each target size, in the targets' order
// (exact text; a decimal beside it for α).
struct CostReport {
  std::string expression;
  std::vector<std::string> at;
  std::vector<std::string> decimal; // each value to 10 significant digits, certified by math, or "unknown"
};

// A piece that blocks the verdict efficient: a fallback's use, an upper bound on its T + R as an expression (a
// fallback counts each rotation an R), and the route to an efficient construction where one is known.
struct Blocker {
  std::string piece;            // the comprehension, as `marble` text writes it
  std::string fallback;         // "per-value loader", "entry loader"
  std::string tPlusRUpperBound; // at least its T + R, as an expression in the parameters
  std::string route;            // "" when none is known
};

// A value the report has none of at a target: past a budget there, or no bound.
inline constexpr std::string_view kUnknown = "unknown";

// What a result's counts at a size are of its circuit as built (ResultReport::countsAre): each equal to the
// circuit's, or upper bounds on it (the cost model's measure, T + R by default, the qubits and the gates at least the
// circuit's; T or R alone may be below it). kUnknown where it has no counts at the size.
inline constexpr std::string_view kCountsWritten = "written";
inline constexpr std::string_view kCountsExact = "exact";
inline constexpr std::string_view kCountsUpperBounds = "upper bounds";

// A headline's name in the report: the second the default cost model's (t+r); another
// model names it by its cost (CostModelReport::headline).
inline constexpr std::string_view kLeastAlpha = "least α";
inline constexpr std::string_view kLeastCost = "least α·(T + R)";
inline constexpr std::string_view kBothHeadlines = "both";
// A frontier result lowered beside the headlines (a test oracle: CompileRequest::frontier): the mark, then its place in
// the report's frontier.
inline constexpr std::string_view kFrontierMark = "frontier ";

// Another bound the certificate holds at a size, weaker there than the reported one: its rule and its decimal.
struct AlsoReport {
  std::string rule;
  std::string decimal;
};
// A bound on σ₁ at one size: its expression in the parameters, the rule and the witness that gave it, the least value
// of each parameter it holds from (none: the whole domain), and its value at the size ("unknown" where it has none
// there), exactly, as a decimal, and as a certified enclosure "[lo, hi]": two doubles that hold it, each rounded
// outward to a decimal of 17 significant digits, so that the decimals hold it too (certify::enclosureText).
struct BoundReport {
  std::string expression = "unknown";
  std::string rule;
  std::vector<std::pair<std::string, std::string>> validFrom;
  std::string at = "unknown";
  std::string decimal = "unknown";
  std::string ball = "unknown";
  std::vector<AlsoReport> also; // the other undominated bounds there, the strongest first (a lower bound's)
};
struct TightClaimReport {
  std::string constant;
  std::vector<std::pair<std::string, std::string>> from;
};

// At one size: tight: "yes" (r ≤ `constant` at every size with each parameter at least `tightFrom`'s, the certificate's
// N₀), "no" (an upper bound below α, `tightWitness`, by more than any constant), or "unknown"; bounded (σ₁ polylog):
// "yes" (hi polylog), "no" (lo not polylog: the warning "norm grows", `witness` the rule that gave it), or "unknown".
// `tried`: the rules the certificate has, where lo is unknown.
struct VerdictReport {
  std::string tight = "unknown";
  std::string constant;
  std::vector<std::pair<std::string, std::string>> tightFrom;
  std::vector<TightClaimReport> earlierTightClaims; // proofs earned before a cut witness search completed on retry
  std::string tightWitness;                         // where tight is "no": the upper bound below α that decides it
  std::string bounded = "unknown";
  std::string witness;
  std::vector<std::string> tried;
};
// The σ₁ certificate of a result at one requested size on the family's domain (Certify/Verdicts.h). The size has its
// own work guard and reads shared symbolic answers. Each tight constant applies from its paired thresholds.
// lo ≤ σ₁ ≤ hi and r = α/σ₁ lies in [α/hi, α/lo] (decimals, "unknown" where a bound is).
struct CertificateReport {
  BoundReport lo;
  BoundReport hi;
  std::string ratioLow = "unknown";
  std::string ratioHigh = "unknown";
  VerdictReport verdicts;
  std::vector<std::string> stoppedBy; // Budget fields that stopped a decision in this size's certificate
};

// The cost model a compilation ranks by (Select/CostModel.h), in the report only where it is not the default t+r, so a
// t+r report carries no cost-model fields.
struct CostModelReport {
  std::string name;     // as the request gives it: "t@1e-10"
  std::string epsilon;  // the synthesis accuracy ε, exactly: "1/10000000000"
  std::string measure;  // the cost: "T + 100·R", "T + C + 201·R"
  std::string headline; // the second headline's name: "least α·(T + 100·R)"
  // m = ⌈3·log₂(1/ε)⌉, a rotation's T after its synthesis at ε; m + 1, its Cliffords, where the model counts them
  std::string rotationT;
  std::optional<std::string> rotationCliffords;
};

// A result's costs under a cost model other than t+r: its cost, and what a synthesis of its R rotations at ε would add,
// the model's (the circuit keeps its rotations), apart from what its circuit determines (T, R, and C where counted).
struct ModelCostReport {
  CostReport cost;                              // the model's cost: T + m·R, or T + C + (2m + 1)·R
  CostReport synthesisT;                        // m·R
  std::optional<CostReport> cliffords;          // C, the Clifford+T expansion's (Count.h), where the model counts it
  std::optional<CostReport> synthesisCliffords; // (m + 1)·R, likewise
};

// One result of the frontier.
struct ResultReport {
  std::string realization; // the tree: construction names, their forms, and the combinators
  // The constructions and combinators the tree uses, each once, in order of first use: a construction's name, or a
  // combinator's symbol as the text writes it (+ ⊗ @ · Σ ⊕ blocks); the compile trace's glossary names each
  std::vector<std::string> parts;
  std::string headline; // kLeastAlpha, kLeastCost, kBothHeadlines, or "" for another result
  CostReport alpha;
  // α found by lowering (a fallback with no bound by its form): "unknown" at a size until its
  // circuit is written there, then the largest modulus of the values written, exactly
  bool alphaFound = false;
  CostReport t;
  CostReport r;
  CostReport qubits;
  CostReport
      gates; // every gate its circuit writes, Cliffords too (Budget::circuit_gates): what simulation time follows
  CostReport alphaCost;                 // the priced α·cost used to choose the second headline (α·(T + R) by default)
  std::optional<ModelCostReport> model; // a cost model other than t+r: its costs
  bool efficient = false;               // certified
  // At each size, T, R, qubits and gates are the written counts where they differ from the price (kCountsWritten).
  // Otherwise the price's claim describes its circuit as built: kCountsExact,
  // kCountsUpperBounds (a rotation not classified counted R, a fallback's safe branch, so T alone may be below the
  // circuit's; a moved register's swaps counted one a qubit; a polynomial's terms each counted R past its walk), or
  // kUnknown where it has no counts there. Its lemma earns it; nothing is exact by default.
  std::vector<std::string> countsAre;
  std::vector<Blocker> blockers;
  // α polylog: "yes", "no" or "undecided", read off α's growth class;
  // a no's cause, "not bounded" (σ₁ grows: no encoding of the problem is polylog) or "the realization"
  std::string alphaPolylog = "undecided";
  std::string alphaPolylogCause;
  // In target order, populated only when a premise is proved false at some size.
  std::vector<std::optional<std::string>> excludedAtSize;
  // The σ₁ certificate at each size, in the targets' order (the JSON writes each of its fields as an array of them).
  std::vector<CertificateReport> certificates;
};

// A written angle: the gate's line in the counted file, the gate, its exact form and the literal written.
struct AngleReport {
  std::size_t line = 0;
  std::string gate;
  std::string exact;
  std::string written;
};

// A circuit's counts (Count.h).
struct CircuitCounts {
  std::uint64_t t = 0;
  std::uint64_t r = 0;
  std::uint64_t qubits = 0;
  std::uint64_t gates = 0;
  std::uint64_t depth = 0; // the layers (Count.h)
};

// A circuit's counts under a cost model other than t+r (Count.h): its Cliffords where the model counts them, and the
// model's cost of its counts (a decimal integer, a string in the JSON: past 2^53 at a small ε), as built and after the
// passes.
struct CircuitModelCounts {
  std::optional<std::uint64_t> cliffords;
  std::string cost;
};
struct CircuitModelReport {
  CircuitModelCounts built;
  CircuitModelCounts afterPasses;
};

// Upper bounds on the distance from the ideal circuit block (M/α when α > 0), e.g. one phase's |θ − θ̂|.
struct NormalizedError {
  std::string printed;
  std::string doubles;
};

// Upper bounds on ‖α·block − M‖ in the matrix's units, e.g. α times that phase error.
struct ScaledError {
  std::string printed;
  std::string doubles;
};

// Both units of the error from writing the angles. Each has a bound for the literal expressions as printed
// and one for a reader evaluating the expressions in binary64, including π and arithmetic.
struct CircuitErrorBounds {
  NormalizedError normalized;
  ScaledError scaled;
};

// A result whose circuit lowering refused at a size, and why: the refusal names the setting that would let it be
// written, or says that the limit is fixed.
struct NotWritten {
  std::string realization;
  std::string reason;
};

// The result written for a headline at a size where lowering refused the headline's own result: the next on the
// headline's ladder that can be written, its realization and its α there, as a decimal and exactly (the α its file is
// written for: α times the file's block is the matrix).
struct WrittenInstead {
  std::string realization;
  std::string alpha;
  std::string alphaExact;
};

// A headline's circuit at one target size: where it was written, what it postselects, and its counts as built
// (Count.h, its lemma's) and as written, after the passes (Passes.h), or the refusal that stopped it (the lowering
// budget, a file that cannot be written).
struct CircuitReport {
  std::size_t target = 0;          // an index into Report::targets
  std::string headline;            // the headline it is the circuit of (kLeastAlpha, kLeastCost or kBothHeadlines)
  std::optional<std::string> file; // the QASM file's name; none where no file is written (a refusal)
  std::optional<std::string> unitaryFile; // beside it, the unitary file
  std::uint64_t t = 0;
  std::uint64_t r = 0;
  std::uint64_t qubits = 0;
  std::uint64_t gates = 0;
  std::uint64_t depth = 0;                 // the layers (Count.h)
  CircuitCounts afterPasses;               // the files' circuit
  std::optional<CircuitModelReport> model; // under a cost model other than t+r
  std::uint64_t unitaryT = 0;              // the unitary file's T: each measured uncompute an AND's inverse
  std::optional<std::string> refusal;
  // Where lowering refused the headline's own result at this size: the results refused, the headline's first, in the
  // order of its ladder, and the next one that could be written (none where every result is refused, `refusal` then
  // the headline's own). Empty where the headline's own result is written.
  std::vector<NotWritten> notWritten;
  std::optional<WrittenInstead> writtenInstead;
  // The layout: the qubits of the column index (the data input) and of the row index (the output), lowest
  // bit first by their QASM names, and each index's shape (its components' extents at the target, the first highest:
  // a code past an extent is padding, on which the block is 0); every other qubit held at the end, by its QASM name,
  // starts in |0⟩ and is postselected on 0 (the report's `ancillas`).
  std::vector<std::string> columns;
  std::vector<std::string> rows;
  std::vector<std::string> columnShape;
  std::vector<std::string> rowShape;
  std::vector<std::string> postselected;
  std::vector<AngleReport> angles;
  // the angles' exact forms' shared subexpressions, `#k` and its text, each before its first use: an angle's `exact`
  // reads them, so that every form is printed and the whole grows like the graph
  std::vector<std::pair<std::string, std::string>> expressions;
  std::optional<CircuitErrorBounds> errorBounds; // present when the circuit's angles have been written
};

struct Warning {
  std::string code; // "fallback", "family-sum", "found", "lowering", "norm-grows", "order", "selection",
                    // "zero-matrix", or an obligation's
  std::string message;
};

// What a compilation did, in nodes and steps, not seconds (compile time does not depend on N):
// the e-graph's classes and nodes, marble_math's steps (this compilation's own) and the nodes it holds (a count, which
// limits nothing), the exact expressions made, the most entries of one class matrix selection made, and the bits of
// the largest exact number among those expressions (a numerator or a denominator). Zeros before the seeds.
struct Work {
  std::uint64_t classes = 0;
  std::uint64_t nodes = 0;
  std::uint64_t steps = 0;
  std::uint64_t held = 0;
  std::uint64_t expressions = 0;
  std::uint64_t matrixEntries = 0;
  std::uint64_t bits = 0;
  std::uint64_t passes = 0; // selection's passes over cyclic components past each one's first, until none gains
  // The sizes that bound selection's work: the candidates the classes' frontiers keep (labels), and for
  // each node of two or more parts, the product of its parts' frontier sizes (joinPairs); and the e-graph's formulas'
  // size, each formula node once with its operands (formulaSize). Counts, never time.
  std::uint64_t labels = 0;
  std::uint64_t joinPairs = 0;
  std::uint64_t formulaSize = 0;
  // The questions about a formula under its scope that normalization's queries put to marble_math, and those they
  // answered from their memory instead, each pure question being asked once per scope, formula and arguments
  // (Normalize/Queries.h). Counts, never time.
  std::uint64_t questionsAskedOfMath = 0;
  std::uint64_t questionsAnsweredFromMemory = 0;

  // Each count with its name in the report's `work`, in the report's order: the one list the report writes from
  // (Report.cpp), beside the declarations, so a new count is declared and named here and filled where it is counted.
  template <class Visit> void forEachCount(Visit &&visit) const {
    visit("classes", classes);
    visit("nodes", nodes);
    visit("steps", steps);
    visit("held", held);
    visit("expressions", expressions);
    visit("matrixEntries", matrixEntries);
    visit("passes", passes);
    visit("bits", bits);
    visit("labels", labels);
    visit("joinPairs", joinPairs);
    visit("formulaSize", formulaSize);
    visit("questionsAskedOfMath", questionsAskedOfMath);
    visit("questionsAnsweredFromMemory", questionsAnsweredFromMemory);
  }
};

// One stage of a compilation in the measure build (marble/math/Measure.h): the compiler's count of the code the stage
// ran and the steps it charged, which a census of the stages compares (tools/measure_census.py). A stage is a
// part of the pipeline, named as the meter names its work ("normalization", "selection", ...).
struct MeasuredStage {
  std::string stage;
  std::uint64_t count = 0;
  std::uint64_t steps = 0;
};

// What the compilation rewrote, for the compile trace (frontend/marble_quantum/trace.py): each
// normalization rule's applications by name, including the reduction of alternatives, and the e-graph nodes
// each exploration rule added, in the order the rules ran.
struct Trace {
  std::map<std::string, std::uint64_t, std::less<>> rules;
  std::vector<std::pair<std::string, std::uint64_t>> explorationRules;
};

struct UnfinishedAttempt {
  std::string attempt;
  std::string reason;
  std::string advice;
  auto operator<=>(const UnfinishedAttempt &) const = default;
};

struct ExplorationStop {
  std::string limit;
};

struct ExactSelectionPoint {
  std::string realization;
  std::string alpha;
  std::string alphaCost;
  std::string t;
  std::string r;
  std::string qubits;
  std::string gates;
  std::string cliffords;
  bool efficient = false;
  bool countsAreExact = false;
};

struct ExactSelectionWork {
  // Counted work used by the selector's growth tests.
  std::uint64_t wayLookups = 0;
  std::uint64_t useSources = 0;
  std::uint64_t useCompletions = 0;
  std::uint64_t resolvedTallies = 0;
  // Exact α comparisons a cycle report makes against the frontier it publishes.
  std::uint64_t cycleComparisons = 0;
  std::uint64_t states = 0;
  std::uint64_t prices = 0;
  std::uint64_t pairCapacity = 0;
  std::uint64_t pairOffers = 0;
  std::uint64_t bounds = 0;
  std::uint64_t indexVisits = 0;
  std::uint64_t labels = 0;
  std::uint64_t checked = 0;
  std::uint64_t steps = 0;
};

struct ExactSelectionAlphaInterval {
  std::string lower;
  std::string upper;
  std::string message;
};

struct ExactSelectionTarget {
  std::vector<ExactSelectionPoint> frontier;
  std::vector<ExactSelectionPoint> headlines; // least α, least α·cost, fewest gates
  ExactSelectionWork work;
  std::optional<ExactSelectionAlphaInterval> alphaInterval;
  std::optional<std::string> stopped;
};

struct Report {
  std::vector<std::map<std::string, std::string>> targets; // each target size: every parameter's value, in decimal
  std::map<std::string, std::string> leastRequestedSizes;  // the domain cut used to prepare this family
  std::optional<CostModelReport> costModel;                // a cost model other than t+r
  std::vector<ResultReport> frontier;                      // the headline first
  std::vector<CircuitReport> circuits;                     // the headline's, one per target size
  std::vector<Warning> warnings;
  std::vector<std::string> refusals; // in a refusal's shape, `[out of a resource: …]`
  std::string obligations;           // the obligations pass's own JSON report of every site, embedded as is
  std::optional<ExplorationStop> explorationStopped;
  std::vector<UnfinishedAttempt> explorationNotFinished;
  std::vector<UnfinishedAttempt> selectionNotFinished;
  std::vector<std::string> sizeHints;
  std::vector<ExactSelectionTarget> exactSelection;
  Work work; // at the end of the compilation, the lowering included
  Trace trace;
  // The measure build's stages, in the order they ran: their steps after the obligations' check add up to work.steps.
  // Empty in every other build, whose report has no `measure`.
  std::vector<MeasuredStage> measured;
};

// The report as JSON, deterministic.
std::string toJson(const Report &report);

// The second headline's name: the cost model's, kLeastCost under t+r.
inline std::string_view costHeadline(const Report &report) {
  return report.costModel ? std::string_view(report.costModel->headline) : kLeastCost;
}

} // namespace marble::compiler
