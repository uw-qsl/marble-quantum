// Lowering the headlines at every target size (LowerAll.h).

#include "Compile/LowerAll.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/Transforms/Faults.h"

#include <algorithm>
#include <cassert>
#include <format>
#include <tuple>
#include <variant>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

#include "Circuit/QasmAngle.h"
#include "Compile/Frontier.h"
#include "Lower/Lower.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Passes.h"
#include "marble/Dialect/Circuit/CircuitAttrs.h"
#include "marble/Dialect/Circuit/CircuitOps.h"
#include "marble/math/Sorting.h"

namespace marble::compile {
namespace {

using Job = std::pair<std::size_t, std::size_t>; // a headline and a target

// Checks the circuit at target k against its lemma under the cost model: the report's counts and the gates budget are
// sound only if the lemma bounds the circuit. Where the realization's counts are exact at k (its claim there, read with
// its prices: Values::countsAreExact, the claim the report states), T, R,
// qubits, gates (and Cliffords where the model counts them) must be equal; otherwise the model's cost (T + R by
// default), the qubits and the gates must be at most the lemma's. T, R or Cliffords alone are no bound: a rotation
// whose class is undecided at the target is counted as an R but may be written as an R, a T or a Clifford, each
// costing at most an R under every model (an R weighs 2m + 1 under clifford+t; a fallback's angle-less rotations are
// counted at the most a rotation takes, Count.h; register moves are bounded).
// A circuit with gates its lemma does not count (such as uncounted swaps) is a compiler bug.
std::expected<void, math::Error> checkCounted(const select::Values &values, std::size_t k,
                                              const circuit::Counts &counts, const select::CostModel &model) {
  const auto as = [](std::uint64_t v) { return math::Integer(static_cast<std::int64_t>(v)); };
  const bool cliffords = model.countsCliffords();
  MARBLE_TRY(rotationCounts, values.rotationCountsAt(k));
  const bool countsAreExact = values.countsAreExactAt(k);
  const bool sameSizes = as(counts.qubits) == values.qubits[k] && as(counts.gates) == values.gates[k];
  const bool sameCost = as(counts.t) == values.t[k] && as(counts.r) == values.r[k] &&
                        (!cliffords || as(counts.cliffords) == values.cliffords[k]);
  if (countsAreExact && sameSizes && sameCost) {
    return {};
  }
  const bool bounded = !(model.cost(values.t[k], values.r[k], values.cliffords[k]) <
                         model.cost(as(counts.t), as(counts.r), as(counts.cliffords)));
  if (!countsAreExact && bounded && !(values.qubits[k] < as(counts.qubits)) && !(values.gates[k] < as(counts.gates))) {
    return {};
  }
  if (countsAreExact && sameSizes && bounded && !(as(counts.t) < values.t[k]) && !(values.r[k] < as(counts.r)) &&
      rotationCounts == select::Values::RotationCounts::pending) {
    return values.keepRotationBound(k);
  }
  const auto clifford = [&](const auto &c) { return cliffords ? std::format(", Cliffords {}", c) : std::string(); };
  return math::internal_error(std::format("The circuit disagrees with the {} count: T {}, R {}, qubits {}, "
                                          "gates {}{} written; T {}, R {}, qubits {}, gates {}{} counted",
                                          countsAreExact ? "exact" : "upper-bound", counts.t, counts.r, counts.qubits,
                                          counts.gates, clifford(counts.cliffords), values.t[k].text(),
                                          values.r[k].text(), values.qubits[k].text(), values.gates[k].text(),
                                          clifford(values.cliffords[k].text())));
}

// A circuit's counts under a cost model other than t+r (Report.h's CircuitModelCounts).
compiler::CircuitModelCounts modelCounts(const circuit::Counts &counts, const select::CostModel &model) {
  const auto as = [](std::uint64_t v) { return math::Integer(static_cast<std::int64_t>(v)); };
  return compiler::CircuitModelCounts{.cliffords =
                                          model.countsCliffords() ? std::optional(counts.cliffords) : std::nullopt,
                                      .cost = model.cost(as(counts.t), as(counts.r), as(counts.cliffords)).text()};
}

// The tail of every size refusal except that of a size without values.
constexpr std::string_view kNoCircuit =
    "; its realization and costs are reported, and no circuit is written at this size";

// Why lowering refuses a result at a size: what stopped it, the tail a refusal of the size ends with where no other
// result is written there, and the advice that names the setting to raise (empty where the cause names it).
struct Refused {
  std::string why;
  std::string_view tail;
  std::string advice;

  // The refusal of a size where no result is written.
  [[nodiscard]] std::string text() const { return why + std::string(tail) + advice; }
  // Why this result is not written, where the next on its headline's ladder is.
  [[nodiscard]] std::string reason() const { return why + advice; }
};

// One result tried at one size for a headline's entries: the headline's own, or the one its ladder chose next.
struct Attempt {
  const select::Realization *result;
  const select::Values *values;
  std::string_view mark; // the entries' headline
  std::size_t k;
};

// What lowerAll needs per attempt: its target's text, why a construction or a budget refuses it before lowering, and
// its report entry once its circuit is written.
class Sizes {
public:
  Sizes(normalize::Queries &queries, math::ExactExprs &exact, const std::vector<math::Names> &names,
        const select::CostModel &model, const compiler::Report &report)
      : queries_(queries), x_(exact), names_(names), model_(model), report_(report),
        allowed_(gatesAllowed(queries.context().budget())) {}

  [[nodiscard]] std::string target(std::string_view mark, std::size_t k) const {
    std::string out;
    for (const auto &[name, value] : report_.targets[k]) {
      out.append(out.empty() ? "" : ", ").append(name).append(" = ").append(value);
    }
    return mark == compiler::costHeadline(report_) ? std::format("{} (the {})", out, mark) : out;
  }

  // the refusal of a size with no values, past the gates budget, refused by a construction, or whose α is open; its
  // counts' claim there read with its prices (Values::countsAreExact)
  [[nodiscard]] std::optional<Refused> refusalBefore(const Attempt &attempt) const {
    const std::size_t k = attempt.k;
    const select::Values &values = *attempt.values;
    const bool countsAreExact = !values.past[k] && values.countsAreExactAt(k);
    const std::string at = target(attempt.mark, k);
    if (values.past[k]) { // a value past a budget at this size, or a route that does not apply there
      return Refused{.why = std::format("no values at {} ({})", at, *values.past[k]),
                     .tail = "; its realization and its costs at the other sizes are reported, and no circuit is "
                             "written at this size",
                     .advice = {}};
    }
    // Keep the default preflight while selection still prices the built circuit.
    // For another gate setting, check a circuit that can be built against its written count.
    const bool usePrice = queries_.context().budget().circuit_gates == math::Budget{}.circuit_gates ||
                          values.open[k] == select::Values::Open::last ||
                          math::Integer::from_natural(x_.context().work_left()) < values.gates[k];
    if (usePrice) {
      if (const auto refusal = gatesRefusal(at, values.gates[k], countsAreExact)) {
        return refusal;
      }
    }
    if (const std::optional<std::string> why = lower::refusal(x_, queries_, names_[k], *attempt.result)) {
      return Refused{.why = std::format("no circuit at {}: {}", at, *why), .tail = kNoCircuit, .advice = {}};
    }
    // Bounds found by lowering are resolved before the headlines are chosen (resolveFound); where one was declined at
    // this size, α is open and no circuit is written, whatever lowering could compute here.
    if (values.open[k] != select::Values::Open::none) {
      return Refused{
          .why = std::format("no circuit at {}: α is open there (its sum was declined or is past a budget)", at),
          .tail = kNoCircuit,
          .advice = {}};
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<Refused> gatesRefusal(std::string_view at, const math::Integer &gates, bool exact,
                                                    std::optional<std::uint64_t> written = std::nullopt) const {
    if (gates <= allowed_) {
      return std::nullopt;
    }
    const auto limit = queries_.context().budget().circuit_gates;
    const std::string_view name = math::knobName(math::Knob::circuit_gates);
    const std::string count = gates.text();
    std::string advice;
    if (written) {
      advice = math::refusal_text("compile.written-gates", name, written, limit);
    } else if (const auto remedy = math::BudgetRemedy::forSetting(name, limit, count).advice(); !remedy.empty()) {
      advice = ". " + remedy;
    }
    return Refused{.why = std::format("no circuit at {}: it would have {}{} gates, past the limit {} ({})", at,
                                      exact ? "" : "at most ", count, name, allowed_.text()),
                   .tail = kNoCircuit,
                   .advice = std::move(advice)};
  }

  // The circuit's report entry: its counts checked against its lemma, the passes run, the counts the file will show,
  // its layout, and a refusal (as Emit refuses) when some angle cannot be written. failure() after a diagnostic. It
  // runs in the size's lowering scope (lower::lower's `finish`). The claim it checks the counts by is the one the
  // report states (Values::countsAreExact), so no circuit is ever checked by a weaker claim than the report's.
  mlir::FailureOr<compiler::CircuitReport> entry(const Attempt &attempt, circuit::CircuitBuilder &builder,
                                                 circuit::PreparedAngles &angles, std::optional<Refused> &overGates) {
    const circuit::CircuitOp c = builder.circuit();
    const std::size_t k = attempt.k;
    const select::Realization &result = *attempt.result;
    const math::MeterSite site(queries_.context(), {.stage = "checking circuit counts"});
    const auto visit = builder.workToVisit();
    if (!x_.context().spend_ops(visit, "counting a circuit's instructions")) {
      return mlir::failure();
    }
    const circuit::Counts counts = circuit::count(c);
    if (const auto check = checkCounted(*attempt.values, k, counts, model_); !check) {
      builder.reject(check.error());
      return mlir::failure();
    }
    if (!x_.context().spend_ops(visit, "running circuit passes") ||
        !x_.context().spend_ops(visit, "counting the instructions in the file")) {
      return mlir::failure();
    }
    builder.discardInversePairs();
    circuit::runPasses(c); // after the check, since selection prices the circuit before the passes
    const auto written = circuit::countWritten(c, angles);
    if (!written) {
      return compiler::CircuitReport{
          .refusal = std::format("no file written at target {} ({}): cannot write an exact angle: {}", k, attempt.mark,
                                 written.error())};
    }
    const auto &passed = *written;
    overGates = gatesRefusal(target(attempt.mark, k), math::Integer::from_natural(passed.gates), true, passed.gates);
    compiler::CircuitReport out{
        .target = k,
        .headline = std::string(attempt.mark),
        .t = counts.t,
        .r = counts.r,
        .qubits = counts.qubits,
        .gates = counts.gates,
        .depth = counts.depth,
        .afterPasses = {
            .t = passed.t, .r = passed.r, .qubits = passed.qubits, .gates = passed.gates, .depth = passed.depth}};
    if (!model_.isDefault()) {
      out.model = compiler::CircuitModelReport{.built = modelCounts(counts, model_),
                                               .afterPasses = modelCounts(passed, model_)};
    }
    if (overGates) {
      return out;
    }
    for (auto [shape, into] :
         {std::pair(result.type.getCols(), &out.columnShape), std::pair(result.type.getRows(), &out.rowShape)}) {
      const std::optional<std::vector<math::PolyId>> extents = queries_.extents(shape);
      if (!extents) {
        return mlir::failure();
      }
      for (const math::PolyId e : *extents) {
        const auto extent = [&]() -> std::expected<math::Integer, math::Error> {
          if (compilerFault(CompilerFault::layout_extent_after_cut)) {
            if (x_.context().spend_ops(math::SaturatingCount::pastAnyBudget(), "checking a circuit layout")) {
              return math::internal_error("The layout fault test must reach the work limit first");
            }
            return math::internal_error("A circuit layout extent must be an integer");
          }
          return x_.count(x_.size(e), names_[k]);
        }();
        if (!extent) {
          return reportInternalError(builder.circuit().getLoc(), "writing a circuit layout", extent.error(),
                                     model_.name(), {&names_[k], 1}, "cannot write a layout: ");
        }
        into->push_back(extent->text());
      }
    }
    return out;
  }

private:
  normalize::Queries &queries_;
  math::ExactExprs &x_;
  const std::vector<math::Names> &names_;
  const select::CostModel &model_;
  const compiler::Report &report_;
  math::Integer allowed_;
};

// A size's entry and circuit, with the angle decisions its files reuse and the site its writing charges, or the
// refusal that stopped the attempt.
struct Written {
  compiler::CircuitReport entry;
  circuit::CircuitOp circuit;
  circuit::PreparedAngles angles;
  math::WorkSite site;
};
using Outcome = std::variant<Written, Refused>;
// The results refused at a size, in the order a ladder passed them, each with why.
using NotWrittenList = std::vector<std::pair<const select::Realization *, Refused>>;

} // namespace

math::Integer gatesAllowed(const math::Budget &budget) {
  math::Integer allowed;
  fmpz_set_ui(allowed.raw(), budget.circuit_gates);
  return allowed;
}

mlir::LogicalResult lowerAll(mlir::ModuleOp module, normalize::Queries &queries, math::ExactExprs &exact,
                             const std::vector<math::Names> &names, std::span<const Lowering> lowerings,
                             NextOnLadder next, const select::CostModel &model, bool strict, compiler::Report &report,
                             std::vector<circuit::CircuitOp> &circuits, std::vector<math::XId> &alphas,
                             std::vector<math::WorkSite> &circuitSites, std::vector<circuit::PreparedAngles> &angles,
                             std::vector<const select::Realization *> &writtenResults, bool &failed) {
  mlir::OpBuilder builder = mlir::OpBuilder::atBlockEnd(module.getBody());
  Sizes sizes(queries, exact, names, model, report);
  // each size's entries, by headline and target: one, a circuit's or a refusal's, or two where one result headed both
  // ladders and each chose another after lowering refused it
  struct Entry {
    compiler::CircuitReport report;
    circuit::CircuitOp circuit; // none where it is a refusal
    math::XId alpha;
    const select::Realization *result;
    circuit::PreparedAngles angles; // the circuit's angle decisions, which its files reuse
    math::WorkSite site;            // what writing its files charges: the result's construction and the size
  };
  std::vector<std::vector<llvm::SmallVector<Entry, 1>>> entries(lowerings.size(),
                                                                std::vector<llvm::SmallVector<Entry, 1>>(names.size()));
  std::vector<Job> order;
  for (std::size_t h = 0; h < lowerings.size(); ++h) {
    if (const auto check = lowerings[h].values->checkTargets(names.size()); !check) {
      const auto result = mlir::cast<ReturnOp>(queries.program().getBody().front().getTerminator()).getValue();
      return reportInternalError(result.getLoc(), "reading the candidate's target sizes", check.error(), model.name(),
                                 names);
    }
    for (std::size_t k = 0; k < names.size(); ++k) {
      order.emplace_back(h, k);
    }
  }
  const auto predicted = [&](const Job &job) {
    const select::Values &v = *lowerings[job.first].values;
    return v.past[job.second] ? math::Integer(0) : v.gates[job.second];
  };
  marble::sort(order, [&](const Job &a, const Job &b) {
    const math::Integer first = predicted(a);
    const math::Integer second = predicted(b);
    if (first != second) {
      return first < second;
    }
    return std::tie(a.first, names[a.second].params) < std::tie(b.first, names[b.second].params);
  });
  // Each attempt spends the compilation's remaining work. A cut discards only that unfinished circuit.
  math::MeterAllowance circuitWork(math::ScopeKind::circuit);
  const mlir::Location matrix =
      mlir::cast<ReturnOp>(queries.program().getBody().front().getTerminator()).getValue().getLoc();
  // Lowers one result at one size: its circuit and entry, or why not.
  const auto lowered = [&](const Attempt &attempt) -> mlir::FailureOr<Outcome> {
    const std::size_t k = attempt.k;
    const std::string_view mark = attempt.mark;
    const select::Realization &result = *attempt.result;
    const std::string_view construction = result.leaf ? result.leaf->construction->name() : "combined circuit";
    // a refusal before lowering: no values at the size, past the gates budget, refused by a construction, α open; its
    // work is the circuit's, so a cut there refuses the size and the compilation goes on
    std::optional<Refused> before;
    if (attempt.values->past[k]) {
      before = sizes.refusalBefore(attempt);
    } else {
      const math::MeterSite site(
          queries.context(),
          {.stage = "checking circuit counts", .ruleOrConstruction = construction, .target = &names[k]});
      std::optional<math::Error> cut;
      if (mlir::failed(queries.optionalWork(
              circuitWork,
              [&]() -> mlir::LogicalResult {
                before = sizes.refusalBefore(attempt);
                return mlir::success();
              },
              cut))) {
        return mlir::failure();
      }
      if (cut) {
        before = Refused{.why = std::format("no circuit at {}: the circuit passed a budget in its lowering: {}",
                                            sizes.target(mark, k), cut->message),
                         .tail = kNoCircuit,
                         .advice = {}};
      }
    }
    if (before) {
      return Outcome(*std::move(before));
    }
    const bool second = mark == compiler::costHeadline(report);
    const bool frontier = mark.starts_with(compiler::kFrontierMark); // a frontier result's (a test oracle)
    std::optional<compiler::CircuitReport> entry;
    circuit::PreparedAngles prepared;
    std::optional<Refused> overGates;
    const auto finish = [&](circuit::CircuitBuilder &c) -> mlir::LogicalResult {
      MARBLE_CHECK(e, sizes.entry(attempt, c, prepared, overGates));
      entry = *std::move(e);
      return mlir::success();
    };
    // The bounds the leaves' circuits read but α did not need (as in 0·max|u|, a constant 0 at this size) are made
    // here, where a circuit is built; resolveFound made only those α needs. Without them a per-value loader could
    // write an angle such as arccos(1 / max|u|) unresolved. A construction that refuses one refuses the size.
    std::optional<math::Names> withBounds;
    std::optional<std::string> declined; // past the work allowance, or a loader's angles past it
    const math::MeterSite site(queries.context(),
                               {.stage = "lowering", .ruleOrConstruction = construction, .target = &names[k]});
    if (!lower::openLeaves(exact, result).empty()) {
      std::optional<math::Error> cut;
      MARBLE_CHECK_OK(queries.optionalWork(
          circuitWork,
          [&]() -> mlir::LogicalResult {
            for (const auto &[leaf, why] : lower::foundRefusals(exact, queries, names[k], result)) {
              if (why) {
                declined = *why;
                return mlir::success();
              }
            }
            std::optional<std::string> boundDeclined;
            mlir::FailureOr<math::Names> bounds =
                lower::foundBounds(module.getContext(), exact, queries, names[k], result, boundDeclined, model.name());
            if (boundDeclined) { // a budget's refusal met reading a leaf's values: no circuit at this size
              declined = "the circuit " + *boundDeclined;
              return mlir::success();
            }
            MARBLE_CHECK_OK(bounds);
            withBounds = *std::move(bounds);
            return mlir::success();
          },
          cut));
      if (cut) {
        declined = "passed a budget in its lowering: " + cut->message;
      }
      if (declined) {
        return Outcome(Refused{.why = std::format("no circuit at {}: {}", sizes.target(mark, k), *declined),
                               .tail = kNoCircuit,
                               .advice = {}});
      }
    }
    const mlir::FailureOr<circuit::CircuitOp> c = lower::lower(
        builder, matrix,
        std::format("target{}{}", k,
                    second     ? "_cost"
                    : frontier ? "_" + std::string(mark.substr(compiler::kFrontierMark.size()))
                               : ""),
        exact, queries, withBounds ? *withBounds : names[k], result, circuitWork, finish, declined, model.name());
    if (declined) {
      return Outcome(Refused{.why = std::format("no circuit at {}: the circuit {}", sizes.target(mark, k), *declined),
                             .tail = kNoCircuit,
                             .advice = {}});
    }
    MARBLE_CHECK_OK(c);
    if (overGates) {
      circuit::CircuitOp built = *c;
      built.erase();
      return Outcome(*std::move(overGates));
    }
    if (entry->refusal) { // an angle no file writes: no circuit at this size
      circuit::CircuitOp written = *c;
      written.erase();
      return Outcome(Refused{.why = *std::move(entry->refusal), .tail = {}, .advice = {}});
    }
    return Outcome(Written{.entry = *std::move(entry),
                           .circuit = *c,
                           .angles = std::move(prepared),
                           .site = {.ruleOrConstruction = construction, .target = &names[k]}});
  };
  // The outcomes at one size, by result, so that two ladders that pass the same result lower it once.
  llvm::DenseMap<std::pair<const select::Realization *, std::size_t>, Outcome> tried;
  const auto triedAt = [&](const OnLadder &result, std::string_view mark, std::size_t k) -> mlir::FailureOr<Outcome *> {
    const auto key = std::pair(result.result, k);
    if (const auto found = tried.find(key); found != tried.end()) {
      return &found->second;
    }
    MARBLE_CHECK(outcome, lowered(Attempt{.result = result.result, .values = result.values, .mark = mark, .k = k}));
    return &tried.try_emplace(key, *std::move(outcome)).first->second;
  };
  // A headline's ladder at a size, from the results refused there so far (the headline's own first): the next result
  // that can be written and the results passed over, or none and every result refused.
  struct Chosen {
    std::optional<OnLadder> result;
    NotWrittenList refused;
  };
  const auto ladder = [&](std::string_view mark, std::size_t k, bool cost,
                          NotWrittenList refused) -> mlir::FailureOr<Chosen> {
    for (;;) {
      if (queries.context().work_left() == 0) {
        // the compilation's work is spent: no further result can be lowered, so none is tried (the refusal names the
        // setting that raises it)
        return Chosen{.result = std::nullopt, .refused = std::move(refused)};
      }
      std::vector<const select::Realization *> passed;
      passed.reserve(refused.size());
      for (const auto &[result, why] : refused) {
        passed.push_back(result);
      }
      MARBLE_CHECK(following, next(passed, cost));
      if (!*following) {
        return Chosen{.result = std::nullopt, .refused = std::move(refused)};
      }
      MARBLE_CHECK(outcome, triedAt(**following, mark, k));
      if (std::holds_alternative<Written>(**outcome)) {
        return Chosen{.result = *following, .refused = std::move(refused)};
      }
      refused.emplace_back((*following)->result, std::get<Refused>(**outcome));
    }
  };
  const auto notWritten = [&](const NotWrittenList &refused) {
    std::vector<compiler::NotWritten> out;
    for (const auto &[result, why] : refused) {
      out.push_back({.realization = describe(*result, exact), .reason = why.reason()});
    }
    return out;
  };
  for (const Job &job : order) {
    const auto [h, k] = job;
    const Lowering &own = lowerings[h];
    MARBLE_CHECK(outcome, lowered(Attempt{.result = own.headline, .values = own.values, .mark = own.mark, .k = k}));
    if (auto *written = std::get_if<Written>(&*outcome)) {
      entries[h][k].push_back({.report = std::move(written->entry),
                               .circuit = written->circuit,
                               .alpha = own.values->alpha[k],
                               .result = own.headline,
                               .angles = std::move(written->angles),
                               .site = written->site});
      continue;
    }
    const Refused refusal = std::get<Refused>(*std::move(outcome));
    const auto refusedOnly = [&](std::string_view mark, const NotWrittenList &refused) {
      compiler::CircuitReport entry{.target = k, .headline = std::string(mark), .refusal = refusal.text()};
      entry.notWritten = notWritten(refused);
      if (!entry.notWritten.empty()) {
        entry.notWritten.erase(entry.notWritten.begin()); // the headline's own refusal is the entry's
      }
      return Entry{.report = std::move(entry),
                   .circuit = circuit::CircuitOp(),
                   .alpha = own.values->alpha[k],
                   .result = nullptr,
                   .angles = {},
                   .site = {.ruleOrConstruction =
                                own.headline->leaf ? own.headline->leaf->construction->name() : "combined circuit",
                            .target = &names[k]}};
    };
    if (own.ladder == Ladder::none) {
      entries[h][k].push_back(refusedOnly(own.mark, {}));
      continue;
    }
    // Headlines are chosen among results whose circuit can be written at this size: each ladder the refused result
    // heads chooses again; where it headed both and both choose one result, that circuit is both.
    const NotWrittenList first{{own.headline, refusal}};
    const bool both = own.ladder == Ladder::both;
    llvm::SmallVector<std::pair<bool, std::string_view>, 2> sides;
    if (both) {
      sides = {{false, compiler::kLeastAlpha}, {true, compiler::costHeadline(report)}};
    } else {
      sides = {{own.ladder == Ladder::leastCost, own.mark}};
    }
    const select::Realization *alphaChoice = nullptr;
    for (const auto &[cost, mark] : sides) {
      MARBLE_CHECK(chosen, ladder(mark, k, cost, first));
      if (!chosen->result) { // no result can be written here: the headline's own refusal, the others named
        entries[h][k].push_back(refusedOnly(both ? compiler::kBothHeadlines : mark, chosen->refused));
        break;
      }
      if (both && cost && chosen->result->result == alphaChoice) {
        Entry &alphaSide = entries[h][k].front();
        alphaSide.report.headline = std::string(compiler::kBothHeadlines);
        for (compiler::NotWritten &passed : notWritten(chosen->refused)) {
          if (!llvm::any_of(alphaSide.report.notWritten,
                            [&](const compiler::NotWritten &n) { return n.realization == passed.realization; })) {
            alphaSide.report.notWritten.push_back(std::move(passed));
          }
        }
        continue;
      }
      // The outcome stays cached for another ladder that chooses the same result at this size: this entry is a copy,
      // given this headline's own fields.
      Written written = std::get<Written>(tried.find(std::pair(chosen->result->result, k))->second);
      written.entry.headline = std::string(mark);
      written.entry.notWritten = notWritten(chosen->refused);
      const math::XId alpha = chosen->result->values->alpha[k];
      const std::optional<math::RoundedDecimal> decimal = exact.rounded_decimal(alpha, kAlphaDigits);
      written.entry.writtenInstead =
          compiler::WrittenInstead{.realization = describe(*chosen->result->result, exact),
                                   .alpha = decimal ? decimal->text() : std::string(compiler::kUnknown),
                                   .alphaExact = exact.text(alpha)};
      entries[h][k].push_back({.report = std::move(written.entry),
                               .circuit = written.circuit,
                               .alpha = alpha,
                               .result = chosen->result->result,
                               .angles = std::move(written.angles),
                               .site = written.site});
      alphaChoice = chosen->result->result;
    }
  }
  for (std::size_t h = 0; h < lowerings.size(); ++h) {
    for (std::size_t k = 0; k < names.size(); ++k) {
      assert(!entries[h][k].empty() && "every size has its entry: a circuit's or a refusal's");
      for (Entry &entry : entries[h][k]) {
        std::optional<std::string> message = entry.report.refusal;
        if (const auto &instead = entry.report.writtenInstead) { // the headline's own result refused: said so
          std::vector<std::string> passed;
          passed.reserve(entry.report.notWritten.size());
          for (const compiler::NotWritten &n : entry.report.notWritten) {
            passed.push_back(std::format("{} ({})", n.realization, n.reason));
          }
          message =
              std::format("the {} headline's result is not written at {}: {}; {}, the next on its ladder, is "
                          "written instead",
                          entry.report.headline, sizes.target("", k), llvm::join(passed, "; "), instead->realization);
        }
        if (message) {
          report.warnings.push_back(compiler::Warning{.code = "lowering", .message = *message});
          (strict ? mlir::emitError(module.getLoc()) : mlir::emitWarning(module.getLoc())) << *message;
          failed = failed || strict;
        }
        report.circuits.push_back(std::move(entry.report));
        circuits.push_back(entry.circuit);
        alphas.push_back(entry.alpha);
        writtenResults.push_back(entry.result);
        circuitSites.push_back(entry.site);
        angles.push_back(std::move(entry.angles));
      }
    }
  }
  return mlir::success();
}

} // namespace marble::compile
