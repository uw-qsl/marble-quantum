// The compile pipeline (Compile.h): read the request against the program and check the obligations on the program as
// written, then work on a copy cut to the least targets and unfolded: seed and explore, select over every target
// size, report the frontier, and lower the two headlines at each target size. The program itself is never changed.

#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/compiler/Compile.h"

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <set>
#include <span>
#include <string>

#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "Circuit/QasmAngle.h"
#include "Compile/Frontier.h"
#include "Compile/LowerAll.h"
#include "Compile/StageMeasure.h"
#include "Compile/Targets.h"
#include "Construct/Diagonalization.h"
#include "Lower/Lower.h"
#include "Saturate/Explore.h"
#include "Saturate/Seed.h"
#include "Saturate/ZeroClasses.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Passes.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Transforms/Obligations.h"
#include "marble/Transforms/Passes.h"
#include "marble/Transforms/Programs.h"
#include "marble/math/ApartTable.h"
#include "marble/math/Sorting.h"

namespace marble::compile {

// Everything the circuits and the report read while the compilation lives. Its exact arena is the dialect's until the
// compilation goes (one compilation per context: claimCompilation). Members die in reverse: the arena, the seeds that
// read the copy, then the copy.
struct Compiled::State {
  MarbleDialect *dialect = nullptr;
  mlir::OwningOpRef<mlir::ModuleOp> copy; // the program's copy, cut and unfolded, in a module of its own
  ProgramOp program;
  std::unique_ptr<saturate::Seeded> seeded;
  std::unique_ptr<math::ExactExprs> exact;
  std::vector<math::Names> resolvedTargets;
  std::uint64_t stepsBefore = 0; // the meter's steps when the pipeline began, spent by the obligations' check
  // the decisions stopped at their limits by then whose stops no BudgetStops collected
  // (Context::uncollected_decision_stops), the check's
  std::uint64_t uncollectedStopsBefore = 0;
  std::uint64_t matrixEntries = 0; // Selector::matrixEntries
  std::uint64_t passes = 0;        // Selector::passes
  std::uint64_t labels = 0;        // Work::labels
  std::uint64_t joinPairs = 0;     // Work::joinPairs
};

circuit::PreparedAngles &Compiled::angles(std::size_t index) { return angles_[index]; }

Compiled::~Compiled() {
  // its own arena unset; one set by none other (one compilation a context, claimCompilation; claimed below)
  if (state_ != nullptr && state_->exact != nullptr && state_->dialect != nullptr) {
    (void)state_->dialect->setExact(nullptr);
  }
}

namespace {

// Makes the copy of `program` that exploration seeds from: cut to the least targets and unfolded.
mlir::LogicalResult prepare(ProgramOp program, const Given &given, Compiled::State &state) {
  state.copy = mlir::ModuleOp::create(program.getLoc());
  state.program = program.clone();
  state.copy->getBody()->push_back(state.program);
  if (std::expected<void, std::string> cut = cutDomain(state.program, given.minima); !cut.has_value()) {
    return mlir::emitError(program.getLoc()) << cut.error();
  }
  mlir::PassManager passes(program->getContext());
  passes.addNestedPass<ProgramOp>(createMarbleUnfold());
  MARBLE_CHECK_OK(passes.run(*state.copy));
  state.program = *state.copy->getOps<ProgramOp>().begin();
  return mlir::success();
}

// Resolves the bounds only lowering can find (the diagonalization's sum over the momenta, a fallback's largest value)
// before the headlines are chosen, so that at each size where a result's α was open it is valued, and ordered, by its
// found bound. A fallback's bound is found only where its circuit is written (lowering on, within the lowering budget,
// no refusal); the diagonalization's wherever its construction makes the sum (no refusal: the expressions' budget,
// every sign decided), even with lowering off. Elsewhere α stays open (e.g. at a size past a budget, L = 2^100).
// `found` is kept: it records that α came from lowering. `resolved` is the names with every bound given, one per size
// and shared by all results, which lowering reads again.
mlir::LogicalResult resolveFound(mlir::MLIRContext *context, Compiled::State &state, select::Selector &selector,
                                 std::vector<math::Names> &resolved, bool lowering, compiler::Report &report) {
  math::ExactExprs &x = *state.exact;
  context->getOrLoadDialect<circuit::CircuitDialect>(); // foundBounds writes into a scratch circuit
  const math::Integer allowed = gatesAllowed(state.seeded->queries->context().budget());
  // whether a result's α is open at size k and should be found there: not past a budget, and for a fallback only
  // where its circuit will be written
  const auto wanted = [&](const select::Values &values, std::size_t k) {
    if (values.past[k] || values.open[k] == select::Values::Open::none) {
      return false;
    }
    return values.open[k] != select::Values::Open::last || (lowering && !(allowed < values.gates[k]));
  };
  // One size at a time. First every bound is made, once per leaf whichever results hold it, inside the size's work
  // scope (Selector::atSize); a budget cut or a refusal declines the leaves at this size, and every result holding a
  // declined leaf stays open there. Then each result is valued from the names carrying every bound that was made.
  for (const std::size_t k : selector.targetOrder()) {
    // Two kinds of "open", kept apart so that one result's refusal never opens another: a *result* is open at the size
    // where its own circuit is refused (a fallback's α is given only where its whole circuit is written: `last`),
    // whatever its leaves are to other results; a *leaf* is declined where its own bound cannot be made (its
    // construction refuses the sum, or a budget cut while it was made), and then every result holding it is open.
    llvm::SmallPtrSet<const select::Realization *, 8> openResults;
    llvm::SmallPtrSet<const construct::LeafData *, 8> declined;
    llvm::SmallPtrSet<const construct::LeafData *, 8> given; // the leaves whose bounds are in resolved[k]
    const auto warn = [&](std::string_view why) {
      report.warnings.push_back(compiler::Warning{
          .code = "found", .message = std::format("α of a result is not given at target {}: a budget: {}", k, why)});
    };
    for (const select::RealizationRef &p : selector.result()) {
      const std::optional<const select::Values *> shown = selector.values(p);
      if (!shown) {
        return mlir::failure();
      }
      if (!wanted(*p->values, k)) {
        continue;
      }
      if (p->values->open[k] == select::Values::Open::last) {
        std::optional<math::Error> cut;
        std::optional<std::string> why;
        if (mlir::failed(selector.atSize(
                k,
                [&]() -> mlir::LogicalResult {
                  why = lower::refusal(x, *state.seeded->queries, resolved[k], *p);
                  return mlir::success();
                },
                &cut))) {
          return mlir::failure();
        }
        if (cut || why) { // the result is open here; the leaves it holds are not declined for the others
          openResults.insert(p.get());
          if (cut) {
            warn(cut->message);
          }
          continue;
        }
      }
      const std::vector<const construct::LeafData *> leaves = lower::openLeaves(x, *p);
      std::vector<const construct::LeafData *> pending;
      for (const construct::LeafData *d : leaves) {
        if (declined.contains(d)) {
          pending.clear();
          break;
        }
        if (!given.contains(d)) {
          pending.push_back(d);
        }
      }
      if (pending.empty()) {
        continue; // a leaf declined (the result is open in the valuation below), or every bound is in resolved[k]
      }
      std::optional<math::Error> cut;
      std::optional<std::string> boundDeclined; // a budget's refusal met reading a leaf's values
      std::vector<const construct::LeafData *> refused;
      std::optional<math::Names> made;
      if (mlir::failed(selector.atSize(
              k,
              [&]() -> mlir::LogicalResult {
                for (const auto &[leaf, why] : lower::foundRefusals(x, *state.seeded->queries, resolved[k], *p)) {
                  if (why && std::ranges::contains(pending, leaf)) {
                    refused.push_back(leaf);
                  }
                }
                if (!refused.empty()) {
                  return mlir::success();
                }
                mlir::FailureOr<math::Names> names = lower::foundBounds(context, x, *state.seeded->queries, resolved[k],
                                                                        *p, boundDeclined, selector.model().name());
                if (boundDeclined) {
                  return mlir::success();
                }
                MARBLE_CHECK_OK(names);
                made = *std::move(names);
                return mlir::success();
              },
              &cut))) {
        return mlir::failure();
      }
      if (cut || boundDeclined) { // neither is attributable to one leaf, so every leaf not yet given is declined
        declined.insert(pending.begin(), pending.end());
        warn(cut ? cut->message : *boundDeclined);
      } else if (!refused.empty() ||
                 !made) { // a construction's refusal is the size's, reported where lowering reports it
        declined.insert(refused.begin(), refused.end());
      } else {
        resolved[k] = *std::move(made);
        given.insert(leaves.begin(), leaves.end());
      }
    }
    for (const select::RealizationRef &p : selector.result()) {
      select::Values &values = *p->values; // the realization's own memo (Realization::values): written here once
      if (!wanted(values, k) || openResults.contains(p.get())) {
        continue;
      }
      const std::vector<const construct::LeafData *> leaves = lower::openLeaves(x, *p);
      if (std::ranges::any_of(leaves, [&](const construct::LeafData *d) { return declined.contains(d); })) {
        continue;
      }
      std::optional<math::Error> cut;
      if (mlir::failed(selector.atSize(
              k,
              [&]() -> mlir::LogicalResult {
                const auto at = x.at(select::alphaOf(x, *p), resolved[k], math::Powers::open);
                if (!at) {
                  if (at.error().code == math::ErrorCode::budget_exceeded) {
                    if (!x.context().meter_refused()) {
                      warn(at.error().message);
                    }
                    return mlir::success();
                  }
                  if (math::implementation_fault(at.error().code)) {
                    return reportInternalError(state.program.getLoc(), "pricing a found α", at.error(),
                                               selector.model().name(), selector.targets());
                  }
                  return mlir::emitError(state.program.getLoc()) << "cannot value a found α: " << at.error().message;
                }
                if (!x.context().meter_refused()) {
                  values.alpha[k] = *at;
                  values.open[k] = select::Values::Open::none;
                  values.alphaBounds[k] = select::enclosureOf(x, *at);
                }
                return mlir::success();
              },
              &cut))) {
        return mlir::failure();
      }
      if (cut) {
        warn(cut->message);
      }
    }
  }
  return mlir::success();
}

// A test oracle (CompileRequest::frontier): lowers, after the headlines, every other frontier result whose description
// contains the request's text, each marked by its place in the report's frontier (headlines first).
mlir::LogicalResult lowerFrontier(select::Selector &selector, const select::Selector::Headlines &headlines,
                                  const Request &request, Compiled::State &state, const std::vector<math::Names> &names,
                                  const select::CostModel &model, mlir::ModuleOp module, compiler::Report &report,
                                  std::vector<circuit::CircuitOp> &circuits, std::vector<math::XId> &alphas,
                                  std::vector<math::WorkSite> &circuitSites,
                                  std::vector<circuit::PreparedAngles> &angles,
                                  std::vector<const select::Realization *> &writtenResults, bool &failed) {
  std::size_t place = headlines.alpha == headlines.cost ? 1 : 2;
  for (const select::RealizationRef &p : selector.result()) {
    if (p == headlines.alpha || p == headlines.cost || p->excludedAtEverySize()) {
      continue;
    }
    const std::size_t mine = place++;
    if (describe(*p, *state.exact).find(request.frontier) == std::string::npos) {
      continue;
    }
    std::optional<const select::Values *> values = selector.values(p);
    if (!values) {
      return reportInternalError(
          mlir::cast<ReturnOp>(state.program.getBody().front().getTerminator()).getValue().getLoc(),
          "lowering a frontier result",
          math::internal_error(
              std::format("The frontier result {} needs its values, found none", describe(*p, *state.exact)))
              .error(),
          model.name(), selector.targets());
    }
    const std::string mark = std::format("{}{}", compiler::kFrontierMark, mine);
    const std::array<Lowering, 1> one{Lowering{.headline = &*p, .values = *values, .mark = mark}};
    const auto noLadder = [](llvm::ArrayRef<const select::Realization *>, bool) {
      return mlir::FailureOr<std::optional<OnLadder>>(std::nullopt);
    };
    if (mlir::failed(lowerAll(module, *state.seeded->queries, *state.exact, names, one, noLadder, model, request.strict,
                              report, circuits, alphas, circuitSites, angles, writtenResults, failed))) {
      return mlir::failure();
    }
  }
  return mlir::success();
}

} // namespace

// The e-graph's formulas' size: each formula node its comprehensions' entries reach, once, with its operands (a
// work list, not recursion: a formula can be deep).
static std::uint64_t formulaSize(const saturate::Seeded &s) {
  const math::Formulas &formulas = s.queries->formulas();
  llvm::DenseSet<std::uint32_t> seen;
  llvm::SmallVector<math::ExprId> pending;
  std::uint64_t out = 0;
  for (std::size_t n = 0; n < s.graph->nodeCount(); ++n) {
    const saturate::ENode &node = s.graph->node(saturate::NodeId{static_cast<std::uint32_t>(n)});
    if (node.kind == normalize::Kind::comp) {
      pending.push_back(s.terms->at(node.term).formula);
    }
  }
  while (!pending.empty()) {
    const math::ExprId e = pending.pop_back_val();
    if (!seen.insert(e.value()).second) {
      continue;
    }
    const math::Formula &f = math::node(formulas, e);
    out += 1 + f.args.size();
    llvm::append_range(pending, f.args);
  }
  return out;
}

// The bits of the largest number any expression of the arena holds: a numerator or a denominator.
static std::uint64_t largestNumberBits(const math::ExactExprs &x) {
  std::uint64_t out = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const math::Rational &q = x.node(math::XId{static_cast<std::uint32_t>(i)}).number;
    out = std::max({out, q.numerator_bits(), q.denominator_bits()});
  }
  return out;
}

Compiled::Work Compiled::work() const {
  if (!state_ || !state_->seeded) {
    return {};
  }
  const saturate::Seeded &s = *state_->seeded;
  const math::Context &ctx = s.queries->context();
  return Work{.classes = s.graph->classes().size(),
              .nodes = s.graph->nodeCount(),
              .steps = ctx.work_spent() - state_->stepsBefore, // the pipeline's own, not the obligations' check's
              .held = ctx.nodes_held(),
              .expressions = state_->exact ? state_->exact->size() : 0,
              .matrixEntries = state_->matrixEntries,
              .bits = state_->exact ? largestNumberBits(*state_->exact) : 0,
              .passes = state_->passes,
              .labels = state_->labels,
              .joinPairs = state_->joinPairs,
              .formulaSize = formulaSize(s),
              .questionsAskedOfMath = s.queries->questionsAskedOfMath(),
              .questionsAnsweredFromMemory = s.queries->questionsAnsweredFromMemory()};
}

std::vector<std::string> explorationRuleNames() { return saturate::explorationRuleNames(); }

mlir::FailureOr<std::unique_ptr<Compiled>>
compileCircuits(ProgramOp program, const Request &request, llvm::function_ref<mlir::LogicalResult(Compiled &)> finish,
                llvm::function_ref<mlir::LogicalResult(Compiled &)> finishReport) {
  if (mlir::failed(MarbleDialect::of(program->getContext()).claimCompilation())) {
    return mlir::emitError(program.getLoc()) << "a second compilation in one MLIR context: compile each program in an "
                                                "MLIR context of its own (Compile.h)";
  }
  for (const std::string &name : request.withoutRules) {
    if (!saturate::hasExplorationRule(name)) {
      return mlir::emitError(program.getLoc()) << "no exploration rule is called `" << name << "`";
    }
  }
  const auto &context = MarbleDialect::of(program->getContext()).math();
  const math::MeterSite compiling(context, {.stage = "compilation"});
  std::unique_ptr<Compiled> out(new Compiled());
  StageMeasure measure(context); // the measure build's stages, in out->report_.measured
  // The stage whose own work a stop names where no rule, construction or size has a narrower site: a stage's work
  // between those (a class keyed again, two frontiers joined, a headline chosen) is charged too, and its stop reads
  // "during selection", never the whole compilation's name.
  std::optional<math::MeterSite> stage;
  const auto enter = [&](std::string_view name) { stage.emplace(context, math::WorkSite{.stage = name}); };
  const std::optional<Given> given = [&] {
    const math::MeterSite reading(context, {.stage = "reading the requested targets"});
    return readRequest(program, request);
  }();
  if (!given) {
    return mlir::failure();
  }
  for (const std::map<std::string, math::Integer> &target : given->targets) {
    std::map<std::string, std::string> &written = out->report_.targets.emplace_back();
    for (const auto &[name, value] : target) {
      written.emplace(name, value.text());
    }
  }
  for (const auto &[name, least] : given->minima) {
    out->report_.leastRequestedSizes.emplace(name, least.text());
  }
  const select::CostModel &model = given->cost;
  if (!model.isDefault()) { // the default t+r model adds nothing to the report
    const std::optional<math::Integer> cliffords = model.rotationCliffords();
    out->report_.costModel =
        compiler::CostModelReport{.name = model.name(),
                                  .epsilon = model.epsilon() ? model.epsilon()->text() : std::string(),
                                  .measure = model.measure(),
                                  .headline = model.headline(),
                                  .rotationT = model.rotationT() ? model.rotationT()->text() : std::string(),
                                  .rotationCliffords = cliffords ? std::optional(cliffords->text()) : std::nullopt};
  }
  const std::optional<obligations::Checked> checked = obligations::check(
      program, obligations::Options{.data = true, .consts = given->consts},
      obligations::Policy{.strict = request.strict, .exploratory = request.exploratory, .compile = true});
  if (!checked) {
    return mlir::failure();
  }
  out->report_.obligations = checked->report;
  out->failed_ = checked->failed;
  if (checked->rejected) {
    measure.end("checking obligations", out->report_.measured);
    return out; // rejected as at check (a site witnessed without the data): no encoding
  }

  out->state_ = std::make_unique<Compiled::State>();
  Compiled::State &state = *out->state_;
  {
    // the pipeline's own work counted from a step's start: the obligations' check's last part step is its own, and so
    // is a stop that falls on it
    const math::MeterSite checking(context, {.stage = "checking obligations"});
    MarbleDialect::of(program->getContext()).math().settle_work();
  }
  state.stepsBefore = MarbleDialect::of(program->getContext()).math().work_spent();
  state.uncollectedStopsBefore = MarbleDialect::of(program->getContext()).math().uncollected_decision_stops();
  measure.end("checking obligations", out->report_.measured);
  {
    const math::MeterSite preparing(context, {.stage = "preparing the program"});
    MARBLE_CHECK_OK(prepare(program, *given, state));
  }
  std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(state.program, normalize::Options{});
  if (!seeded) {
    return mlir::failure();
  }
  measure.end("normalization", out->report_.measured);
  enter("exploration");
  MARBLE_CHECK_OK(saturate::explore(**seeded, request.withoutRules, out->report_));
  MARBLE_CHECK_OK(saturate::markZeroClasses(**seeded));
  const auto &counts = (*seeded)->driver->ruleCounts(); // reduction rules used on seeds and alternatives
  out->report_.trace.rules.insert(counts.begin(), counts.end());
  measure.end("exploration", out->report_.measured);
  enter("selection");
  state.seeded = std::move(*seeded);
  normalize::Queries &queries = *state.seeded->queries;
  state.dialect = &MarbleDialect::of(program->getContext());
  state.exact = std::make_unique<math::ExactExprs>(queries.context(), queries.formulas());
  if (math::ExactExprs *previous = state.dialect->setExact(state.exact.get()); previous != nullptr) {
    (void)state.dialect->setExact(previous); // another's arena stays; this compilation keeps none
    state.exact.reset();
    return reportInternalError(
        program.getLoc(), "claiming the compilation's exact arena",
        math::internal_error("A compilation's MLIR context must hold 0 other exact arenas, found 1").error());
  }
  math::ExactExprs &x = *state.exact;

  std::optional<TargetSet> targets = targetSetOf(state.program, x, queries, *given);
  std::optional<std::set<std::string, std::less<>>> logs = logParams(state.program, queries);
  std::optional<std::set<std::string, std::less<>>> sizes = sizeParams(state.program, queries);
  const mlir::FailureOr<bool> box =
      targets ? checkDomain(state.program, x, queries, *targets) : mlir::FailureOr<bool>(mlir::failure());
  if (!targets || !logs || !sizes || mlir::failed(box)) {
    return mlir::failure();
  }
  x.declare_size_params(*sizes);
  select::Combine combine{.exact = x, .queries = queries, .logParams = *logs, .model = model};
  construct::MatchContext match{
      .queries = queries, .build = *state.seeded->build, .exact = x, .fixed = targets->fixedNames()};
  combine.skylines.work.audit = request.auditFrontier;
  combine.boundSums = request.boundSums;
  select::Selector selector(*state.seeded, combine, match, *targets);
  // Count unfinished decisions by phase. Certification reports the limiting fields for each target in reportFrontier.
  const math::Context &ctx = queries.context();
  const std::uint64_t seededUndecided = ctx.uncollected_decision_stops() - state.uncollectedStopsBefore;
  if (request.exactSelection != compiler::ExactSelection::off) {
    selector.requestOffers();
  }
  const mlir::LogicalResult selected = selector.run();
  out->filter_ = FilterWork{.insertions = combine.skylines.work.insertions,
                            .looked = combine.skylines.work.looked,
                            .allPairs = combine.skylines.work.allPairs,
                            .ties = combine.skylines.work.ties,
                            .adopted = combine.skylines.work.adopted};
  state.matrixEntries = selector.matrixEntries();
  state.passes = selector.passes();
  // The frontiers' sizes: the labels the classes keep, and the product of each binary join's two inputs (an n-ary
  // node joins its children two at a time: its children's product would count combinations never made)
  for (const saturate::ClassId c : state.seeded->graph->classes()) {
    state.labels += selector.membersKept(c);
  }
  state.joinPairs = selector.joinPairs();
  if (const auto &fault = selector.fault()) {
    return reportInternalError(state.seeded->terms->here(), "selecting a candidate", *fault, model.name(),
                               selector.targets());
  }
  MARBLE_CHECK_OK(selected);
  auto &resolved = state.resolvedTargets = targets->listed(); // lowering's names, each size's found bounds put in
  MARBLE_CHECK_OK(resolveFound(program->getContext(), state, selector, resolved, request.lower, out->report_));
  mlir::FailureOr<select::Selector::Headlines> headlines = selector.headlines();
  if (mlir::failed(headlines) || headlines->alpha == nullptr) {
    return mlir::failure();
  }
  const std::uint64_t selectedUndecided =
      ctx.uncollected_decision_stops() - state.uncollectedStopsBefore - seededUndecided;
  out->report_.selectionNotFinished.assign(selector.unfinished().begin(), selector.unfinished().end());
  if (seededUndecided + selectedUndecided != 0) {
    for (const auto &remedy : ctx.decision_remedies_since(state.uncollectedStopsBefore))
      out->report_.selectionNotFinished.emplace_back("exact decision", "unresolved decision", remedy.advice());
    marble::sort(out->report_.selectionNotFinished);
  }
  // a host function's fault that a decision could only read as undecided (ExactExprs::host_fault): the compiler's
  const mlir::Location matrix = mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue().getLoc();
  const auto reportHostFault = [&] {
    return reportInternalError(matrix, "deciding an exact value", *x.host_fault(), model.name(), selector.targets());
  };
  if (x.host_fault()) {
    return reportHostFault();
  }
  const normalize::Terms &terms = *state.seeded->terms;
  const bool zero = reportZero(*state.seeded, *headlines, x, terms, request.strict, out->report_);
  const bool thinned = reportSelectionStops(*state.seeded, selector, terms, request.strict, out->report_);
  const bool seededStops =
      reportUndecided(seededUndecided, "before selection, in normalization and exploration", "selection",
                      "some candidates may be missing", terms, request.strict, out->report_);
  const bool selectedStops = reportUndecided(selectedUndecided, "in selection", "selection",
                                             "some candidates may be missing", terms, request.strict, out->report_);
  out->failed_ = out->failed_ || zero || thinned || seededStops || selectedStops;
  measure.end("selection", out->report_.measured);
  std::vector<const select::Realization *> writtenResults;
  if (request.lower) {
    enter("lowering");
    program->getContext()->getOrLoadDialect<circuit::CircuitDialect>();
    const std::uint64_t lowering = ctx.uncollected_decision_stops();
    out->module_ = mlir::ModuleOp::create(program.getLoc());
    // each headline's circuits, the least α's first; one set where the two coincide
    const bool one = headlines->cost == headlines->alpha;
    const std::string_view costMark = compiler::costHeadline(out->report_);
    std::vector<Lowering> lowerings;
    for (const auto &[headline, mark] :
         {std::pair(headlines->alpha, one ? compiler::kBothHeadlines : compiler::kLeastAlpha),
          std::pair(headlines->cost, costMark)}) {
      if (mark == costMark && one) {
        continue;
      }
      std::optional<const select::Values *> values = selector.values(headline);
      if (!values) {
        return mlir::failure();
      }
      lowerings.push_back(Lowering{.headline = &*headline,
                                   .values = *values,
                                   .mark = mark,
                                   .ladder = one                ? Ladder::both
                                             : mark == costMark ? Ladder::leastCost
                                                                : Ladder::leastAlpha});
    }
    const auto next = [&](llvm::ArrayRef<const select::Realization *> refused,
                          bool cost) -> mlir::FailureOr<std::optional<OnLadder>> {
      MARBLE_CHECK(result, selector.nextOnLadder(refused, cost));
      if (*result == nullptr) {
        return std::optional<OnLadder>();
      }
      std::optional<const select::Values *> values = selector.values(*result);
      if (!values) {
        return mlir::failure();
      }
      return std::optional(OnLadder{.result = &**result, .values = *values});
    };
    if (mlir::failed(lowerAll(*out->module_, *state.seeded->queries, x, resolved, lowerings, next, model,
                              request.strict, out->report_, out->circuits_, out->alphas_, out->circuitSites_,
                              out->angles_, writtenResults, out->failed_))) {
      return mlir::failure();
    }
    if (!request.frontier.empty() &&
        mlir::failed(lowerFrontier(selector, *headlines, request, state, resolved, model, *out->module_, out->report_,
                                   out->circuits_, out->alphas_, out->circuitSites_, out->angles_, writtenResults,
                                   out->failed_))) {
      return mlir::failure();
    }
    if (mlir::failed(mlir::verify(*out->module_))) { // a written circuit that fails to verify is a lowering bug
      return reportInternalError(
          matrix, "verifying the written circuits",
          math::internal_error("A written circuit must verify; the verifier's errors are above").error(), model.name(),
          selector.targets());
    }
    if (x.host_fault()) {
      return reportHostFault();
    }
    out->failed_ = reportUndecided(ctx.uncollected_decision_stops() - lowering, "in lowering", "lowering",
                                   "their safe branches were taken", terms, request.strict, out->report_) ||
                   out->failed_;
    if (finish && mlir::failed(finish(*out))) {
      return mlir::failure();
    }
    measure.end("lowering", out->report_.measured);
  }
  stage.reset(); // the report's stage has its own site (reportFrontier)
  // Only the file writer publishes written counts. A circuit built for simulation
  // still reports the selection prices and its as-built count claims.
  const llvm::ArrayRef<const select::Realization *> written =
      finish ? llvm::ArrayRef(writtenResults) : llvm::ArrayRef<const select::Realization *>{};
  std::vector<std::optional<math::XId>> certifiedLowerBounds;
  if (request.exactSelection != compiler::ExactSelection::off) {
    certifiedLowerBounds.resize(resolved.size());
  }
  std::optional<bool> blocked = reportFrontier(selector, *headlines, *logs, *box, x, *state.seeded->terms,
                                               request.strict, out->report_, written, certifiedLowerBounds);
  if (!blocked) {
    return mlir::failure();
  }
  if (x.host_fault()) {
    return reportHostFault();
  }
  out->failed_ = out->failed_ || *blocked;
  measure.end("reporting the frontier", out->report_.measured);
  if (finishReport) {
    MARBLE_CHECK_OK(finishReport(*out));
  }
  out->report_.work = out->work();
  if (request.exactSelection != compiler::ExactSelection::off) {
    MARBLE_CHECK_OK(
        selector.runExact(request.exactSelection, resolved, out->report_.exactSelection, certifiedLowerBounds));
  }
  // a development check's value the compilation read after the check (in builds with assertions: ApartTable.h)
  if (std::optional<std::string> leaked = math::detail::take_check_entry_read_outside()) {
    return reportInternalError(matrix, "reading what a development check made", math::internal_error(*leaked).error(),
                               model.name(), selector.targets());
  }
  return out;
}

} // namespace marble::compile
