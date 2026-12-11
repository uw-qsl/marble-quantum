// The compilation as the bindings and marblec call it (Entry.h): the program read and verified, the request turned into
// compile::Request (the Cartesian product of the targets), compile::compile run, the report written as JSON and each
// circuit given its files' names (CircuitFiles.h).

#include <algorithm>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <string_view>
#include <tuple>

#include "CircuitFiles.h"
#include "Compilation.h"
#include "Compile/Targets.h"
#include "Construct/Construction.h"
#include "Select/CostModel.h"
#include "marble/Circuit/Simulate.h"
#include "marble/compiler/Compile.h"
#include "marble/compiler/Entry.h"
#include "marble/compiler/Report.h"
#include "marble/math/Measure.h"
#include "marble/math/Sorting.h"

namespace marble::compiler {
namespace {

// The target sizes: each parameter's values, each once by value (2 and 02 are one size, written 2), in the order
// given, and their product. Each size is charged to the compilation's meter before it is read, and each target before
// it is made: k parameters of m sizes make m^k targets, which the compilation's budget and its watcher bound as they
// bound the rest of its work. The repeated sizes are found by sorting, not by a search per size.
std::expected<std::vector<std::map<std::string, std::string>>, std::string>
product(const CompileRequest &request, const math::Budget &budget, const math::Context &meter) {
  const math::MeterSite site(meter, {.stage = "reading the target sizes"});
  const auto charge = [&](std::uint64_t ops, std::string_view what) -> std::expected<void, std::string> {
    std::expected<void, math::Error> spent = meter.spend_ops(math::SaturatingCount(ops), what);
    if (!spent.has_value()) {
      return std::unexpected(std::move(spent.error().message));
    }
    return {};
  };
  std::vector<std::map<std::string, std::string>> out = {{}};
  for (const auto &[name, values] : request.targets) {
    if (values.empty()) {
      return std::unexpected(std::format(
          "the parameter {} has no target size. Supply at least one size with --target (-p in marblec)", name));
    }
    std::vector<math::Integer> sizes;
    sizes.reserve(values.size());
    for (const std::string &value : values) {
      if (std::expected<void, std::string> charged = charge(1, "a target size"); !charged.has_value()) {
        return std::unexpected(std::move(charged.error()));
      }
      std::expected<math::Integer, std::string> size = compile::targetSize(name, value, budget);
      if (!size.has_value()) {
        return std::unexpected(size.error());
      }
      sizes.push_back(*std::move(size));
    }
    // The sizes' positions by value, the first of equal sizes first: each later one of them is a repeat.
    std::vector<std::size_t> byValue(sizes.size());
    std::ranges::iota(byValue, std::size_t{0});
    marble::sort(byValue, [&](std::size_t a, std::size_t b) { return std::tie(sizes[a], a) < std::tie(sizes[b], b); });
    std::vector<bool> repeated(sizes.size(), false);
    for (std::size_t k = 1; k < byValue.size(); ++k) {
      repeated[byValue[k]] = sizes[byValue[k]] == sizes[byValue[k - 1]];
    }
    std::vector<std::map<std::string, std::string>> next;
    for (const auto &partial : out) {
      for (std::size_t k = 0; k < sizes.size(); ++k) {
        if (repeated[k]) {
          continue;
        }
        if (std::expected<void, std::string> charged = charge(partial.size() + 1, "a target"); !charged.has_value()) {
          return std::unexpected(std::move(charged.error()));
        }
        next.push_back(partial);
        next.back()[name] = sizes[k].text();
      }
    }
    out = std::move(next);
  }
  return out;
}

// The measure build's first stage (Compile/StageMeasure.h), before the pipeline's own: reading and verifying the
// program, its count from `countAtStart`, its steps all that the compilation's Context charged so far. None in every
// other build.
std::optional<MeasuredStage> readingMeasured(ProgramOp root, std::uint64_t countAtStart) {
  if constexpr (!math::kCompilerCounts) {
    return std::nullopt;
  }
  return MeasuredStage{.stage = "reading and verifying the program",
                       .count = math::compiler_count() - countAtStart,
                       .steps = MarbleDialect::of(root->getContext()).math().work_spent()};
}

// The report as JSON, each circuit written with its files' names (detail::circuitFiles; none for a refusal, which
// writes none), the measure build's reading stage first among its stages.
std::string namedReport(Report report, const std::optional<MeasuredStage> &reading) {
  if (reading.has_value()) {
    report.measured.insert(report.measured.begin(), *reading);
  }
  const std::vector<std::optional<detail::CircuitFiles>> files = detail::circuitFiles(report);
  for (std::size_t i = 0; i < report.circuits.size(); ++i) {
    if (CircuitReport &circuit = report.circuits[i]; files[i] && !circuit.refusal.has_value()) {
      circuit.file = files[i]->circuit;
      circuit.unitaryFile = files[i]->unitary;
    }
  }
  return toJson(report);
}

// The request as the pipeline reads it.
marble::compile::Request pipelineRequest(const CompileRequest &request,
                                         std::vector<std::map<std::string, std::string>> targets) {
  return marble::compile::Request{.targets = std::move(targets),
                                  .consts = request.consts,
                                  .strict = request.strict,
                                  .exploratory = request.exploratory,
                                  .lower = request.lower,
                                  .frontier = request.frontier,
                                  .auditFrontier = false,
                                  .boundSums = request.boundSums,
                                  .cost = request.cost,
                                  .withoutRules = {request.withoutRules.begin(), request.withoutRules.end()},
                                  .exactSelection = request.exactSelection};
}

} // namespace

std::vector<std::string> explorationRuleNames() { return marble::compile::explorationRuleNames(); }

std::vector<std::string> construction_names() { return construct::constructionNames(); }

std::expected<CostModelInfo, std::string> costModel(std::string_view name, const math::Budget &budget) {
  std::expected<select::CostModel, std::string> model = select::CostModel::parse(name, budget);
  if (!model.has_value()) {
    return std::unexpected(model.error());
  }
  const auto text = [](const auto &n) { return n.transform([](const auto &v) { return v.text(); }); };
  return CostModelInfo{.name = model->name(),
                       .epsilon = text(model->epsilon()),
                       .measure = model->measure(),
                       .headline = model->headline(),
                       .rotationT = text(model->rotationT()),
                       .rotationCliffords = text(model->rotationCliffords())};
}

std::string familySizeNote(std::size_t targetCount, const std::map<std::string, std::string> &leastRequestedSizes) {
  if (targetCount < 2) {
    return {};
  }
  std::string domain;
  for (const auto &[name, value] : leastRequestedSizes) {
    domain += std::format("{}{} >= {}", domain.empty() ? "" : ", ", name, value);
  }
  return std::format("Compiled as one family for {}. A size compiled alone can get a smaller alpha or a stronger "
                     "certificate.",
                     domain);
}

std::expected<CompileResult, std::string> compile(std::string_view text, const CompileRequest &request,
                                                  const math::Budget &budget) {
  return detail::onStackForNesting(text, [&]() -> std::expected<CompileResult, std::string> {
    const std::uint64_t countAtStart = math::compiler_count();
    detail::Compilation compilation(budget, request.cost);
    auto targets = product(request, budget, compilation.math());
    if (!targets.has_value()) {
      return std::unexpected(targets.error());
    }
    const std::expected<ProgramOp, std::string> program = compilation.read(text);
    if (!program.has_value()) {
      return std::unexpected(program.error());
    }
    const ProgramOp root = *program; // NOLINT(bugprone-unchecked-optional-access): checked above
    const std::optional<MeasuredStage> reading = readingMeasured(root, countAtStart);
    const mlir::FailureOr<marble::compile::Output> output =
        marble::compile::compile(root, pipelineRequest(request, *targets));
    if (mlir::failed(output)) {
      return std::unexpected(compilation.failure());
    }
    const marble::compile::Output &done = *output; // NOLINT(bugprone-unchecked-optional-access): checked above
    CompileResult result;
    const std::vector<std::optional<detail::CircuitFiles>> files = detail::circuitFiles(done.report);
    result.report = namedReport(done.report, reading);
    result.familySizeNote = familySizeNote(done.report.targets.size(), done.report.leastRequestedSizes);
    for (std::size_t i = 0; i < done.report.circuits.size(); ++i) {
      if (!done.qasm[i].empty() && files[i]) {
        result.files.emplace_back(files[i]->circuit, done.qasm[i]);
        result.files.emplace_back(files[i]->unitary, done.unitary[i]);
      }
    }
    result.diagnostics = compilation.collected();
    result.failed = done.failed;
    return result;
  });
}

namespace {

// The compilation, and `run` on each target's circuit while the compilation lives (its angles are read then): each
// target's run, "no circuit was written" where none was.
template <typename Out, typename Run>
std::expected<std::pair<Simulated, std::vector<Out>>, std::string>
simulated(std::string_view text, const CompileRequest &request, const math::Budget &budget, const Run &run) {
  return detail::onStackForNesting(text, [&]() -> std::expected<std::pair<Simulated, std::vector<Out>>, std::string> {
    const std::uint64_t countAtStart = math::compiler_count();
    detail::Compilation compilation(budget, request.cost);
    auto targets = product(request, budget, compilation.math());
    if (!targets.has_value()) {
      return std::unexpected(targets.error());
    }
    const std::expected<ProgramOp, std::string> program = compilation.read(text);
    if (!program.has_value()) {
      return std::unexpected(program.error());
    }
    const ProgramOp root = *program; // NOLINT(bugprone-unchecked-optional-access): checked above
    const std::optional<MeasuredStage> reading = readingMeasured(root, countAtStart);
    mlir::FailureOr<std::unique_ptr<marble::compile::Compiled>> compiled =
        marble::compile::compileCircuits(root, pipelineRequest(request, *targets));
    if (mlir::failed(compiled)) {
      return std::unexpected(compilation.failure());
    }
    const marble::compile::Compiled &held = **compiled; // NOLINT(bugprone-unchecked-optional-access): checked
    Simulated result;
    result.report = namedReport(held.report(), reading);
    std::vector<Out> runs;
    for (const circuit::CircuitOp circuit : held.circuits()) {
      Out &out = runs.emplace_back();
      if (!circuit) {
        out.error = "no circuit was written";
        continue;
      }
      run(circuit, out);
    }
    // a size with no circuit gets its entry; the frontier's results (CompileRequest::frontier) follow the
    // headlines'
    runs.resize(std::max(runs.size(), targets->size()));
    result.diagnostics = compilation.collected();
    result.failed = held.failed();
    return std::pair(std::move(result), std::move(runs));
  });
}

} // namespace

std::expected<Simulated, std::string> simulate(std::string_view text, const CompileRequest &request,
                                               const math::Budget &budget) {
  auto done = simulated<SimulatedBlock>(text, request, budget, [](circuit::CircuitOp circuit, SimulatedBlock &out) {
    std::expected<circuit::Block, std::string> block = circuit::simulate(circuit);
    if (!block.has_value()) {
      out.error = std::move(block.error());
      return;
    }
    out.rows = block->rows;
    out.cols = block->cols;
    out.entries = std::move(block->entries);
    out.writes = block->writes;
  });
  if (!done.has_value()) {
    return std::unexpected(done.error());
  }
  done->first.blocks = std::move(done->second);
  return std::move(done->first);
}

std::expected<std::pair<Simulated, std::vector<SimulatedColumns>>, std::string>
simulateColumns(std::string_view text, const CompileRequest &request, const std::vector<math::Integer> &columns,
                const math::Budget &budget, std::uint64_t support) {
  return simulated<SimulatedColumns>(text, request, budget, [&](circuit::CircuitOp circuit, SimulatedColumns &out) {
    std::expected<circuit::Columns, std::string> run = circuit::simulateColumns(circuit, columns, support);
    if (!run.has_value()) {
      out.error = std::move(run.error());
      return;
    }
    out.rowWidth = run->rowWidth;
    out.colWidth = run->colWidth;
    out.nonzeros = std::move(run->nonzeros);
    out.writes = run->writes;
  });
}

} // namespace marble::compiler
