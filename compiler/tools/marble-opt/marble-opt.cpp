// marble-opt: MLIR's opt driver with the builtin, func, marble and circuit dialects, MARBLE's passes and its test
// passes. MLIR's multithreading is off in every run, because a marble_math Context is single-threaded.
// --marble-domain="n >= 1, N >= 2" sets the program's domain before anything is parsed. The driver runs on a thread
// whose stack holds MLIR's recursion over the input's nesting (Support/DeepNesting.h), as the compiler's entry points
// do.

#include <cstdio>
#include <expected>
#include <format>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "common/DomainFlag.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Support/DeepNesting.h"
#include "marble/Transforms/Passes.h"
#include "marble/Transforms/TestPasses.h"

namespace {

std::expected<marble::math::Budget, std::string> readBudget(const llvm::cl::list<std::string> &settings) {
  marble::math::Budget budget;
  std::set<std::string_view> written;
  for (const auto &setting : settings) {
    const auto equal = setting.find('=');
    if (equal == std::string::npos || equal == 0) {
      return std::unexpected(std::format("--budget expects NAME=VALUE, got '{}'.", setting));
    }
    const auto name = std::string_view(setting).substr(0, equal);
    const marble::math::BudgetKnob *field = marble::math::find_budget_knob(name);
    if (!field) {
      if (auto removed = marble::math::removed_budget_option(name); !removed.empty()) {
        return std::unexpected(std::move(removed));
      }
      return std::unexpected(std::format("Unknown budget '{}'. See docs/REFUSALS.md for the budget names.", name));
    }
    if (!written.insert(name).second) {
      return std::unexpected(std::format("Budget '{}' was given twice. Give one --budget value for it.", name));
    }
    if (const auto set = marble::math::set_budget_knob(budget, *field, std::string_view(setting).substr(equal + 1));
        !set) {
      return std::unexpected("--budget " + set.error());
    }
  }
  return budget;
}

// MLIR's driver on the input of `inputName`, written to `outputName` (mlir::MlirOptMain's own steps, with the driver
// run on a thread whose stack holds the input's nesting); its exit status.
int runDriver(int argc, char **argv, const std::string &inputName, const std::string &outputName,
              mlir::DialectRegistry &registry) {
  const llvm::InitLLVM init(argc, argv);
  const mlir::MlirOptMainConfig config = mlir::MlirOptMainConfig::createFromCLOptions();
  if (config.shouldShowDialects() || config.shouldListPasses()) { // before any input is read
    return mlir::asMainReturnCode(
        mlir::MlirOptMain(llvm::outs(), llvm::MemoryBuffer::getMemBuffer(""), registry, config));
  }
  if (inputName == "-" && llvm::sys::Process::FileDescriptorIsDisplayed(fileno(stdin))) {
    llvm::errs() << "(processing input from stdin now, hit ctrl-c/ctrl-d to interrupt)\n";
  }
  std::string error;
  std::unique_ptr<llvm::MemoryBuffer> input = mlir::openInputFile(inputName, &error);
  if (!input) {
    llvm::errs() << error << "\n";
    return 1;
  }
  std::unique_ptr<llvm::ToolOutputFile> output = mlir::openOutputFile(outputName, &error);
  if (!output) {
    llvm::errs() << error << "\n";
    return 1;
  }
  const llvm::StringRef text = input->getBuffer();
  const std::string bufferName = input->getBufferIdentifier().str();
  mlir::LogicalResult result = mlir::failure();
  const std::expected<void, std::string> ran = marble::runOnStackForNesting(text, bufferName, [&] {
    marble::math::use_opt_budget_messages(); // this thread's messages, as marble-opt words them
    result = mlir::MlirOptMain(output->os(), std::move(input), registry, config);
  });
  if (!ran.has_value()) {
    llvm::errs() << ran.error();
    return 1;
  }
  if (mlir::failed(result)) {
    return 1;
  }
  output->keep();
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  marble::math::use_opt_budget_messages();
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  marble::registerMarbleDialect(registry);
  marble::registerCircuitDialect(registry);
  marble::registerMarblePasses();
  marble::registerTestPasses();

  const llvm::cl::opt<std::string> domainText(
      "marble-domain", llvm::cl::desc("The program's domain, as minima: \"n >= 1, N >= 2\""), llvm::cl::init(""));

  const llvm::cl::list<std::string> settings("budget",
                                             llvm::cl::desc("Set a compiler budget (repeatable, see docs/REFUSALS.md)"),
                                             llvm::cl::value_desc("NAME=VALUE"));

  std::string disableThreading = "--mlir-disable-threading";
  std::vector<char *> args(argv, argv + argc);
  args.push_back(disableThreading.data());
  const int count = static_cast<int>(args.size());

  auto [input, output] = mlir::registerAndParseCLIOptions(count, args.data(), "marble-opt", registry);
  std::expected<marble::math::Domain, std::string> domain = marble::tools::domainFlag(domainText.getValue());
  if (!domain.has_value()) {
    llvm::errs() << "marble-opt: " << domain.error() << "\n";
    return 1;
  }
  const auto budget = readBudget(settings);
  if (!budget) {
    llvm::errs() << "marble-opt: " << budget.error() << "\n";
    return 1;
  }
  marble::registerMarbleDomain(registry, *std::move(domain), *budget);
  return runDriver(count, args.data(), input, output, registry);
}
