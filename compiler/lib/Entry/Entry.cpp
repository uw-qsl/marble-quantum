#include "marble/compiler/Entry.h"

#include "Compilation.h"
#include "Compile/Targets.h"

#include <algorithm>
#include <format>
#include <memory>
#include <string>

#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Dialect/Marble/MarbleTypes.h"
#include "marble/Transforms/Obligations.h"
#include "marble/Transforms/Passes.h"
#include "marble/Transforms/Programs.h"
#include "marble/math/Domain.h"
#include "marble/math/Formula.h"
#include "marble/math/Integer.h"

namespace marble::compiler {
namespace {

using detail::Compilation;

// The program read, `prepare`d (its result an error message, or nothing), then compiled by the passes `fill` adds, on a
// thread whose stack holds the text's nesting (detail::onStackForNesting).
template <class Prepare, class Fill>
std::expected<std::string, std::string> compiled(std::string_view text, const math::Budget &budget, Prepare &&prepare,
                                                 Fill &&fill) {
  return detail::onStackForNesting(text, [&] {
    Compilation compilation(budget);
    return compilation.read(text).and_then(std::forward<Prepare>(prepare)).and_then([&] {
      return compilation.run(std::forward<Fill>(fill));
    });
  });
}

std::expected<void, std::string> asWritten(ProgramOp) { return {}; }

void unfolded(mlir::PassManager &passes) { passes.addNestedPass<ProgramOp>(createMarbleUnfold()); }
void normalized(mlir::PassManager &passes) {
  unfolded(passes);
  passes.addNestedPass<ProgramOp>(createMarbleNormalize());
}
void normalChecked(mlir::PassManager &passes) {
  passes.addNestedPass<ProgramOp>(createMarbleVerifyNormal());
  passes.addNestedPass<ProgramOp>(createMarblePieces());
}

// The program's domain with each target's least size as its parameter's minimum. A target names a parameter of the
// program (its domain names every one) and is a natural number in decimal digits, read under the compilation's budget
// as an integer, so spellings such as "6/2" or "-0" are refused.
std::expected<void, std::string> cut(ProgramOp program, const std::map<std::string, std::string> &minima) {
  std::vector<std::pair<std::string, math::Integer>> targets;
  for (const auto &[name, least] : minima) {
    std::expected<math::Integer, std::string> value =
        compile::targetSize(name, least, MarbleDialect::of(program->getContext()).getBudget());
    if (!value.has_value()) {
      return std::unexpected(value.error());
    }
    targets.emplace_back(name, *std::move(value));
  }
  return cutDomain(program, targets);
}

} // namespace

std::expected<std::string, std::string> verify(std::string_view text, const math::Budget &budget) {
  return compiled(text, budget, asWritten, [](mlir::PassManager &) {});
}

std::expected<std::string, std::string> unfold(std::string_view text, const math::Budget &budget) {
  return compiled(text, budget, asWritten, unfolded);
}

std::expected<std::string, std::string>
normalize(std::string_view text, const std::map<std::string, std::string> &minima, const math::Budget &budget) {
  return compiled(text, budget, [&](ProgramOp program) { return cut(program, minima); }, normalized);
}

std::expected<std::string, std::string> check_normal(std::string_view text, const math::Budget &budget) {
  return compiled(text, budget, asWritten, normalChecked);
}

std::vector<std::string> rules() { return normalizationRules(); }

std::expected<ObligationsResult, std::string> obligations(std::string_view text, const ObligationsRequest &request,
                                                          const math::Budget &budget) {
  return detail::onStackForNesting(text, [&] {
    Compilation compilation(budget);
    return compilation.read(text).and_then([&](ProgramOp program) -> std::expected<ObligationsResult, std::string> {
      const auto consts = obligations::parseConsts(*program->getContext(), request.consts);
      if (!consts.has_value()) {
        return std::unexpected(consts.error());
      }
      const mlir::FailureOr<obligations::Checked> checked = obligations::check(
          program, obligations::Options{.data = request.data, .consts = *consts},
          obligations::Policy{
              .strict = request.strict, .exploratory = request.exploratory, .compile = request.compile});
      if (mlir::failed(checked)) {
        return std::unexpected(compilation.failure("checking obligations"));
      }
      return ObligationsResult{
          .report = checked->report, .diagnostics = compilation.collected(), .failed = checked->failed};
    });
  });
}

std::expected<Applied, std::string> apply_rule(std::string_view text, std::string_view rule, const math::Budget &budget,
                                               std::size_t occurrence) {
  return detail::onStackForNesting(text, [&] {
    Compilation compilation(budget);
    std::uint64_t applied = 0;
    const auto once = [&](ProgramOp program) -> mlir::LogicalResult {
      const mlir::FailureOr<std::uint64_t> count = applyRule(program, rule, occurrence);
      applied = mlir::succeeded(count) ? *count : 0; // NOLINT(bugprone-unchecked-optional-access): asked succeeded()
      return mlir::failure(mlir::failed(count));
    };
    return compilation.read(text)
        .and_then([&](ProgramOp) { return compilation.run(unfolded, once); })
        .transform([&](std::string out) { return Applied{.text = std::move(out), .applied = applied}; });
  });
}

} // namespace marble::compiler
