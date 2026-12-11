#pragma once

#include "CompileFixture.h"
#include "Normalize/Transfer.h"
#include "RuleExamples.h"
#include "RulePriceChecks.h"
#include "Transforms/Flatten.h"
#include "marble/Dialect/Marble/MarbleOps.h"

namespace marble::normalize::testing {

class RulePriceFixture : public compile::testing::CompileFixture, public ::testing::WithParamInterface<RegisteredRule> {
protected:
  using Prices = RulePriceChecks::Prices;
  void prices(Terms &terms, TermId subject, ProgramOp prototype, Prices &points) {
    mlir::OwningOpRef<ProgramOp> program = mlir::cast<ProgramOp>(prototype->clone());
    const auto result = exportTerm(terms, subject, *program, KroneckerGroups::asWritten);
    program->getBody().front().getTerminator()->setOperand(0, result);
    ASSERT_TRUE(mlir::succeeded(marble::detail::flattenMatrixOperands(*program)));
    std::string source;
    llvm::raw_string_ostream stream(source);
    (*program)->print(stream);
    compile::Request request;
    request.lower = false;
    request.targets.push_back({{"n", "1"}});
    auto compiled = compile(source, request);
    ASSERT_TRUE(mlir::succeeded(compiled)) << diagnostics_ << source;
    // An input outside an obligation still has an exact value under the published convention.
    // Compare the default verdict as well as the prices when that convention is allowed.
    if ((*compiled)->failed()) {
      points.insert("default compilation declined");
      request.exploratory = true;
      compiled = compile(source, request);
      ASSERT_TRUE(mlir::succeeded(compiled)) << diagnostics_ << source;
    }
    ASSERT_FALSE((*compiled)->failed()) << diagnostics_ << source;
    ASSERT_FALSE((*compiled)->report().explorationStopped);
    ASSERT_FALSE((*compiled)->report().frontier.empty()) << source << "\n" << compiler::toJson((*compiled)->report());
    for (const auto &point : (*compiled)->report().frontier) {
      points.insert(std::format("efficient={} alpha={} T={} R={} qubits={} gates={} counts={}", point.efficient,
                                point.alpha.at.front(), point.t.at.front(), point.r.at.front(), point.qubits.at.front(),
                                point.gates.at.front(), point.countsAre.front()));
    }
  }
};

// Each executable supplies the list whose production registry it links.
class ApplicableSpellings : public RulePriceFixture {};

} // namespace marble::normalize::testing
