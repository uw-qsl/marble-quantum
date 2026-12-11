#pragma once

// The σ₁ certificate's tests (CertifyTest.cpp, CertifyCharactersTest.cpp, ...): a program compiled at the sizes of one
// parameter, its report's results.

#include "CompileFixture.h"

namespace marble::compile::testing {

class CertifyFixture : public CompileFixture {
protected:
  // The headline's report at each n of `sizes` (one compilation, lowering off).
  std::vector<compiler::ResultReport> heads(const std::string &text, const std::vector<std::int64_t> &sizes,
                                            const std::string &name = "n") {
    Request request;
    request.lower = false;
    for (const std::int64_t n : sizes) {
      request.targets.push_back({{name, std::to_string(n)}});
    }
    if (sizes.empty()) {
      request.targets.emplace_back(); // a program of no parameter: one target
    }
    std::optional<std::unique_ptr<Compiled>> compiled = compile(text, request);
    if (!compiled.has_value() || (*compiled)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*compiled)->report().frontier;
  }
};

} // namespace marble::compile::testing
