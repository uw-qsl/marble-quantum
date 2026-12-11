#pragma once

// The fixture of the compression tests: the headline of a case compiled (lowering off), a case compiled and checked
// to be a compression at σ₁ and simulated against its matrix, and a circuit's deviation from a given matrix.

#include "CompressionCase.h"
#include "ReportText.h"

namespace marble::compile::testing {

class CompressionFixture : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, const std::map<std::string, std::string> &target = {}) {
    Request request;
    request.lower = false;
    request.targets.push_back(target);
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return noResult();
    }
    return (*c)->report().frontier.front();
  }
  // Whether a result of the frontier is a realization containing `part`.
  bool onFrontier(const std::string &text, const std::string &part) {
    Request request;
    request.lower = false;
    request.targets.emplace_back();
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return false;
    }
    return std::ranges::any_of((*c)->report().frontier, [&](const compiler::ResultReport &r) {
      return r.realization.find(part) != std::string::npos;
    });
  }

  // The case compiled: its headline a compression with `detail`, at σ₁ (the oracle's, to the report's ten digits),
  // simulated on every column against a0 + c·I, its lemma counted.
  compiler::ResultReport expectCompressed(const Case &k, const std::string &detail) {
    const compiler::ResultReport h = head(k.text());
    EXPECT_EQ(h.realization, "compression⟨" + detail + "⟩") << k.text();
    const double sigma = k.sigma1();
    EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), sigma, 1e-8 * sigma) << h.realization;
    EXPECT_TRUE(countsExactAtEverySize(h));
    EXPECT_TRUE(h.efficient);
    expectEncodesAt(k.text(), {}, k.extents, k.extents,
                    [&](const Value &r, const Value &c) -> std::complex<double> { return k.at(r, c); });
    return h;
  }

  // The largest |α·block − matrix| of the headline's circuit over the stored entries and 0 on padding.
  double deviation(const std::string &text, const std::vector<std::int64_t> &extents, const Matrix &matrix,
                   const std::map<std::string, std::string> &target = {}) {
    Request request;
    request.targets.push_back(target);
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->failed()) {
      ADD_FAILURE() << diagnostics_;
      return 1e9;
    }
    circuit::CircuitOp circuit;
    double alpha = 0;
    if (const ::testing::AssertionResult found = headlineAt(**c, 0, circuit, alpha); !found) {
      ADD_FAILURE() << found.message();
      return 1e9;
    }
    std::expected<circuit::Block, std::string> block = circuit::simulate(circuit, {});
    EXPECT_TRUE(block.has_value());
    if (!block) {
      return 1e9;
    }
    double worst = 0;
    for (std::uint64_t i = 0; i < block->rows; ++i) {
      for (std::uint64_t j = 0; j < block->cols; ++j) {
        const std::optional<Value> row = decode(i, extents);
        const std::optional<Value> col = decode(j, extents);
        const std::complex<double> want = row && col ? matrix(*row, *col) : 0.0;
        worst = std::max(worst, std::abs(alpha * block->at(i, j) - want));
      }
    }
    return worst;
  }
};

} // namespace marble::compile::testing
