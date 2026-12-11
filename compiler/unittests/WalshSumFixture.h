#pragma once

// The Walsh-sum class's tests' fixture (WalshSumDiagonal.h): programs of one weight on
// Range m, the diagonal's circuit simulated and its α checked against the transform of the weight.

#include <bit>
#include <cmath>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {

using Point = std::map<std::string, std::int64_t>;

inline std::string program(const std::string &weight, const std::string &shape, const std::string &decls = "",
                           const std::string &domain = "n >= 1") {
  return R"mb(marble.program ")mb" + domain + R"mb(" {
    )mb" +
         decls + R"mb(
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * )mb" +
         weight + R"mb(">) : !marble.matrix<[)mb" + shape + "], [" + shape + R"mb(]>
    marble.return %0 : !marble.matrix<[)mb" +
         shape + "], [" + shape + R"mb(]>
  })mb";
}

inline constexpr const char *kWalsh = "diagonal⟨Walsh sum⟩";

class WalshSumTest : public CompileFixture {
protected:
  // the class's own circuit: a product weight, (Σ bits)², is also the product of two Walsh sums (the rule
  // `diagonal factors`), which ties or beats the one transform; these tests are the transform's
  WalshSumTest() {
    withoutRules_.insert({"side cut", "bitwise brackets", "scale extraction", "diagonal factors", "scale split",
                          "Kronecker split", "image extraction"});
  }
  // The diagonal t on Range m, every column simulated (or `columns`), headline and α checked.
  void expectWalsh(const std::string &text, const Point &point, std::int64_t m,
                   const std::function<double(std::int64_t)> &t, double alpha,
                   const std::vector<std::uint64_t> &columns = {}, bool chosen = true) {
    expectEncodesAt(
        text, point, {m}, {m},
        [t](const Value &row, const Value &col) -> std::complex<double> { return row == col ? t(row[0]) : 0.0; },
        columns);
    if (chosen) {
      EXPECT_EQ(headline(text, point), kWalsh) << text;
    }
    Request request;
    request.lower = false;
    std::map<std::string, std::string> target;
    for (const auto &[name, value] : point) {
      target.emplace(name, std::to_string(value));
    }
    request.targets.push_back(std::move(target));
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    ASSERT_TRUE(c.has_value()) << diagnostics_;
    ASSERT_FALSE((*c)->report().frontier.empty()) << diagnostics_;
    EXPECT_NEAR(reportDecimal((*c)->report().frontier.front().alpha.decimal.front()), alpha,
                1e-9 * std::max(1.0, alpha));
  }
};

// Σ_T |ĝ_T| of t on `bits` bits, by the transform: ĝ_T = 2^−bits Σ_x t(x)·(−1)^popcount(x ∧ T).
inline double walshNorm(const std::function<double(std::int64_t)> &t, unsigned bits) {
  const std::int64_t size = pow2(bits);
  double total = 0;
  for (std::int64_t mask = 0; mask < size; ++mask) {
    double sum = 0;
    for (std::int64_t x = 0; x < size; ++x) {
      sum += std::popcount(static_cast<std::uint64_t>(x) & static_cast<std::uint64_t>(mask)) % 2 == 0 ? t(x) : -t(x);
    }
    total += std::abs(sum / static_cast<double>(size));
  }
  return total;
}

// ⟦w₀⟧ + ⟦w₁⟧ + …, one sum of the weights.
inline std::string chainOf(const std::vector<std::string> &weights, const std::string &shape,
                           const std::string &domain) {
  const std::string type = "!marble.matrix<[" + shape + "], [" + shape + "]>";
  std::string text = "marble.program \"" + domain + "\" {\n";
  std::string operands;
  std::string types;
  for (std::size_t k = 0; k < weights.size(); ++k) {
    text += "  %" + std::to_string(k) + " = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j] * " + weights[k] +
            "\">) : " + type + "\n";
    operands += (k > 0 ? ", %" : "%") + std::to_string(k);
    types += (k > 0 ? ", " : "") + type;
  }
  const std::string last = "%" + std::to_string(weights.size());
  text += "  " + last + " = marble.add " + operands + " : (" + types + ") -> " + type + "\n";
  return text + "  marble.return " + last + " : " + type + "\n}";
}

// ⊕_a (⟦w⟧ + ⟦a + 1⟧), `depth` times over (a, b, c), the weight w under that many selections and the sum's: depth + 1
// controls.
inline std::string blocksOf(const std::string &weight, unsigned depth, const std::string &domain) {
  const std::string base = "!marble.matrix<[\"2 ^ n\"], [\"2 ^ n\"]>";
  const std::vector<std::string> names{"a", "b", "c"};
  std::string shapes;
  for (unsigned k = 0; k < depth; ++k) {
    shapes += "\"2\", ";
  }
  const std::string outer = "!marble.matrix<[" + shapes + "\"2 ^ n\"], [" + shapes + "\"2 ^ n\"]>";
  std::string offset = "1";
  for (unsigned k = 0; k < depth; ++k) {
    offset += " + $" + names[k];
  }
  std::string text = "marble.program \"" + domain + "\" {\n";
  for (unsigned k = 0; k < depth; ++k) {
    text += "    %d" + std::to_string(k) + " = marble.dsum \"" + names[k] + "\" : !marble.shape<[\"2\"]> {\n";
  }
  text += "    %w = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j] * " + weight + "\">) : " + base +
          "\n    %s = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j] * (" + offset + ")\">) : " + base +
          "\n    %t = marble.add %w, %s : (" + base + ", " + base + ") -> " + base + "\n";
  std::string inner = "%t";
  std::string innerType = base;
  for (unsigned k = depth; k-- > 0;) {
    std::string shape; // the result of the dsum k has depth − k selections before the register
    for (unsigned j = k; j < depth; ++j) {
      shape += "\"2\", ";
    }
    const std::string full = "!marble.matrix<[" + shape + "\"2 ^ n\"], [" + shape + "\"2 ^ n\"]>";
    text += "    marble.yield " + inner + " : " + innerType + "\n  } : " + full + "\n";
    inner = "%d" + std::to_string(k);
    innerType = full;
  }
  return text + "  marble.return " + inner + " : " + outer + "\n}";
}

// The kinetic energy's shape: K components of n − 1 bits each, in n, the parameter's bits.
inline const std::string kKinetic = "0.5 * (sum $1 : Range 2. ($j div 2 ^ (n * $1) mod 2 ^ (n - 1)) ^ 2)";

// The n bits of x from a, as a number: (x div 2^a) mod 2^n.
inline double field(std::int64_t x, std::int64_t a, std::int64_t n) {
  return static_cast<double>(shr(x, static_cast<unsigned>(a)) % pow2(n));
}

inline double component(std::int64_t x, std::int64_t k, std::int64_t n) { return field(x, n * k, n - 1); }

inline const auto kBit = [](std::int64_t x, std::int64_t k) { return field(x, k, 1); };

} // namespace marble::compile::testing
