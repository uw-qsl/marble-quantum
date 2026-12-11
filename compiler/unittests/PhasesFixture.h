#pragma once

// Two-phase assembly's tests (PhasesTest.cpp, PhasesPlacementTest.cpp): programs of a 1D periodic assembly G·D·Gᵀ,
// D = [e.1 = f.1]·Φ(e)·k, and their assembled matrices.
//
// The moduli of the fields: a field `if B then E₁ else E₀` is also the sum E₀ + (E₁ − E₀)·[B] (a conditional is the sum
// of its branches under its condition), which selection builds from brackets at α ∝ |E₀| + |E₁ − E₀|. The phases' α is
// ∝ max(|E₁|, |E₀|): the smaller where the moduli differ in sign (3 and −1: 3 against 5), the same where they share one
// (3 and 1), and then the sum, the cheaper of the two, is the head. The tests of the phases' own reading and circuits
// use moduli of opposite signs; TiesWithTheSumWhereTheModuliShareASign holds the tie.

#include <format>

#include "CompileFixture.h"

namespace marble::compile::testing {

class PhasesTest : public CompileFixture {
protected:
  compiler::ResultReport head(const std::string &text, const std::map<std::string, std::string> &target) {
    return headAt(text, {target});
  }
  compiler::ResultReport headAt(const std::string &text, const std::vector<std::map<std::string, std::string>> &at) {
    Request request;
    request.lower = false;
    request.targets = at;
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return noResult();
    }
    return (*c)->report().frontier.front();
  }
  // Every result of the frontier at one target, the head first.
  std::vector<compiler::ResultReport> frontier(const std::string &text,
                                               const std::map<std::string, std::string> &target) {
    Request request;
    request.lower = false;
    request.targets = {target};
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier;
  }
};

inline bool hasPhases(const compiler::ResultReport &h) { return h.realization.find("phases") != std::string::npos; }

// The 1D periodic assembly on m elements of a c-node element k (c × c, row-major entries), each scaled by `field` (a
// formula in the element $i.1 or $j.1), and `extra` added to the product (a term of the same type, `%sum`'s operand).
inline std::string line(const std::string &field, const std::string &k, int c = 2, const std::string &extra = "") {
  const std::string g = std::format(R"(!marble.matrix<["m"], ["m", "{}"]>)", c);
  const std::string d = std::format(R"(!marble.matrix<["m", "{}"], ["m", "{}"]>)", c, c);
  const std::string gt = std::format(R"(!marble.matrix<["m", "{}"], ["m"]>)", c);
  const std::string out = R"(!marble.matrix<["m"], ["m"]>)";
  std::string text = std::format(R"mb(marble.program "m >= 3" {{
    marble.table @k : scalar ["{}", "{}"] = [{}]
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == ($j.1 + $j.2) mod m]">) : {}
    %1 = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * ({}) * @k{{$i.2, $j.2}}">) : {}
    %2 = marble.adjoint %0 : {} -> {}
    %3 = marble.matmul %0, %1, %2 : ({}, {}, {}) -> {}
)mb",
                                 c, c, k, g, field, d, g, gt, g, d, gt, out);
  if (extra.empty()) {
    return text + std::format("    marble.return %3 : {}\n  }}", out);
  }
  return text + std::format(R"mb(    %4 = marble.comp "i", "j" (#marble.scalar<"{}">) : {}
    %5 = marble.add %3, %4 : ({}, {}) -> {}
    marble.return %5 : {}
  }})mb",
                            extra, out, out, out, out, out);
}

inline const std::string kLaplacian = R"("1", "-1", "-1", "1")";

// Σ_e E(e)·k[a][b] at the nodes (e + a, e + b) mod m, k c × c.
inline Matrix assembled1D(std::int64_t m, const std::function<double(std::int64_t)> &modulus,
                          const std::vector<double> &k) {
  const auto c = static_cast<std::int64_t>(std::llround(std::sqrt(static_cast<double>(k.size()))));
  return [=](const Value &i, const Value &j) -> std::complex<double> {
    double sum = 0;
    for (std::int64_t e = 0; e < m; ++e) {
      for (std::int64_t a = 0; a < c; ++a) {
        for (std::int64_t b = 0; b < c; ++b) {
          if (i[0] == (e + a) % m && j[0] == (e + b) % m) {
            sum += modulus(e) * k[static_cast<std::size_t>(a * c + b)];
          }
        }
      }
    }
    return sum;
  };
}

} // namespace marble::compile::testing
