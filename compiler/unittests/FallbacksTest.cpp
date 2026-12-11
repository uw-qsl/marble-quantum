// The fallback and the entry loader: the per-value loader
// is the one fallback, multiplexing over what its value reads; the entry loader is a construction over a diagonal that
// its loading class builds, or the fallback, generated only for a piece nothing else builds.

#include <cmath>

#include "CompileFixture.h"

namespace marble::compile::testing {
namespace {

class FallbacksTest : public CompileFixture {
protected:
  // The report of `text` at L = `l`, lowering off.
  compiler::Report reportAt(const std::string &text, std::int64_t l) {
    Request request;
    request.lower = false;
    request.targets.push_back({{"L", std::to_string(l)}});
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report();
  }
};

// ⊕ s : Range L. √(s + 1)·X₀ on Qubits L: the scale reads only the family's index, so the per-value loader multiplexes
// over s alone, 2^w(L) values, polylog in N = L·2^L, and the encoding is efficient (2.3: a load over sites is). A
// per-value loader multiplexing over the whole data register too would take 2^(w(L) + L).
TEST_F(FallbacksTest, ALoadOverSitesIsEfficient) {
  const std::string text = R"mb(marble.program "L >= 1" {
    %0 = marble.dsum "s" : !marble.shape<["L"]> {
      %1 = marble.comp "i", "j" (#marble.scalar<"[$i == $j xor 1]">) : !marble.matrix<["2 ^ L"], ["2 ^ L"]>
      %2 = marble.scale (#marble.scalar<"sqrt($s + 1)">) %1 : !marble.matrix<["2 ^ L"], ["2 ^ L"]>
      marble.yield %2 : !marble.matrix<["2 ^ L"], ["2 ^ L"]>
    } : !marble.matrix<["L", "2 ^ L"], ["L", "2 ^ L"]>
    marble.return %0 : !marble.matrix<["L", "2 ^ L"], ["L", "2 ^ L"]>
  })mb";
  const compiler::Report report = reportAt(text, 3);
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_TRUE(report.frontier.front().efficient) << report.frontier.front().realization;
  EXPECT_TRUE(report.frontier.front().blockers.empty());
  EXPECT_EQ(report.frontier.front().r.expression.find("2^L"), std::string::npos)
      << report.frontier.front().r.expression;
  for (const std::int64_t l : {2, 3}) {
    expectEncodesAt(text, {{"L", l}}, {l, pow2(l)}, {l, pow2(l)},
                    [](const Value &r, const Value &c) -> std::complex<double> {
                      const bool flipped = r[1] / 2 == c[1] / 2 && r[1] != c[1]; // r[1] = c[1] ⊕ 1
                      return r[0] == c[0] && flipped ? std::sqrt(static_cast<double>(r[0]) + 1.0) : 0.0;
                    });
  }
}

// A diagonal the per-value loader builds over the whole of a size N: not efficient (2^w(N) values, N the dimension),
// so its use is a blocker named for the fallback, and the entry loader, which only a piece nothing builds gets, is
// not among the candidates.
TEST_F(FallbacksTest, TheFallbackOverASize) {
  const std::string text = R"mb(marble.program "L >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sqrt($i + 1) * [$i == $j]">) : !marble.matrix<["L"], ["L"]>
    marble.return %0 : !marble.matrix<["L"], ["L"]>
  })mb";
  const compiler::Report report = reportAt(text, 5);
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_FALSE(report.frontier.front().efficient);
  ASSERT_EQ(report.frontier.front().blockers.size(), 1U);
  EXPECT_EQ(report.frontier.front().blockers.front().fallback, "per-value loader");
  for (const compiler::ResultReport &r : report.frontier) {
    EXPECT_EQ(r.realization.find("entry loader"), std::string::npos) << r.realization;
  }
  expectEncodesAt(text, {{"L", 5}}, {5}, {5}, [](const Value &r, const Value &c) -> std::complex<double> {
    return r == c ? std::sqrt(static_cast<double>(r[0]) + 1.0) : 0.0;
  });
}

// A piece nothing else builds: the entry loader over the per-value loader's diagonal, the blocker named for the
// fallback inside it, and the circuit as before ((I ⊗ 1ᵀ) @ diag(f) @ (1 ⊗ I), α = √(R·C)·A).
TEST_F(FallbacksTest, TheEntryLoaderOverTheFallback) {
  const std::string text = R"mb(marble.program "L >= 2" {
    %0 = marble.comp "i", "j" (#marble.scalar<"sqrt($i + 2 * $j + 1)">) : !marble.matrix<["L"], ["L"]>
    marble.return %0 : !marble.matrix<["L"], ["L"]>
  })mb";
  const compiler::Report report = reportAt(text, 3);
  ASSERT_FALSE(report.frontier.empty());
  EXPECT_EQ(report.frontier.front().realization, "entry loader⟨per-value loader⟩");
  ASSERT_EQ(report.frontier.front().blockers.size(), 1U);
  EXPECT_EQ(report.frontier.front().blockers.front().fallback, "per-value loader (in the entry loader)");
  for (const std::int64_t l : {2, 3, 4}) {
    expectEncodesAt(text, {{"L", l}}, {l}, {l}, [](const Value &r, const Value &c) -> std::complex<double> {
      return std::sqrt(static_cast<double>(r[0] + 2 * c[0] + 1));
    });
  }
}

} // namespace
} // namespace marble::compile::testing
