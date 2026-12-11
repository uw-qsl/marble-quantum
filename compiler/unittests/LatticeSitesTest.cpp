// Per-piece χ: a lattice term I on
// Qubits n ⊗ block, the block a parameter-free class of its own (merging and the early split make it one), is
// compressed at the block's σ₁ like the block alone, at every n: the whole-class evidence decides its symmetries, and
// the two-sided form (c = 0) is tried at the block as at a root (a site block). Every circuit simulated against I ⊗
// block, α against the block's σ₁, the work the same at every n.

#include <array>

#include "CompressionFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

class LatticeFixture : public CompressionFixture {
protected:
  // I on Qubits n ⊗ the case's block.
  static std::string lattice(const Case &k) {
    const std::string block = "!marble.matrix<[" + shapeOf(k.extents) + "], [" + shapeOf(k.extents) + "]>";
    const std::string id = R"(!marble.matrix<["2 ^ n"], ["2 ^ n"]>)";
    const std::string both =
        "!marble.matrix<[\"2 ^ n\", " + shapeOf(k.extents) + "], [\"2 ^ n\", " + shapeOf(k.extents) + "]>";
    return std::string("marble.program \"n >= 1\" {\n") + k.tables() +
           R"(    %0 = marble.comp "a", "b" (#marble.scalar<")" + k.weight() + R"(">) : )" + block +
           "\n    %1 = marble.comp \"i\", \"j\" (#marble.scalar<\"[$i == $j]\">) : " + id +
           "\n    %2 = marble.kron %1, %0 : (" + id + ", " + block + ") -> " + both +
           "\n    marble.return %2 : " + both + "\n  }";
  }
  compiler::ResultReport headAt(const std::string &text, std::int64_t n) {
    return head(text, {{"n", std::to_string(n)}});
  }
  // The headline of one compilation at n = 1, 2 and 3 (lowering off), its fields at each.
  compiler::ResultReport headAtEach(const std::string &text) {
    Request request;
    request.lower = false;
    for (const std::int64_t n : kSizes) {
      request.targets.push_back({{"n", std::to_string(n)}});
    }
    std::optional<std::unique_ptr<Compiled>> c = compile(text, request);
    if (!c || (*c)->report().frontier.empty()) {
      ADD_FAILURE() << diagnostics_;
      return {};
    }
    return (*c)->report().frontier.front();
  }
  static constexpr std::array<std::int64_t, 3> kSizes{1, 2, 3};
};

// The block alone and beside I at n = 1, 2 and 3: the same construction, α = σ₁ of the block (the oracle's), the same
// T and R, the lattice's circuit I ⊗ block on every column (n = 1, 2); the scalar part of either sign and 0 (the
// two-sided form, which is the root's alone).
TEST_F(LatticeFixture, ABlockBesideTheIdentityIsCompressedAtSigma1) {
  const std::vector<std::int64_t> u = vec(24, 1), v = vec(24, 2), s = vec(24, 3), t = vec(24, 4);
  const Table rankOne = outer(u, v);
  const Table rankTwo = sum(outer(u, v), outer(s, t));
  for (const std::int64_t c : {0, -2, 3}) {
    for (const Table &a0 : {rankOne, rankTwo}) {
      const Case k{.extents = {24}, .a0 = a0, .c = c};
      SCOPED_TRACE("c = " + std::to_string(c) + (a0 == rankOne ? ", rank 1" : ", rank 2"));
      const compiler::ResultReport alone = head(k.text());
      ASSERT_TRUE(alone.realization.starts_with("compression⟨")) << alone.realization;
      const compiler::ResultReport h = headAtEach(lattice(k)); // one compilation at every n
      EXPECT_EQ(h.realization, "(diagonal⟨identity⟩ ⊗ " + alone.realization + ")");
      ASSERT_EQ(h.alpha.decimal.size(), kSizes.size());
      for (std::size_t at = 0; at < kSizes.size(); ++at) {
        SCOPED_TRACE("n = " + std::to_string(kSizes[at]));
        EXPECT_NEAR(reportDecimal(h.alpha.decimal[at]), k.sigma1(), 1e-8 * k.sigma1());
        EXPECT_EQ(h.t.at[at], alone.t.at.front());
        EXPECT_EQ(h.r.at[at], alone.r.at.front());
        // the σ₁ certificate: sound against σ₁ itself, and at least the block's (⊗ with I keeps it; the lattice's
        // class has members of its own)
        if (h.certificates[at].lo.decimal != "unknown") {
          EXPECT_LE(reportDecimal(h.certificates[at].lo.decimal), k.sigma1() * (1 + 1e-9))
              << h.certificates[at].lo.rule;
        }
        if (alone.certificates.front().lo.decimal != "unknown") {
          ASSERT_NE(h.certificates[at].lo.decimal, "unknown") << alone.certificates.front().lo.rule;
          EXPECT_GE(reportDecimal(h.certificates[at].lo.decimal),
                    reportDecimal(alone.certificates.front().lo.decimal) * (1 - 1e-9))
              << h.certificates[at].lo.rule;
        }
      }
      for (const std::int64_t n : {1, 2}) {
        const std::int64_t sites = n == 1 ? 2 : 4;
        expectEncodesAt(lattice(k), {{"n", n}}, {sites, 24}, {sites, 24},
                        [&](const Value &r, const Value &col) -> std::complex<double> {
                          return r[0] == col[0] ? k.at({r[1]}, {col[1]}) : 0.0;
                        });
      }
    }
  }
}

// The same block with symmetries (sectors): F1 beside I and the sectored blocks of CompressionFramesTest, c either sign
// and 0: the lattice's compression has the block's windows, its circuit is I ⊗ block, and it is far from I ⊗ blockᵀ and
// from the block alone's negation.
TEST_F(LatticeFixture, ASectoredBlockAndItsNegativeControls) {
  const std::vector<std::int64_t> p{1, 1, 2}, q{1, 1, 3}, r{2, 2, 1}, s{1, 1, 1}, o{1, -1, 0};
  const Table a0 =
      sum(outer(kron(kron(p, q), r), kron(kron(s, r), q)), outer(kron(kron(o, q), p), kron(kron(o, s), r)));
  for (const std::int64_t c : {0, -2}) {
    const Case k{.extents = {3, 3, 3}, .a0 = a0, .c = c};
    SCOPED_TRACE("c = " + std::to_string(c));
    const compiler::ResultReport alone = head(k.text());
    ASSERT_TRUE(alone.realization.starts_with("compression⟨")) << alone.realization;
    const compiler::ResultReport h = headAt(lattice(k), 1);
    EXPECT_EQ(h.realization, "(diagonal⟨identity⟩ ⊗ " + alone.realization + ")");
    EXPECT_NEAR(reportDecimal(h.alpha.decimal.front()), k.sigma1(), 1e-8 * k.sigma1());
    const auto wide = [&](const std::function<std::complex<double>(const Value &, const Value &)> &f) {
      return [=](const Value &r, const Value &col) -> std::complex<double> {
        return r[0] == col[0] ? f({r[1], r[2], r[3]}, {col[1], col[2], col[3]}) : 0.0;
      };
    };
    const auto at = [&](const Value &x, const Value &y) -> std::complex<double> { return k.at(x, y); };
    expectEncodesAt(lattice(k), {{"n", 1}}, {2, 3, 3, 3}, {2, 3, 3, 3}, wide(at));
    EXPECT_GT(deviation(lattice(k), {2, 3, 3, 3}, wide([&](const Value &x, const Value &y) { return k.at(y, x); }),
                        {{"n", "1"}}),
              1e-2); // I ⊗ blockᵀ
    EXPECT_GT(deviation(lattice(k), {2, 3, 3, 3}, wide([&](const Value &x, const Value &y) { return -k.at(x, y); }),
                        {{"n", "1"}}),
              1e-2);
  }
}

// Nothing enumerates the lattice: at n = 8, 64 and 100 the same e-graph, steps and expressions within a factor of 4, α
// the same (work, not time).
TEST_F(LatticeFixture, TheWorkIsTheSameAtEveryN) {
  const Case k{.extents = {24}, .a0 = sum(outer(vec(24, 1), vec(24, 2)), outer(vec(24, 3), vec(24, 4))), .c = 0};
  const std::optional<compiler::ResultReport> small = report(lattice(k), {{"n", "8"}});
  ASSERT_TRUE(small.has_value()) << diagnostics_;
  const Compiled::Work smallWork = work_;
  for (const char *n : {"64", "100"}) {
    const std::optional<compiler::ResultReport> big = report(lattice(k), {{"n", n}});
    ASSERT_TRUE(big.has_value()) << diagnostics_;
    EXPECT_EQ(big->alpha.decimal, small->alpha.decimal);
    EXPECT_TRUE(big->efficient);
    expectWorkAsSmall(smallWork);
  }
}

// The two-sided form stays the root's and the site block's: a parameter-free product of two blocks (no lattice) is
// compressed whole at the root, not each factor.
TEST_F(LatticeFixture, ABlockInAProductWithNoLatticeIsNotATwoSidedPiece) {
  const Case k{.extents = {24}, .a0 = outer(vec(24, 1), vec(24, 2)), .c = 0};
  const std::string block = "!marble.matrix<[" + shapeOf(k.extents) + "], [" + shapeOf(k.extents) + "]>";
  const std::string text = std::string("marble.program \"\" {\n") + k.tables() +
                           R"(    %0 = marble.comp "a", "b" (#marble.scalar<")" + k.weight() + R"(">) : )" + block +
                           "\n    %1 = marble.matmul %0, %0 : (" + block + ", " + block + ") -> " + block +
                           "\n    marble.return %1 : " + block + "\n  }";
  const compiler::ResultReport h = head(text);
  const std::size_t first = h.realization.find("compression⟨");
  EXPECT_EQ(first == std::string::npos ? 0U : h.realization.find("compression⟨", first + 1) == std::string::npos, 1U)
      << h.realization; // at most one compression: the root's
}

} // namespace
} // namespace marble::compile::testing
