// Each predicate circuit simulated against its diagonal and its
// lemma counted, on registers of several components, padded and not: the FEM beam's mask (a subset type's fixed degrees
// of freedom), `or`, `not`, `!=`, 1 − [·] and nested connectives, a constant's
// phase, under a sum (the factors' flags under the controls), one component's disjunction; efficient at 2^100; and
// what it leaves to other classes.

#include <array>
#include <random>

#include "CompileFixture.h"
#include "ReportText.h"

namespace marble::compile::testing {
namespace {

using Point = std::map<std::string, std::int64_t>;

// ⟦[i = j]·w⟧ on `shape` (the rows' and the columns'), its components equal one by one.
std::string program(const std::string &weight, const std::string &shape, std::size_t components,
                    const std::string &domain) {
  std::string diagonal;
  for (std::size_t k = 1; k <= components; ++k) {
    diagonal += "[$i." + std::to_string(k) + " == $j." + std::to_string(k) + "] * ";
  }
  const std::string type = "!marble.matrix<[" + shape + "], [" + shape + "]>";
  return "marble.program \"" + domain + "\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + diagonal + weight +
         "\">) : " + type + "\n  marble.return %0 : " + type + "\n}";
}

template <typename U> auto diagonalOf(U u) {
  return [u](const Value &i, const Value &j) -> std::complex<double> { return i == j ? u(i) : 0.0; };
}

// The beam's mask on (M + 1) × (M + 1) × 2: zero where x.1 = 0 and x.3 = 0 (the left edge's x displacement), and where
// x = (M, M, 1) (the corner's y displacement).
const std::string kBeamMask = "[not $i.1 == 0 or not $i.3 == 0] * [not $i.1 == M or not $i.2 == M or not $i.3 == 1]";
const std::string kBeamShape = R"("M + 1", "M + 1", "2")";

std::complex<double> beamMask(const Value &x, std::int64_t m) {
  const bool fixed = (x[0] == 0 && x[2] == 0) || (x[0] == m && x[1] == m && x[2] == 1);
  return fixed ? 0.0 : 1.0;
}

class PredicateTest : public CompileFixture {};

TEST_F(PredicateTest, TheBeamsMask) {
  const std::string text = program(kBeamMask, kBeamShape, 3, "M >= 1");
  for (const std::int64_t m : {1, 2, 3, 4, 7, 8}) {
    expectEncodesAt(text, {{"M", m}}, {m + 1, m + 1, 2}, {m + 1, m + 1, 2},
                    diagonalOf([m](const Value &x) { return beamMask(x, m); }));
    EXPECT_EQ(headline(text, {{"M", m}}), "diagonal⟨predicate⟩") << "M = " << m;
  }
}

// The mask times a constant: α = |c|, arg c a global phase.
TEST_F(PredicateTest, AConstantsPhase) {
  for (const std::string &c : {std::string("-2"), std::string("im")}) {
    const std::string text = program(std::string(kBeamMask).append(" * ").append(c), kBeamShape, 3, "M >= 1");
    const std::complex<double> value = c == "im" ? std::complex<double>(0, 1) : -2.0;
    for (const std::int64_t m : {2, 5}) {
      expectEncodesAt(text, {{"M", m}}, {m + 1, m + 1, 2}, {m + 1, m + 1, 2},
                      diagonalOf([m, value](const Value &x) { return value * beamMask(x, m); }));
    }
  }
}

// The connectives on two components, N ≥ 3 so that every bound is inside the comparator's range: `or` of comparisons
// either way, `not` of an `and` with `!=`, 1 − [·], `and` of an `or`, two factors.
TEST_F(PredicateTest, Connectives) {
  struct Case {
    std::string weight;
    std::function<bool(std::int64_t, std::int64_t, std::int64_t)> holds; // (x₁, x₂, N)
  };
  const std::vector<Case> cases{
      {.weight = "[$i.1 < 2 or $i.2 >= N - 1]", .holds = [](auto a, auto b, auto n) { return a < 2 || b >= n - 1; }},
      {.weight = "[not ($i.1 == 1 and $i.2 != 0)]", .holds = [](auto a, auto b, auto) { return !(a == 1 && b != 0); }},
      {.weight = "(1 - [$i.1 > 0 and $i.2 > 0])", .holds = [](auto a, auto b, auto) { return !(a > 0 && b > 0); }},
      {.weight = "[$i.1 <= 1 and ($i.2 == 0 or $i.2 == N - 1)]",
       .holds = [](auto a, auto b, auto n) { return a <= 1 && (b == 0 || b == n - 1); }},
      {.weight = "[$i.1 != N - 1 or $i.2 != 1] * [$i.2 > 0 or $i.1 > 1]",
       .holds = [](auto a, auto b, auto n) { return (a != n - 1 || b != 1) && (b > 0 || a > 1); }},
  };
  for (const Case &k : cases) {
    const std::string text = program(k.weight, R"("N", "N")", 2, "N >= 3");
    for (const std::int64_t n : {3, 4, 5, 8}) {
      expectEncodesAt(text, {{"N", n}}, {n, n}, {n, n}, diagonalOf([&k, n](const Value &x) -> std::complex<double> {
                        return k.holds(x[0], x[1], n) ? 1.0 : 0.0;
                      }));
    }
    // a factor whose conjuncts read one component each is split by normalization (interval ⊗ predicate)
    EXPECT_NE(headline(text, {{"N", 5}}).find("diagonal⟨predicate⟩"), std::string::npos) << k.weight;
  }
}

// Under a sum the factors' flags take the branch's control and the literals' do not: the mask plus a cyclic shift on
// the second component.
TEST_F(PredicateTest, UnderASum) {
  const std::string mask = "[$i.1 == $j.1] * [$i.2 == $j.2] * [$i.1 < 2 or $i.2 >= N - 1]";
  const std::string shift = "[$i.1 == $j.1] * [$i.2 == ($j.2 + 1) mod N]";
  const std::string text = sumOf(mask, shift, R"("N", "N")", R"("N", "N")", "N >= 3");
  for (const std::int64_t n : {3, 4, 5}) {
    expectEncodesAt(text, {{"N", n}}, {n, n}, {n, n}, [n](const Value &i, const Value &j) -> std::complex<double> {
      const double masked = i == j && (i[0] < 2 || i[1] >= n - 1) ? 1.0 : 0.0;
      const double shifted = i[0] == j[0] && i[1] == (j[1] + 1) % n ? 1.0 : 0.0;
      return masked + shifted;
    });
  }
}

// One component: a disjunction is this class's (the interval class takes conjunctions only, Intervals in
// CompileTest.cpp), on padded sizes and not.
TEST_F(PredicateTest, OneComponentsDisjunction) {
  const std::string text = R"mb(marble.program "N >= 3" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * [$i < 2 or $i >= N - 1]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb";
  for (const std::int64_t n : {3, 4, 5, 8}) {
    expectEncodesAt(text, {{"N", n}}, {n}, {n}, diagonalOf([n](const Value &x) -> std::complex<double> {
                      return x[0] < 2 || x[0] >= n - 1 ? 1.0 : 0.0;
                    }));
    EXPECT_EQ(headline(text, {{"N", n}}), "diagonal⟨predicate⟩") << "N = " << n;
  }
}

// Efficient at M = 2^100: a per-value loader would take 2^(1 + 2·w(M + 1)) T + R.
TEST_F(PredicateTest, EfficientAt2To100) {
  Request request;
  request.lower = false;
  request.targets.push_back({{"M", "1267650600228229401496703205376"}});
  std::optional<std::unique_ptr<Compiled>> c = compile(program(kBeamMask, kBeamShape, 3, "M >= 1"), request);
  ASSERT_TRUE(c.has_value()) << diagnostics_;
  const std::unique_ptr<Compiled> &compiled = *c;
  ASSERT_FALSE(compiled->report().frontier.empty()) << diagnostics_;
  EXPECT_EQ(compiled->report().frontier.front().realization, "diagonal⟨predicate⟩");
  EXPECT_TRUE(compiled->report().frontier.front().efficient);
  EXPECT_EQ(reportDecimal(compiled->report().frontier.front().alpha.decimal.front()), 1.0);
}

// A bound inside the comparator's range only where the size's regime decides it (x₁ = 5: N ≥ 6): another class at
// N = 3, where no x₁ is 5, this one at N = 8.
TEST_F(PredicateTest, ABoundDecidedInItsRegime) {
  const std::string text = program("[$i.1 == 5 or $i.2 == 0]", R"("N", "N")", 2, "N >= 3");
  for (const std::int64_t n : {3, 8}) {
    expectEncodesAt(text, {{"N", n}}, {n, n}, {n, n}, diagonalOf([](const Value &x) -> std::complex<double> {
                      return x[0] == 5 || x[1] == 0 ? 1.0 : 0.0;
                    }));
  }
  EXPECT_NE(headline(text, {{"N", 3}}), "diagonal⟨predicate⟩");
  EXPECT_EQ(headline(text, {{"N", 8}}), "diagonal⟨predicate⟩");
}

// A random predicate: its text and its value at a point and a size.
struct Predicate {
  std::string text;
  std::function<bool(const Value &, std::int64_t)> holds;
};

// A tree of `and`, `or` and `not` (depth at most `depth`) over comparisons of one component with 0, 1, 2, N − 2 or
// N − 1, every comparison: some always true or false (x < 0, x > N − 1), which the reading folds.
// NOLINTNEXTLINE(misc-no-recursion): `depth` counts down from the test's own constant
Predicate randomPredicate(std::mt19937 &rng, std::size_t components, int depth) {
  if (depth == 0 || rng() % 10 < 4) {
    static const std::array<std::string, 6> kOps{"==", "!=", "<", "<=", ">", ">="};
    const std::size_t d = rng() % components;
    const std::size_t op = rng() % kOps.size();
    const auto bound = static_cast<std::int64_t>(rng() % 5); // 3: N − 2, 4: N − 1
    const std::string b = bound < 3 ? std::to_string(bound) : bound == 3 ? "N - 2" : "N - 1";
    return Predicate{.text = "($i." + std::to_string(d + 1) + " " + kOps[op] + " " + b + ")",
                     .holds = [d, op, bound](const Value &x, std::int64_t n) {
                       const std::int64_t v = bound < 3 ? bound : n - (5 - bound);
                       const std::int64_t a = x[d];
                       const std::array<bool, 6> results{a == v, a != v, a<v, a <= v, a> v, a >= v};
                       return results[op];
                     }};
  }
  switch (rng() % 3) {
  case 0: {
    const Predicate inner = randomPredicate(rng, components, depth - 1);
    return Predicate{.text = "not " + inner.text,
                     .holds = [inner](const Value &x, std::int64_t n) { return !inner.holds(x, n); }};
  }
  case 1: {
    const Predicate a = randomPredicate(rng, components, depth - 1);
    const Predicate b = randomPredicate(rng, components, depth - 1);
    return Predicate{.text = "(" + a.text + " and " + b.text + ")",
                     .holds = [a, b](const Value &x, std::int64_t n) { return a.holds(x, n) && b.holds(x, n); }};
  }
  default: {
    const Predicate a = randomPredicate(rng, components, depth - 1);
    const Predicate b = randomPredicate(rng, components, depth - 1);
    return Predicate{.text = "(" + a.text + " or " + b.text + ")",
                     .holds = [a, b](const Value &x, std::int64_t n) { return a.holds(x, n) || b.holds(x, n); }};
  }
  }
}

// Random predicates, seeded, one or two factors, on two and three components: each circuit simulated against the
// predicate's own value and its lemma counted, at sizes padded and not. Most are this class's (normalization splits
// some into a tensor product, which the encoding checks all the same).
TEST_F(PredicateTest, RandomPredicates) {
  std::mt19937 rng(20261025); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::size_t built = 0;
  std::size_t checked = 0;
  std::size_t headlines = 0;
  for (int k = 0; k < 36; ++k) {
    const std::size_t components = k % 3 == 2 ? 3 : 2;
    const Predicate p = randomPredicate(rng, components, 3);
    const std::optional<Predicate> q =
        k % 2 == 1 ? std::optional(randomPredicate(rng, components, 2)) : std::optional<Predicate>();
    const std::string weight = "[" + p.text + "]" + (q ? " * [" + q->text + "]" : "");
    const std::string shape = components == 3 ? R"("N", "N", "N")" : R"("N", "N")";
    const std::string text = program(weight, shape, components, "N >= 3");
    const std::vector<std::int64_t> sizes =
        components == 3 ? std::vector<std::int64_t>{3, 5} : std::vector<std::int64_t>{3, 4, 6};
    for (const std::int64_t n : sizes) {
      const auto value = [&p, &q, n](const Value &x) -> std::complex<double> {
        return p.holds(x, n) && (!q || q->holds(x, n)) ? 1.0 : 0.0;
      };
      const std::vector<std::int64_t> extents(components, n);
      bool some = false; // a predicate false everywhere is the zero matrix's, not this class's
      for (Value x(components, 0); !some && x.front() < n;) {
        some = value(x) != 0.0;
        for (std::size_t d = components; d-- > 0;) { // the next point, the last component fastest
          if (++x[d] < n || d == 0) {
            break;
          }
          x[d] = 0;
        }
      }
      if (!some) {
        continue;
      }
      expectEncodesAt(text, {{"N", n}}, extents, extents, diagonalOf(value));
      ++checked;
      if (n ==
          sizes.back()) { // the smallest size folds more and decides fewer bounds: the class's share is the largest's
        ++headlines;
        built += headline(text, {{"N", n}}).find("diagonal⟨predicate⟩") != std::string::npos ? 1 : 0;
      }
    }
  }
  EXPECT_GE(checked, 60U);
  EXPECT_GE(2 * built, headlines) << built << " of " << headlines << " built by the predicate class";
}

// Not this class: a comparison of two components with each other, and one component's conjunction (the interval
// class's).
TEST_F(PredicateTest, NotPredicates) {
  EXPECT_NE(headline(program("[$i.1 < $i.2 or $i.1 == 0]", R"("N", "N")", 2, "N >= 3"), {{"N", 4}}),
            "diagonal⟨predicate⟩");
  EXPECT_EQ(headline(R"mb(marble.program "N >= 1" {
    %0 = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * [$i < N - 1] * [2 <= $i]">) : !marble.matrix<["N"], ["N"]>
    marble.return %0 : !marble.matrix<["N"], ["N"]>
  })mb",
                     {{"N", 5}}),
            "diagonal⟨interval⟩");
}

} // namespace
} // namespace marble::compile::testing
