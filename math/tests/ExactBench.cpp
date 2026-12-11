// A measurement, not a test (tests assert work, never time): the exact expressions on the workloads,
// timed, with how each question was answered. Run by hand.
//
//   build/dev/math/tests/marble_exact_bench

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <numbers>
#include <print>
#include <vector>

#include "marble/math/ExactExpr.h"

namespace marble::math {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

long max_rss_mib() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_maxrss / (1024L * 1024); // bytes on macOS
}

Rational frac(std::int64_t p, std::int64_t q) { return *Rational::fraction(Integer(p), Integer(q)); }

// The per-value loader's multiplexed Ry on a table of N = 2^W values u(x) = sqrt(x / 2): θ_x =
// 2·arccos(u(x)/A), the 2^W Walsh angles φ_i = 2^-W Σ_x ±θ_x, and each classified: a multiple of π/4 or not.
void walsh(int w, bool constant) {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const auto n = static_cast<std::int64_t>(std::uint64_t{1} << static_cast<unsigned>(w));
  const auto start = Clock::now();
  const XId a = x.sqrt(x.number(frac(n - 1, 2)));
  std::vector<XId> theta;
  for (std::int64_t v = 0; v < n; ++v) {
    const XId u = constant ? x.number(frac(1, 3)) : x.sqrt(x.number(frac(v, 2)));
    theta.push_back(x.mul(x.number(Rational(2)), x.acos(constant ? u : x.quotient(u, a))));
  }
  std::size_t clifford = 0;
  std::size_t tGates = 0;
  std::size_t rotations = 0;
  std::size_t unknown = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    std::vector<XId> terms;
    for (std::int64_t j = 0; j < n; ++j) {
      const bool odd =
          (__builtin_popcountll(static_cast<unsigned long long>(i) & static_cast<unsigned long long>(j)) % 2) != 0;
      terms.push_back(odd ? x.neg(theta[static_cast<std::size_t>(j)]) : theta[static_cast<std::size_t>(j)]);
    }
    const XId phi = x.mul(x.number(frac(1, n)), x.add(terms));
    // The nearest multiple of π/4, then whether φ is it exactly; at an odd multiple a T, an even one a Clifford.
    const double turns = x.approx(phi).real() / (std::numbers::pi / 4);
    const auto k = static_cast<std::int64_t>(turns + (turns < 0 ? -0.5 : 0.5));
    const Truth is = x.equals(phi, x.mul(x.number(frac(k, 4)), x.pi()));
    if (is == Truth::yes) {
      (k % 2 == 0 ? clifford : tGates) += 1;
    } else {
      rotations += 1;
      unknown += is == Truth::unknown ? 1 : 0;
    }
  }
  std::println("walsh  W={:2} {}  {:8.3f} s  nodes {:9}  C {:4} T {:4} R {:5} (unknown {})", w,
               constant ? "constant" : "sqrt(x/2)", seconds_since(start), x.size(), clifford, tGates, rotations,
               unknown);
}

// α at a target size, compared: 10,000 pairs a + b√c against a′ + b′√c′.
void comparisons() {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const auto start = Clock::now();
  std::size_t yes = 0;
  std::size_t unknown = 0;
  for (std::int64_t k = 0; k < 10000; ++k) {
    const XId s = x.add(x.number(Rational(k % 97)),
                        x.mul(x.number(Rational(k % 13 + 1)), x.sqrt(x.number(Rational(k % 31 + 2)))));
    const XId t = x.add(x.number(Rational(k % 89)),
                        x.mul(x.number(Rational(k % 11 + 1)), x.sqrt(x.number(Rational(k % 29 + 3)))));
    const Truth r = x.less(s, t);
    yes += r == Truth::yes ? 1 : 0;
    unknown += r == Truth::unknown ? 1 : 0;
  }
  std::println("compare 10000 pairs  {:8.3f} s  yes {} unknown {}", seconds_since(start), yes, unknown);
}

// Identities only Calcium proves: 2·arccos(x) = arccos(2x² − 1) for 1,000 rationals x in (0, 1).
void identities() {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const auto start = Clock::now();
  std::size_t yes = 0;
  for (std::int64_t k = 1; k <= 1000; ++k) {
    const Rational v = frac(k, 1001);
    const XId lhs = x.mul(x.number(Rational(2)), x.acos(x.number(v)));
    const XId rhs = x.acos(x.number(Rational(2) * v * v - Rational(1)));
    yes += x.equals(lhs, rhs) == Truth::yes ? 1 : 0;
  }
  std::println("identities 1000  {:8.3f} s  proved {} (unknown, not wrong, where no form proves one)",
               seconds_since(start), yes);
}

// Memory: 10,000 distinct square roots, each compared with the next.
void roots() {
  Context ctx;
  Formulas formulas;
  ExactExprs x(ctx, formulas);
  const auto start = Clock::now();
  std::size_t yes = 0;
  for (std::int64_t k = 2; k < 10002; ++k) {
    yes += x.less(x.sqrt(x.number(Rational(k))), x.sqrt(x.number(Rational(k + 1)))) == Truth::yes ? 1 : 0;
  }
  std::println("roots 10000  {:8.3f} s  proved {}  max RSS {} MiB", seconds_since(start), yes, max_rss_mib());
}

} // namespace
} // namespace marble::math

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  for (int w = 2; w <= 11; ++w) {
    marble::math::walsh(w, false);
  }
  marble::math::walsh(10, true);
  marble::math::comparisons();
  marble::math::identities();
  marble::math::roots();
  std::println("max RSS {} MiB", marble::math::max_rss_mib());
  return 0;
}
