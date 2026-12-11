#include "Construct/BitProductPhases.h"

#include "Construct/BitProductPhaseArguments.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Denotation.h"
#include <array>
#include <map>

namespace marble::construct {
namespace {

using bit_product_phases::Arguments;
using bit_product_phases::argumentsOf;
using math::Integer;
using math::Rational;
using math::XId;

constexpr std::size_t kClasses = 5; // no gate, π, π/2, π/4, an R

// The turns 2π·t of a numerator over a denominator, t = n/d mod 1, reduced: its denominator's class, 0 none, 1 π, 2
// π/2, 3 π/4, 4 an R.
std::size_t classOf(const Integer &n, const Integer &d) {
  const Integer g = math::gcd(math::abs(n), math::abs(d));
  const Integer den = math::divexact(math::abs(d), g);
  if (den == Integer(1)) {
    return 0;
  }
  if (math::popcount(den) != 1 || math::trailing_zeros(den) > 3) {
    return 4;
  }
  return static_cast<std::size_t>(math::trailing_zeros(den));
}

// Counts every set a monomial reaches as an R, by its size (slot (s − 1)·5 + 4): Σ_m Π_c g_mc, g_mc = Σ_(k=1..e_mc)
// C(w_c, k) z^k (1 where e_mc is 0), a bound on the gates of each number of controls in closed form at any width.
std::vector<Integer> bounded(const Arguments &a) {
  if (const std::size_t factors = a.polynomial.factorOffsets.size(); factors > 0) {
    // The positive offsets give all powers from the number of zero offsets
    // through the degree. Each power e reaches C(w, s) sets of size s <= e.
    std::vector<Integer> counts(factors * kClasses, Integer(0));
    Integer binomial(1);
    for (std::size_t s = 1; s <= factors; ++s) {
      binomial = math::divexact(binomial * (a.widths.front() - Integer(static_cast<std::int64_t>(s - 1))),
                                Integer(static_cast<std::int64_t>(s)));
      counts[s * kClasses - 1] =
          binomial * Integer(static_cast<std::int64_t>(factors + 1 - std::max(s, a.zeroOffsets)));
    }
    return counts;
  }
  std::vector<Integer> total;
  for (const PhaseMonomial &mono : a.polynomial.monomials) {
    std::vector<Integer> poly{Integer(1)}; // by size
    for (std::size_t c = 0; c < a.widths.size(); ++c) {
      const std::uint32_t e = mono.exponents[c];
      if (e == 0) {
        continue;
      }
      std::vector<Integer> g(e + 1, Integer(0));
      Integer binomial(1); // C(w, k)
      for (std::uint32_t k = 1; k <= e; ++k) {
        binomial = math::divexact(binomial * (a.widths[c] - Integer(k - 1)), Integer(k));
        g[k] = binomial.sign() > 0 ? binomial : Integer(0);
      }
      std::vector<Integer> next(poly.size() + e, Integer(0));
      for (std::size_t i = 0; i < poly.size(); ++i) {
        for (std::size_t k = 1; k <= e; ++k) {
          next[i + k] += poly[i] * g[k];
        }
      }
      poly = std::move(next);
    }
    total.resize(std::max(total.size(), poly.size()), Integer(0));
    for (std::size_t s = 1; s < poly.size(); ++s) {
      total[s] += poly[s];
    }
  }
  std::vector<Integer> counts;
  for (std::size_t s = 1; s < total.size(); ++s) {
    counts.resize(((s - 1) * kClasses) + kClasses, Integer(0));
    counts[((s - 1) * kClasses) + kClasses - 1] = total[s];
  }
  return counts;
}

// What the host functions keep for one size's arguments: the gates of each class (slot = controls·5 + class), and
// whether they are the circuit's (its terms walked to the end, or none at M = 0) or the bound that counts every term an
// R (a register too wide to walk, or a circuit past the lowering budget, whose gates' classes no circuit needs).
struct ClassCounts {
  std::vector<Integer> gates;
  bool countsAreExact = false;
};
struct ClassMemo {
  std::map<std::vector<Integer>, std::size_t> recorded;
  std::vector<ClassCounts> counts;
};

// The counts at the arguments, made once and kept, since every slot asks again and the claim reads the same entry; a
// count the meter stopped is not kept. nullptr for malformed arguments or past the meter.
std::optional<Integer> prepareClassCounts(ClassMemo &kept, std::span<const Integer> arguments,
                                          const math::Context &ctx) {
  std::vector<Integer> key(arguments.begin(), arguments.end());
  if (const auto at = kept.recorded.find(key); at != kept.recorded.end()) {
    return Integer(static_cast<std::int64_t>(at->second));
  }
  std::optional<Arguments> read = argumentsOf(key);
  if (!read) {
    return std::nullopt;
  }
  std::vector<Integer> counts;
  const Integer m = math::abs(read->modulus);
  // An angle n/M is an R unless M / 2^min(3, tz M) divides n: one reduction per set, a gcd only for the rest.
  const Integer odd =
      m.is_zero() ? m : math::divexact(m, math::power2(std::min<std::uint64_t>(3, math::trailing_zeros(m))));
  const Integer cap(static_cast<std::int64_t>(std::min<std::uint64_t>(ctx.budget().phase_count_gates, INT64_MAX)));
  Integer gates(0);
  const auto tally = [&](llvm::ArrayRef<std::uint32_t> bits, const Integer &n) {
    const std::size_t cls = math::denotation::mod(n, odd).is_zero() ? classOf(n, m) : kClasses - 1;
    const std::size_t s = ((bits.size() - 1) * kClasses) + cls;
    counts.resize(std::max(counts.size(), s + 1), Integer(0));
    counts[s] += Integer(1);
    gates += cls == 0 ? Integer(0) : Integer(1);
    return gates <= cap; // past the lowering budget the circuit is not written: no gate's class is needed
  };
  const std::optional<std::vector<std::uint32_t>> widths = read->walked();
  const bool walkFinished =
      !m.is_zero() && widths && forEachPhaseTerm(*widths, read->polynomial, read->modulus, ctx, tally);
  const bool bound = !m.is_zero() && (!widths || gates > cap);
  if (bound) {
    counts = bounded(*read); // every set an R: a bound, where the circuit is past the lowering budget
  } else if (!m.is_zero() && !walkFinished) {
    return std::nullopt; // stopped by the meter
  }
  const std::size_t id = kept.counts.size();
  kept.counts.push_back({.gates = std::move(counts), .countsAreExact = !bound});
  kept.recorded.emplace(std::move(key), id);
  return Integer(static_cast<std::int64_t>(id));
}

// Each gate slot and the exactness claim refer to the same prepared counts.
struct ClassFunctions {
  std::uint32_t prepare;
  std::uint32_t gates;
  std::uint32_t countsAreExact;
};
ClassFunctions classFunctions(math::ExactExprs &x) {
  const auto kept = std::make_shared<ClassMemo>();
  const auto prepare = [kept](std::span<const Integer> args, const math::Context &ctx) {
    return prepareClassCounts(*kept, args, ctx);
  };
  const auto countsAt = [kept](const Integer &id) -> const ClassCounts * {
    const auto index = id.as_natural_at_most(std::numeric_limits<std::size_t>::max());
    return index && *index < kept->counts.size() ? &kept->counts[*index] : nullptr;
  };
  const auto gates = [countsAt](std::span<const Integer> args, const math::Context &) -> std::optional<Integer> {
    const auto *counts = args.size() == 2 ? countsAt(args.front()) : nullptr;
    const auto slot = counts ? args.back().as_natural_at_most(std::numeric_limits<std::size_t>::max()) : std::nullopt;
    if (!slot) {
      return std::nullopt;
    }
    return *slot < counts->gates.size() ? counts->gates[*slot] : Integer(0);
  };
  const auto countsAreExact = [countsAt](std::span<const Integer> args,
                                         const math::Context &) -> std::optional<Integer> {
    const auto *counts = args.size() == 1 ? countsAt(args.front()) : nullptr;
    return counts ? std::optional(Integer(counts->countsAreExact ? 1 : 0)) : std::nullopt;
  };
  return ClassFunctions{.prepare = x.function("phase-polynomial-counts", prepare),
                        .gates = x.function("phase-polynomial", gates),
                        .countsAreExact =
                            x.function("phase-polynomial-counts-exact", countsAreExact, math::Growth::constant)};
}

} // namespace

mlir::FailureOr<BitMonomialGates> priceBitMonomials(math::ExactExprs &x, const normalize::Queries &queries,
                                                    llvm::ArrayRef<math::XId> arguments) {
  const ClassFunctions fn = classFunctions(x);
  const auto prepared = x.call(fn.prepare, arguments);
  if (!prepared) {
    return reportInternalError(queries.terms().here(), "counting a phase polynomial's gates", prepared.error());
  }
  // The most controls a term has: its set's size less one, at most the polynomial's degree less one. The degree is
  // read back from the encoding (exponents are numbers there), as the arguments are read at a size.
  const auto number = [&](math::XId id) { return x.rational(id); };
  std::uint32_t degree = 0;
  if (const auto components = number(arguments.front()); components && components->is_integer()) {
    const std::size_t k = static_cast<std::size_t>(*components->numerator().as_natural_at_most(1U << 20U));
    const std::size_t at = 1 + k;
    if (at + 3 < arguments.size() && number(arguments[at + 1]) == Rational(-1) && k == 1) {
      degree = static_cast<std::uint32_t>(arguments.size() - at - 4); // a signed product: one factor each
    } else if (at + 1 < arguments.size()) {
      const std::size_t n =
          static_cast<std::size_t>(*number(arguments[at + 1])->numerator().as_natural_at_most(1U << 20U));
      for (std::size_t m = 0; m < n; ++m) {
        std::uint32_t total = 0;
        for (std::size_t c = 0; c < k; ++c) {
          total += static_cast<std::uint32_t>(
              *number(arguments[at + 2 + (m * (k + 1)) + c])->numerator().as_natural_at_most(1U << 20U));
        }
        degree = std::max(degree, total);
      }
    }
  }
  const auto pi = [&](std::int64_t p, std::int64_t r) { return x.mul(x.number(*Rational::fraction(p, r)), x.pi()); };
  const std::array<XId, 4> angles{pi(1, 1), pi(1, 2), pi(1, 4), pi(1, 8)}; // the classes 1 to 4
  BitMonomialGates out;
  for (std::uint32_t controls = 0; controls < degree; ++controls) {
    for (std::size_t cls = 1; cls < kClasses; ++cls) {
      const std::array args{*prepared, x.number(Rational(static_cast<std::int64_t>((controls * kClasses) + cls)))};
      std::expected<XId, math::Error> count = x.call(fn.gates, args);
      if (!count) {
        return reportInternalError(queries.terms().here(), "counting a phase polynomial's gates", count.error());
      }
      out.groups.push_back(select::GateGroup{
          .kind = select::GateKind::phase, .controls = controls, .angle = angles[cls - 1], .count = *count});
    }
  }
  // its gates the circuit's where its count walked its terms to the end at the size (or there are none, M = 0), a
  // bound where it counted every term an R
  std::expected<XId, math::Error> countsAreExact = x.call(fn.countsAreExact, std::span(&*prepared, 1));
  if (!countsAreExact) {
    return reportInternalError(queries.terms().here(), "counting a phase polynomial's gates", countsAreExact.error());
  }
  out.claim = select::ExactCountWhere{.conditions = {*countsAreExact}};
  return out;
}

} // namespace marble::construct
