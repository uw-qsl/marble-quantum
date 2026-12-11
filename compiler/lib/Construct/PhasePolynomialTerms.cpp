#include "Construct/PhasePolynomialTerms.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <optional>
#include <ranges>
#include <string_view>
#include <utility>
#include <variant>

#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/Denotation.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::construct {
namespace {

using math::Integer;
using math::SaturatingCount;

// A product, a sum or a difference of two numbers below |M| with its reduction, beside the product's own price by the
// numbers' size (Context::spend_products, which is nothing for numbers of one limb): two calls of the number library
// and a temporary, about 30 ns, 64 operations of half a nanosecond.
constexpr std::uint64_t kModularOperationOps = 64;
// The live bits of a register whose points are indexed by one machine word.
constexpr std::uint64_t kMostPointBits = 62;

// |M| and what the two ways read of it.
struct Modulus {
  explicit Modulus(const Integer &modulus)
      : value(math::abs(modulus)), twos(math::trailing_zeros(value)), isPowerOfTwo(value == math::power2(twos)),
        bits(value.bits()) {}

  // The least sum of a set's bits at which every numerator from a product carrying `productTwos` factors of 2 is 0 mod
  // M, where |M| = 2^t: t less those twos, as every F_e(T) has at least Σ_(b ∈ T) b factors of 2 (0 once they reach t).
  // None for any other M, where no sum makes a numerator 0. The walk prunes there, and the choice counts the sets
  // below.
  [[nodiscard]] std::optional<std::uint64_t> leastZeroingBitSum(std::uint64_t productTwos) const {
    if (!isPowerOfTwo) {
      return std::nullopt;
    }
    return twos - std::min(twos, productTwos);
  }

  Integer value;      // |M|, not 0
  std::uint64_t twos; // its factors of 2
  bool isPowerOfTwo;
  std::uint64_t bits;
};

// Charges `count` modular operations on numbers below |M|; false past the meter.
bool chargeModularOperations(const math::Context &ctx, SaturatingCount count, const Modulus &modulus,
                             std::string_view what) {
  return ctx.spend_products(count, modulus.bits, modulus.bits, what).has_value() &&
         ctx.spend_ops(count * kModularOperationOps, what).has_value();
}

// Whether chargeModularOperations(count) would pass now, charging nothing.
bool affordsModularOperations(const math::Context &ctx, SaturatingCount count, const Modulus &modulus) {
  return ctx.affords_products_and_ops(count, modulus.bits, modulus.bits, count * kModularOperationOps);
}

// Each component's lowest bit in the register.
llvm::SmallVector<std::uint32_t> firstRegisterBits(llvm::ArrayRef<std::uint32_t> widths) {
  llvm::SmallVector<std::uint32_t> first;
  std::uint32_t next = 0;
  for (const std::uint32_t width : widths) {
    first.push_back(next);
    next += width;
  }
  return first;
}

// The largest set of a component's `bits` with a term, where the live monomials' largest exponent there is
// `largestExponent`: F_e(T) = 0 for a set T larger than e. The walk prunes past it, and the choice counts the sets up
// to it.
std::uint32_t largestSetWithATerm(std::uint64_t largestExponent, std::uint32_t bits) {
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(largestExponent, bits));
}

// The twos of a number below |M|; past every count for 0, which every power of two divides.
std::uint64_t twosOf(const Integer &value) {
  return value.is_zero() ? std::numeric_limits<std::uint64_t>::max() : math::trailing_zeros(value);
}

bool anyNonzero(const std::vector<Integer> &values) {
  return std::ranges::any_of(values, [](const Integer &value) { return !value.is_zero(); });
}

// The walk of the sets: each nonempty set S of the register's bits with its numerator n_S mod |M|,
// n_S = Σ_m a_m·Π_c F_(e_mc)(S ∩ c), F_e(T) the coefficient of Π_(b ∈ T) b in x^e, x = Σ_i 2^i·b_i (b² = b), the sum
// over the maps of e factors onto T of 2^(Σ their bits), made as the walk adds bits:
// F_e(T ∪ {b}) = Σ_(k=1..e) C(e, k)·2^(k·b)·F_(e−k)(T) for b past T's bits, F_0(∅) = 1. The walk is depth first,
// carrying each monomial's running product mod M, so nothing is stored but the path. It prunes: a component's sets are
// no larger than the live monomials' largest exponent there (largestSetWithATerm; none live, ∅ alone); and where M is
// 2^t, once each live product's twos and its set's bits reach t (Modulus::leastZeroingBitSum), the set, every set with
// a larger last bit and every superset are 0 mod M (a monomial that reads no bit here is 0 at every such set;
// phase(x^4, N) at N = 2^100 walks only the sets of bits summing below 100). Each set walked is charged; false past
// the meter or where `visit` says to stop.
bool walkSets(llvm::ArrayRef<std::uint32_t> widths, llvm::ArrayRef<PhaseMonomial> monomials, const Modulus &modulus,
              const math::Context &ctx, PhaseTermVisitor visit) {
  const Integer &reducing = modulus.value;
  const llvm::SmallVector<std::uint32_t> firstBits = firstRegisterBits(widths);
  std::vector<std::uint32_t> bits;
  bool stopped = false;
  const auto charge = [&](std::uint64_t products) {
    stopped = stopped ||
              !ctx.spend_products(SaturatingCount(products), modulus.bits, modulus.bits, "a phase polynomial's terms")
                   .has_value();
    return !stopped;
  };
  // The component from `products`, each monomial's a_m·Π of the earlier components' F mod M. The components, and the
  // sets of one component's bits, are walked depth first on the shared frames: one child frame a level.
  using Walk = Traversal<std::monostate>;
  const auto fromComponent = [&](this const auto &self, std::size_t component,
                                 const std::vector<Integer> &products) -> Walk {
    if (stopped) {
      co_return std::monostate{};
    }
    if (component == widths.size()) {
      if (bits.empty() || !charge(monomials.size())) {
        co_return std::monostate{};
      }
      Integer numerator(0);
      for (const Integer &product : products) {
        if (!math::check_for_compilation_stop(ctx)) {
          stopped = true;
          co_return std::monostate{};
        }
        numerator += product;
      }
      numerator = math::denotation::mod(numerator, reducing);
      stopped = !numerator.is_zero() && !visit(bits, numerator);
      co_return std::monostate{};
    }
    std::uint32_t most = 0; // the live monomials' largest exponent here
    for (std::size_t monomial = 0; monomial < monomials.size(); ++monomial) {
      most = products[monomial].is_zero() ? most : std::max(most, monomials[monomial].exponents[component]);
    }
    std::vector<Integer> extended(monomials.size(), Integer(0));
    for (std::size_t monomial = 0; monomial < monomials.size(); ++monomial) { // T = ∅: F_e(∅) = [e = 0]
      extended[monomial] = monomials[monomial].exponents[component] == 0 ? products[monomial] : Integer(0);
    }
    if (anyNonzero(extended)) {
      co_await [&] { return self(component + 1, extended); };
    }
    const std::uint32_t largest = largestSetWithATerm(most, widths[component]);
    // the sets with their last bit past `last`: T's F_0..F_most, T's size and its bits' sum
    const auto extend = [&](this const auto &more, const std::vector<Integer> &setCoefficients, std::int64_t last,
                            std::uint32_t size, std::uint64_t bitSum) -> Walk {
      for (auto bit = static_cast<std::uint32_t>(last + 1); bit < widths[component] && !stopped; ++bit) {
        if (std::ranges::all_of(std::views::iota(std::size_t{0}, monomials.size()), [&](std::size_t monomial) {
              const std::optional<std::uint64_t> zeroing = modulus.leastZeroingBitSum(twosOf(products[monomial]));
              return monomials[monomial].exponents[component] == 0 || (zeroing && bitSum + bit >= *zeroing);
            })) {
          break; // this set, those with a larger last bit and their supersets: 0 mod M
        }
        if (!charge((std::uint64_t{most} * most) + monomials.size())) {
          co_return std::monostate{};
        }
        std::vector<Integer> withBit(most + 1, Integer(0)); // F_0..F_most of T ∪ {bit}
        for (std::uint32_t exponent = 1; exponent <= most; ++exponent) {
          Integer binomial(1);
          for (std::uint32_t taken = 1; taken <= exponent; ++taken) {
            if (!math::check_for_compilation_stop(ctx)) {
              stopped = true;
              co_return std::monostate{};
            }
            binomial = math::divexact(binomial * Integer(exponent - taken + 1), Integer(taken));
            withBit[exponent] +=
                binomial * math::power2(static_cast<std::uint64_t>(taken) * bit) * setCoefficients[exponent - taken];
          }
          withBit[exponent] = math::denotation::mod(withBit[exponent], reducing);
        }
        for (std::size_t monomial = 0; monomial < monomials.size(); ++monomial) {
          if (!math::check_for_compilation_stop(ctx)) {
            stopped = true;
            co_return std::monostate{};
          }
          const std::uint32_t exponent = monomials[monomial].exponents[component];
          extended[monomial] = exponent > 0 && exponent <= most && !products[monomial].is_zero()
                                   ? math::denotation::mod(products[monomial] * withBit[exponent], reducing)
                                   : Integer(0);
        }
        bits.push_back(firstBits[component] + bit);
        if (anyNonzero(extended)) {
          co_await [&] { return self(component + 1, extended); };
        }
        if (size + 1 < largest) {
          co_await [&] { return more(withBit, bit, size + 1, bitSum + bit); };
        }
        bits.pop_back();
      }
      co_return std::monostate{};
    };
    if (largest > 0) {
      std::vector<Integer> emptySetCoefficients(most + 1, Integer(0));
      emptySetCoefficients[0] = Integer(1);
      co_await [&] { return extend(emptySetCoefficients, -1, 0, 0); };
    }
    co_return std::monostate{};
  };
  std::vector<Integer> coefficients;
  for (const PhaseMonomial &monomial : monomials) {
    coefficients.push_back(math::denotation::mod(monomial.coefficient, reducing));
  }
  (void)Walk::run([&] { return fromComponent(0, coefficients); });
  return !stopped;
}

// The monomials of ±(x + c_1)·…·(x + c_k) mod |M| for the walk, those of exponent 1 and more whose coefficient is not
// 0 (the constant is a global phase, no term): the factors multiplied in one at a time, a product and a sum for each
// coefficient held, k(k + 1) operations mod |M| in all and never a number of the integers' expansion. nullopt past the
// meter.
std::optional<std::vector<PhaseMonomial>> monomialsOfProduct(const PhasePolynomial &polynomial, const Modulus &modulus,
                                                             const math::Context &ctx) {
  const std::uint64_t factors = polynomial.factorOffsets.size();
  if (!chargeModularOperations(ctx, SaturatingCount(factors) * (factors + 1), modulus,
                               "a phase polynomial's coefficients")) {
    return std::nullopt;
  }
  const Integer &reducing = modulus.value;
  std::vector<Integer> coefficients{math::denotation::mod(Integer(1), reducing)}; // of x^0, x^1, …
  for (const Integer &offset : polynomial.factorOffsets) {
    coefficients.emplace_back(0);
    for (std::size_t exponent = coefficients.size() - 1; exponent > 0; --exponent) {
      if (!math::check_for_compilation_stop(ctx)) {
        return std::nullopt;
      }
      coefficients[exponent] =
          math::denotation::mod((coefficients[exponent] * offset) + coefficients[exponent - 1], reducing);
    }
    coefficients[0] = math::denotation::mod(coefficients[0] * offset, reducing);
  }
  std::vector<PhaseMonomial> monomials;
  for (std::size_t exponent = 1; exponent < coefficients.size(); ++exponent) {
    if (!math::check_for_compilation_stop(ctx)) {
      return std::nullopt;
    }
    Integer coefficient = polynomial.productIsNegated ? math::denotation::mod(-coefficients[exponent], reducing)
                                                      : std::move(coefficients[exponent]);
    if (!coefficient.is_zero()) {
      monomials.push_back({.exponents = {static_cast<std::uint32_t>(exponent)}, .coefficient = std::move(coefficient)});
    }
  }
  return monomials;
}

// The bits of the register a term can hold. Where |M| = 2^t they are each component's lowest t: 2^b is 0 mod M from
// bit t on, so x and x mod 2^t give P the same value mod M and no term holds a higher bit. For any other M, every bit.
struct LiveBits {
  llvm::SmallVector<std::uint32_t> ofComponent; // how many of each component's lowest bits
  std::uint64_t total = 0;
};
LiveBits liveBitsOf(llvm::ArrayRef<std::uint32_t> widths, const Modulus &modulus) {
  LiveBits live;
  for (const std::uint32_t width : widths) {
    const auto bits =
        modulus.isPowerOfTwo ? static_cast<std::uint32_t>(std::min<std::uint64_t>(width, modulus.twos)) : width;
    live.ofComponent.push_back(bits);
    live.total += bits;
  }
  return live;
}

// P's value mod |M| at a point of the register, one coordinate a component. A product of factors is multiplied out
// at the point, a product and a sum a factor. A sum of monomials takes each component's powers in ascending order,
// each from the one before by the power of their gap (modular exponentiation: two products a bit of the gap), then a
// product a component for each monomial. Each modular operation counts itself as it is made, the same at every point,
// so that the count charged for the points is the count made (operationsAPoint).
class PointEvaluator {
public:
  PointEvaluator(const PhasePolynomial &polynomial, std::size_t components, const Modulus &modulus,
                 const math::Context &context)
      : polynomial_(polynomial), modulus_(modulus), context_(context), exponents_(components), powers_(components) {
    for (std::size_t component = 0; component < components; ++component) {
      for (const PhaseMonomial &monomial : polynomial.monomials) {
        exponents_[component].push_back(monomial.exponents[component]);
      }
      marble::sort(exponents_[component]);
      const auto repeated = std::ranges::unique(exponents_[component]);
      exponents_[component].erase(repeated.begin(), repeated.end());
      powers_[component].resize(exponents_[component].size());
    }
    (void)at(llvm::SmallVector<std::uint64_t>(components, 0));
    operationsAPoint_ = std::exchange(operations_, SaturatingCount(0));
  }

  // The modular operations of one evaluation: those at() made at a point, counted once at the origin.
  [[nodiscard]] SaturatingCount operationsAPoint() const { return operationsAPoint_; }

  [[nodiscard]] std::optional<Integer> at(llvm::ArrayRef<std::uint64_t> point) {
    const Integer &reducing = modulus_.value;
    if (!polynomial_.factorOffsets.empty()) {
      const Integer x = Integer::from_natural(point.front());
      Integer product = math::denotation::mod(Integer(1), reducing);
      for (const Integer &offset : polynomial_.factorOffsets) {
        if (!math::check_for_compilation_stop(context_)) {
          return std::nullopt;
        }
        product = multiplied(product, added(x, offset));
      }
      return polynomial_.productIsNegated ? math::denotation::mod(-product, reducing) : product;
    }
    for (std::size_t component = 0; component < exponents_.size(); ++component) {
      const Integer x = Integer::from_natural(point[component]);
      Integer power = math::denotation::mod(Integer(1), reducing);
      std::uint32_t before = 0;
      for (std::size_t distinct = 0; distinct < exponents_[component].size(); ++distinct) {
        if (!math::check_for_compilation_stop(context_)) {
          return std::nullopt;
        }
        const std::uint32_t exponent = exponents_[component][distinct];
        if (exponent != before) {
          power = multiplied(power, raised(x, exponent - before));
        }
        powers_[component][distinct] = power;
        before = exponent;
      }
    }
    Integer value(0);
    for (const PhaseMonomial &monomial : polynomial_.monomials) {
      Integer term = monomial.coefficient;
      for (std::size_t component = 0; component < exponents_.size(); ++component) {
        if (!math::check_for_compilation_stop(context_)) {
          return std::nullopt;
        }
        const auto found = std::ranges::lower_bound(exponents_[component], monomial.exponents[component]);
        term = multiplied(term, powers_[component][static_cast<std::size_t>(found - exponents_[component].begin())]);
      }
      value = added(value, term);
    }
    return math::denotation::mod(value, modulus_.value);
  }

private:
  // a·b mod |M|, a modular operation.
  Integer multiplied(const Integer &a, const Integer &b) {
    operations_ = operations_ + 1;
    return math::denotation::mod(a * b, modulus_.value);
  }
  // a + b, a modular operation.
  Integer added(const Integer &a, const Integer &b) {
    operations_ = operations_ + 1;
    return a + b;
  }
  // x^gap mod |M| by modular exponentiation: two modular operations a bit of the gap.
  Integer raised(const Integer &x, std::uint32_t gap) {
    operations_ = operations_ + (2 * static_cast<std::uint64_t>(std::bit_width(gap)));
    return math::power_modulo(x, Integer(static_cast<std::int64_t>(gap)), modulus_.value);
  }

  const PhasePolynomial &polynomial_;
  const Modulus &modulus_;
  const math::Context &context_;
  std::vector<std::vector<std::uint32_t>> exponents_; // each component's distinct exponents, ascending
  std::vector<std::vector<Integer>> powers_;          // the point's coordinate to each of them
  SaturatingCount operations_{0};                     // made since the last count
  SaturatingCount operationsAPoint_{0};
};

// The modular operations of P's values at every point of the live bits: an evaluation a point, then a difference a
// point for each live bit (the subset lattice's transform) and one more a point.
SaturatingCount pointValuesOperations(const PointEvaluator &evaluator, const LiveBits &live) {
  return (evaluator.operationsAPoint() + live.total + 1) * (std::uint64_t{1} << live.total);
}

// The sets the walk can reach, at most, in one component of `live` bits whose sets are no larger than `largest`: every
// such nonempty set, or where |M| = 2^t only those whose bits sum below Modulus::leastZeroingBitSum (the walk's
// pruning, for a product with no factor of 2). Counted by the bits in turn, each taken or not: sets[size][sum].
std::optional<SaturatingCount> setsWalkedAtMost(std::uint32_t live, std::uint32_t largest, const Modulus &modulus,
                                                const math::Context &ctx) {
  const std::uint64_t mostSum = (std::uint64_t{live} * (live > 0 ? live - 1 : 0)) / 2;
  const std::optional<std::uint64_t> zeroing = modulus.leastZeroingBitSum(0);
  const std::uint64_t sums = zeroing ? std::min(*zeroing, mostSum + 1) : 1; // one class: any sum
  if (sums == 0) {
    return SaturatingCount(0); // |M| = 1: every numerator is 0
  }
  const std::uint32_t sizes = std::min(live, largest);
  std::vector<std::vector<std::uint64_t>> sets(sizes + 1, std::vector<std::uint64_t>(sums, 0));
  sets[0][0] = 1;
  for (std::uint32_t bit = 0; bit < live; ++bit) {
    for (std::uint32_t size = std::min(bit + 1, sizes); size > 0; --size) {
      if (!math::check_for_compilation_stop(ctx)) {
        return std::nullopt;
      }
      for (std::uint64_t sum = sums; sum-- > 0;) {
        const std::uint64_t earlier = zeroing ? sum - std::min<std::uint64_t>(sum, bit) : 0;
        if (!zeroing || sum >= bit) {
          sets[size][sum] += sets[size - 1][earlier];
        }
      }
    }
  }
  SaturatingCount total(0);
  for (std::uint32_t size = 1; size <= sizes; ++size) {
    for (const std::uint64_t count : sets[size]) {
      total = total + count;
    }
  }
  return total;
}

// Whether P's values at every point are the way taken: they cost fewer modular operations than the walk of the sets,
// by each way's count, and their upfront charge fits in the work left. When the charge does not fit, the set walk
// makes the same visits in the same order.
bool pointValuesAreTaken(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial,
                         const Modulus &modulus, const math::Context &ctx) {
  const LiveBits live = liveBitsOf(widths, modulus);
  if (live.total > kMostPointBits) {
    return false;
  }
  const bool product = !polynomial.factorOffsets.empty();
  const std::uint64_t terms = product ? polynomial.factorOffsets.size() : polynomial.monomials.size();
  SaturatingCount walked(1); // the product of each component's sets and its empty one
  std::uint64_t largestExponent = 0;
  for (std::size_t component = 0; component < widths.size(); ++component) {
    std::uint64_t exponent = product ? terms : 0;
    for (const PhaseMonomial &monomial : polynomial.monomials) {
      exponent = std::max<std::uint64_t>(exponent, monomial.exponents[component]);
    }
    largestExponent = std::max(largestExponent, exponent);
    const std::uint32_t largest = largestSetWithATerm(exponent, live.ofComponent[component]);
    const auto sets = setsWalkedAtMost(live.ofComponent[component], largest, modulus, ctx);
    if (!sets) {
      return false;
    }
    walked = walked * (*sets + 1);
  }
  const SaturatingCount walk =
      (walked * ((SaturatingCount(largestExponent) * largestExponent) + terms)) + (product ? terms * (terms + 1) : 0);
  const SaturatingCount values = pointValuesOperations(PointEvaluator(polynomial, widths.size(), modulus, ctx), live);
  return walk.exceeds(values) && affordsModularOperations(ctx, values, modulus);
}

} // namespace

bool forEachPhaseTermBySetWalk(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial,
                               const Integer &modulus, const math::Context &ctx, PhaseTermVisitor visit) {
  if (modulus.is_zero()) {
    return true; // phase(P, 0) = 1: no term
  }
  const Modulus reducing(modulus);
  if (polynomial.factorOffsets.empty()) {
    return walkSets(widths, polynomial.monomials, reducing, ctx, visit);
  }
  const std::optional<std::vector<PhaseMonomial>> monomials = monomialsOfProduct(polynomial, reducing, ctx);
  return monomials && walkSets(widths, *monomials, reducing, ctx, visit);
}

// n_S = Σ_(U ⊆ S) (−1)^|S \ U|·P(the point whose bits are U): P's values at the 2^W points of the W live bits, then,
// for each bit in turn, every value whose point has the bit less the value of the point without it (the transform of
// the subsets' lattice, W·2^(W−1) differences), which leaves n_S at the point whose bits are S. The sets are then
// visited in the walk's order.
bool forEachPhaseTermFromPointValues(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial,
                                     const Integer &modulus, const math::Context &ctx, PhaseTermVisitor visit) {
  if (modulus.is_zero()) {
    return true; // phase(P, 0) = 1: no term
  }
  const Modulus reducing(modulus);
  const LiveBits live = liveBitsOf(widths, reducing);
  if (live.total > kMostPointBits) {
    return false;
  }
  const std::uint64_t points = std::uint64_t{1} << live.total;
  PointEvaluator evaluate(polynomial, widths.size(), reducing, ctx);
  if (!chargeModularOperations(ctx, pointValuesOperations(evaluate, live), reducing, "a phase polynomial's values")) {
    return false;
  }

  const llvm::SmallVector<std::uint32_t> firstLiveBit = firstRegisterBits(live.ofComponent); // among the live ones
  std::vector<Integer> values;
  values.reserve(points);
  llvm::SmallVector<std::uint64_t> point(widths.size(), 0);
  for (std::uint64_t at = 0; at < points; ++at) {
    if (!math::check_for_compilation_stop(ctx)) {
      return false;
    }
    for (std::size_t component = 0; component < widths.size(); ++component) {
      point[component] = (at >> firstLiveBit[component]) & ((std::uint64_t{1} << live.ofComponent[component]) - 1);
    }
    std::optional<Integer> value = evaluate.at(point);
    if (!value) {
      return false;
    }
    values.push_back(*std::move(value));
  }
  for (std::uint64_t bit = 1; bit < points; bit <<= 1U) {
    for (std::uint64_t without = 0; without < points; ++without) {
      if (!math::check_for_compilation_stop(ctx)) {
        return false;
      }
      if ((without & bit) == 0) {
        Integer &value = values[without | bit];
        value -= values[without];
        if (value.sign() < 0) {
          value += reducing.value;
        }
      }
    }
  }

  // The walk's order: a component's set as it stands with the later components' sets, then the sets that extend it.
  struct Frame {
    std::size_t component = 0;
    std::uint32_t nextBit = 0; // the next bit of the component to extend its set by
    bool laterComponentsVisited = false;
    bool addedBit = false; // whether entering the frame added a bit, taken back as it ends
  };
  const llvm::SmallVector<std::uint32_t> firstRegisterBit = firstRegisterBits(widths);
  llvm::SmallVector<Frame> frames{Frame{}};
  llvm::SmallVector<std::uint32_t> bits;      // the set, by the register's bits
  llvm::SmallVector<std::uint64_t> pointBits; // the same bits among the live ones
  std::uint64_t at = 0;
  while (!frames.empty()) {
    if (!math::check_for_compilation_stop(ctx)) {
      return false;
    }
    Frame &frame = frames.back();
    const std::size_t component = frame.component;
    if (component == widths.size()) {
      if (!bits.empty() && !values[at].is_zero() && !visit(bits, values[at])) {
        return false;
      }
      frames.pop_back();
      continue;
    }
    if (!frame.laterComponentsVisited) {
      frame.laterComponentsVisited = true;
      frames.push_back(Frame{.component = component + 1});
      continue;
    }
    if (frame.nextBit < live.ofComponent[component]) {
      const std::uint32_t bit = frame.nextBit++;
      bits.push_back(firstRegisterBit[component] + bit);
      pointBits.push_back(std::uint64_t{1} << (firstLiveBit[component] + bit));
      at |= pointBits.back();
      frames.push_back(Frame{.component = component, .nextBit = bit + 1, .addedBit = true});
      continue;
    }
    if (frame.addedBit) {
      at &= ~pointBits.pop_back_val();
      bits.pop_back();
    }
    frames.pop_back();
  }
  return true;
}

bool forEachPhaseTerm(llvm::ArrayRef<std::uint32_t> widths, const PhasePolynomial &polynomial, const Integer &modulus,
                      const math::Context &ctx, PhaseTermVisitor visit) {
  if (modulus.is_zero()) {
    return true; // phase(P, 0) = 1: no term
  }
  const bool takePointValues = pointValuesAreTaken(widths, polynomial, Modulus(modulus), ctx);
  if (!math::check_for_compilation_stop(ctx)) {
    return false;
  }
  return takePointValues ? forEachPhaseTermFromPointValues(widths, polynomial, modulus, ctx, visit)
                         : forEachPhaseTermBySetWalk(widths, polynomial, modulus, ctx, visit);
}

} // namespace marble::construct
