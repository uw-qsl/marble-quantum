// The exact Fourier transform's constant operations at one size (FourierTally.h): gate for gate as Gadgets.h and the
// lemma helpers of Arithmetic.cpp count them, at the constants StepFormsTransformsBases.cpp and FourierOdd.cpp add. Its
// work is polylog in a: the j < a of P_in's and P_out's additions fall in min(a, d) classes mod d, the order of 2 mod
// K, each counted once and weighted by the j it holds; P_out's product by K mod 2^a is a sum in closed form over K's
// bits and −1/K's 2-adic digits. What can take d steps is the walk around the orbit of 2 mod K, charged step by step.

#include "Construct/FourierTally.h"

#include <algorithm>
#include <array>

#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/ModularInverse.h"
#include "marble/math/Denotation.h"

namespace marble::construct {
namespace {

using math::Integer;
using Gates = FourierGates;

// A controlled adder's CNOTs on each middle one of its constant (circuit::addConstantControlled).
inline constexpr std::int64_t kControlledMiddleCnots = 10;

Integer pos(std::int64_t v) { return Integer(std::max<std::int64_t>(0, v)); }
std::int64_t tz(const Integer &k) { return static_cast<std::int64_t>(math::trailing_zeros(k)); }
std::int64_t ones(const Integer &k) { return static_cast<std::int64_t>(math::popcount(k)); }
Integer mod(const Integer &v, const Integer &m) { return math::denotation::mod(v, m); }
Integer count(std::uint64_t v) { return Integer(static_cast<std::int64_t>(v)); }

// The 1 bits of k strictly between tz(k) and w − 1, for k in (0, 2^w): the carries that are ORs (adder) or majorities
// (controlled adder).
std::int64_t middleOnes(std::uint64_t w, const Integer &k) {
  const std::int64_t top = math::bit(k, w - 1) ? 1 : 0;
  return std::max<std::int64_t>(0, ones(k) - 1 - top);
}

// x ← x + k mod 2^w (circuit::addConstant), k reduced: max(0, w − 2 − tz) ANDs, w − 1 − tz CNOTs, and
// popcount + 2·middle X.
Gates adder(std::uint64_t w, const Integer &k) {
  if (k.is_zero()) {
    return {};
  }
  const auto s = tz(k);
  const Integer carries = pos(static_cast<std::int64_t>(w) - 2 - s);
  return Gates{.ands = carries,
               .xs = Integer(ones(k) + 2 * middleOnes(w, k)),
               .cnots = pos(static_cast<std::int64_t>(w) - 1 - s),
               .carries = carries};
}

// flag ⊕= [x ≥ k] (circuit::compareAtLeast): max(0, w − 1 − tz) ANDs, 2·max(0, w − tz − popcount) X, one CNOT.
Gates comparator(std::uint64_t w, const Integer &k) {
  const Integer carries = pos(static_cast<std::int64_t>(w) - 1 - tz(k));
  return Gates{.ands = carries,
               .xs = Integer(2) * pos(static_cast<std::int64_t>(w) - tz(k) - ones(k)),
               .cnots = Integer(1),
               .carries = carries};
}

// The digits c_p of an odd 2-adic u below a: s0 = Σ c_p and s1 = Σ p·c_p over p < a.
struct Digits {
  Integer s0;
  Integer s1;
};

// The a controlled adders on a ≥ 1 bits of u·2^j mod 2^a, j < a, for an odd u of digits c_p: the one at j adds
// u mod 2^(a − j) shifted by j, so its carries are a − 1 − j, its ones S(a − j) (S(i) = Σ_(p < i) c_p) and its top bit
// c_(a − 1 − j), its middle ones the ones less 1 and the top but at j = a − 1 (one bit, none). Summed: Σ ones =
// Σ_(p < a) c_p·(a − p) = a·s0 − s1, Σ top = s0, Σ middle = Σ ones − (a − 1) − s0.
Gates shifted(const Integer &a, const Digits &u) {
  const Integer carries = a - Integer(1);
  const Integer ands = math::divexact(a * carries, Integer(2));
  const Integer onesSum = a * u.s0 - u.s1;
  return Gates{.ands = ands,
               .xs = Integer(0),
               .cnots = ands + onesSum + Integer(kControlledMiddleCnots) * (onesSum - carries - u.s0),
               .carries = carries};
}

// 2^a mod K, K odd past 1: a's bits from the top, a squaring each and a doubling where the bit is set.
Integer powerOfTwo(const Integer &a, const Integer &k) {
  Integer r(1);
  for (std::uint64_t i = a.bits(); i-- > 0;) {
    r = mod(r * r, k);
    if (math::bit(a, i)) {
      r = mod(r + r, k);
    }
  }
  return r;
}

// The slots at N = 2^a·K, K odd past 1, as they are added up stage by stage, and the work charged to the meter as it
// is done: each stage false past it.
class Tally {
public:
  // Its limbs are those of the largest numbers it handles: the accumulator's constants on 2·w(K) bits, counts up to a.
  Tally(const math::Context &ctx, const Integer &k, const Integer &a, const Integer &u)
      : ctx_(ctx), k_(k), a_(a), u_(u), n_(math::register_width(k)), limbs_(1 + ((2 * k.bits()) + a.bits()) / 64),
        out_{.slots = std::vector<Integer>(kFourierSlots, Integer(0))} {}

  // P_in, and P_out where a > 0: x_hi ← u·(2^a·x_hi + x_lo) mod K, the additions of u times x_lo's bits; k_lo = K·k₁
  // mod 2^a, k_hi −= 2^(−a)·k_lo mod K. The error of an inverse that does not exist (u or 2 no unit mod K: a caller's
  // fault, fourierConstants checks both).
  [[nodiscard]] std::expected<bool, math::Error> remainders() {
    // 2^a mod K by a's bits and 2^(−a) mod K by Euclid's steps, a bit of K's each
    if (!charge(a_.bits() + k_.bits())) {
      return false;
    }
    const Integer two = powerOfTwo(a_, k_);
    const Integer c = mod(u_ * two, k_);
    if (c != Integer(1)) { // the product by u·2^a mod K and back
      MARBLE_TRY(back, circuit::inverseModuloIfUnit(c, k_));
      for (std::uint64_t j = 0; j < n_; ++j) {
        if (!charge(2)) {
          return false;
        }
        addModulus(c * math::power2(j), Integer(1), FourierSlot::multiplyIn);
        addModulus(-(back * math::power2(j)), Integer(1), FourierSlot::multiplyIn);
      }
      swaps(count(n_));
    }
    if (a_.is_zero()) {
      return true;
    }
    MARBLE_TRY(twoInverse, circuit::inverseModuloIfUnit(two, k_)); // 2^(−a) mod K
    const std::optional<Digits> inverse = additions(twoInverse);
    if (!inverse) {
      return false;
    }
    // the product in place by K, a unit of Z_(2^a), unless K ≡ 1 mod 2^a, and back by K^(−1)
    if (a_ <= count(math::trailing_zeros(k_ - Integer(1)))) {
      return true;
    }
    Digits product{.s0 = Integer(0), .s1 = Integer(0)}; // K's bits below a
    for (std::uint64_t p = 0; p < k_.bits() && count(p) < a_; ++p) {
      if (!charge(1)) {
        return false;
      }
      if (math::bit(k_, p)) {
        product.s0 += Integer(1);
        product.s1 += count(p);
      }
    }
    gadget(shifted(a_, product), Integer(1), 0, FourierSlot::multiplyOut);
    gadget(shifted(a_, *inverse), Integer(1), 0, FourierSlot::multiplyOut);
    swaps(a_);
    return true;
  }

  // The odd transform's: the estimator's three attempts forward (−2^j under E_j) and three backwards (+2^j), n bits of
  // E each; the accumulator's K·2^j on 2n bits, added and taken off again in each of six decodes.
  [[nodiscard]] bool odd() {
    const Integer attempts(3);
    const Integer decodes(6);
    const Integer wrap = math::power2(2 * n_);
    for (std::uint64_t j = 0; j < n_; ++j) {
      if (!charge(4)) {
        return false;
      }
      addModulus(-math::power2(j), attempts, FourierSlot::estimate);
      addModulus(math::power2(j), attempts, FourierSlot::estimate);
      const Integer add = k_ * math::power2(j);
      gadget(fourierControlledAdder(2 * n_, mod(add, wrap)), decodes, 0, FourierSlot::accumulate);
      gadget(fourierControlledAdder(2 * n_, mod(wrap - add, wrap)), decodes, 0, FourierSlot::accumulate);
    }
    return true;
  }

  FourierTally take() { return std::move(out_); }

private:
  // The a additions of P_in, u·2^j mod K, and of P_out, −2^(j − a) mod K (`unit` 2^(−a)), by their classes mod d, the
  // order of 2 mod K: m = min(a, d) of them, class i holding a div m of the j and one more where i < a mod m (a < d:
  // each j its own class). And −1/K's digits below a (its inverse mod 2^a negated), the parities of 2^(−p) mod K: the
  // p = i + t·m of class i for t below its share.
  [[nodiscard]] std::optional<Digits> additions(const Integer &unit) {
    Integer m(0);
    Integer r(1);
    do {
      if (!charge(1)) {
        return std::nullopt;
      }
      r = mod(r + r, k_);
      m += Integer(1);
    } while (r != Integer(1) && m < a_);
    const Integer whole = math::denotation::div(a_, m);
    const Integer rest = mod(a_, m);
    Integer in = u_;
    Integer out = mod(-unit, k_);
    Integer half(1);
    Digits inverse{.s0 = Integer(0), .s1 = Integer(0)};
    for (Integer i(0); i < m; i += Integer(1)) {
      if (!charge(3)) {
        return std::nullopt;
      }
      const Integer times = i < rest ? whole + Integer(1) : whole;
      addModulus(in, times, FourierSlot::addIn);
      addModulus(out, times, FourierSlot::addOut);
      if (math::bit(half, 0)) {
        inverse.s0 += times;
        inverse.s1 += times * i + m * math::divexact(times * (times - Integer(1)), Integer(2));
      }
      in = mod(in + in, k_);
      out = mod(out + out, k_);
      half = math::divexact(math::bit(half, 0) ? half + k_ : half, Integer(2));
    }
    return inverse;
  }

  // `evaluations` units of the work (kFourierEvaluationOps a limb) charged before they are done: false past the meter.
  [[nodiscard]] bool charge(std::uint64_t evaluations) const {
    return ctx_
        .spend_ops(math::SaturatingCount(evaluations) * kFourierEvaluationOps * limbs_,
                   "the Fourier transform's constant gadgets")
        .has_value();
  }
  // `g` `times` over, under `held` controls in force around it (0 or 1); its stretch `slot` keeps 1 + the most carries
  // of its calls'.
  void gadget(const Gates &g, const Integer &times, unsigned held, FourierSlot slot) {
    const std::size_t at = held == 0 ? 0 : 3;
    out_.slots[at] += g.ands * times;
    out_.slots[at + 1] += g.xs * times;
    out_.slots[at + 2] += g.cnots * times;
    Integer &kept = out_.slots[static_cast<std::size_t>(slot)];
    kept = std::max(kept, g.carries + Integer(1));
  }
  // x += c mod K under a control in force, `times` over
  void addModulus(const Integer &c, const Integer &times, FourierSlot slot) {
    const Integer reduced = mod(c, k_);
    if (!reduced.is_zero()) {
      gadget(fourierModularAdder(n_, reduced, k_), times, 1, slot);
    }
  }
  void swaps(const Integer &n) { out_.slots[static_cast<std::size_t>(FourierSlot::swaps)] += n; }

  const math::Context &ctx_;
  const Integer &k_;
  const Integer &a_;
  const Integer &u_; // the twist, a unit mod K in [0, K)
  std::uint64_t n_;
  std::uint64_t limbs_;
  FourierTally out_;
};

} // namespace

// x ← x + [ctl]·k mod 2^w: max(0, w − 1 − tz) ANDs; CNOTs as many, popcount and 10·middle.
FourierGates fourierControlledAdder(std::uint64_t w, const Integer &k) {
  if (k.is_zero()) {
    return {};
  }
  const Integer carries = pos(static_cast<std::int64_t>(w) - 1 - tz(k));
  return Gates{.ands = carries,
               .xs = Integer(0),
               .cnots = carries + Integer(ones(k) + kControlledMiddleCnots * middleOnes(w, k)),
               .carries = carries};
}

// The comparator at M − k, the adder of k, the controlled adder of 2^w − M, the comparator at k, one X; its flag (a
// temporary) is beside the carries, the caller's to count.
FourierGates fourierModularAdder(std::uint64_t w, const Integer &k, const Integer &m) {
  const std::array<Gates, 4> parts{comparator(w, m - k), adder(w, k), fourierControlledAdder(w, math::power2(w) - m),
                                   comparator(w, k)};
  Gates out{.ands = Integer(0), .xs = Integer(1), .cnots = Integer(0), .carries = Integer(0)};
  for (const Gates &g : parts) {
    out.ands += g.ands;
    out.xs += g.xs;
    out.cnots += g.cnots;
    out.carries = std::max(out.carries, g.carries);
  }
  return out;
}

std::expected<std::optional<FourierTally>, math::Error> fourierConstants(const Integer &k, const Integer &a,
                                                                         const Integer &u, const math::Context &ctx) {
  if (k.sign() < 0 || a.sign() < 0 || (k > Integer(1) && !math::bit(k, 0))) {
    return std::nullopt;
  }
  if (k <= Integer(1)) { // no odd part: no gadget
    return FourierTally{.slots = std::vector<Integer>(kFourierSlots, Integer(0))};
  }
  const Integer twist = mod(u, k);
  if (math::gcd(twist, k) != Integer(1)) { // no unit: not a transform
    return std::nullopt;
  }
  Tally tally(ctx, k, a, twist);
  MARBLE_TRY(completed, tally.remainders());
  if (!completed || !tally.odd()) {
    return std::nullopt;
  }
  return tally.take();
}

} // namespace marble::construct
