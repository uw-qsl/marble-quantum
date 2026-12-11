// The frequency at which a symbol's modulus is largest (Frequency.h).

#include "Certify/Frequency.h"

#include <array>
#include <utility>

#include <flint/arb.h>
#include <flint/fmpq.h>

#include "Certify/Certifier.h"
#include "marble/math/RealBall.h"

namespace marble::certify {

namespace {

// The precision of the search's balls: the coefficients' own balls are their approximation's.
constexpr long kFrequencyBits = 64;

} // namespace

// |a| at the frequency p_i/2^j on component i, p_i·d_i summed modulo 2^j (wrapping 64-bit arithmetic is exact modulo
// 2^j for j ≤ 63, and each d_i is held modulo 2^64).
math::RealBall modulusAt(const Samples &s, const std::vector<std::pair<math::RealBall, math::RealBall>> &turn,
                         const std::vector<std::uint64_t> &p, std::uint64_t mask) {
  math::RealBall realSum = math::RealBall::of(math::Rational(0), kFrequencyBits);
  math::RealBall imaginarySum = realSum;
  for (std::size_t t = 0; t < s.offsets.size(); ++t) {
    std::uint64_t k = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
      k += s.offsets[t][i] * p[i];
    }
    const auto &[real, imaginary] = s.coefficients[t];
    const auto &[cosine, sine] = turn[k & mask];
    realSum = realSum.add(real.mul(cosine, kFrequencyBits).sub(imaginary.mul(sine, kFrequencyBits), kFrequencyBits),
                          kFrequencyBits);
    imaginarySum = imaginarySum.add(
        real.mul(sine, kFrequencyBits).add(imaginary.mul(cosine, kFrequencyBits), kFrequencyBits), kFrequencyBits);
  }
  const math::RealBall squared =
      realSum.mul(realSum, kFrequencyBits).add(imaginarySum.mul(imaginarySum, kFrequencyBits), kFrequencyBits);
  return *squared.sqrt(kFrequencyBits); // a sum of squares holds no negative point alone
}

std::uint64_t frequencyResidue(const math::Integer &offset) {
  constexpr std::uint64_t kWordBits = 64;
  return fmpz_get_ui(math::modulo_power2(offset, kWordBits).raw()); // in [0, 2^64): one word
}

const std::vector<std::pair<math::RealBall, math::RealBall>> &frequencyTurns(unsigned bits) {
  // Every coarser grid is a subset of the finest grid, whose points are enclosed once per process.
  static const auto grids = [] {
    constexpr unsigned finestBits = Certifier::kCharacterBits;
    constexpr std::uint64_t size = std::uint64_t{1} << finestBits;
    std::array<std::vector<std::pair<math::RealBall, math::RealBall>>, finestBits + 1> out;
    auto &finest = out.back();
    finest.reserve(size);
    for (std::uint64_t k = 0; k < size; ++k) {
      math::Rational angle; // 2k/2^bits, in units of π
      fmpq_set_ui(angle.raw(), 2 * k, size);
      std::pair<math::RealBall, math::RealBall> point;
      arb_sin_cos_pi_fmpq(point.second.raw(), point.first.raw(), angle.raw(), kFrequencyBits);
      finest.push_back(std::move(point));
    }
    for (unsigned coarse = 0; coarse < finestBits; ++coarse) {
      const auto stride = std::uint64_t{1} << (finestBits - coarse);
      out[coarse].reserve(size / stride);
      for (std::uint64_t k = 0; k < size; k += stride) {
        out[coarse].push_back(finest[k]);
      }
    }
    return out;
  }();
  return grids[bits];
}

std::vector<std::uint64_t> bestFrequency(const Samples &s, std::size_t components, unsigned bits,
                                         std::size_t exhaustive) {
  const auto &turn = frequencyTurns(bits);
  const std::uint64_t size = turn.size();
  const std::uint64_t mask = size - 1;
  std::vector<std::uint64_t> best(components, 0);
  math::RealBall value = math::RealBall::of(math::Rational(-1), kFrequencyBits);
  const std::uint64_t starts = components <= exhaustive ? (std::uint64_t{1} << components) : 2;
  for (std::uint64_t start = 0; start < starts; ++start) {
    std::vector<std::uint64_t> p(components, 0);
    for (std::size_t i = 0; i < components; ++i) {
      p[i] = components <= exhaustive ? (((start >> i) & 1U) != 0 ? size / 2 : 0) : (start != 0 ? size / 2 : 0);
    }
    math::RealBall here = modulusAt(s, turn, p, mask);
    for (bool moved = true; moved;) {
      moved = false;
      for (std::size_t i = 0; i < components; ++i) {
        std::uint64_t at = p[i];
        for (std::uint64_t k = 0; k < size; ++k) {
          p[i] = k;
          math::RealBall v = modulusAt(s, turn, p, mask);
          if (v.above(here)) {
            here = std::move(v);
            at = k;
            moved = true;
          }
        }
        p[i] = at;
      }
    }
    if (here.above(value)) {
      value = std::move(here);
      best = p;
    }
  }
  return best;
}

} // namespace marble::certify
