#pragma once

// The frequency at which a symbol's modulus is largest on a grid of fractions of the turn: a witness's choice, by balls
// (a move counts only where its modulus is certainly larger), never a certificate (the bound is evaluated exactly at
// the frequency chosen).

#include <cstdint>
#include <utility>
#include <vector>

#include "marble/math/Integer.h"
#include "marble/math/RealBall.h"

namespace marble::certify {

// An offset d modulo 2^64, all the grid reads of it: its turns are p/2^j with j <= 63, and p·d modulo 2^j depends on d
// modulo 2^j alone. Every integer has one (an offset of 2^63 or -2^64 as well as a small one).
std::uint64_t frequencyResidue(const math::Integer &offset);

// The symbol Σ_d c_d·e^(i d·t)'s offsets (one entry per component, each its frequencyResidue) and its coefficients'
// values at one target.
struct Samples {
  std::vector<std::vector<std::uint64_t>> offsets;
  std::vector<std::pair<math::RealBall, math::RealBall>> coefficients; // real and imaginary parts, as balls
};

// The unit circle at k/2^bits turns, in order of k, for bits up to Certifier::kCharacterBits: each point's cosine and
// sine, as balls of the exact angle.
const std::vector<std::pair<math::RealBall, math::RealBall>> &frequencyTurns(unsigned bits);

// The symbol's modulus at frequency p_i/2^bits on component i, with mask = 2^bits − 1, as a ball.
math::RealBall modulusAt(const Samples &s, const std::vector<std::pair<math::RealBall, math::RealBall>> &turn,
                         const std::vector<std::uint64_t> &p, std::uint64_t mask);

// The numerators (one per component, over 2^bits) of the largest |a| on the grid: the extremes {0, 1/2}^r started from
// (every one while r ≤ `exhaustive`, else the two uniform ones), then each component scanned over the whole grid in
// turn until no scan certainly raises the value (a move counts only where the balls order it above).
std::vector<std::uint64_t> bestFrequency(const Samples &s, std::size_t components, unsigned bits,
                                         std::size_t exhaustive);

} // namespace marble::certify
