#pragma once

// The dense reduction's trees (Dense.h's reduce). Each column j is cleared along a spanning tree of the hypercube on
// the unfinished rows, leaves first, each rotation moving a row's entry onto its parent's; tree edges join rows one
// bit apart, so every rotation is a two-level gate. The walk is generic over the entries' representation E: exact
// values (DenseReduce.cpp), or V by its rows' and columns' square roots (DenseScaled.cpp), whose rotations stay
// rational. E reads and rotates them:
//   columns();
//   zero(r, c): v[r][c] decided 0;  sign(r, c): its sign, 0 for 0, nullopt where it is not decided;
//   smaller(a, b, c): |v[a][c]| < |v[b][c]| decided;
//   unit(lo, hi, j, toLo): (cos φ, sin φ) = (X, Y)/ρ, (X, Y) = (v[lo][j], −v[hi][j]) where the parent is lo, else
//     (v[hi][j], v[lo][j]), ρ = √(X² + Y²);
//   rotate(lo, hi, j, toLo, done): the pair to (c·lo − s·hi, s·lo + c·hi) on the columns not done, column j's to ρ on
//     the parent and 0 on the other;
//   negate(r, done): −1 on the columns not done;  finish(j, done): row j's columns not done to 0 (nothing reads row j
//     after);
//   stopReason(): why a rotation stopped (the scales' number bound or the meter), else nullopt.
// Those three read real entries (E::phased false). A representation of complex entries (E::phased true,
// DenseReduce.cpp's) reads a pair through align instead, rotates it as align read it, and reads a column's last
// entry through phaseOfLastEntry:
//   align(lo, hi, j, toLo, done): the pair given one phase, Rz(δ) on it where its entries' phases differ by other than
//     0 or π (applied to the columns not done and to column j), and its values against that phase (a PairInOnePhase);
//     nullopt where a value it needs is not decided, or the meter refuses its work;
//   rotate(pair, done): the pair's Ry, as align read it;
//   phaseOfLastEntry(j): ψ where row j's entry is e^(iψ), nullopt where the entry is not decided nonzero;
//   turnRow(j, partner, ψ, done): row j times e^(−iψ) (to 1), the partner times e^(iψ), on the columns not done.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "Construct/Dense.h"

namespace marble::construct::tree {

// The rows not finished (no earlier column's own row) in breadth-first order from j over the hypercube's edges (one
// bit apart), and each one's parent (2^d where it is not reached).
std::pair<std::vector<std::uint64_t>, std::vector<std::uint64_t>> tree(std::uint64_t j, unsigned d,
                                                                       const std::vector<bool> &finished);

// atan2(Y, X) from (cos, sin) using only the sign it needs (DenseReduce.cpp); nullopt where neither sign is decided.
std::optional<math::XId> atan2(math::ExactExprs &x, std::pair<math::XId, math::XId> unit, std::optional<int> sy,
                               std::optional<int> sx, bool steep);

// A pair of a column's entries given one phase (a phased representation's align): its rows and column and which of
// them is the parent, the Rz that gave them one phase where one was needed, the phase u they then share, and their
// real values against u as the real reduction reads a pair: ρ = √(X² + Y²), (cos φ, sin φ) = (X, Y)/ρ, the signs of
// the cosine and the sine, and whether |Y| < |X| is decided (`steep`: arcsin is the better conditioned, atan2's).
// Example: (1, i)/√2 on rows 0 and 1, onto row 0: Rz(−π/2), u = e^(iπ/4), ρ = 1, (cos φ, sin φ) = (1, −1)/√2.
struct PairInOnePhase {
  std::uint64_t low = 0;
  std::uint64_t high = 0;
  std::uint64_t column = 0;
  bool ontoLow = true; // the parent is the low row
  std::optional<math::XId> turn;
  math::XId phase;
  math::XId radius;
  std::pair<math::XId, math::XId> cosineAndSine;
  int cosineSign = 0;
  int sineSign = 0;
  bool steep = false;
};

// The bit of a partner for row j, one bit apart and not finished (so that the reduced columns are 0 there): the top bit
// where j has none (the ancilla's, for a block encoding's V), else j's lowest 0 bit, else any bit to a row not
// finished; nullopt where every neighbour is finished.
std::optional<unsigned> partnerBit(std::uint64_t j, unsigned d, const std::vector<bool> &finished);

// The reduction taking the columns in `columns`' order, each to its own row; a reason where a sign is not decided, or
// where a column's entry lies on a row its tree does not reach (finished rows can cut the hypercube; never in the
// natural order, where the rows left are those ≥ j).
template <class E>
std::expected<std::vector<TwoLevel>, select::UnfinishedReason>
reduceInOrder(math::ExactExprs &x, E &v, unsigned d, const std::vector<std::uint64_t> &columns) {
  const std::uint64_t rows = std::uint64_t{1} << d;
  const math::XId two = x.number(math::Rational(2));
  std::vector<TwoLevel> out;
  std::vector<bool> finished(rows, false);
  std::vector<bool> done(v.columns(), false);
  for (const std::uint64_t j : columns) {
    done[j] = true;
    const auto [order, parent] = tree(j, d, finished);
    for (std::uint64_t r = 0; r < rows; ++r) {
      if (parent[r] == rows && !finished[r] && !v.zero(r, j)) {
        return std::unexpected(select::UnfinishedReason::unprovedCut); // no path through unfinished rows
      }
    }
    bool moved = false;
    for (std::size_t k = order.size(); k-- > 1;) {
      const std::uint64_t b = order[k];
      const std::uint64_t a = parent[b];
      if (v.zero(b, j)) {
        continue;
      }
      const std::uint64_t bitMask = a ^ b;
      const std::uint64_t lo = (a & bitMask) == 0 ? a : b;
      const std::uint64_t hi = lo ^ bitMask;
      const bool toLo = a == lo;
      const auto bit = static_cast<unsigned>(std::countr_zero(bitMask));
      std::optional<math::XId> phi;
      if constexpr (E::phased) {
        const std::optional<PairInOnePhase> pair = v.align(lo, hi, j, toLo, done);
        if (!pair.has_value()) {
          return std::unexpected(x.context().meter_refused() ? select::UnfinishedReason::budget
                                                             : select::UnfinishedReason::unresolvedDecision);
        }
        if (pair->turn.has_value()) {
          out.push_back(TwoLevel{.at = lo, .bit = bit, .angle = *pair->turn, .gate = TwoLevelGate::rz});
        }
        phi = atan2(x, pair->cosineAndSine, pair->sineSign, pair->cosineSign, pair->steep);
        if (!phi.has_value()) {
          return std::unexpected(x.context().meter_refused() ? select::UnfinishedReason::budget
                                                             : select::UnfinishedReason::unresolvedDecision);
        }
        v.rotate(*pair, done);
      } else {
        const std::optional<int> below = v.sign(lo, j);
        const std::optional<int> above = v.sign(hi, j);
        const std::optional<int> sx = toLo ? below : above;
        const std::optional<int> sy = !toLo ? below : above.has_value() ? std::optional(-*above) : std::nullopt;
        const bool steep = sx.has_value() && *sx != 0 && v.smaller(toLo ? hi : lo, toLo ? lo : hi, j);
        phi = atan2(x, v.unit(lo, hi, j, toLo), sy, sx, steep);
        if (!phi.has_value()) {
          return std::unexpected(x.context().meter_refused() ? select::UnfinishedReason::budget
                                                             : select::UnfinishedReason::unresolvedDecision);
        }
        v.rotate(lo, hi, j, toLo, done);
      }
      if (const auto reason = v.stopReason()) {
        return std::unexpected(*reason);
      }
      moved = moved || a == j;
      out.push_back(TwoLevel{.at = lo, .bit = bit, .angle = x.mul(two, *phi)});
    }
    if constexpr (E::phased) { // row j holds e^(iψ): Rz on rows j and a partner takes it to 1
      const std::optional<math::XId> turn = v.phaseOfLastEntry(j);
      if (!turn.has_value()) {
        return std::unexpected(x.context().meter_refused() ? select::UnfinishedReason::budget
                                                           : select::UnfinishedReason::unresolvedDecision);
      }
      if (x.is_zero(*turn) != math::Truth::yes) {
        const std::optional<unsigned> bit = partnerBit(j, d, finished);
        if (!bit.has_value()) {
          return std::unexpected(select::UnfinishedReason::scopeRestriction);
        }
        const std::uint64_t partner = j ^ (std::uint64_t{1} << *bit);
        // Rz(θ) multiplies the pair's lower row by e^(−iθ/2): θ = 2ψ where j is the lower, −2ψ where the upper
        const bool lower = ((j >> *bit) & 1U) == 0;
        out.push_back(TwoLevel{.at = std::min(j, partner),
                               .bit = *bit,
                               .angle = x.mul(x.number(math::Rational(lower ? 2 : -2)), *turn),
                               .gate = TwoLevelGate::rz});
        v.turnRow(j, partner, *turn, done);
        if (const auto reason = v.stopReason()) {
          return std::unexpected(*reason);
        }
      }
    } else if (!moved) { // row j holds ±1, untouched: −1 is fixed by Ry(2π) = −I on rows j and a partner
      const std::optional<int> sign = v.sign(j, j);
      if (!sign.has_value()) {
        return std::unexpected(x.context().meter_refused() ? select::UnfinishedReason::budget
                                                           : select::UnfinishedReason::unresolvedDecision);
      }
      if (*sign < 0) {
        const std::optional<unsigned> bit = partnerBit(j, d, finished);
        if (!bit.has_value()) {
          return std::unexpected(select::UnfinishedReason::scopeRestriction);
        }
        const std::uint64_t partner = j ^ (std::uint64_t{1} << *bit);
        out.push_back(TwoLevel{.at = std::min(j, partner), .bit = *bit, .angle = x.mul(two, x.pi())});
        v.negate(j, done);
        v.negate(partner, done);
      }
    }
    v.finish(j, done);
    finished[j] = true;
  }
  return out;
}

using Run =
    std::function<std::expected<std::vector<TwoLevel>, select::UnfinishedReason>(const std::vector<std::uint64_t> &)>;
// Runs the reduction in the columns' own order, or with `sparsest` also sparsest first, keeping whichever takes fewer
// rotations (Dense.h). `entries` counts each column's nonzero entries; `run` reduces in a given order.
std::expected<std::vector<TwoLevel>, select::UnfinishedReason> ordered(const std::vector<std::uint64_t> &entries,
                                                                       bool sparsest, const Run &run);

// The reduction over exact values in that order (DenseReduce.cpp), the scaled one's fallback past its bound.
std::expected<std::vector<TwoLevel>, select::UnfinishedReason> reduceValues(math::ExactExprs &x,
                                                                            std::vector<std::vector<math::XId>> v,
                                                                            unsigned d,
                                                                            const std::vector<std::uint64_t> &order);

} // namespace marble::construct::tree
