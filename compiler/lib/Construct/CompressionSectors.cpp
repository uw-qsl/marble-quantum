// The compression's per-sector frames (CompressionData.h): each window's columns are reduced on the bits they vary on
// alone, under a flag of the bits they do not, rather than over the whole register.

#include <algorithm>

#include "Construct/CompressionData.h"
#include "Construct/CompressionResidue.h"
#include "marble/math/Sorting.h"

namespace marble::construct {

using math::XId;

namespace {

using Columns = std::vector<std::vector<XId>>; // one window's columns, each over the register's codes

// Column 0 of `rows` (2^a rows) split at bit q into a tensor factor: every row r with the bit clear and its partner
// r|2^q hold a multiple of one pair, decided exactly; the pair (lo, hi) of the first row with a nonzero one. none where
// column 0 is not a product at the bit.
std::optional<std::pair<XId, XId>> factorAt(math::ExactExprs &x, const Columns &rows, unsigned q) {
  const std::uint64_t bit = std::uint64_t{1} << q;
  std::optional<std::pair<XId, XId>> pivot;
  for (std::uint64_t r = 0; r < rows.size(); ++r) {
    if ((r & bit) != 0 || (decidedZero(x, rows[r][0]) && decidedZero(x, rows[r | bit][0]))) {
      continue;
    }
    const XId lo = rows[r][0];
    const XId hi = rows[r | bit][0];
    if (!pivot) {
      pivot = {lo, hi};
    } else if (!decidedZero(x, x.sub(x.mul(lo, pivot->second), x.mul(hi, pivot->first)))) {
      return std::nullopt;
    }
  }
  return pivot;
}

// The ANDs a frame's gates take beside `extra` more controls, and its rotations: a gate under c controls c − 1 ANDs, a
// two-level rotation's controls the other a − 1 bits (SectorCounts.cpp prices them so).
struct FrameCost {
  std::uint64_t ands = 0;
  std::uint64_t rotations = 0;
};
FrameCost costOf(const SectorFrame &f, unsigned a, unsigned extra) {
  const auto ands = [&](std::size_t own) { return own + extra >= 2 ? own + extra - 1 : 0; };
  FrameCost out;
  for (const FrameGate &g : f.prelude) {
    out.ands += ands(g.controls.size());
    out.rotations += g.kind == FrameGate::Kind::ry ? 1 : 0;
  }
  out.ands += f.rotations.size() * ands(a == 0 ? 0 : a - 1);
  out.rotations += f.rotations.size();
  return out;
}

// The columns' frame on the active bits, whose 2^a rows are the codes read on them. The prelude peels column 0's
// tensor factors, each by the one-qubit rotation that takes its pair to (1, 0), applied to every column; then, where
// column 1 is a product's residue, the chain takes it to e_1. The chain is kept only where, under the window's own
// controls (`flagged`: the flag of its fixed bits, one) and under one more (a combinator's), its ANDs are no more at
// both and fewer at one, and its rotations no more; under several more controls the tree's fewer gates can cost less.
// The reduction then takes the remaining columns to e_i.
std::expected<SectorFrame, select::UnfinishedReason> frameOn(math::ExactExprs &x, const Columns &columns,
                                                             const std::vector<unsigned> &active, std::uint64_t codes,
                                                             bool flagged, select::SearchOutcome *outcome) {
  const XId zero = x.number(math::Rational(0));
  FrameRows rows(std::size_t{1} << active.size(), std::vector<XId>(columns.size(), zero));
  for (std::uint64_t code = 0; code < codes; ++code) {
    std::uint64_t row = 0;
    for (std::size_t q = 0; q < active.size(); ++q) {
      row |= ((code >> active[q]) & 1U) << q;
    }
    for (std::size_t c = 0; c < columns.size(); ++c) {
      if (columns[c][code] != zero) {
        rows[row][c] = columns[c][code];
      }
    }
  }
  SectorFrame out;
  for (unsigned q = 0; q < active.size(); ++q) {
    const std::optional<std::pair<XId, XId>> pair = factorAt(x, rows, q);
    if (pair) {
      const auto rotated = rotateOnto(x, rows, q, {}, pair->first, pair->second, out.prelude);
      if (!rotated)
        return std::unexpected(rotated.error());
    }
  }
  const auto a = static_cast<unsigned>(active.size());
  const auto finish = [&](SectorFrame f, FrameRows r) -> std::expected<SectorFrame, select::UnfinishedReason> {
    std::expected<std::vector<TwoLevel>, select::UnfinishedReason> rotations = reduce(x, std::move(r), a);
    if (!rotations) {
      return std::unexpected(rotations.error());
    }
    f.rotations = *std::move(rotations);
    return f;
  };
  FrameRows chained = rows;
  SectorFrame withResidue = out;
  std::expected<SectorFrame, select::UnfinishedReason> plain = finish(std::move(out), std::move(rows));
  if (!reduceResidue(x, chained, withResidue.prelude)) {
    return plain;
  }
  std::expected<SectorFrame, select::UnfinishedReason> residue = finish(std::move(withResidue), std::move(chained));
  if (!residue || !plain) {
    return residue ? residue : plain;
  }
  const unsigned own = flagged ? 1 : 0;
  const FrameCost r0 = costOf(*residue, a, own);
  const FrameCost r1 = costOf(*residue, a, own + 1);
  const FrameCost p0 = costOf(*plain, a, own);
  const FrameCost p1 = costOf(*plain, a, own + 1);
  const bool noMore = r0.ands <= p0.ands && r1.ands <= p1.ands && r0.rotations <= p0.rotations;
  if (outcome != nullptr)
    outcome->include({.attempt = "sector frame", .reason = select::UnfinishedReason::unprovedCut});
  return noMore && (r0.ands < p0.ands || r1.ands < p1.ands) ? residue : plain;
}

} // namespace

bool sectorFrames(math::ExactExprs &x, const std::vector<Columns> &left, const std::vector<Columns> &right,
                  unsigned width, std::uint64_t budget, std::vector<Window> &windows, select::SearchOutcome *outcome) {
  const XId zero = x.number(math::Rational(0));
  const std::uint64_t codes = std::uint64_t{1} << width;
  std::vector<Window> out = windows;
  for (std::size_t j = 0; j < windows.size(); ++j) {
    // the codes where some column of either side is not 0
    std::vector<bool> support(codes, false);
    for (const Columns *side : {&left[j], &right[j]}) {
      for (const std::vector<XId> &column : *side) {
        for (std::uint64_t code = 0; code < codes; ++code) {
          support[code] = support[code] || column[code] != zero;
        }
      }
    }
    const auto first = std::ranges::find(support, true);
    if (first == support.end()) {
      return false;
    }
    const auto at = static_cast<std::uint64_t>(first - support.begin());
    std::vector<bool> varies(width, false);
    for (std::uint64_t code = 0; code < codes; ++code) {
      for (unsigned t = 0; t < width && support[code]; ++t) {
        varies[t] = varies[t] || ((code ^ at) >> t & 1U) != 0;
      }
    }
    Window &w = out[j];
    for (unsigned t = 0; t < width; ++t) {
      if (varies[t]) {
        w.active.push_back(t);
      }
    }
    // a fixed bit made active (the lowest): the core's e position qubits are active bits, so where the columns vary on
    // fewer the lowest fixed bits join them; and one more where the columns fill the active bits' space and the
    // reduction has no partner row to negate the last column by (a unitary of determinant −1)
    const auto promote = [&] {
      const auto fixedBit = std::ranges::find(varies, false);
      if (fixedBit == varies.end()) {
        return false;
      }
      const auto t = static_cast<unsigned>(fixedBit - varies.begin());
      w.active.push_back(t);
      varies[t] = true;
      marble::sort(w.active);
      return true;
    };
    // the frame's work on 2^a rows (the frame's guard, per window): two reductions of m² rows' operations (with
    // the chain and without) and the chain's a² gates on m columns, within the budget
    const std::uint64_t m = right[j].size();
    while (w.active.size() < w.e) {
      if (!promote()) {
        return false;
      }
    }
    for (;;) {
      const auto a = w.active.size();
      if (a >= 63) {
        if (outcome != nullptr)
          outcome->include({.attempt = "sector frame", .reason = select::UnfinishedReason::sizeLimit});
        return false;
      }
      const auto operations =
          (math::SaturatingCount(2) * m * m + math::SaturatingCount(a) * a * m) * (std::uint64_t{1} << a);
      if (!select::SearchOutcome::permitsNodes(outcome, "sector frame", operations, budget)) {
        return false;
      }
      const bool flagged = w.active.size() < width; // fixed bits: the window's flag over its frames
      std::expected<SectorFrame, select::UnfinishedReason> r = frameOn(x, right[j], w.active, codes, flagged, outcome);
      std::expected<SectorFrame, select::UnfinishedReason> l =
          left[j] == right[j] ? r : frameOn(x, left[j], w.active, codes, flagged, outcome);
      if (r && l) {
        w.frameRight = *std::move(r);
        w.frameLeft = *std::move(l);
        break;
      }
      // only a unitary of determinant −1, the columns filling their space, has a missing partner row that one more bit
      // gives; a sign not decided stays so
      if (m != (std::uint64_t{1} << w.active.size()) || !promote()) {
        if (outcome != nullptr) {
          if (!r)
            outcome->include({.attempt = "sector frame", .reason = r.error()});
          if (!l)
            outcome->include({.attempt = "sector frame", .reason = l.error()});
        }
        return false;
      }
    }
    for (unsigned t = 0; t < width; ++t) {
      if (!varies[t]) {
        w.fixed.emplace_back(t, ((at >> t) & 1U) != 0);
      }
    }
  }
  // the windows' flags must be disjoint: every two windows fix some bit differently
  for (std::size_t j = 0; j < out.size(); ++j) {
    for (std::size_t k = j + 1; k < out.size(); ++k) {
      const bool apart = std::ranges::any_of(out[j].fixed, [&](const auto &bit) {
        return std::ranges::any_of(
            out[k].fixed, [&](const auto &other) { return other.first == bit.first && other.second != bit.second; });
      });
      if (!apart) {
        return false;
      }
    }
  }
  windows = std::move(out);
  return true;
}

} // namespace marble::construct
