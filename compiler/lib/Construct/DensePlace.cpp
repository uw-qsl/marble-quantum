// Placing the reduction by minors' turns on a register (Dense.h's placeTurns). A two-level rotation needs its rows one
// bit apart, so CNOTs from a differing bit make each turn's rows so; they are kept, and later turns read the rows as
// relabeled. The relabeling, linear over GF(2), is undone wholly at the end (by Gauss–Jordan or by the kept CNOTs
// reversed, whichever is shorter), so the core's CNOTs multiply to the identity and a control in force need only take
// the rotations. Labels start as the rows' own or as their Gray codes, whichever takes fewer CNOTs; the rotations are
// the same either way.

#include <algorithm>
#include <bit>
#include <numeric>

#include "Construct/Dense.h"

namespace marble::construct {
namespace {

using Cnots = std::vector<std::pair<unsigned, unsigned>>;

// CNOT(control, target) on labels: every label with `control` set has `target` flipped.
void relabel(std::vector<std::uint64_t> &label, unsigned control, unsigned target) {
  for (std::uint64_t &l : label) {
    l ^= ((l >> control) & 1U) << target;
  }
}

// A placement of turns on the register: each V row's current label (a linear relabeling over GF(2), the CNOTs so far)
// and the rotations and CNOTs written.
struct Placement {
  std::vector<std::uint64_t> label;
  Placed out;
  std::uint64_t cnots = 0;

  void cnot(unsigned control, unsigned target, Cnots &into) {
    relabel(label, control, target);
    into.emplace_back(control, target);
  }
};

std::expected<Placement, std::string> placement(math::ExactExprs &x, const std::vector<Turn> &turns, unsigned d,
                                                bool fromGray) {
  Placement p;
  p.label.resize(std::size_t{1} << d);
  std::ranges::iota(p.label, std::uint64_t{0});
  Cnots pending;  // the CNOTs before the next rotation
  Cnots kept;     // every rotation's, in order
  if (fromGray) { // r to r ⊕ (r >> 1): bit i ^= bit i + 1, ascending
    for (unsigned i = 0; i + 1 < d; ++i) {
      p.cnot(i + 1, i, pending);
    }
  }
  // The next pair's CNOT count if this pair is joined on bit `pivot` of `mask` (the row with that bit set takes the
  // other differing bits): a one-step lookahead that picks the pivot.
  const auto after = [](std::vector<std::uint64_t> label, std::uint64_t mask, unsigned pivot, const Turn &next) {
    for (std::uint64_t &l : label) {
      if (((l >> pivot) & 1U) != 0) {
        l ^= mask & ~(std::uint64_t{1} << pivot);
      }
    }
    return std::popcount(label[next.first] ^ label[next.second]);
  };
  // Validate every turn up front: choosing a pivot reads the next turn as well.
  if (!std::ranges::all_of(turns, [&](const Turn &t) {
        return t.first != t.second && t.first < p.label.size() && t.second < p.label.size();
      })) {
    return std::unexpected("a dense core's turn is on one row, or off the register");
  }
  for (std::size_t k = 0; k < turns.size(); ++k) {
    const Turn &t = turns[k];
    const std::uint64_t mask = p.label[t.first] ^ p.label[t.second];
    unsigned pivot = static_cast<unsigned>(std::bit_width(mask)) - 1;
    if (std::popcount(mask) > 1 && k + 1 < turns.size()) { // the pivot that leaves the next pair nearest
      int best = after(p.label, mask, pivot, turns[k + 1]);
      for (unsigned b = 0; b < pivot; ++b) {
        if (((mask >> b) & 1U) != 0) {
          if (const int cost = after(p.label, mask, b, turns[k + 1]); cost < best) {
            best = cost;
            pivot = b;
          }
        }
      }
    }
    for (unsigned i = 0; i < d; ++i) { // the row with the pivot bit set takes the other differing bits
      if (i != pivot && ((mask >> i) & 1U) != 0) {
        p.cnot(pivot, i, pending);
      }
    }
    const std::uint64_t first = p.label[t.first];
    const std::uint64_t second = p.label[t.second];
    const bool firstLow = ((first >> pivot) & 1U) == 0;
    p.out.rotations.push_back(TwoLevel{.at = firstLow ? first : second,
                                       .bit = pivot,
                                       .angle = firstLow ? t.angle : x.neg(t.angle), // the pair the other way round
                                       .before = pending});
    kept.insert(kept.end(), pending.begin(), pending.end());
    pending.clear();
  }
  // Undo the relabeling wholly after the last rotation, not only where an input reaches: the core's CNOTs are written
  // uncontrolled, which is right only where they multiply to the identity (a control in force that is off leaves
  // them in place). Either the CNOTs after the last rotation (the Gray encoding where no turn follows it) plus
  // Gauss–Jordan over GF(2) on the labels (M·r, M's column j the label of 2^j; a CNOT adds the control's row to the
  // target's, taking M to I), or the kept CNOTs reversed in place of both (each is its own inverse: d − 1 for Gray's
  // ladder, where elimination takes more), whichever is shorter.
  Cnots eliminated = std::move(pending);
  const auto at = [&](unsigned row, unsigned column) {
    return ((p.label[std::uint64_t{1} << column] >> row) & 1U) != 0;
  };
  for (unsigned j = 0; j < d; ++j) {
    if (!at(j, j)) {
      for (unsigned i = j + 1; i < d; ++i) {
        if (at(i, j)) {
          p.cnot(i, j, eliminated);
          break;
        }
      }
    }
    for (unsigned r = 0; r < d; ++r) {
      if (r != j && at(r, j)) {
        p.cnot(j, r, eliminated);
      }
    }
  }
  Cnots reversed(kept.rbegin(), kept.rend());
  p.out.after = reversed.size() < eliminated.size() ? std::move(reversed) : std::move(eliminated);
  p.cnots = kept.size() + p.out.after.size();
  // Check on fresh labels that the CNOTs as placed multiply to the identity (Uncontrolled's premise).
  std::vector<std::uint64_t> label(p.label.size());
  std::ranges::iota(label, std::uint64_t{0});
  for (const auto &[control, target] : kept) {
    relabel(label, control, target);
  }
  for (const auto &[control, target] : p.out.after) {
    relabel(label, control, target);
  }
  for (std::uint64_t r = 0; r < label.size(); ++r) {
    if (label[r] != r) {
      return std::unexpected("a dense core's relabeling CNOTs do not multiply to the identity");
    }
  }
  return p;
}

} // namespace

std::expected<Placed, std::string> placeTurns(math::ExactExprs &x, const std::vector<Turn> &turns, unsigned d) {
  std::expected<Placement, std::string> natural = placement(x, turns, d, false);
  std::expected<Placement, std::string> gray = placement(x, turns, d, true);
  if (!natural.has_value() || !gray.has_value()) {
    return std::unexpected(natural.has_value() ? gray.error() : natural.error());
  }
  return std::move(gray->cnots < natural->cnots ? *gray : *natural).out;
}

} // namespace marble::construct
