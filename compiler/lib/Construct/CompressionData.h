#pragma once

// Exact rotations and masks for the frames and sectors of a block.

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "Construct/Dense.h"

namespace marble::construct {

// A gate of a window's frame on its active bits, under `controls` of its own (an active bit, its value): Ry(angle) on
// `bit`, or an X on it. The prelude's.
struct FrameGate {
  enum class Kind : std::uint8_t { ry, x };
  Kind kind = Kind::ry;
  unsigned bit = 0;
  std::vector<std::pair<unsigned, bool>> controls;
  std::optional<math::XId> angle; // an Ry's
  friend bool operator==(const FrameGate &, const FrameGate &) = default;
};

// A window's frame on one side: the prelude, which splits the first column's tensor factors off (one qubit each) and,
// where the second column is a product's residue, takes it to e_1 by the chain (CompressionResidue.h); then
// the reduction's two-level rotations of the columns left. It takes column i to e_i; the other side's frame is its
// inverse, the reduction inverted and then the prelude, last first, each angle negated.
struct SectorFrame {
  std::vector<FrameGate> prelude;
  std::vector<TwoLevel> rotations;
  friend bool operator==(const SectorFrame &, const SectorFrame &) = default;
};

// One block's window of the frame's codes: 2^e codes from `offset` (a multiple of 2^e), the code's high bits the
// window's flag, the dense core on the low e bits, the rotation of the scaling qubit that takes the rest's amplitude
// to this window's.
struct Window {
  unsigned e = 0;
  std::uint64_t offset = 0;
  DenseCore core;
  math::XId correction;
  // The per-sector frame (SectorEmbedding::sectors): the bits the window's columns vary on (ascending; the e lowest are
  // the core's positions), the bits fixed with their values, and the frame's reductions on the active bits (right,
  // then left).
  std::vector<unsigned> active;
  std::vector<std::pair<unsigned, bool>> fixed;
  SectorFrame frameRight;
  SectorFrame frameLeft;
  friend bool operator==(const Window &, const Window &) = default;
};

struct SectorEmbedding {
  std::vector<math::Integer> extents;
  unsigned width = 0;
  std::vector<std::vector<TwoLevel>> change; // per component: K's reduction (empty where K is the identity)
  std::vector<TwoLevel> left;                // the frame's reduction on the rows' side (V), written inverted
  std::vector<TwoLevel> right;               // and on the columns' side (W), written as it is
  bool flags = false;                        // c ≠ 0: the padding flags on the input
  bool negative = false;                     // c < 0
  bool sectors = false;                      // the frames are the windows' own (Window::active), not left/right above
  math::XId rest;                            // the scaling qubit's first rotation, for the c-branch
  std::vector<Window> windows;
  friend bool operator==(const SectorEmbedding &, const SectorEmbedding &) = default;
};

// A component's padding codes m..2^w − 1 as aligned blocks, ascending: the codes whose bits from `bits` up are those of
// `lo`, 2^bits of them. The padding flag of a component is one multi-controlled X per block, no temporary live: the
// leaf's qubits are then exact under any controls (every ladder is a gate's own, transient; Inventory.cpp).
struct PaddingBlock {
  std::uint64_t lo = 0;
  unsigned bits = 0;
};
std::expected<std::vector<PaddingBlock>, math::Error> paddingBlocks(const math::Integer &extent);

// sectorFrames makes the per-sector frames of the windows from each
// window's columns on the left and on the right (as vectors over the register's codes; the same lists where c ≠ 0):
// the active and fixed bits, the reductions. It returns false, the windows untouched, where two windows' flags
// overlap, a reduction's sign is not decided, or its work ((2m² + a²·m) operations on 2^a rows, a the window's active
// bits: two reductions and the chain) passes `budget`.
bool sectorFrames(math::ExactExprs &x, const std::vector<std::vector<std::vector<math::XId>>> &left,
                  const std::vector<std::vector<std::vector<math::XId>>> &right, unsigned width, std::uint64_t budget,
                  std::vector<Window> &windows, select::SearchOutcome *outcome = nullptr);

// The flags a window needs (sectors only): f for its fixed bits, g for the core's other active bits.
inline bool needsF(const Window &w) { return !w.fixed.empty(); }
inline bool needsG(const Window &w) { return w.active.size() > w.e; }

mlir::LogicalResult countSectorEmbedding(MatchContext &cx, const SectorEmbedding &data, select::Inventory &inventory);

} // namespace marble::construct
