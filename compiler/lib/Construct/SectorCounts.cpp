#include "Construct/CompressionData.h"

#include <algorithm>

#include "Construct/FusedSides.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/InternalDiagnostic.h"

namespace marble::construct {

using math::Rational;
using math::XId;

mlir::LogicalResult countSectorEmbedding(MatchContext &cx, const SectorEmbedding &d, select::Inventory &inventory) {
  math::ExactExprs &x = cx.exact;
  const std::vector<math::Integer> &extents = d.extents;
  const unsigned bits = d.width;
  const auto number = [&](std::uint64_t k) { return x.number(Rational(static_cast<std::int64_t>(k))); };
  const auto gate = [&](select::GateKind kind, unsigned controls, std::optional<XId> angle = std::nullopt) {
    inventory.groups.push_back(
        select::GateGroup{.kind = kind, .controls = controls, .angle = angle, .count = number(1)});
  };
  // the qubits: the data register, the scaling qubit, the dense ancilla and the window flag (the sector frames: the
  // flags only where a window needs them); no temporary is live across gates, so every ladder is a gate's own and the
  // count is exact under any controls
  const bool anyF = std::ranges::any_of(d.windows, needsF);
  const bool anyG = std::ranges::any_of(d.windows, needsG);
  const std::uint64_t held = d.sectors ? 2 + (anyF ? 1 : 0) + (anyG ? 1 : 0) : 3;
  inventory = select::Inventory{.width = number(bits), .ancillas = number(held), .temporaries = number(0)};
  if (d.flags) {
    for (const math::Integer &extent : extents) {
      const std::expected<std::vector<PaddingBlock>, math::Error> padding = paddingBlocks(extent);
      if (!padding) {
        return reportInternalError(cx.queries.terms().here(), "counting a compressed register's padding",
                                   padding.error());
      }
      const std::vector<PaddingBlock> &blocks = *padding;
      inventory.ancillas = x.add(inventory.ancillas, number(blocks.empty() ? 0 : 1));
      for (const PaddingBlock &block : blocks) {
        gate(select::GateKind::x, static_cast<unsigned>(math::register_width(extent)) - block.bits);
      }
    }
  }
  for (std::size_t k = 0; k < extents.size(); ++k) {
    basesLemma(x, d.change[k], static_cast<unsigned>(math::register_width(extents[k])), false, inventory);
  }
  basesLemma(x, d.right, bits, false, inventory);
  gate(select::GateKind::ry, 0, d.rest);
  if (d.negative) {
    gate(select::GateKind::gphase, 0, x.pi());
  }
  for (const Window &w : d.windows) {
    // the core's gates: the correction, the phase, the dense core, under one control where any flag holds them
    const auto core = [&](unsigned controls) {
      select::Inventory inside{.width = number(bits), .ancillas = number(0), .temporaries = number(0)};
      inside.groups.push_back(
          select::GateGroup{.kind = select::GateKind::ry, .angle = w.correction, .count = number(1)});
      if (d.negative) {
        inside.groups.push_back(
            select::GateGroup{.kind = select::GateKind::gphase, .angle = x.pi(), .count = number(1)});
      }
      coreLemma(x, w.core, inside);
      const select::Inventory under = select::controlled(inside, controls);
      inventory.groups.insert(inventory.groups.end(), under.groups.begin(), under.groups.end());
    };
    if (d.sectors) {
      const auto frame = [&](const SectorFrame &side, bool inverted) {
        select::Inventory inside{.width = number(bits), .ancillas = number(0), .temporaries = number(0)};
        for (const FrameGate &g : side.prelude) { // one qubit under its own controls
          const auto controls = static_cast<unsigned>(g.controls.size());
          switch (g.kind) {
          case FrameGate::Kind::ry:
            inside.groups.push_back(select::GateGroup{.kind = select::GateKind::ry,
                                                      .controls = controls,
                                                      .angle = inverted ? x.neg(*g.angle) : *g.angle,
                                                      .count = number(1)});
            break;
          case FrameGate::Kind::x:
            inside.groups.push_back(
                select::GateGroup{.kind = select::GateKind::x, .controls = controls, .count = number(1)});
            break;
          }
        }
        basesLemma(x, side.rotations, static_cast<unsigned>(w.active.size()), inverted, inside);
        const select::Inventory under = select::controlled(inside, needsF(w) ? 1 : 0);
        inventory.groups.insert(inventory.groups.end(), under.groups.begin(), under.groups.end());
      };
      const unsigned others = static_cast<unsigned>(w.active.size()) - w.e;
      if (needsF(w)) {
        gate(select::GateKind::x, static_cast<unsigned>(w.fixed.size())); // f, computed
      }
      frame(w.frameRight, false);
      if (needsG(w)) {
        gate(select::GateKind::x, others + (needsF(w) ? 1 : 0)); // g, computed
      }
      core(needsG(w) || needsF(w) ? 1 : 0);
      if (needsG(w)) {
        gate(select::GateKind::x, others + (needsF(w) ? 1 : 0)); // and uncomputed
      }
      frame(w.frameLeft, true);
      if (needsF(w)) {
        gate(select::GateKind::x, static_cast<unsigned>(w.fixed.size()));
      }
      continue;
    }
    const unsigned literals = bits - w.e;
    if (literals > 0) {
      gate(select::GateKind::x, literals); // the flag, computed
    }
    core(literals > 0 ? 1 : 0);
    if (literals > 0) {
      gate(select::GateKind::x, literals); // and uncomputed
    }
  }
  basesLemma(x, d.left, bits, true, inventory);
  for (std::size_t k = 0; k < extents.size(); ++k) {
    basesLemma(x, d.change[k], static_cast<unsigned>(math::register_width(extents[k])), true, inventory);
  }
  return mlir::success();
}

} // namespace marble::construct
