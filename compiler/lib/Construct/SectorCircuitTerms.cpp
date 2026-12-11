#include <algorithm>
#include <ranges>

#include "Construct/FusedSides.h"
#include "Construct/Registers.h"
#include "Construct/SectorCircuitTerms.h"

#include "Construct/RegisterPlanTerms.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

namespace marble::construct {
namespace {

using circuit::Control;
using circuit::Qubit;

// The padding flag of each padded component: a flag qubit, postselected 0, X'd by one multi-controlled gate per
// aligned block of its padding codes (paddingBlocks).
void writePaddingFlags(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                       const std::vector<math::Integer> &extents) {
  const std::vector<std::vector<Qubit>> parts = components(reg, extents);
  for (std::size_t k = 0; k < extents.size(); ++k) {
    const std::expected<std::vector<PaddingBlock>, math::Error> padding = paddingBlocks(extents[k]);
    if (!padding) {
      b.reject(padding.error());
      return;
    }
    const std::vector<PaddingBlock> &blocks = *padding;
    if (blocks.empty()) {
      continue;
    }
    const mlir::Value flag = b.alloc(1);
    for (const PaddingBlock &block : blocks) {
      std::vector<Control> controls;
      for (unsigned bit = block.bits; bit < parts[k].size(); ++bit) {
        controls.push_back(Control{.qubit = parts[k][bit], .value = ((block.lo >> bit) & 1U) != 0});
      }
      b.x(Qubit{.reg = flag, .bit = 0}, controls);
    }
    b.postselect(flag);
  }
}

} // namespace

mlir::LogicalResult writeRegisterCircuit(const SectorEmbedding &d, LowerContext &lx, llvm::ArrayRef<Qubit> in,
                                         llvm::ArrayRef<Qubit> out) {
  circuit::CircuitBuilder &b = lx.builder;
  if (d.flags) {
    writePaddingFlags(b, in, d.extents);
  }
  writeBases(b, in, d.extents, d.change, false);
  writeRotations(b, in, d.right, false);
  const mlir::Value scale = b.alloc(1);
  const mlir::Value spare = b.alloc(1);
  // the window flag f (the sector frames: f for the fixed bits and g for the core's other active bits, each only
  // where a window needs it)
  const bool anyF = std::ranges::any_of(d.windows, needsF);
  const bool anyG = std::ranges::any_of(d.windows, needsG);
  const mlir::Value flagged = !d.sectors || anyF ? b.alloc(1) : mlir::Value();
  const mlir::Value others = d.sectors && anyG ? b.alloc(1) : mlir::Value();
  const Qubit z{.reg = scale, .bit = 0};
  const Qubit a{.reg = spare, .bit = 0};
  const math::XId pi = lx.exact.pi();
  b.ry(z, d.rest);
  if (d.negative) {
    b.gphase(pi);
  }
  for (const Window &w : d.windows) {
    // the flags this window uses, as qubits only where it uses them (a null register otherwise)
    const std::optional<Qubit> flagF = needsF(w) ? std::optional(Qubit{.reg = flagged, .bit = 0}) : std::nullopt;
    const std::optional<Qubit> flagG = needsG(w) ? std::optional(Qubit{.reg = others, .bit = 0}) : std::nullopt;
    // the core under `held`: the correction, the phase, the dense core on the low e qubits and a
    const auto core = [&](llvm::ArrayRef<Qubit> low, const std::vector<Control> &held) {
      const circuit::CircuitBuilder::Controlled under(b, held);
      b.ry(z, w.correction);
      if (d.negative) {
        b.gphase(pi);
      }
      std::vector<Qubit> work(low.begin(), low.begin() + w.e);
      work.push_back(a);
      writeCore(lx, w.core, work);
    };
    if (d.sectors) {
      std::vector<Qubit> active;
      active.reserve(w.active.size());
      for (const unsigned bit : w.active) {
        active.push_back(in[bit]);
      }
      std::vector<Control> fixed;
      fixed.reserve(w.fixed.size());
      for (const auto &[bit, value] : w.fixed) {
        fixed.push_back(Control{.qubit = in[bit], .value = value});
      }
      const std::vector<Control> underF =
          flagF ? std::vector<Control>{{.qubit = *flagF, .value = true}} : std::vector<Control>{};
      if (flagF) {
        b.x(*flagF, fixed);
      }
      const auto gate = [&](const FrameGate &g, bool inverted) {
        std::vector<Control> own;
        own.reserve(g.controls.size());
        for (const auto &[q, value] : g.controls) {
          own.push_back(Control{.qubit = active[q], .value = value});
        }
        switch (g.kind) {
        case FrameGate::Kind::ry:
          b.ry(active[g.bit], inverted ? lx.exact.neg(*g.angle) : *g.angle, own);
          break;
        case FrameGate::Kind::x:
          b.x(active[g.bit], own);
          break;
        }
      };
      const auto frame = [&](const SectorFrame &side, bool inverted) {
        const circuit::CircuitBuilder::Controlled under(b, underF);
        if (!inverted) {
          for (const FrameGate &g : side.prelude) {
            gate(g, false);
          }
        }
        writeRotations(b, active, side.rotations, inverted);
        if (inverted) {
          for (const FrameGate &g : std::views::reverse(side.prelude)) {
            gate(g, true);
          }
        }
      };
      frame(w.frameRight, false);
      // g: f (where used) and the other active bits 0
      std::vector<Control> zeros = underF;
      for (std::size_t q = w.e; q < active.size(); ++q) {
        zeros.push_back(Control{.qubit = active[q], .value = false});
      }
      if (needsG(w)) {
        b.x(*flagG, zeros);
        core(active, {Control{.qubit = *flagG, .value = true}});
        b.x(*flagG, zeros);
      } else {
        core(active, underF);
      }
      frame(w.frameLeft, true);
      if (flagF) {
        b.x(*flagF, fixed);
      }
      continue;
    }
    // the window's flag f: the code's bits from e up are the window's prefix
    const Qubit f{.reg = flagged, .bit = 0};
    std::vector<Control> literals;
    for (unsigned bit = w.e; bit < d.width; ++bit) {
      literals.push_back(Control{.qubit = in[bit], .value = ((w.offset >> bit) & 1U) != 0});
    }
    if (!literals.empty()) {
      b.x(f, literals);
    }
    core(in, literals.empty() ? std::vector<Control>{} : std::vector<Control>{{.qubit = f, .value = true}});
    if (!literals.empty()) {
      b.x(f, literals);
    }
  }
  writeRotations(b, in, d.left, true);
  writeBases(b, in, d.extents, d.change, true);
  transfer(b, in, out);
  b.postselect(scale);
  b.postselect(spare);
  if (flagged) {
    b.postselect(flagged);
  }
  if (others) {
    b.postselect(others);
  }
  return mlir::success();
}

mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const SectorEmbedding &data,
                                                                        MatchContext &match) {
  select::Inventory inventory;
  MARBLE_CHECK_OK(countSectorEmbedding(match, data, inventory));
  return declaration::RegisterCircuitPrice{.inventory = std::move(inventory), .claim = select::ExactCount{}};
}
} // namespace marble::construct

namespace marble::declaration {

std::optional<SectorWindows> sector_windows(const EntryRegisters &registers, Qubits code,
                                            const std::vector<math::Integer> &extents, unsigned width,
                                            const BasisTurns &coordinates, llvm::ArrayRef<BasisTurn> left,
                                            llvm::ArrayRef<BasisTurn> right, ScalingAmplitude remaining,
                                            SectorLayout layout, bool padding, llvm::ArrayRef<Sector> sectors) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  const bool framed = layout == SectorLayout::fixedBits;
  // each padded component's padding codes as aligned blocks: the qubits from the block's size up hold its bits
  std::vector<PaddedComponent> padded;
  for (std::size_t c = 0; padding && c < extents.size(); ++c) {
    const auto blocks = construct::paddingBlocks(extents[c]);
    if (!blocks) {
      (void)reportInternalError(reading.context.queries.terms().here(), "reading a compressed register's padding",
                                blocks.error());
      reading.recordFailure();
      return std::nullopt;
    }
    if (blocks->empty())
      continue;
    const auto bits = static_cast<unsigned>(math::register_width(extents[c]));
    PaddedComponent flagged{.component = Index(c), .blocks = {}};
    for (const construct::PaddingBlock &block : *blocks) {
      PaddingCodes codes;
      for (unsigned bit = block.bits; bit < bits; ++bit) {
        codes.bits.emplace_back(bit);
        codes.values.emplace_back(static_cast<unsigned>((block.lo >> bit) & 1U));
      }
      flagged.blocks.push_back(std::move(codes));
    }
    padded.push_back(std::move(flagged));
  }
  const auto core_of = [&](const Sector &w) {
    return SectorCore{.unitary = completed_matrix(registers, w.core),
                      .normalization = formula_of(registers, w.core.alpha),
                      .correction = formula_of(registers, w.correction),
                      .core_qubits = Index(w.e)};
  };
  const auto frame_of = [&](const construct::SectorFrame &frame, std::size_t active) {
    std::vector<FrameStep> steps;
    for (const construct::FrameGate &gate : frame.prelude) {
      FrameStep step{.target = Index(gate.bit), .controls = {}, .values = {}, .turn = {}};
      for (const auto &[position, value] : gate.controls) {
        step.controls.emplace_back(position);
        step.values.emplace_back(static_cast<unsigned>(value));
      }
      if (gate.kind == construct::FrameGate::Kind::ry)
        step.turn.push_back(formula_of(registers, *gate.angle));
      steps.push_back(std::move(step));
    }
    return WindowFrame{.steps = steps,
                       .steps_back = {steps.rbegin(), steps.rend()},
                       .rotations = found_basis(registers, frame.rotations, static_cast<unsigned>(active))};
  };
  std::vector<PrefixWindow> prefix;
  std::vector<FramedWindow> windows;
  bool anyFixed = false;
  bool anyBeyond = false;
  for (const Sector &w : sectors) {
    if (!framed) {
      PrefixWindow window{.core = core_of(w), .address_bits = {}, .address_values = {}};
      for (unsigned bit = w.e; bit < width; ++bit) {
        window.address_bits.emplace_back(bit);
        window.address_values.emplace_back(static_cast<unsigned>((w.offset >> bit) & 1U));
      }
      prefix.push_back(std::move(window));
      continue;
    }
    std::vector<Index> active_bits;
    active_bits.reserve(w.active.size());
    for (const unsigned bit : w.active)
      active_bits.emplace_back(bit);
    FramedWindow window{.core = core_of(w),
                        .active = qubits_at(code, active_bits),
                        .fixed_bits = {},
                        .fixed_values = {},
                        .beyond_core = {},
                        .zeros = {},
                        .right = frame_of(w.frameRight, w.active.size()),
                        .left = frame_of(w.frameLeft, w.active.size())};
    for (const auto &[bit, value] : w.fixed) {
      window.fixed_bits.emplace_back(bit);
      window.fixed_values.emplace_back(static_cast<unsigned>(value));
    }
    for (std::size_t position = w.e; position < w.active.size(); ++position) {
      window.beyond_core.emplace_back(position);
      window.zeros.emplace_back(0);
    }
    anyFixed = anyFixed || construct::needsF(w);
    anyBeyond = anyBeyond || construct::needsG(w);
    windows.push_back(std::move(window));
  }
  std::vector<Formula> sign;
  if (remaining.negative)
    sign.push_back(pi());
  return SectorWindows{.padded = std::move(padded),
                       .coordinates = side_basis(registers, code, extents, coordinates),
                       .right = found_basis(registers, right, width),
                       .left = found_basis(registers, left, width),
                       .rest = formula_of(registers, remaining.angle),
                       .sign = std::move(sign),
                       .window_flags = Index(!framed || anyFixed ? 1 : 0),
                       .other_flags = Index(framed && anyBeyond ? 1 : 0),
                       .prefix = std::move(prefix),
                       .framed = std::move(windows)};
}

} // namespace marble::declaration
