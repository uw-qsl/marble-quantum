#pragma once

#include <string>

#include "Construct/Declaration.h"
#include "Construct/MatrixFacts.h"
#include "Construct/SectorCircuitTerms.h"

namespace marble::declaration {

// Orthogonal sectors carry the dense blocks and the remaining subspace carries a scalar.
struct Compression : Construction<{.family = "compression", .name = ""}>, OfferedBySelection {
  struct FromSelection {
    std::vector<math::Integer> extents;
    unsigned width;
    BasisTurns coordinates;
    std::vector<BasisTurn> left;
    std::vector<BasisTurn> right;
    ScalingAmplitude remaining;
    SectorLayout layout;
    bool padding;
    std::vector<Sector> sectors;
    math::XId maximum;
    bool normIsExact;
    std::string description;
  };
  struct Prepared {
    SectorWindows windows;
    Formula maximum;
    Formula norm_is_exact; // 1 where the maximum is the largest singular value, else 0
    std::string description;
  };

  [[nodiscard]] Accepted<Prepared> when(EntryRegisters registers, const FromSelection &piece) const {
    if (piece.sectors.empty() || piece.coordinates.size() != piece.extents.size())
      return {};
    auto windows = sector_windows(registers, column.qubits(), piece.extents, piece.width, piece.coordinates, piece.left,
                                  piece.right, piece.remaining, piece.layout, piece.padding, piece.sectors);
    if (!windows)
      return {};
    return Prepared{.windows = *std::move(windows),
                    .maximum = formula_of(registers, piece.maximum),
                    .norm_is_exact = Formula(piece.normIsExact ? 1 : 0),
                    .description = piece.description};
  }

  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return prepared.maximum; }

  [[nodiscard]] MatrixFacts facts(const Prepared &prepared) const {
    return {.largest_singular_value_is_subnormalization = prepared.norm_is_exact,
            .isometry = Formula(0),
            .coisometry = Formula(0),
            .row_sum = {},
            .column_sum = {}};
  }

  [[nodiscard]] std::vector<std::string> description(const Prepared &prepared) const { return {prepared.description}; }

  // The padding flags; the code to the sectors' basis; a scaling qubit turned to the rest's amplitude; each window's
  // dense core on its qubits and a spare one, where the code is in the window, with the scaling qubit's correction;
  // the code back from the basis on the rows' side.
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const SectorWindows &windows = prepared.windows;
    const Qubits code = column.qubits();
    // a component's change of coordinates: its tail, then its head under no control in force
    const auto basis = [](const ComponentBasis &component) {
      return sequence({unitary_circuit_of(component.tail, component.part),
                       uncontrolled(unitary_circuit_of(component.head, component.part))});
    };
    return sequence({
        repeat(windows.padded, [&](const PaddedComponent &padded) { return padding_flag(padded, code); }),
        repeat(windows.coordinates, [&](const ComponentBasis &component) { return inverse(basis(component)); }),
        inverse(unitary_circuit_of(windows.right, code)),
        with_fresh_qubits({Index(1), Index(1), windows.window_flags, windows.other_flags},
                          [&](const std::vector<Qubits> &fresh) {
                            const Qubits scale = fresh[0];
                            const Qubits spare = fresh[1];
                            const Qubits window = fresh[2];
                            const Qubits others = fresh[3];
                            return sequence({
                                rotate_y(scale.bit(0), windows.rest),
                                repeat(windows.sign, [&](const Formula &sign) { return phase(sign); }),
                                repeat(windows.prefix,
                                       [&](const PrefixWindow &w) {
                                         return prefix_window(w, code, scale, spare, window, windows.sign);
                                       }),
                                repeat(windows.framed,
                                       [&](const FramedWindow &w) {
                                         return framed_window(w, code, scale, spare, window, others, windows.sign);
                                       }),
                                unitary_circuit_of(windows.left, code),
                                repeat(windows.coordinates, basis),
                                move(code, row.qubits()),
                                postselect_zero(scale),
                                postselect_zero(spare),
                                postselect_zero(window),
                                postselect_zero(others),
                            });
                          }),
    });
  }

private:
  // A padded component's flag: a fresh qubit, flipped for each aligned block of the component's padding codes and
  // kept where it is 0.
  [[nodiscard]] static Circuit padding_flag(const PaddedComponent &padded, Qubits code) {
    const Qubits part = code.component(padded.component);
    return with_fresh_qubits(1, [&](Qubits flag) {
      return sequence({
          repeat(padded.blocks,
                 [&](const PaddingCodes &block) {
                   return controlled_if(bits_hold(part, block.bits, block.values), x(flag.bit(0)));
                 }),
          postselect_zero(flag),
      });
    });
  }

  // A step of a frame: an X on its target, or its rotation about Y, where its controls hold their values.
  [[nodiscard]] static ReversibleCircuit frame_step(const FrameStep &step, Qubits active) {
    const Qubit target = active.bit(step.target);
    const ReversibleCircuit gate = step.turn.empty() ? x(target) : rotate_y(target, step.turn.front());
    return controlled_if(bits_hold(active, step.controls, step.values), gate);
  }

  // A frame on a window's active qubits: its steps in order, then its rotations.
  [[nodiscard]] static ReversibleCircuit frame(const WindowFrame &side, Qubits active) {
    return sequence({
        repeat(side.steps, [&](const FrameStep &step) { return frame_step(step, active); }),
        inverse(unitary_circuit_of(side.rotations, active)),
    });
  }

  // A frame taken back: its rotations inverted, then its steps the last first, each inverted.
  [[nodiscard]] static ReversibleCircuit frame_back(const WindowFrame &side, Qubits active) {
    return sequence({
        unitary_circuit_of(side.rotations, active),
        repeat(side.steps_back, [&](const FrameStep &step) { return inverse(frame_step(step, active)); }),
    });
  }

  // Where `held`: the scaling qubit's correction, the sign, and the dense core on the window's low qubits and the
  // spare one.
  [[nodiscard]] static Circuit core_where(const std::optional<Condition> &held, const SectorCore &core, Qubits low,
                                          Qubits scale, Qubits spare, const std::vector<Formula> &sign) {
    const Qubits work = joined({low.lowest(core.core_qubits), spare});
    return controlled_if(held, sequence({
                                   rotate_y(scale.bit(0), core.correction),
                                   repeat(sign, [&](const Formula &angle) { return phase(angle); }),
                                   unitary_completion(core.unitary, core.normalization, work),
                               }));
  }

  // The window's flag is set where the code's high qubits hold its address, the core runs under it, the flag is unset.
  // A window that is the whole code has no address and no flag.
  [[nodiscard]] static Circuit prefix_window(const PrefixWindow &w, Qubits code, Qubits scale, Qubits spare,
                                             Qubits window, const std::vector<Formula> &sign) {
    const auto address = bits_hold(code, w.address_bits, w.address_values);
    if (!address)
      return core_where(std::nullopt, w.core, code, scale, spare, sign);
    return sequence({
        controlled_by(*address, x(window.bit(0))),
        core_where(std::optional<Condition>(window.bit(0) == 1), w.core, code, scale, spare, sign),
        controlled_by(*address, x(window.bit(0))),
    });
  }

  // The window's flag is set where its fixed qubits hold their values (no flag where it fixes none); under it, the
  // frame on the active qubits, the core where the active qubits beyond its own are 0 (a second flag, where there are
  // such qubits), and the frame back.
  [[nodiscard]] static Circuit framed_window(const FramedWindow &w, Qubits code, Qubits scale, Qubits spare,
                                             Qubits window, Qubits others, const std::vector<Formula> &sign) {
    const Qubits active = w.active;
    const auto fixed = bits_hold(code, w.fixed_bits, w.fixed_values);
    const std::optional<Condition> flagged = fixed ? std::optional<Condition>(window.bit(0) == 1) : std::nullopt;
    const auto beyond = bits_hold(active, w.beyond_core, w.zeros);
    std::vector<Circuit> steps;
    if (fixed)
      steps.push_back(controlled_by(*fixed, x(window.bit(0))));
    steps.push_back(controlled_if(flagged, frame(w.right, active)));
    if (beyond) {
      // the second flag's controls: the window's flag where there is one, then the qubits beyond the core at 0
      const Condition zeros = flagged ? *flagged && *beyond : *beyond;
      steps.push_back(controlled_by(zeros, x(others.bit(0))));
      steps.push_back(core_where(std::optional<Condition>(others.bit(0) == 1), w.core, active, scale, spare, sign));
      steps.push_back(controlled_by(zeros, x(others.bit(0))));
    } else {
      steps.push_back(core_where(flagged, w.core, active, scale, spare, sign));
    }
    steps.push_back(controlled_if(flagged, frame_back(w.left, active)));
    if (fixed)
      steps.push_back(controlled_by(*fixed, x(window.bit(0))));
    return sequence(steps);
  }
};

} // namespace marble::declaration
