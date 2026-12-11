#include "Construct/CircuitPlacement.h"

#include "Circuit/PassGates.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::declaration {

circuit::passes::Kind Circuit::circuitKind(Gate gate, bool reversed) {
  using Kind = circuit::passes::Kind;
  switch (gate) {
  case Gate::x:
    return Kind::x;
  case Gate::z:
    return Kind::z;
  case Gate::h:
    return Kind::h;
  case Gate::ry:
    return Kind::ry;
  case Gate::rz:
    return Kind::rz;
  case Gate::gphase:
    return Kind::gphase;
  case Gate::computeAnd:
    return reversed ? Kind::unand : Kind::andGate;
  case Gate::uncomputeAnd:
    return reversed ? Kind::andGate : Kind::unand;
  }
}

void Circuit::emitControlledX(Qubit control, Qubit target) {
  controls_.push_back(control == 1);
  emit(Gate::x, target);
  controls_.pop_back();
}

void Circuit::emit(Gate gate, std::optional<Qubit> target, std::optional<math::XId> angle) {
  ++visitedGates_;
  inputMayHaveChanged_ = true;
  auto controls = effectiveControls();
  if (!controls) {
    return;
  }
  if (gate == Gate::computeAnd && controls->size() < 2) {
    gate = Gate::x;
  }
  Instruction instruction{.gate = gate,
                          .target = target,
                          .controls = std::move(*controls),
                          .angle = angle,
                          .cancelsOutsideControls = !outsideControls_,
                          .controlSlices = controlSlices_};
  appendSequence(recordGate(std::move(instruction)));
}

bool Circuit::emptyAtPlacement(llvm::ArrayRef<SequenceNode> nodes, SequenceView view,
                               llvm::DenseMap<std::size_t, bool> &memo) {
  using Frame = TraversalFrame<std::size_t, bool>;
  return Frame::run(view.node, [&](std::size_t index) -> Frame {
    if (index == 0)
      co_return true;
    const auto &node = nodes[index];
    if (!node.mayBeEmpty)
      co_return false;
    if (const auto found = memo.find(index); found != memo.end())
      co_return found->second;
    bool empty = false;
    if (const auto *projection = std::get_if<Projection>(&node.contents);
        projection && node.barrierPresent && std::holds_alternative<FullRangeProjection>(projection->accept)) {
      // A full-range projection's extent belongs to the coordinate, independently of the trip.
      const auto presence = exact_.count(*node.barrierPresent, lower_->names);
      empty = presence && presence->is_zero();
    } else if (const auto *sequence = std::get_if<SequenceParts>(&node.contents)) {
      empty = true;
      for (const auto part : sequence->parts) {
        if (!(co_await part.node)) {
          empty = false;
          break;
        }
      }
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&node.contents)) {
      empty = co_await repeat->body.node;
    } else if (const auto *placement = std::get_if<SequencePlacement>(&node.contents)) {
      empty = co_await placement->view.node;
    } else if (const auto *choice = std::get_if<SequenceChoice>(&node.contents)) {
      if (co_await choice->yes.node)
        empty = co_await choice->no.node;
    }
    memo.try_emplace(index, empty);
    co_return empty;
  });
}

void Circuit::writeSequence(llvm::ArrayRef<SequenceNode> nodes, SequenceView view) {
  struct Trips {
    SequenceView body;
    std::size_t loop;
    math::Integer start;
    std::uint64_t remaining;
    bool reversed;
  };
  struct Unbind {
    std::size_t loop;
  };
  using Pending = std::variant<SequenceView, Trips, Unbind>;
  llvm::SmallVector<Pending> pending{view};
  llvm::DenseMap<std::size_t, bool> empty;
  const auto natural = [&](math::XId value, std::string_view purpose) {
    const auto bound = planIndexAt(value, purpose);
    failed_ |= mlir::failed(bound);
    return mlir::succeeded(bound) ? *bound : 0;
  };
  while (!pending.empty() && !failed_ && !exact_.context().meter_refused()) {
    auto event = pending.pop_back_val();
    if (auto *trip = std::get_if<Trips>(&event)) {
      if (trip->remaining == 0) {
        continue;
      }
      if (trip->loop != 0) {
        bindPosition(trip->loop, trip->start);
        pending.emplace_back(Unbind{trip->loop});
      }
      const auto body = trip->body;
      if (--trip->remaining != 0) {
        trip->start += math::Integer(trip->reversed ? -1 : 1);
        pending.emplace_back(std::move(*trip));
      }
      pending.emplace_back(body);
      continue;
    }
    if (const auto *unbind = std::get_if<Unbind>(&event)) {
      bindPosition(unbind->loop, std::nullopt);
      continue;
    }
    const auto next = std::get<SequenceView>(event);
    if (next.node == 0) {
      continue;
    }
    const auto &node = nodes[next.node];
    const auto &contents = node.contents;
    const auto oriented = [&](SequenceView part) {
      part.reversed = part.reversed != next.reversed;
      return part;
    };
    if (const auto *gate = std::get_if<Instruction>(&contents)) {
      ++visitedGates_;
      writeGate(*gate, next.reversed);
    } else if (const auto *lifetime = std::get_if<RegisterLifetime>(&contents)) {
      if (!next.reversed || registers_[lifetime->registerId].temporary) {
        writeLifetime({.registerId = lifetime->registerId, .opens = lifetime->opens != next.reversed});
      }
    } else if (const auto *projection = std::get_if<Projection>(&contents)) {
      writeProjection(*projection);
    } else if (const auto *rotations = std::get_if<ThresholdRotations>(&contents)) {
      writeThresholdRotations(*rotations);
    } else if (const auto *predicate = std::get_if<PredicateProjection>(&contents)) {
      writePredicateProjection(*predicate);
    } else if (const auto *sequence = std::get_if<SequenceParts>(&contents)) {
      const auto push = [&](SequenceView part) { pending.push_back(oriented(part)); };
      if (next.reversed) {
        llvm::for_each(sequence->parts, push);
      } else {
        llvm::for_each(llvm::reverse(sequence->parts), push);
      }
    } else if (const auto *choice = std::get_if<SequenceChoice>(&contents)) {
      const auto *question = std::get_if<math::XId>(&choice->condition);
      const bool yes =
          question ? natural(*question, "a construction plan condition") != 0 : lower_->builder.inForce().empty();
      pending.push_back(oriented(yes ? choice->yes : choice->no));
    } else if (const auto *repeat = std::get_if<SequenceRepeat>(&contents)) {
      if (emptyAtPlacement(nodes, repeat->body, empty))
        continue;
      // A full qubit range already has an exact length in the register's
      // placement. A sliced range retains its own exact start and length.
      const auto trips = repeat->fullRegister ? registers_[*repeat->fullRegister].qubits.size()
                                              : natural(repeat->copies, "a construction range’s length");
      if (trips != 0 && !failed_) {
        auto start = math::Integer(0);
        if (repeat->loop != 0) {
          if (!repeat->fullRegister) {
            const auto bound = planCountAt(repeat->start, "a construction range’s first index");
            if (mlir::failed(bound)) {
              failed_ = true;
              continue;
            }
            start = *bound;
          }
          if (next.reversed) {
            start += math::Integer::from_natural(trips - 1);
          }
        }
        pending.emplace_back(Trips{.body = oriented(repeat->body),
                                   .loop = repeat->loop,
                                   .start = std::move(start),
                                   .remaining = trips,
                                   .reversed = next.reversed});
      }
    } else if (const auto *placement = std::get_if<SequencePlacement>(&contents)) {
      auto point = planCountAt(placement->position, "a construction range’s position");
      if (mlir::failed(point)) {
        failed_ = true;
        continue;
      }
      bindPosition(placement->loop, std::move(point));
      pending.emplace_back(Unbind{placement->loop});
      pending.push_back(oriented(placement->view));
    }
  }
}

void Circuit::writeGate(const Instruction &instruction, bool reversed) {
  llvm::SmallVector<circuit::Control, 4> controls;
  for (const QubitEquals &control : instruction.controls) {
    controls.push_back({.qubit = written(control.qubit), .value = control.value == 1});
  }
  const circuit::Qubit target = instruction.target ? written(*instruction.target) : circuit::Qubit{};
  std::optional<math::XId> angle;
  if (instruction.angle) {
    const auto valued = planValueAt(*instruction.angle, "a construction gate angle");
    if (mlir::failed(valued)) {
      failed_ = true;
      return;
    }
    // A transpose preserves diagonal phases. An inverse negates their angles.
    const bool negate = reversed != (transpose_ && instruction.gate != Gate::ry);
    angle = negate ? exact_.neg(*valued) : *valued;
  }
  if (failed_) {
    return;
  }
  auto &builder = lower_->builder;
  const auto write = [&] {
    switch (instruction.gate) {
    case Gate::x:
      builder.x(target, controls);
      break;
    case Gate::z:
      builder.z(target, controls);
      break;
    case Gate::h:
      builder.h(target, controls);
      break;
    case Gate::ry:
      builder.ry(target, *angle, controls);
      break;
    case Gate::rz:
      builder.rz(target, *angle, controls);
      break;
    case Gate::gphase:
      builder.gphase(*angle, controls);
      break;
    case Gate::computeAnd:
    case Gate::uncomputeAnd: {
      const auto own = llvm::ArrayRef(controls).take_back(2);
      const circuit::CircuitBuilder::Controlled under(builder, llvm::ArrayRef(controls).drop_back(2));
      if ((instruction.gate == Gate::computeAnd) != reversed) {
        builder.andGate(target, own[0], own[1]);
      } else {
        builder.unand(target, own[0], own[1]);
      }
      break;
    }
    }
  };
  const auto writeWithRegisterControls = [&] {
    if (instruction.controlSlices.empty()) {
      write();
      return;
    }
    llvm::SmallVector<circuit::Control> selected;
    for (const auto &slice : instruction.controlSlices) {
      const auto start = planIndexAt(slice.start, "a control register’s first qubit");
      const auto width = planIndexAt(slice.width, "a control register’s length");
      if (mlir::failed(start) || mlir::failed(width)) {
        failed_ = true;
        return;
      }
      const auto &qubits = registers_[slice.registerId].qubits;
      if (*start > qubits.size() || *width > qubits.size() - *start) {
        reject("A control register slice must stay inside its register");
        return;
      }
      for (const auto qubit : llvm::ArrayRef(qubits).slice(*start, *width))
        selected.push_back({.qubit = qubit, .value = true});
    }
    circuit::whenAll(builder, selected, [&](std::optional<circuit::Control> predicate) {
      if (predicate)
        controls.push_back(*predicate);
      write();
    });
  };
  if (instruction.cancelsOutsideControls) {
    const circuit::CircuitBuilder::Uncontrolled under(builder);
    writeWithRegisterControls();
  } else {
    writeWithRegisterControls();
  }
}

} // namespace marble::construct::declaration
