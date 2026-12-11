#pragma once

#include "Normalize/Declarations/DeclarationFormula.h"

#include <functional>
#include <vector>

namespace marble::declaration {

// A symbolic wire, such as `column.qubits()[bit]`.
class [[nodiscard]] Qubit final : public detail::Value<detail::Sort::qubit> {
public:
  static constexpr detail::Sort sort = detail::Sort::qubit;
  friend Condition operator==(Qubit left, Qubit right) {
    return detail::make<Condition>(detail::Operation::equal, {detail::Access::id(left), detail::Access::id(right)}, {});
  }
  friend Condition operator!=(Qubit left, Qubit right) { return !(left == right); }

  friend Condition operator==(Qubit wire, Index bit) {
    return detail::make<Condition>(detail::Operation::wireIs, {detail::Access::id(wire), detail::Access::id(bit)}, {});
  }
  friend Condition operator==(Index bit, Qubit wire) { return wire == bit; }
  friend Condition operator!=(Qubit wire, Index bit) { return !(wire == bit); }
  friend Condition operator!=(Index bit, Qubit wire) { return !(wire == bit); }
  // The condition that the qubit is 0.
  friend Condition operator!(Qubit wire) { return wire == 0; }

private:
  friend struct detail::Access;
  using Value::Value;
};

// An ordered register, such as `column.qubits()`, with symbolic width and no C++ iteration.
class [[nodiscard]] Qubits final : public detail::Value<detail::Sort::qubits> {
public:
  static constexpr detail::Sort sort = detail::Sort::qubits;
  [[nodiscard]] Index width(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::width, {detail::Access::id(*this)}, source);
  }
  [[nodiscard]] Qubit operator[](Index bit) const { return at(bit, {}); }
  // The qubit at position k, counting from the lowest at 0.
  [[nodiscard]] Qubit bit(Index k, source_location source = source_location::current()) const { return at(k, source); }
  // The n highest qubits.
  [[nodiscard]] Qubits highest(Index count, source_location source = source_location::current()) const {
    return from(width(source) - count, source);
  }
  // The condition that the value of these qubits is in the range.
  [[nodiscard]] Condition in(Range values, source_location source = source_location::current()) const {
    return detail::make<Condition>(detail::Operation::registerIn,
                                   {detail::Access::id(*this), detail::Access::id(values)}, source);
  }
  // The condition that the value of these qubits is one of the values.
  [[nodiscard]] Condition is_one_of(const std::vector<Index> &values,
                                    source_location source = source_location::current()) const {
    llvm::SmallVector<detail::NodeId> operands{detail::Access::id(*this)};
    for (const Index value : values)
      operands.push_back(detail::Access::id(value));
    return detail::Access::value<Condition>(
        detail::DeclarationBuild::append(detail::Operation::registerOneOf, detail::Sort::condition, operands, source));
  }
  // The condition that the value of these qubits is the value.
  friend Condition operator==(Qubits register_, Index value) {
    return detail::make<Condition>(detail::Operation::registerEquals,
                                   {detail::Access::id(register_), detail::Access::id(value)}, {});
  }
  // The condition that the value of these qubits is at least the value.
  friend Condition operator>=(Qubits register_, Index value) {
    return detail::make<Condition>(detail::Operation::registerAtLeast,
                                   {detail::Access::id(register_), detail::Access::id(value)}, {});
  }
  // The condition that the value of these qubits is at least the value of the others.
  friend Condition operator>=(Qubits register_, Qubits other) {
    return detail::make<Condition>(detail::Operation::registerAtLeast,
                                   {detail::Access::id(register_), detail::Access::id(other)}, {});
  }
  // count qubits from position start.
  [[nodiscard]] Qubits slice(Index start, Index count, source_location source = source_location::current()) const {
    return from(start, source).lowest(count, source);
  }
  // The qubits of component k of the coordinate these qubits hold (the last component lowest).
  [[nodiscard]] Qubits component(Index k, source_location source = source_location::current()) const {
    return detail::make<Qubits>(detail::Operation::component, {detail::Access::id(*this), detail::Access::id(k)},
                                source);
  }
  // The index these qubits hold, as a leaf of a formula, such as `value_at(table, q.value())` (no exact value: a form
  // reads it where it reads the formula).
  [[nodiscard]] Index value(source_location source = source_location::current()) const {
    return detail::make<Index>(detail::Operation::heldValue, {detail::Access::id(*this)}, source);
  }
  // The qubits of this list above the qubit q, or below it.
  [[nodiscard]] Qubits above(Qubit q, source_location source = source_location::current()) const {
    return detail::make<Qubits>(detail::Operation::above, {detail::Access::id(*this), detail::Access::id(q)}, source);
  }
  [[nodiscard]] Qubits below(Qubit q, source_location source = source_location::current()) const {
    return detail::make<Qubits>(detail::Operation::below, {detail::Access::id(*this), detail::Access::id(q)}, source);
  }
  [[nodiscard]] Qubits lowest(Index count, source_location source = source_location::current()) const {
    return detail::make<Qubits>(detail::Operation::lowest, {detail::Access::id(*this), detail::Access::id(count)},
                                source);
  }
  [[nodiscard]] Qubits from(Index start, source_location source = source_location::current()) const {
    return detail::make<Qubits>(detail::Operation::from, {detail::Access::id(*this), detail::Access::id(start)},
                                source);
  }
  template <class Predicate>
    requires std::invocable<Predicate, Index> && std::convertible_to<std::invoke_result_t<Predicate, Index>, Condition>
  [[nodiscard]] Qubits where(Predicate &&predicate, source_location source = source_location::current()) const {
    const auto bit = detail::make<Index>(detail::Operation::binder, {}, source);
    const Condition selected = std::invoke(std::forward<Predicate>(predicate), bit);
    return detail::make<Qubits>(detail::Operation::where,
                                {detail::Access::id(*this), detail::Access::id(bit), detail::Access::id(selected)},
                                source);
  }

private:
  friend struct detail::Access;
  using Value::Value;
  [[nodiscard]] Qubit at(Index bit, source_location source) const {
    return detail::make<Qubit>(detail::Operation::qubitAt, {detail::Access::id(*this), detail::Access::id(bit)},
                               source);
  }
};

template <class CoordinateIndex> inline Qubits CoordinateOf<CoordinateIndex>::qubits(source_location source) const {
  return detail::make<Qubits>(detail::Operation::qubits, {detail::Access::id(value(source))}, source);
}

// A circuit that admits a structural inverse, such as `cx(a, b)`.
class [[nodiscard]] ReversibleCircuit final : public detail::Value<detail::Sort::reversibleCircuit> {
public:
  static constexpr detail::Sort sort = detail::Sort::reversibleCircuit;

private:
  friend struct detail::Access;
  using Value::Value;
};

// A circuit that may include a projection, such as `postselect(row.in(row.range()))`.
class [[nodiscard]] Circuit final : public detail::Value<detail::Sort::circuit> {
public:
  static constexpr detail::Sort sort = detail::Sort::circuit;
  Circuit(ReversibleCircuit reversible) : Value(detail::Access::id(reversible)) {}

private:
  friend struct detail::Access;
  using Value::Value;
};

namespace detail {

template <class T>
concept CircuitTerm = std::same_as<T, Circuit> || std::same_as<T, ReversibleCircuit>;

template <class Body, class Argument>
concept CircuitBody = std::invocable<Body, Argument> && CircuitTerm<std::invoke_result_t<Body, Argument>>;

template <CircuitTerm T> T sequenceOf(std::initializer_list<T> parts, source_location source) {
  llvm::SmallVector<NodeId> operands;
  operands.reserve(parts.size());
  for (T part : parts) {
    operands.push_back(Access::id(part));
  }
  return Access::value<T>(DeclarationBuild::append(Operation::sequence, T::sort, operands, source));
}

} // namespace detail

// Words outside the circuit vocabulary of CircuitWords.h, kept for their present users. Each goes when its users
// are written in the vocabulary; the header guard rejects them in a construction's circuit().

template <detail::CircuitTerm Yes, detail::CircuitTerm No = ReversibleCircuit>
[[nodiscard]] auto if_(Condition test, Yes yes, No no = detail::sequenceOf<ReversibleCircuit>({}, {}),
                       source_location source = source_location::current()) {
  using Result = std::conditional_t<std::same_as<Yes, No>, Yes, Circuit>;
  return detail::make<Result>(detail::Operation::branch,
                              {detail::Access::id(test), detail::Access::id(yes), detail::Access::id(no)}, source);
}

// The callbacks are called while building the term and their closures are never stored in it.
struct ComputeUseUncompute {
  Index temporary_qubits;
  std::function<ReversibleCircuit(Qubits)> compute;
  std::function<Circuit(Qubits)> use;
};

[[nodiscard]] inline Circuit compute_use_uncompute(const ComputeUseUncompute &steps,
                                                   source_location source = source_location::current()) {
  if (!steps.compute || !steps.use) {
    detail::DeclarationBuild::reportIssue("Provide both .compute and .use in compute_use_uncompute", source);
    return detail::sequenceOf<ReversibleCircuit>({}, source);
  }
  const auto temporary =
      detail::make<Qubits>(detail::Operation::temporary, {detail::Access::id(steps.temporary_qubits)}, source);
  const ReversibleCircuit computed = steps.compute(temporary);
  const Circuit used = steps.use(temporary);
  return detail::make<Circuit>(detail::Operation::computeUseUncompute,
                               {detail::Access::id(temporary), detail::Access::id(computed), detail::Access::id(used),
                                detail::Access::id(detail::make<ReversibleCircuit>(
                                    detail::Operation::inverse, {detail::Access::id(computed)}, source))},
                               source);
}

[[nodiscard]] inline ReversibleCircuit cx(Qubit control, Qubit target,
                                          source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::cx,
                                         {detail::Access::id(control), detail::Access::id(target)}, source);
}
[[nodiscard]] inline ReversibleCircuit cx(Qubits controls, Qubits targets,
                                          source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::cx,
                                         {detail::Access::id(controls), detail::Access::id(targets)}, source);
}
[[nodiscard]] inline ReversibleCircuit parity_into(Qubit target, Qubits controls,
                                                   source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::parityInto,
                                         {detail::Access::id(target), detail::Access::id(controls)}, source);
}
[[nodiscard]] inline ReversibleCircuit multiply_amplitude_by(Formula unit,
                                                             source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::amplitude, {detail::Access::id(unit)}, source);
}
// Apply the argument of a coefficient as a global phase.
[[nodiscard]] inline ReversibleCircuit apply_phase_of(Formula coefficient,
                                                      source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::applyPhase, {detail::Access::id(coefficient)}, source);
}

} // namespace marble::declaration
