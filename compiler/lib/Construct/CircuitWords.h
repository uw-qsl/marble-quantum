#pragma once

// The words a construction's circuit() is written in: 34 verbs over the nouns Qubits, Index, Range, Formula and Matrix.
// A circuit() uses these and its own private helpers, nothing else. Each verb returns a Circuit; the verbs that can run
// backwards return a ReversibleCircuit, which is a Circuit that inverse() accepts. How each verb is emitted and counted
// (the cheapest control, multiplexed rotations, shared comparators, the adder, exact symbolic counts) is the
// framework's.

#include <concepts>
#include <functional>
#include <initializer_list>
#include <type_traits>
#include <vector>

#include "Construct/CircuitTerms.h"
#include "Normalize/Declarations/Language.h"

namespace marble::declaration {

namespace detail {

template <class Body, class Item> using CircuitOfBody = std::remove_cvref_t<std::invoke_result_t<Body, Item>>;

// A ReversibleCircuit where every part is one, a Circuit otherwise.
template <class... Parts>
using JoinedCircuit = std::conditional_t<(std::same_as<Parts, ReversibleCircuit> && ...), ReversibleCircuit, Circuit>;

template <class Table>
concept IndexTable = std::invocable<Table, Index> && std::convertible_to<std::invoke_result_t<Table, Index>, Formula>;

// How a table of values by an Index is written.
enum class TableKind : std::uint8_t { listed, byIndex, uniformCount, uniformRange, geometric };
// A table add's literal is kind * 8 + steps + 1, plus this where the add is modulo a modulus (operands: q, p, modulus,
// padded, then the table).
inline constexpr int modularTableBit = 64;
// What for_each_value_of runs over.
enum class EachValue : std::uint8_t { everyCode, inRange, ofCoordinates };
enum class Axis : std::uint8_t { y, z };
// Which with_fresh_qubits was written: one register of a width, or a list of sizes (whose entries of size 0 open
// nothing).
enum class FreshQubits : std::uint8_t { one, list };

// Amplitudes 1, ratio, ratio^2, ..., from geometric(...).
struct GeometricAmplitudes {
  NodeId count;
  NodeId ratio;
};

// Equal amplitudes, from uniform(...).
struct UniformAmplitudes {
  NodeId values;
  TableKind kind;
};

template <class Result>
Result build(Operation operation, llvm::ArrayRef<NodeId> operands, source_location source, Literal literal = {}) {
  return Access::value<Result>(DeclarationBuild::append(operation, Result::sort, operands, source, literal));
}

inline Literal tableKind(TableKind kind) { return Literal::from(static_cast<int>(kind)); }

// The operands of a table: its values, or the bound index and the value it gives.
template <class Value, class Table> void appendTable(llvm::SmallVectorImpl<NodeId> &operands, Table &&table) {
  if constexpr (std::same_as<std::remove_cvref_t<Table>, std::vector<Value>>) {
    for (const Value value : table)
      operands.push_back(Access::id(value));
  } else {
    const auto index = make<Index>(Operation::binder, {}, {});
    operands.push_back(Access::id(index));
    operands.push_back(Access::id(Value(std::invoke(std::forward<Table>(table), index))));
  }
}

template <class Value, class Table> TableKind kindOf() {
  return std::same_as<std::remove_cvref_t<Table>, std::vector<Value>> ? TableKind::listed : TableKind::byIndex;
}

} // namespace detail

// ---- structure ----

// a, then b, ...
[[nodiscard]] inline ReversibleCircuit sequence(source_location source = source_location::current()) {
  return detail::sequenceOf<ReversibleCircuit>({}, source);
}
[[nodiscard]] inline ReversibleCircuit sequence(std::initializer_list<ReversibleCircuit> parts,
                                                source_location source = source_location::current()) {
  return detail::sequenceOf(parts, source);
}
[[nodiscard]] inline Circuit sequence(std::initializer_list<Circuit> parts,
                                      source_location source = source_location::current()) {
  return detail::sequenceOf(parts, source);
}
// ---- a, then b, ... for a list built step by step ----
[[nodiscard]] inline Circuit sequence(const std::vector<Circuit> &parts,
                                      source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands;
  operands.reserve(parts.size());
  for (const Circuit part : parts)
    operands.push_back(detail::Access::id(part));
  return detail::build<Circuit>(detail::Operation::sequence, operands, source);
}
template <detail::CircuitTerm First, detail::CircuitTerm... Rest>
[[nodiscard]] auto sequence(First first, Rest... rest) {
  return detail::sequenceOf<detail::JoinedCircuit<First, Rest...>>({first, rest...}, {});
}

// c backwards.
[[nodiscard]] inline ReversibleCircuit inverse(ReversibleCircuit term,
                                               source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::inverse, {detail::Access::id(term)}, source);
}

// c where the condition holds: a qubit, q == value, q.is_one_of(values), q >= value, or all of the qubits at one.
template <detail::CircuitTerm T>
[[nodiscard]] T controlled_by(Condition control, T body, source_location source = source_location::current()) {
  return detail::make<T>(detail::Operation::controlled, {detail::Access::id(control), detail::Access::id(body)},
                         source);
}
template <detail::CircuitTerm T>
[[nodiscard]] T controlled_by(Qubit control, T body, source_location source = source_location::current()) {
  return controlled_by(control == 1, body, source);
}
template <detail::CircuitTerm T>
[[nodiscard]] T controlled_by(Qubits controls, T body, source_location source = source_location::current()) {
  return detail::make<T>(detail::Operation::controlled, {detail::Access::id(controls), detail::Access::id(body)},
                         source);
}

// One circuit per item, in order: each Index of a range, or each item of a list the match found.
template <detail::CircuitBody<Index> Body>
[[nodiscard]] auto repeat(Range items, Body &&body, source_location source = source_location::current()) {
  const auto index = detail::make<Index>(detail::Operation::binder, {}, source);
  const auto term = std::invoke(std::forward<Body>(body), index);
  return detail::make<std::remove_cv_t<decltype(term)>>(
      detail::Operation::repeat, {detail::Access::id(items), detail::Access::id(index), detail::Access::id(term)},
      source);
}
template <class Item, detail::CircuitBody<const Item &> Body>
[[nodiscard]] auto repeat(const std::vector<Item> &items, Body &&body,
                          source_location source = source_location::current()) {
  using Result = detail::CircuitOfBody<Body, const Item &>;
  llvm::SmallVector<detail::NodeId> parts;
  parts.reserve(items.size());
  for (const Item &item : items)
    parts.push_back(detail::Access::id(Result(std::invoke(body, item))));
  return detail::build<Result>(detail::Operation::sequence, parts, source);
}

// On each basis value x of q, the circuit for x (a multiplexer); with a range, on the values in it and `otherwise`
// on the other codes; on a coordinate (or several), on each of its values and `otherwise` on its padding codes.
template <detail::CircuitBody<Index> Body>
[[nodiscard]] auto for_each_value_of(Qubits q, Body &&body, source_location source = source_location::current()) {
  const auto value = detail::make<Index>(detail::Operation::binder, {}, source);
  const auto term = std::invoke(std::forward<Body>(body), value);
  return detail::make<std::remove_cv_t<decltype(term)>>(
      detail::Operation::eachValue, {detail::Access::id(q), detail::Access::id(value), detail::Access::id(term)},
      source, detail::Literal::from(static_cast<int>(detail::EachValue::everyCode)));
}
template <detail::CircuitBody<Index> Body>
[[nodiscard]] Circuit for_each_value_of(Qubits q, Range values, Body &&body, Circuit otherwise = sequence(),
                                        source_location source = source_location::current()) {
  const auto value = detail::make<Index>(detail::Operation::binder, {}, source);
  const Circuit term = std::invoke(std::forward<Body>(body), value);
  return detail::make<Circuit>(detail::Operation::eachValue,
                               {detail::Access::id(q), detail::Access::id(values), detail::Access::id(value),
                                detail::Access::id(term), detail::Access::id(otherwise)},
                               source, detail::Literal::from(static_cast<int>(detail::EachValue::inRange)));
}
template <detail::CircuitBody<Index> Body>
[[nodiscard]] Circuit for_each_value_of(Index coordinate, Body &&body, Circuit otherwise = sequence(),
                                        source_location source = source_location::current()) {
  const auto value = detail::make<Index>(detail::Operation::binder, {}, source);
  const Circuit term = std::invoke(std::forward<Body>(body), value);
  return detail::make<Circuit>(detail::Operation::eachValue,
                               {detail::Access::id(coordinate), detail::Access::id(value), detail::Access::id(term),
                                detail::Access::id(otherwise)},
                               source, detail::Literal::from(static_cast<int>(detail::EachValue::ofCoordinates)));
}
template <detail::CircuitBody<const std::vector<Index> &> Body>
[[nodiscard]] Circuit for_each_value_of(const std::vector<Index> &coordinates, Body &&body,
                                        Circuit otherwise = sequence(),
                                        source_location source = source_location::current()) {
  std::vector<Index> values;
  llvm::SmallVector<detail::NodeId> operands;
  for (const Index coordinate : coordinates)
    operands.push_back(detail::Access::id(coordinate));
  for (std::size_t next = 0; next < coordinates.size(); ++next) {
    values.push_back(detail::make<Index>(detail::Operation::binder, {}, source));
    operands.push_back(detail::Access::id(values.back()));
  }
  operands.push_back(detail::Access::id(Circuit(std::invoke(std::forward<Body>(body), values))));
  operands.push_back(detail::Access::id(otherwise));
  return detail::build<Circuit>(detail::Operation::eachValue, operands, source,
                                detail::Literal::from(static_cast<int>(detail::EachValue::ofCoordinates)));
}

// n more qubits at 0, returned to 0 or postselected by the body.
template <detail::CircuitBody<Qubits> Body>
[[nodiscard]] auto with_fresh_qubits(Index n, Body &&body, source_location source = source_location::current()) {
  const auto fresh = detail::make<Qubits>(detail::Operation::temporary, {detail::Access::id(n)}, source);
  const auto term = std::invoke(std::forward<Body>(body), fresh);
  return detail::make<std::remove_cv_t<decltype(term)>>(detail::Operation::freshQubits,
                                                        {detail::Access::id(fresh), detail::Access::id(term)}, source);
}

// One register per size, opened in this order; an entry of size 0 opens and declares nothing.
template <class Body>
  requires std::invocable<Body, const std::vector<Qubits> &> &&
           detail::CircuitTerm<detail::CircuitOfBody<Body, const std::vector<Qubits> &>>
[[nodiscard]] auto with_fresh_qubits(const std::vector<Index> &sizes, Body &&body,
                                     source_location source = source_location::current()) {
  using Result = detail::CircuitOfBody<Body, const std::vector<Qubits> &>;
  std::vector<Qubits> fresh;
  llvm::SmallVector<detail::NodeId> operands;
  for (const Index size : sizes) {
    fresh.push_back(detail::make<Qubits>(detail::Operation::temporary, {detail::Access::id(size)}, source));
    operands.push_back(detail::Access::id(fresh.back()));
  }
  operands.push_back(detail::Access::id(Result(std::invoke(std::forward<Body>(body), fresh))));
  return detail::build<Result>(detail::Operation::freshQubits, operands, source,
                               detail::Literal::from(static_cast<int>(detail::FreshQubits::list)));
}

// compute, use, compute backwards.
template <detail::CircuitTerm Use>
[[nodiscard]] Use compute_use_uncompute(ReversibleCircuit compute, Use use,
                                        source_location source = source_location::current()) {
  return detail::make<Use>(
      detail::Operation::computeUseUncompute,
      {detail::Access::id(compute), detail::Access::id(use), detail::Access::id(inverse(compute, source))}, source);
}

// c run without the controls around it.
template <detail::CircuitTerm T>
[[nodiscard]] T uncontrolled(T body, source_location source = source_location::current()) {
  return detail::make<T>(detail::Operation::uncontrolled, {detail::Access::id(body)}, source);
}

// Several circuits for one matrix; selection prices each.
[[nodiscard]] inline Circuit alternatives(std::initializer_list<Circuit> choices,
                                          source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands;
  for (const Circuit choice : choices)
    operands.push_back(detail::Access::id(choice));
  return detail::build<Circuit>(detail::Operation::alternatives, operands, source);
}
[[nodiscard]] inline Circuit alternatives(const std::vector<Circuit> &choices,
                                          source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands;
  for (const Circuit choice : choices)
    operands.push_back(detail::Access::id(choice));
  return detail::build<Circuit>(detail::Operation::alternatives, operands, source);
}

// The same, each with its own subnormalization (the lists in the same order).
[[nodiscard]] inline Circuit alternatives(const std::vector<Circuit> &choices,
                                          const std::vector<Formula> &subnormalizations,
                                          source_location source = source_location::current()) {
  if (choices.size() != subnormalizations.size())
    detail::DeclarationBuild::reportIssue("Give one subnormalization for each alternative", source);
  llvm::SmallVector<detail::NodeId> operands;
  for (const Circuit choice : choices)
    operands.push_back(detail::Access::id(choice));
  for (const Formula subnormalization : subnormalizations)
    operands.push_back(detail::Access::id(subnormalization));
  return detail::build<Circuit>(detail::Operation::alternatives, operands, source, detail::Literal::from(1));
}

// The circuit the compiler builds for a matrix inside this one, on these qubits (a fixed one-qubit matrix: its
// one-qubit decomposition).
[[nodiscard]] inline Circuit circuit_of(Matrix matrix, Qubits q, source_location source = source_location::current()) {
  return detail::make<Circuit>(detail::Operation::circuitOf, {detail::Access::id(matrix), detail::Access::id(q)},
                               source);
}

// transforms-bases: the circuit of a matrix that is unitary, on these qubits: a basis, as the rotations that carry
// its columns onto the lowest codes of q (inverse(unitary_circuit_of(basis, q)) turns the basis's space onto them).
[[nodiscard]] inline ReversibleCircuit unitary_circuit_of(Matrix matrix, Qubits q,
                                                          source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::unitaryCircuitOf,
                                         {detail::Access::id(matrix), detail::Access::id(q)}, source);
}

// ---- states ----

// Equal amplitudes on the lowest count values, or on the values of a range.
[[nodiscard]] inline detail::UniformAmplitudes uniform(Index count) {
  return {.values = detail::Access::id(count), .kind = detail::TableKind::uniformCount};
}
[[nodiscard]] inline detail::UniformAmplitudes uniform(Range values) {
  return {.values = detail::Access::id(values), .kind = detail::TableKind::uniformRange};
}

// Amplitudes 1, ratio, ratio^2, ... on the lowest count values.
[[nodiscard]] inline detail::GeometricAmplitudes geometric(Index count, Formula ratio) {
  return {.count = detail::Access::id(count), .ratio = detail::Access::id(ratio)};
}

// From 0, the state with these amplitudes (a list by value of q, or a formula of the value), normalized.
[[nodiscard]] inline ReversibleCircuit prepare_state(detail::UniformAmplitudes amplitudes, Qubits q,
                                                     source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::prepareState, {detail::Access::id(q), amplitudes.values},
                                         source, detail::tableKind(amplitudes.kind));
}
[[nodiscard]] inline ReversibleCircuit prepare_state(detail::GeometricAmplitudes amplitudes, Qubits q,
                                                     source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::prepareState,
                                         {detail::Access::id(q), amplitudes.count, amplitudes.ratio}, source,
                                         detail::tableKind(detail::TableKind::geometric));
}
template <class Amplitudes>
  requires std::same_as<std::remove_cvref_t<Amplitudes>, std::vector<Formula>> || detail::IndexTable<Amplitudes>
[[nodiscard]] ReversibleCircuit prepare_state(Amplitudes &&amplitudes, Qubits q,
                                              source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(q)};
  detail::appendTable<Formula>(operands, std::forward<Amplitudes>(amplitudes));
  return detail::build<ReversibleCircuit>(detail::Operation::prepareState, operands, source,
                                          detail::tableKind(detail::kindOf<Formula, Amplitudes>()));
}

// Keep the part where q is 0.
[[nodiscard]] inline Circuit postselect_zero(Qubits q, source_location source = source_location::current()) {
  return detail::make<Circuit>(detail::Operation::postselectZero, {detail::Access::id(q)}, source);
}
[[nodiscard]] inline Circuit postselect_zero(Qubit q, source_location source = source_location::current()) {
  return detail::make<Circuit>(detail::Operation::postselectZero, {detail::Access::id(q)}, source);
}

// Keep the part where the condition holds, such as q.in(range) or row.in(range).
[[nodiscard]] inline Circuit postselect(Condition test, source_location source = source_location::current()) {
  return detail::make<Circuit>(detail::Operation::postselect, {detail::Access::id(test)}, source);
}

// ---- arithmetic ----

// q += constant, modulo q's size.
[[nodiscard]] inline ReversibleCircuit add(Qubits q, Index constant,
                                           source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::addTo,
                                         {detail::Access::id(q), detail::Access::id(constant)}, source);
}
// q += p's value, modulo q's size.
[[nodiscard]] inline ReversibleCircuit add(Qubits q, Qubits p, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::addTo, {detail::Access::id(q), detail::Access::id(p)},
                                         source);
}

// q += constant, modulo the modulus (the values of q below it).
[[nodiscard]] inline ReversibleCircuit add(Qubits q, Index constant, Index modulus,
                                           source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(
      detail::Operation::addTo, {detail::Access::id(q), detail::Access::id(constant), detail::Access::id(modulus)},
      source);
}

// q += constant, modulo the modulus; with padded nonzero, the values of q from the modulus up are flagged and the
// flag postselected (the padding stated, not assumed).
[[nodiscard]] inline ReversibleCircuit add(Qubits q, Index constant, Index modulus, Formula padded,
                                           source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(
      detail::Operation::addTo,
      {detail::Access::id(q), detail::Access::id(constant), detail::Access::id(modulus), detail::Access::id(padded)},
      source);
}
[[nodiscard]] inline ReversibleCircuit add(Qubits q, Qubits p, Index modulus, Formula padded,
                                           source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(
      detail::Operation::addTo,
      {detail::Access::id(q), detail::Access::id(p), detail::Access::id(modulus), detail::Access::id(padded)}, source);
}

// How a table of constants indexed by a register is applied: one lookup, each value its own controlled step, equal
// values grouped into one step under their common controls, or bit by bit.
//   lookup               a fresh addend register loaded from the table by a lookup, added, and unloaded;
//   each_value           each value its own add, folded with the equality literals of the register's bits
//                        (the constant adder under controls);
//   each_value_chained   each value its own controlled add under the equality chain of the register's value;
//   equal_values_grouped the values that agree grouped, a group added once under the literals of the bits its
//                        members share (a subcube) or once per member;
//   each_bit             the table has one entry per qubit of the register: the constant added where that qubit is 1.
enum class TableSteps : std::uint8_t { lookup, each_value, equal_values_grouped, each_bit, each_value_chained };

// q += table[value of p], applied as stated.
template <class Table>
  requires std::same_as<std::remove_cvref_t<Table>, std::vector<Index>> ||
           (std::invocable<Table, Index> && std::convertible_to<std::invoke_result_t<Table, Index>, Index>)
[[nodiscard]] ReversibleCircuit add(Qubits q, Qubits p, Table &&table, TableSteps steps,
                                    source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(q), detail::Access::id(p)};
  detail::appendTable<Index>(operands, std::forward<Table>(table));
  return detail::build<ReversibleCircuit>(
      detail::Operation::addTo, operands, source,
      detail::Literal::from(static_cast<int>(detail::kindOf<Index, Table>()) * 8 + static_cast<int>(steps) + 1));
}

// The same modulo the modulus (the values of q below it), with the padding stated as in the constant add above:
// q += table[value of p] mod M. The table's values are read as the adder takes them (mod M).
template <class Table>
  requires std::same_as<std::remove_cvref_t<Table>, std::vector<Index>> ||
           (std::invocable<Table, Index> && std::convertible_to<std::invoke_result_t<Table, Index>, Index>)
[[nodiscard]] ReversibleCircuit add(Qubits q, Qubits p, Table &&table, Index modulus, Formula padded, TableSteps steps,
                                    source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(q), detail::Access::id(p), detail::Access::id(modulus),
                                             detail::Access::id(padded)};
  detail::appendTable<Index>(operands, std::forward<Table>(table));
  return detail::build<ReversibleCircuit>(detail::Operation::addTo, operands, source,
                                          detail::Literal::from(static_cast<int>(detail::kindOf<Index, Table>()) * 8 +
                                                                static_cast<int>(steps) + 1 + detail::modularTableBit));
}

// q -= p's value, modulo q's size.
[[nodiscard]] inline ReversibleCircuit subtract(Qubits q, Qubits p,
                                                source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::subtractFrom,
                                         {detail::Access::id(q), detail::Access::id(p)}, source);
}

// q *= an odd constant, modulo q's size.
[[nodiscard]] inline ReversibleCircuit multiply(Qubits q, Index odd,
                                                source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::multiplyBy,
                                         {detail::Access::id(q), detail::Access::id(odd)}, source);
}

// q *= a unit modulo the modulus (the values of q below it).
[[nodiscard]] inline ReversibleCircuit multiply(Qubits q, Index unit, Index modulus,
                                                source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::multiplyBy,
                                         {detail::Access::id(q), detail::Access::id(unit), detail::Access::id(modulus)},
                                         source);
}

// q becomes image(value of q), in place: image is a formula of the index q holds, one to one on its values,
// realised as stated where it adds a table.
[[nodiscard]] inline ReversibleCircuit assign(Qubits q, Formula image, TableSteps steps = TableSteps::lookup,
                                              source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::assignTo,
                                         {detail::Access::id(q), detail::Access::id(image)}, source,
                                         detail::Literal::from(static_cast<int>(steps)));
}

// The same, with the padding stated as in add(q, constant, modulus, padded): where `padded` is 1, values of q past a
// modulus of the image reach its modular steps, and the flag such a step writes is postselected.
[[nodiscard]] inline ReversibleCircuit assign(Qubits q, Formula image, Formula padded, TableSteps steps,
                                              source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::assignTo,
                                         {detail::Access::id(q), detail::Access::id(image), detail::Access::id(padded)},
                                         source, detail::Literal::from(static_cast<int>(steps)));
}

// The same, with the image an Index expression.
[[nodiscard]] inline ReversibleCircuit assign(Qubits q, Index image, Formula padded, TableSteps steps,
                                              source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::assignTo,
                                         {detail::Access::id(q), detail::Access::id(image), detail::Access::id(padded)},
                                         source, detail::Literal::from(static_cast<int>(steps)));
}

// The value on `from` becomes the register `onto`: qubits of onto not in from start at 0 and take from's place.
[[nodiscard]] inline ReversibleCircuit move(Qubits from, Qubits onto,
                                            source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::moveOnto,
                                         {detail::Access::id(from), detail::Access::id(onto)}, source);
}

// q ^= the constant.
[[nodiscard]] inline ReversibleCircuit copy(Index constant, Qubits q,
                                            source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::copyTo,
                                         {detail::Access::id(constant), detail::Access::id(q)}, source);
}

// q ^= p's value.
[[nodiscard]] inline ReversibleCircuit copy(Qubits p, Qubits q, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::copyTo, {detail::Access::id(p), detail::Access::id(q)},
                                         source);
}

// flag ^= [condition], the condition on values of qubits: q >= value, q >= p, q == value, q.in(range),
// q.is_one_of(values), a coordinate's comparison, and these joined by &&, || and !.
[[nodiscard]] inline ReversibleCircuit compute(Condition condition, Qubit flag,
                                               source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::computeInto,
                                         {detail::Access::id(condition), detail::Access::id(flag)}, source);
}
[[nodiscard]] inline ReversibleCircuit compute(Condition condition, Qubits flag,
                                               source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::computeInto,
                                         {detail::Access::id(condition), detail::Access::id(flag)}, source);
}

// The contents of each list of `from` moved onto the list at the same place in `to` (a rearrangement of the same
// qubits), by exchanges.
[[nodiscard]] inline ReversibleCircuit permute(const std::vector<Qubits> &from, const std::vector<Qubits> &to,
                                               source_location source = source_location::current()) {
  if (from.size() != to.size())
    detail::DeclarationBuild::reportIssue("Give each list of from its place in to", source);
  llvm::SmallVector<detail::NodeId> operands;
  for (const Qubits list : from)
    operands.push_back(detail::Access::id(list));
  for (const Qubits list : to)
    operands.push_back(detail::Access::id(list));
  return detail::build<ReversibleCircuit>(detail::Operation::permuteQubits, operands, source);
}

// Exchange two lists of qubits.
[[nodiscard]] inline ReversibleCircuit swap(Qubits p, Qubits q, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::swapQubits, {detail::Access::id(p), detail::Access::id(q)},
                                         source);
}

// target ^= table[value of q], the table a list by value of q or a formula of the value.
template <class Table>
  requires std::same_as<std::remove_cvref_t<Table>, std::vector<Index>> ||
           (std::invocable<Table, Index> && std::convertible_to<std::invoke_result_t<Table, Index>, Index>)
[[nodiscard]] ReversibleCircuit lookup(Qubits q, Table &&table, Qubits target,
                                       source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(q), detail::Access::id(target)};
  detail::appendTable<Index>(operands, std::forward<Table>(table));
  return detail::build<ReversibleCircuit>(detail::Operation::lookupInto, operands, source,
                                          detail::tableKind(detail::kindOf<Index, Table>()));
}

// For each value v of the pointers, the qubits of q at positions(v) exchanged with places, in order (a window
// brought to fixed places); its inverse takes them back.
template <class Positions>
  requires std::invocable<Positions, const std::vector<Index> &> &&
           std::convertible_to<std::invoke_result_t<Positions, const std::vector<Index> &>, std::vector<Index>>
[[nodiscard]] ReversibleCircuit gather(Qubits q, const std::vector<Qubits> &pointers, Positions &&positions,
                                       Qubits places, source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(q), detail::Access::id(places)};
  std::vector<Index> values;
  for (const Qubits pointer : pointers) {
    operands.push_back(detail::Access::id(pointer));
    values.push_back(detail::make<Index>(detail::Operation::binder, {}, source));
  }
  for (const Index value : values)
    operands.push_back(detail::Access::id(value));
  const std::vector<Index> found = std::invoke(std::forward<Positions>(positions), values);
  for (const Index position : found)
    operands.push_back(detail::Access::id(position));
  return detail::build<ReversibleCircuit>(detail::Operation::gather, operands, source,
                                          detail::Literal::from(pointers.size()));
}

// The positions gather takes for a window whose places selection planned (a matrix found with its anchors): for each
// value of the pointers, the qubit each anchor names, in the anchors' order.
using PositionsAtPointers = std::function<std::vector<Index>(const std::vector<Index> &)>;
[[nodiscard]] PositionsAtPointers anchor_positions(Matrix window);

// ---- gates ----

// H, X, Y, Z or S on the qubit, or on each qubit of q.
[[nodiscard]] inline ReversibleCircuit h(Qubit wire, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::h, {detail::Access::id(wire)}, source);
}
[[nodiscard]] inline ReversibleCircuit h(Qubits wires, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::h, {detail::Access::id(wires)}, source);
}
[[nodiscard]] inline ReversibleCircuit x(Qubit wire, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::x, {detail::Access::id(wire)}, source);
}
[[nodiscard]] inline ReversibleCircuit x(Qubits wires, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::x, {detail::Access::id(wires)}, source);
}
[[nodiscard]] inline ReversibleCircuit y(Qubit wire, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::y, {detail::Access::id(wire)}, source);
}
[[nodiscard]] inline ReversibleCircuit y(Qubits wires, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::y, {detail::Access::id(wires)}, source);
}
[[nodiscard]] inline ReversibleCircuit z(Qubit wire, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::z, {detail::Access::id(wire)}, source);
}
[[nodiscard]] inline ReversibleCircuit z(Qubits wires, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::z, {detail::Access::id(wires)}, source);
}
[[nodiscard]] inline ReversibleCircuit s(Qubit wire, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::s, {detail::Access::id(wire)}, source);
}
[[nodiscard]] inline ReversibleCircuit s(Qubits wires, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::s, {detail::Access::id(wires)}, source);
}

// The qubit turned about Y by an exact angle in radians: cos(angle/2) |0> + sin(angle/2) |1> from |0>.
[[nodiscard]] inline ReversibleCircuit rotate_y(Qubit qubit, Formula angle,
                                                source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::rotate,
                                         {detail::Access::id(qubit), detail::Access::id(angle)}, source,
                                         detail::Literal::from(static_cast<int>(detail::Axis::y)));
}
// The qubit turned about Z by an exact angle in radians: e^(-i angle/2) |0>, e^(i angle/2) |1>.
[[nodiscard]] inline ReversibleCircuit rotate_z(Qubit qubit, Formula angle,
                                                source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::rotate,
                                         {detail::Access::id(qubit), detail::Access::id(angle)}, source,
                                         detail::Literal::from(static_cast<int>(detail::Axis::z)));
}

// e^(i angle) on everything it is applied to (with controlled_by: a diagonal phase).
[[nodiscard]] inline ReversibleCircuit phase(Formula angle, source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::phaseBy, {detail::Access::id(angle)}, source);
}

// e^(-i angle/2 P) for a Pauli matrix P on the qubits.
[[nodiscard]] inline ReversibleCircuit rotate_about(Matrix pauli, Qubits q, Formula angle,
                                                    source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::rotateAbout,
                                         {detail::Access::id(pauli), detail::Access::id(q), detail::Access::id(angle)},
                                         source);
}
// The Pauli matrix on the qubits: X, Y or Z on each, in qubit order, and its phase.
[[nodiscard]] inline ReversibleCircuit pauli_word(Matrix pauli, Qubits q,
                                                  source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::pauliWord,
                                         {detail::Access::id(pauli), detail::Access::id(q)}, source);
}

// ---- transforms ----

// The Fourier transform over the integers modulo modulus, on the values of q below it.
[[nodiscard]] inline ReversibleCircuit fourier_transform(Qubits q, Index modulus,
                                                         source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::fourierTransform,
                                         {detail::Access::id(q), detail::Access::id(modulus)}, source);
}

// The Fourier transform modulo modulus twisted by a unit: |x> to the sum over k of e^(2 pi i twist x k / modulus) |k>,
// normalized; twist -1 is the backward transform in its own gate order.
[[nodiscard]] inline ReversibleCircuit fourier_transform(Qubits q, Index modulus, Index twist,
                                                         source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(
      detail::Operation::fourierTransform,
      {detail::Access::id(q), detail::Access::id(modulus), detail::Access::id(twist)}, source);
}

// The single-particle basis change by the matrix on fermionic modes (the Fourier case leaves the modes bit-reversed).
[[nodiscard]] inline ReversibleCircuit change_mode_basis(Qubits modes, Matrix matrix,
                                                         source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::changeModeBasis,
                                         {detail::Access::id(modes), detail::Access::id(matrix)}, source);
}

// The same, with the qubit at 0 the basis change uses as its workspace, given by the circuit so
// that it is opened where the circuit says (0 before and after).
[[nodiscard]] inline ReversibleCircuit change_mode_basis(Qubits modes, Matrix matrix, Qubit workspace,
                                                         source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(
      detail::Operation::changeModeBasis,
      {detail::Access::id(modes), detail::Access::id(matrix), detail::Access::id(workspace)}, source);
}

// The k-th entry on the diagonal of basis^dagger * matrix * basis, for a basis that diagonalises
// the matrix, in the order change_mode_basis(modes, basis) leaves the modes (a Fourier basis: each coordinate's bits
// reversed).
[[nodiscard]] inline Formula diagonal_in_basis(Matrix matrix, Matrix basis, Index k,
                                               source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::diagonalInBasis,
                               {detail::Access::id(matrix), detail::Access::id(basis), detail::Access::id(k)}, source);
}

// The unitary on the qubits (the last one added) whose block where that qubit is 0 is matrix / alpha.
[[nodiscard]] inline ReversibleCircuit unitary_completion(Matrix matrix, Formula alpha, Qubits q,
                                                          source_location source = source_location::current()) {
  return detail::make<ReversibleCircuit>(detail::Operation::unitaryCompletion,
                                         {detail::Access::id(matrix), detail::Access::id(alpha), detail::Access::id(q)},
                                         source);
}

// ---- values ----

// The table's entry at an index (the first entry at 0): a list of Formula read at an Index, such as a repeat's index.
// Where the index is exact the reader gives the entry; elsewhere a form reads the table and the index as operands.
[[nodiscard]] inline Formula value_at(const std::vector<Formula> &table, Index at,
                                      source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(at)};
  for (const Formula entry : table)
    operands.push_back(detail::Access::id(entry));
  return detail::build<Formula>(detail::Operation::valueAt, operands, source);
}
// The same over a list of Index, giving an Index (an image that stays an index expression: ^, >>, value_at again).
[[nodiscard]] inline Index value_at(const std::vector<Index> &table, Index at,
                                    source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(at)};
  for (const Index entry : table)
    operands.push_back(detail::Access::id(entry));
  return detail::build<Index>(detail::Operation::valueAt, operands, source);
}

// The same over a matrix found as a table of matrices (a word for each monomial; a word's operator for each value of
// the indices): its entry at the index.
[[nodiscard]] inline Matrix value_at(Matrix table, Index at, source_location source = source_location::current()) {
  return detail::make<Matrix>(detail::Operation::valueAt, {detail::Access::id(at), detail::Access::id(table)}, source);
}

// The entry of a diagonal matrix at an index (a weight found over the values of a register).
[[nodiscard]] inline Formula diagonal_entry(Matrix diagonal, Index at,
                                            source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::valueAt, {detail::Access::id(at), detail::Access::id(diagonal)},
                               source);
}

// ---- lists of qubits ----

// The qubits of the lists as one list, the first list lowest.
[[nodiscard]] inline Qubits joined(std::initializer_list<Qubits> lists,
                                   source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands;
  for (const Qubits list : lists)
    operands.push_back(detail::Access::id(list));
  return detail::build<Qubits>(detail::Operation::joined, operands, source);
}
[[nodiscard]] inline Qubits joined(const std::vector<Qubits> &lists,
                                   source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands;
  for (const Qubits list : lists)
    operands.push_back(detail::Access::id(list));
  return detail::build<Qubits>(detail::Operation::joined, operands, source);
}

// How many qubits hold the values of the range (from 0 to its last value).
[[nodiscard]] inline Index width_of(Range values, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::widthOfRange, {detail::Access::id(values)}, source);
}

// The qubits that hold an index: an enclosing family's index (family_index(...): that component of the
// family's register, found where written); a coordinate (row, column): its register, whose components are
// `.component(k)` of it.
[[nodiscard]] inline Qubits qubits_holding(Index index, source_location source = source_location::current()) {
  return detail::make<Qubits>(detail::Operation::qubitsHolding, {detail::Access::id(index)}, source);
}

// 2^exponent: the weight of bit `exponent` (a repeat's index over a register's bits).
[[nodiscard]] inline Index power_of_two(Index exponent, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::power,
                             {detail::Access::id(Index(2, source)), detail::Access::id(exponent)}, source);
}

// ---- the bits of a register, and matrices of given entries ----

// The integer a Formula holds (a count a Prepared keeps as a Formula), as an Index, for a Range or a width.
[[nodiscard]] inline Index as_index(Formula value, source_location source = source_location::current()) {
  return detail::make<Index>(detail::Operation::exactValue, {detail::Access::id(value)}, source);
}
// The larger of two real values.
[[nodiscard]] inline Formula maximum(Formula first, Formula second,
                                     source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::maximum, {detail::Access::id(first), detail::Access::id(second)},
                               source);
}
// The matrix with these entries, row by row, `columns` to a row.
[[nodiscard]] inline Matrix matrix_of_entries(std::initializer_list<Formula> row_major, Index columns,
                                              source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(columns)};
  for (const Formula entry : row_major)
    operands.push_back(detail::Access::id(entry));
  return detail::build<Matrix>(detail::Operation::explicitMatrix, operands, source);
}
// With the bits b_i of a register (each component of a coordinate register from its lowest bit, the components in
// order), a polynomial in the register's values modulo a modulus is n_0 + the sum over sets S of bits of n_S times the
// product of the b_i in S (b^2 = b). The terms are the nonempty sets S with n_S not 0 modulo the modulus, as a family
// indexed by the Range bit_monomials returns: bits_of(terms, t) is the set S of term t (ascending),
// coefficient_of(terms, t) its n_S. The family is symbolic (a register of 2^25 bits has one): a term is only listed at
// a written size.
//
// The polynomial is given as the list of exact numbers a reader of the numerator makes of it: the number of
// components, their widths in bits, the modulus, then either the number of monomials and for each its exponent in each
// component and its coefficient, or -1, the number of factors that are the coordinate itself, a sign and the offsets
// of a signed product of shifted factors (PhasePolynomialTerms.h). (A reader of a numerator Formula may replace this
// list.)
[[nodiscard]] inline Range bit_monomials(Qubits register_, const std::vector<Formula> &polynomial,
                                         source_location source = source_location::current()) {
  llvm::SmallVector<detail::NodeId> operands{detail::Access::id(register_)};
  for (const Formula entry : polynomial)
    operands.push_back(detail::Access::id(entry));
  return detail::build<Range>(detail::Operation::bitMonomials, operands, source);
}
[[nodiscard]] inline Qubits bits_of(Range terms, Index term, source_location source = source_location::current()) {
  return detail::make<Qubits>(detail::Operation::monomialBits, {detail::Access::id(terms), detail::Access::id(term)},
                              source);
}
[[nodiscard]] inline Formula coefficient_of(Range terms, Index term,
                                            source_location source = source_location::current()) {
  return detail::make<Formula>(detail::Operation::monomialCoefficient,
                               {detail::Access::id(terms), detail::Access::id(term)}, source);
}

} // namespace marble::declaration
