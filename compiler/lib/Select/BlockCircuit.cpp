#include "BlockCircuit.h"

#include <numeric>

#include "Combinators.h"
#include "Construct/SharedBlocks.h"
#include "Construct/WeightedBlocks.h"
#include "marble/Support/Check.h"
#include "marble/math/TraversalFrame.h"

namespace marble::select {

using construct::ChildCircuit;
using construct::declaration::ClassAnswer;
using construct::declaration::ClassMatch;
using construct::declaration::ClassValue;
using construct::declaration::RegisterSpan;
using marble::declaration::detail::Access;
using marble::declaration::detail::NodeId;
using marble::declaration::detail::Operation;
using math::XId;

namespace {

class Reader {
public:
  // `wholeData`: each part is on the whole data register (the weighted blocks), and only its matrix is read.
  Reader(SumReading &reading, ClassMatch &match, XId unit, bool wholeData = false)
      : reading_(reading), match_(match), terms_(match.exact().terms), x_(reading.combine().exact), unit_(unit),
        wholeData_(wholeData) {}

  mlir::FailureOr<BlockCircuit> read(const ClassAnswer &answer) {
    const NodeId root = Access::id(answer.circuit);
    if (operation(root) != Operation::freshQubits || operands(root).size() != 2)
      return fault("the circuit is one fresh code register around its steps");
    code_ = operands(root)[0];
    out_.plan.alpha = answer.subnormalization;
    out_.plan.dataWidth = wholeData_ ? unit_ : x_.mul(number(reading_.slots), unit_);
    const std::optional<unsigned> levels = reading_.levels();
    if (!levels)
      return fault("the blocks' positions are a number");
    out_.plan.levels = *levels;
    std::vector<NodeId> steps;
    flatten(operands(root)[1], steps);
    bool prepared = false;
    bool unprepared = false;
    for (const NodeId step : steps) {
      const Operation kind = operation(step);
      if (kind == Operation::eachValue) {
        MARBLE_CHECK_OK(preparation(step, out_.plan.cols, out_.plan.rightSquares));
        prepared = true;
      } else if (kind == Operation::inverse) {
        if (operation(operands(step).front()) != Operation::eachValue)
          return fault("the only inverse is the code register's unpreparation");
        MARBLE_CHECK_OK(preparation(operands(step).front(), out_.plan.rows, out_.plan.leftSquares));
        unprepared = true;
      } else if (kind == Operation::controlled) {
        MARBLE_CHECK_OK(underCodes(step));
      } else if (kind == Operation::postselectZero) {
        if (operands(step).front() != code_)
          return fault("only the code register is kept at 0 at the end");
      } else {
        return fault("a step between the code register's preparations is under a code");
      }
    }
    if (!prepared || !unprepared || out_.plan.rows.size() != out_.plan.cols.size())
      return fault("the code register is prepared by the block's column and unprepared by its row");
    return std::move(out_);
  }

private:
  mlir::LogicalResult fault(const std::string &what) {
    return reading_.fault("reading a block construction's circuit", what);
  }
  [[nodiscard]] Operation operation(NodeId id) const {
    const auto *node = terms_.find(id);
    return node != nullptr ? node->operation : Operation::wildcard;
  }
  [[nodiscard]] llvm::ArrayRef<NodeId> operands(NodeId id) const {
    const auto *node = terms_.find(id);
    return node != nullptr ? terms_.operands(*node) : llvm::ArrayRef<NodeId>();
  }
  [[nodiscard]] XId number(std::uint64_t value) const {
    return x_.number(math::Rational(static_cast<std::int64_t>(value)));
  }
  void flatten(NodeId step, std::vector<NodeId> &into) const {
    // The steps left to right: a sequence is replaced by its steps, the first next.
    llvm::SmallVector<NodeId, 8> pending{step};
    while (!pending.empty()) {
      const NodeId next = pending.pop_back_val();
      if (operation(next) != Operation::sequence) {
        into.push_back(next);
        continue;
      }
      const auto inner = operands(next);
      pending.append(inner.rbegin(), inner.rend());
    }
  }
  // A natural number a term states.
  [[nodiscard]] std::optional<unsigned> natural(NodeId term) const {
    const auto value = match_.number(Access::value<marble::declaration::Formula>(term));
    const auto rational = value ? x_.rational(*value) : std::nullopt;
    if (!rational || !rational->is_integer())
      return std::nullopt;
    const auto bounded = rational->numerator().as_natural_at_most(std::numeric_limits<unsigned>::max());
    return bounded ? std::optional(static_cast<unsigned>(*bounded)) : std::nullopt;
  }
  // The units of the data register a list of qubits is, lowest first; none where it is not whole units of it.
  [[nodiscard]] std::optional<std::vector<unsigned>> units(NodeId qubits) const {
    const auto spans = match_.spans(qubits);
    if (!spans)
      return std::nullopt;
    // how many units a number of qubits is: the multiple of the unit's width it equals (the width may read a size,
    // and may be 0 at one: no division)
    const auto whole = [&](XId qubits) -> std::optional<unsigned> {
      for (unsigned k = 0; k <= reading_.slots; ++k) {
        const XId multiple = x_.mul(number(k), unit_);
        if (qubits == multiple || x_.equals(qubits, multiple) == math::Truth::yes)
          return k;
      }
      return std::nullopt;
    };
    std::vector<unsigned> out;
    for (const RegisterSpan &span : *spans) {
      const auto from = whole(span.start);
      const auto count = whole(span.width);
      if (!from || !count || *from + *count > reading_.slots)
        return std::nullopt;
      for (unsigned k = 0; k < *count; ++k)
        out.push_back(*from + k);
    }
    return out;
  }
  // A list's spans as text, for a fault's message.
  [[nodiscard]] std::string shown(NodeId qubits) const {
    return Traversal<std::string>::run(visit(&Reader::shownStep, this, qubits));
  }
  [[nodiscard]] Traversal<std::string> shownStep(NodeId qubits) const {
    const auto spans = match_.spans(qubits);
    if (!spans) {
      const auto parts = operands(qubits);
      std::string out = "its qubits are not read back";
      if (parts.size() == 2) {
        const auto count = match_.amount(parts[1]);
        const auto inner = operands(parts[1]);
        std::string amount;
        if (count)
          amount = x_.text(*count);
        else
          amount = "an amount not read (" +
                   (inner.size() == 1 ? co_await visit(&Reader::shownStep, this, inner[0]) : std::string("no list")) +
                   ")";
        out += "; cut at " + amount + " of {" + co_await visit(&Reader::shownStep, this, parts[0]) + "}";
      }
      co_return out;
    }
    std::string out = "unit " + x_.text(unit_) + ", spans";
    for (const RegisterSpan &span : *spans)
      out += " [" + x_.text(span.start) + ", +" + x_.text(span.width) + ")";
    co_return out;
  }
  // Units [from, to) of the data register as qubits.
  [[nodiscard]] QubitSpan slots(unsigned from, unsigned to) const {
    return from == to ? QubitSpan{}
                      : QubitSpan{.start = x_.mul(number(from), unit_), .width = x_.mul(number(to - from), unit_)};
  }
  // A list of qubits that is one stretch of units, as a span (none of them: no span).
  [[nodiscard]] std::optional<QubitSpan> stretch(NodeId qubits) const {
    const auto list = units(qubits);
    if (!list)
      return std::nullopt;
    for (std::size_t k = 1; k < list->size(); ++k)
      if ((*list)[k] != (*list)[k - 1] + 1)
        return std::nullopt;
    return list->empty() ? QubitSpan{} : slots(list->front(), list->back() + 1);
  }

  // for_each_value_of(block, value -> prepare_state(amplitudes, code)): amplitude j is the square root of
  // [position_j == value] * square_j; the two after the codes' are the spare codes'.
  mlir::LogicalResult preparation(NodeId each, std::vector<unsigned> &positions, std::vector<XId> &squares) {
    const auto parts = operands(each);
    if (parts.size() != 3 || operation(parts[2]) != Operation::prepareState)
      return fault("the code register's state is prepared for each value of the block register");
    const NodeId value = parts[1];
    const auto state = operands(parts[2]);
    if (state.size() < 3 || state.front() != code_)
      return fault("the prepared state is the code register's, an amplitude a code and two spare ones");
    for (std::size_t j = 1; j + 2 < state.size(); ++j) {
      const auto root = operands(state[j]);
      const auto product =
          operation(state[j]) == Operation::power && root.size() == 2 ? operands(root[0]) : llvm::ArrayRef<NodeId>();
      const auto test = product.size() == 2 && operation(root[0]) == Operation::multiply &&
                                operation(product[0]) == Operation::bracket
                            ? operands(operands(product[0]).front())
                            : llvm::ArrayRef<NodeId>();
      if (test.size() != 2 || operation(operands(product[0]).front()) != Operation::equal || test[1] != value)
        return fault("a code's amplitude is the square root of [its position is the block's value] times its square");
      const auto position = natural(test[0]);
      const auto square = match_.number(Access::value<marble::declaration::Formula>(product[1]));
      if (!position || !square)
        return fault("a code's position and square are exact numbers");
      positions.push_back(*position);
      squares.push_back(*square);
    }
    return mlir::success();
  }

  // The exchanges of whole units that move the content of each list of `from` onto its list of `to`.
  mlir::LogicalResult exchanges(NodeId permute, std::vector<CircuitStep> &body) {
    const auto lists = operands(permute);
    std::vector<unsigned> target(reading_.slots);
    std::ranges::iota(target, 0U);
    for (std::size_t k = 0; 2 * k < lists.size(); ++k) {
      const auto from = units(lists[k]);
      const auto to = units(lists[lists.size() / 2 + k]);
      if (!from || !to || from->size() != to->size())
        return fault("a permuted list is whole units of the data register, as many as the list it moves onto");
      for (std::size_t u = 0; u < from->size(); ++u)
        target[(*from)[u]] = (*to)[u];
    }
    std::vector<bool> seen(target.size(), false);
    for (const unsigned at : target) {
      if (seen[at])
        return fault("the permuted lists are the same units rearranged");
      seen[at] = true;
    }
    for (const auto &[a, b] : transpositions(target))
      body.push_back(CircuitStep{.kind = CircuitStep::Kind::swap, .first = slots(a, a + 1), .second = slots(b, b + 1)});
    return mlir::success();
  }

  // controlled_by(code == j, ...) or controlled_by(code.is_one_of(js), ...).
  mlir::LogicalResult underCodes(NodeId controlled) {
    const NodeId condition = operands(controlled)[0];
    const auto test = operands(condition);
    const bool one = operation(condition) == Operation::registerEquals;
    if ((!one && operation(condition) != Operation::registerOneOf) || test.empty() || test.front() != code_)
      return fault("a step is under a value, or one of several values, of the code register");
    CircuitStep step{.kind = one ? CircuitStep::Kind::whenCode : CircuitStep::Kind::whenOneOf};
    for (const NodeId value : test.drop_front()) {
      const auto j = natural(value);
      if (!j)
        return fault("a code is a number");
      step.codes.push_back(*j);
    }
    std::vector<NodeId> body;
    flatten(operands(controlled)[1], body);
    const bool piece = llvm::any_of(body, [&](NodeId inner) { return operation(inner) == Operation::freshQubits; });
    for (const NodeId inner : body) {
      const Operation kind = operation(inner);
      if (kind == Operation::permuteQubits) {
        MARBLE_CHECK_OK(exchanges(inner, step.body));
      } else if (kind == Operation::addTo) { // the block register moved by a constant
        const auto shift = match_.number(Access::value<marble::declaration::Formula>(operands(inner)[1]));
        const auto rational = shift ? x_.rational(*shift) : std::nullopt;
        if (operands(inner).size() != 2 || !rational || !rational->is_integer())
          return fault("the block register is moved by a whole number");
        step.body.push_back(CircuitStep{.kind = CircuitStep::Kind::add, .shift = rational->numerator()});
      } else if (kind == Operation::circuitOf) {
        MARBLE_CHECK_OK(part(inner, piece, step.body));
      } else if (kind == Operation::freshQubits) {
        // the qubits a piece read and did not write, moved onto fresh ones kept at 0
        std::vector<NodeId> moved;
        flatten(operands(inner)[1], moved);
        if (moved.size() != 2 || operation(moved[0]) != Operation::swapQubits ||
            operation(moved[1]) != Operation::postselectZero || operands(moved[0])[1] != operands(inner)[0] ||
            operands(moved[1])[0] != operands(inner)[0])
          return fault("fresh qubits take the qubits a piece left and are kept at 0");
        const auto left = stretch(operands(moved[0])[0]);
        if (!left)
          return fault("the qubits a piece left are one stretch of whole units: " + shown(operands(moved[0])[0]));
        step.body.push_back(CircuitStep{.kind = CircuitStep::Kind::discard, .first = *left});
      } else {
        return fault("a step under a code is an exchange, a move of the block, a part or the qubits a part left");
      }
    }
    out_.plan.steps.push_back(std::move(step));
    return mlir::success();
  }

  // circuit_of(matrix, qubits): a piece on the lowest qubits it reads (it writes the lowest it writes), or the other
  // factors on joined({the data above the piece, the qubits the piece left}).
  mlir::LogicalResult part(NodeId circuit, bool piece, std::vector<CircuitStep> &body) {
    const auto child = match_.child(operands(circuit)[0]);
    if (!child)
      return fault("a part is a matrix selection found a circuit for");
    const std::size_t index = out_.parts.size();
    out_.parts.push_back(*child);
    if (wholeData_)
      return mlir::success();
    const NodeId qubits = operands(circuit)[1];
    if (piece) {
      const auto columns = stretch(qubits);
      const auto counts = match_.parts().units(*child);
      if (!columns || !counts)
        return fault("a piece is on whole units of the data register");
      body.push_back(CircuitStep{.kind = CircuitStep::Kind::part,
                                 .first = *columns,
                                 .second = slots(0, counts->rows),
                                 .part = index,
                                 .lowest = true});
      return mlir::success();
    }
    const auto lists = operands(qubits);
    const auto above = operation(qubits) == Operation::joined && lists.size() == 2 ? stretch(lists[0]) : std::nullopt;
    const auto left = above ? stretch(lists[1]) : std::nullopt;
    if (!above || !left)
      return fault("the other factors are on the data above the piece, then the qubits it left");
    body.push_back(
        CircuitStep{.kind = CircuitStep::Kind::part, .first = *above, .second = *above, .third = *left, .part = index});
    return mlir::success();
  }

  SumReading &reading_;
  ClassMatch &match_;
  const marble::declaration::detail::Arena &terms_;
  math::ExactExprs &x_;
  XId unit_;
  bool wholeData_;
  NodeId code_{};
  BlockCircuit out_;
};

} // namespace

mlir::FailureOr<BlockCircuit> readBlockCircuit(SumReading &reading, ClassMatch &match, const ClassAnswer &answer) {
  MARBLE_CHECK(unit, widthOf(reading.combine().exact, reading.combine().queries, reading.slot));
  return Reader(reading, match, *unit).read(answer);
}

// The reading's products are the header's summands: each its scale, its block's row and column, and its factors.
mlir::FailureOr<RealizationRef> sharedPieces(SumReading &reading) {
  if (std::ranges::any_of(reading.terms, [](const BlockTerm &t) { return t.low || t.entry != math::Rational(1); }))
    return RealizationRef();
  MARBLE_CHECK(products, reading.products());
  if (!products->has_value())
    return RealizationRef();
  std::vector<std::vector<ClassValue>> summands;
  for (const SlotProduct &product : **products) {
    summands.push_back({ClassValue{.kind = ClassValue::Kind::formula, .factors = product.scales},
                        ClassValue{.kind = ClassValue::Kind::index, .index = product.row},
                        ClassValue{.kind = ClassValue::Kind::index, .index = product.col},
                        ClassValue{.kind = ClassValue::Kind::matrices, .matrices = product.factors}});
  }
  SumParts parts(reading);
  RealizationRef node;
  MARBLE_CHECK_OK(construct::declaration::readAtClass<marble::declaration::SharedBlocks>(
      reading.match(), reading.type, parts, summands,
      [&](ClassMatch &match, const ClassAnswer &answer) -> mlir::LogicalResult {
        MARBLE_CHECK(circuit, readBlockCircuit(reading, match, answer));
        std::vector<RealizationRef> realized;
        for (const ChildCircuit &part : circuit->parts) {
          MARBLE_CHECK(made, reading.realize(part));
          realized.push_back(*made);
        }
        MARBLE_CHECK(built,
                     stepsNode(reading.combine(), reading.cls, reading.type, std::move(circuit->plan), realized));
        node = *built;
        return mlir::success();
      }));
  return node;
}

// The header's blocks are the terms in order: each block's part, its row and column and its squares are read back from
// the circuit, and the node is Combinators.h's blocksNode.
mlir::FailureOr<RealizationRef> weightedBlocks(SumReading &reading,
                                               const std::vector<std::vector<ClassValue>> &summands, bool low) {
  SumParts parts(reading);
  RealizationRef node;
  const auto use = [&](ClassMatch &match, const ClassAnswer &answer) -> mlir::LogicalResult {
    math::ExactExprs &x = reading.combine().exact;
    MARBLE_CHECK(circuit, Reader(reading, match, x.number(math::Rational(0)), true).read(answer));
    std::vector<RealizationRef> realized;
    for (const ChildCircuit &part : circuit->parts) {
      MARBLE_CHECK(made, reading.realize(part));
      realized.push_back(*made);
    }
    const StepsPlan &plan = circuit->plan;
    if (realized.size() != plan.rows.size())
      return reading.fault("reading a block construction's circuit", "each block's circuit runs under its code");
    MARBLE_CHECK(
        built, blocksNode(reading.combine(), reading.cls, reading.type, plan.levels, plan.rows, plan.cols, realized,
                          BlockWeights{
                              .alpha = plan.alpha, .leftSquares = plan.leftSquares, .rightSquares = plan.rightSquares},
                          low));
    node = *built;
    return mlir::success();
  };
  if (low)
    MARBLE_CHECK_OK(construct::declaration::readAtClass<marble::declaration::WeightedBlocksBelow>(
        reading.match(), reading.type, parts, summands, use));
  else
    MARBLE_CHECK_OK(construct::declaration::readAtClass<marble::declaration::WeightedBlocks>(
        reading.match(), reading.type, parts, summands, use));
  return node;
}

} // namespace marble::select
