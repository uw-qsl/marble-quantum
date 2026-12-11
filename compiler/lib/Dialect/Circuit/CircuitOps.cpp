#include "marble/Support/Check.h"
#include "llvm/ADT/TypeSwitch.h"
#include <utility>

#include "marble/Dialect/Circuit/CircuitOps.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wunused-parameter"
#define GET_OP_CLASSES
#include "marble/Dialect/Circuit/CircuitOps.cpp.inc"
#pragma clang diagnostic pop

namespace marble::circuit {
namespace {

// %r[3]: a register operand and a position.
mlir::ParseResult parseQubit(mlir::OpAsmParser &parser,
                             llvm::SmallVectorImpl<mlir::OpAsmParser::UnresolvedOperand> &regs,
                             llvm::SmallVectorImpl<std::int64_t> &bits) {
  mlir::OpAsmParser::UnresolvedOperand reg;
  std::int64_t bit = 0;
  if (mlir::failed(parser.parseOperand(reg)) || mlir::failed(parser.parseLSquare()) ||
      mlir::failed(parser.parseInteger(bit)) || mlir::failed(parser.parseRSquare())) {
    return mlir::failure();
  }
  regs.push_back(reg);
  bits.push_back(bit);
  return mlir::success();
}

// The gates' one syntax: `circuit.ry %r[1], %s[0] ctrl(%c[0], neg %c[2]) angle "2 * arccos(1/3)" : types`, a
// control on |0⟩ marked `neg` (OpenQASM's negctrl).
template <class Gate> mlir::ParseResult parseGate(mlir::OpAsmParser &parser, mlir::OperationState &result) {
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> regs;
  llvm::SmallVector<std::int64_t> bits;
  llvm::SmallVector<bool> values;
  for (unsigned k = 0; k < Gate::kTargets; ++k) {
    if ((k > 0 && mlir::failed(parser.parseComma())) || mlir::failed(parseQubit(parser, regs, bits))) {
      return mlir::failure();
    }
  }
  if (mlir::succeeded(parser.parseOptionalKeyword("ctrl"))) {
    const auto one = [&]() -> mlir::ParseResult {
      values.push_back(mlir::failed(parser.parseOptionalKeyword("neg")));
      return parseQubit(parser, regs, bits);
    };
    MARBLE_CHECK_OK(parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::Paren, one));
  }
  mlir::Builder &b = parser.getBuilder();
  if constexpr (Gate::kAngle) {
    std::string text;
    if (mlir::failed(parser.parseKeyword("angle")) || mlir::failed(parser.parseString(&text))) {
      return mlir::failure();
    }
    const std::optional<AngleAttr> angle = parseAngle(parser, text);
    if (!angle) {
      return mlir::failure();
    }
    result.addAttribute(Gate::getAngleAttrName(result.name), *angle);
  }
  result.addAttribute(Gate::getBitsAttrName(result.name), b.getDenseI64ArrayAttr(bits));
  result.addAttribute(Gate::getControlValuesAttrName(result.name), b.getDenseBoolArrayAttr(values));
  llvm::SmallVector<mlir::Type> types;
  if (mlir::failed(parser.parseOptionalAttrDict(result.attributes)) ||
      (!regs.empty() && (mlir::failed(parser.parseColon()) || mlir::failed(parser.parseTypeList(types)))) ||
      mlir::failed(parser.resolveOperands(regs, types, parser.getCurrentLocation(), result.operands))) {
    return mlir::failure();
  }
  return mlir::success();
}

template <class Gate> void printGate(Gate gate, mlir::OpAsmPrinter &printer) {
  const auto qubit = [&](unsigned k) { printer << gate.getRegs()[k] << '[' << gate.getBits()[k] << ']'; };
  for (unsigned k = 0; k < Gate::kTargets; ++k) {
    printer << (k == 0 ? " " : ", ");
    qubit(k);
  }
  if (gate.getRegs().size() > Gate::kTargets) {
    printer << " ctrl(";
    for (unsigned k = Gate::kTargets; k < gate.getRegs().size(); ++k) {
      printer << (k == Gate::kTargets ? "" : ", ") << (gate.getControlValues()[k - Gate::kTargets] ? "" : "neg ");
      qubit(k);
    }
    printer << ')';
  }
  if (const std::optional<AngleAttr> angle = gate.getAngle()) {
    printer << " angle ";
    printer.printString(angle->text());
  }
  printer.printOptionalAttrDict(gate->getAttrs(),
                                {gate.getBitsAttrName(), gate.getControlValuesAttrName(), gate.getAngleAttrName()});
  if (!gate.getRegs().empty()) {
    printer << " : ";
    llvm::interleaveComma(gate.getRegs().getTypes(), printer);
  }
}

// Each qubit a bit of its register, and none named twice: a gate's targets and controls, the output's rows.
mlir::LogicalResult verifyQubits(mlir::Operation *op, mlir::ValueRange regs, llvm::ArrayRef<std::int64_t> bits) {
  llvm::DenseSet<std::pair<mlir::Value, std::int64_t>> seen;
  for (unsigned k = 0; k < regs.size(); ++k) {
    const auto width = mlir::cast<RegisterType>(regs[k].getType()).getWidth();
    if (bits[k] < 0 || std::cmp_greater_equal(bits[k], width)) {
      return op->emitOpError() << "names bit " << bits[k] << " of a register of " << width;
    }
    if (!seen.insert({regs[k], bits[k]}).second) {
      return op->emitOpError() << "names one qubit twice";
    }
  }
  return mlir::success();
}

template <class Gate> mlir::LogicalResult verifyGate(Gate gate) {
  const unsigned count = gate.getRegs().size();
  if (count < Gate::kTargets || count - Gate::kTargets != gate.getControlValues().size() ||
      gate.getBits().size() != count) {
    return gate.emitOpError() << "has " << Gate::kTargets << " targets and one value for each control";
  }
  if (gate.getAngle().has_value() != Gate::kAngle) {
    return gate.emitOpError() << (Gate::kAngle ? "needs an angle" : "has no angle");
  }
  if constexpr (std::is_same_v<Gate, AndOp> || std::is_same_v<Gate, UnandOp>) {
    if (count != 3) {
      return gate.emitOpError() << "is an AND of two controls";
    }
  }
  return verifyQubits(gate, gate.getRegs(), gate.getBits());
}

} // namespace

#define MARBLE_CIRCUIT_GATE(Gate)                                                                                      \
  mlir::ParseResult Gate::parse(mlir::OpAsmParser &parser, mlir::OperationState &result) {                             \
    return parseGate<Gate>(parser, result);                                                                            \
  }                                                                                                                    \
  void Gate::print(mlir::OpAsmPrinter &printer) { printGate(*this, printer); }                                         \
  mlir::LogicalResult Gate::verify() { return verifyGate(*this); }
MARBLE_CIRCUIT_GATE(XOp)
MARBLE_CIRCUIT_GATE(ZOp)
MARBLE_CIRCUIT_GATE(HOp)
MARBLE_CIRCUIT_GATE(SOp)
MARBLE_CIRCUIT_GATE(SdgOp)
MARBLE_CIRCUIT_GATE(TOp)
MARBLE_CIRCUIT_GATE(TdgOp)
MARBLE_CIRCUIT_GATE(SwapOp)
MARBLE_CIRCUIT_GATE(RyOp)
MARBLE_CIRCUIT_GATE(RzOp)
MARBLE_CIRCUIT_GATE(PhaseOp)
MARBLE_CIRCUIT_GATE(GPhaseOp)
MARBLE_CIRCUIT_GATE(AndOp)
MARBLE_CIRCUIT_GATE(UnandOp)
#undef MARBLE_CIRCUIT_GATE

// `circuit.output %r[0], %a[1] : types`: the qubits, in order.
mlir::ParseResult OutputOp::parse(mlir::OpAsmParser &parser, mlir::OperationState &result) {
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> regs;
  llvm::SmallVector<std::int64_t> bits;
  if (mlir::failed(parser.parseCommaSeparatedList(mlir::AsmParser::Delimiter::None,
                                                  [&]() { return parseQubit(parser, regs, bits); }))) {
    return mlir::failure();
  }
  result.addAttribute(getBitsAttrName(result.name), parser.getBuilder().getDenseI64ArrayAttr(bits));
  llvm::SmallVector<mlir::Type> types;
  if (mlir::failed(parser.parseOptionalAttrDict(result.attributes)) || mlir::failed(parser.parseColon()) ||
      mlir::failed(parser.parseTypeList(types)) ||
      mlir::failed(parser.resolveOperands(regs, types, parser.getCurrentLocation(), result.operands))) {
    return mlir::failure();
  }
  return mlir::success();
}

void OutputOp::print(mlir::OpAsmPrinter &printer) {
  for (unsigned k = 0; k < getRegs().size(); ++k) {
    printer << (k == 0 ? " " : ", ") << getRegs()[k] << '[' << getBits()[k] << ']';
  }
  printer.printOptionalAttrDict((*this)->getAttrs(), {getBitsAttrName()});
  if (!getRegs().empty()) {
    printer << " : ";
    llvm::interleaveComma(getRegs().getTypes(), printer);
  }
}

mlir::LogicalResult OutputOp::verify() {
  if (getBits().size() != getRegs().size()) {
    return emitOpError() << "has one position for each register";
  }
  return verifyQubits(*this, getRegs(), getBits());
}

llvm::SmallVector<Qubit, 2> basisChangingTargets(mlir::Operation *operation) {
  using Targets = llvm::SmallVector<Qubit, 2>;
  return llvm::TypeSwitch<mlir::Operation *, Targets>(operation)
      .Case<XOp, HOp, RyOp, AndOp, UnandOp>([](auto gate) { return Targets{target(gate, 0)}; })
      .Case<SwapOp>([](auto gate) { return Targets{target(gate, 0), target(gate, 1)}; })
      .Default([](auto) { return Targets{}; });
}

// One data input, first, and one data output: the encoded matrix's columns and rows. A freed register is a temporary
// that no operation uses afterwards, and every temporary is freed. The simulator and the live-qubit counter rely on
// these rules: a gate before the input, a gate on a freed register, or a freed persistent register misleads them.
mlir::LogicalResult CircuitOp::verifyRegions() {
  mlir::Block &body = getBody().front();
  unsigned inputs = 0;
  unsigned outputs = 0;
  for (const mlir::Operation &op : body) {
    inputs += mlir::isa<InputOp>(op) ? 1 : 0;
    outputs += mlir::isa<OutputOp>(op) ? 1 : 0;
  }
  if (inputs != 1 || outputs != 1) {
    return emitOpError() << "has one data input and one data output, not " << inputs << " and " << outputs;
  }
  if (!mlir::isa<InputOp>(body.front())) {
    return emitOpError() << "begins with its data input";
  }
  llvm::DenseSet<mlir::Value> freed;
  llvm::SmallDenseSet<mlir::Value, 4> projected;
  auto output =
      mlir::cast<OutputOp>(*std::ranges::find_if(body, [](mlir::Operation &op) { return mlir::isa<OutputOp>(op); }));
  const llvm::SmallDenseSet<mlir::Value, 4> returned(output.getRegs().begin(), output.getRegs().end());
  for (mlir::Operation &op : body) {
    for (const mlir::Value operand : op.getOperands()) {
      if (freed.contains(operand)) {
        return op.emitOpError() << "uses a register after it is freed";
      }
    }
    if (auto projection = mlir::dyn_cast<PostselectOp>(op)) {
      const auto reg = projection.getReg();
      if (auto alloc = reg.getDefiningOp<AllocOp>(); alloc && alloc.getTemporary()) {
        return op.emitOpError() << "requires a register held until output";
      }
      if (returned.contains(reg)) {
        return op.emitOpError() << "requires a register disjoint from the data output";
      }
      projected.insert(reg);
    } else if (!projected.empty()) {
      if (llvm::any_of(basisChangingTargets(&op), [&](Qubit qubit) { return projected.contains(qubit.reg); })) {
        return op.emitOpError() << "changes a postselected register after its projection";
      }
    }
    if (auto free = mlir::dyn_cast<FreeOp>(op)) {
      auto alloc = free.getReg().getDefiningOp<AllocOp>();
      if (!alloc || !alloc.getTemporary()) {
        return op.emitOpError() << "frees a register that is not a temporary";
      }
      freed.insert(free.getReg());
    }
  }
  for (mlir::Operation &op : body) {
    if (auto alloc = mlir::dyn_cast<AllocOp>(op); alloc && alloc.getTemporary() && !freed.contains(alloc.getReg())) {
      return op.emitOpError() << "allocates a temporary that is never freed";
    }
  }
  return mlir::success();
}

} // namespace marble::circuit
