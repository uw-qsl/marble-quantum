// The verifiers of programs: operands flattened, shapes that match, every variable bound by an enclosing binder,
// every formula of its sort, every parameter the program's, every @name declared with its sort and arity, names that
// are identifiers, and sizes that read only parameters and are at least 1 where they are introduced. Shapes match
// when their sizes are equal formulas on the program's domain (MarbleChecks.h).
//
// A term's own verifier checks what it holds alone; what it reads of the program around it (the domain, the binders
// around it, the consts and tables it names) the program checks, in one walk over its terms (MarbleTerms.cpp).

#include "marble/Dialect/Marble/DomainConstraints.h"
#include "marble/Support/Check.h"
#include <format>

#include "MarbleChecks.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"

namespace marble {
namespace {

// A term is in a program's body or a binder's, where the program's walk checks it. One under an operation of another
// dialect is that operation's error (onlyMarble, once the operation around it is verified); one outside every program
// is refused here. Each operation read on the way up is a visit of verification (MarbleDialect::verificationVisits):
// one, the parent, for a term in a program's body or a binder's.
mlir::LogicalResult inProgram(mlir::Operation *op) {
  MarbleDialect &dialect = MarbleDialect::of(op->getContext());
  mlir::Operation *parent = op->getParentOp();
  dialect.countVerificationVisits(1);
  if (mlir::isa_and_nonnull<ProgramOp, SumOp, DsumOp>(parent)) {
    return mlir::success();
  }
  while (parent != nullptr) {
    parent = parent->getParentOp();
    dialect.countVerificationVisits(1);
    if (mlir::isa_and_nonnull<ProgramOp>(parent)) {
      return mlir::success();
    }
  }
  return op->emitOpError() << "is outside a marble.program";
}

// add, matmul and kron: two operands or more, none made by the same operation (flattened).
template <class Op> mlir::LogicalResult verifyVariadic(Op op) {
  if (op.getOperands().size() < 2) {
    return op.emitOpError() << "takes two operands or more";
  }
  // Flattened through an operand used only here; one used twice is a shared term, which merging into its
  // users would copy.
  for (const mlir::Value operand : op.getOperands()) {
    if (operand.getDefiningOp<Op>() && operand.hasOneUse()) {
      return op.emitOpError() << "has an operand made by " << Op::getOperationName()
                              << " itself and used only here: the term is flattened";
    }
  }
  return inProgram(op);
}

template <class Op> mlir::LogicalResult verifyBinder(Op op) {
  MARBLE_CHECK_OK(detail::checkName(op, op.getVar(), "the variable"));
  return inProgram(op);
}

// Only marble operations in a program's or a binder's body: a foreign one, a builtin.module holding another program,
// would be read as part of it. With them only, a program's body ends with marble.return, and a binder's
// with marble.yield, each the only terminator its parent may hold.
mlir::LogicalResult onlyMarble(mlir::Operation *op) {
  for (mlir::Operation &inner : op->getRegion(0).front()) {
    if (inner.getDialect() != op->getDialect()) {
      return inner.emitOpError() << "is in the body of " << op->getName() << ", which holds only marble operations";
    }
  }
  return mlir::success();
}

} // namespace

mlir::LogicalResult ProgramOp::verify() {
  std::uint64_t visits = 0;
  const std::expected<math::Domain, math::Error> domain = math::Domain::parse(getDomain().str(), nullptr, &visits);
  MarbleDialect::of(getContext()).countVerificationVisits(visits);
  if (!domain.has_value()) {
    return emitOpError() << "has the domain \"" << getDomain() << "\": " << domain.error().message;
  }
  MARBLE_CHECK_OK(givenConstraints(*this, *domain));
  // A module is one program, with its own Context (MarbleDialect::contextFor): each past the first is refused.
  if (*(*this)->getParentOp()->getRegion(0).getOps<ProgramOp>().begin() != *this) {
    return emitOpError() << "follows another marble.program: a module holds one marble.program";
  }
  // Each constraint on an expression reads only the program's parameters, so a name the domain gives no minimum is
  // refused here, not later when a target sizes it.
  const math::Context *ctx = detail::contextOf(*this, *this);
  if (ctx == nullptr) {
    return mlir::failure();
  }
  for (const math::Domain::Constraint &c : domain->constraints()) {
    const std::string what = std::format("the domain's constraint {} >= {}", c.expr, c.bound.text());
    const std::expected<math::ExprId, math::Error> e =
        math::parse_formula(MarbleDialect::of(getContext()).formulas(), c.expr);
    if (!e.has_value()) {
      return emitOpError() << what << ": " << e.error().message;
    }
    MARBLE_CHECK_OK(detail::checkFormula(*this, *ctx, *e, {}, what));
  }
  return mlir::success();
}

mlir::LogicalResult ProgramOp::verifyRegions() {
  MARBLE_CHECK_OK(onlyMarble(*this));
  return detail::checkTerms(*this);
}

mlir::LogicalResult ConstOp::verify() { return detail::checkName(*this, getSymName(), "the const"); }

mlir::LogicalResult TableOp::verify() { // its program the operation around it (HasParent)
  MARBLE_CHECK_OK(detail::checkName(*this, getSymName(), "the table"));
  if (getShape().getSizes().empty()) {
    return emitOpError() << "is over one axis or more";
  }
  math::Context *ctx = detail::contextOf(*this, mlir::cast<ProgramOp>((*this)->getParentOp()));
  if (ctx == nullptr) {
    return mlir::failure();
  }
  MARBLE_CHECK_OK(detail::checkIntroducedSizes(*this, *ctx, getShape()));
  return detail::checkEntries(*this, *ctx);
}

mlir::LogicalResult CompOp::verify() {
  if (mlir::failed(detail::checkName(*this, getRow(), "the row variable")) ||
      mlir::failed(detail::checkName(*this, getCol(), "the column variable"))) {
    return mlir::failure();
  }
  if (getRow() == getCol()) {
    return emitOpError() << "binds $" << getRow() << " to its rows and its columns";
  }
  return inProgram(*this);
}

mlir::LogicalResult AddOp::verify() { return verifyVariadic(*this); }
mlir::LogicalResult MatmulOp::verify() { return verifyVariadic(*this); }
mlir::LogicalResult KronOp::verify() { return verifyVariadic(*this); }
mlir::LogicalResult SumOp::verify() { return verifyBinder(*this); }
mlir::LogicalResult DsumOp::verify() { return verifyBinder(*this); }
mlir::LogicalResult SumOp::verifyRegions() { return onlyMarble(*this); }
mlir::LogicalResult DsumOp::verifyRegions() { return onlyMarble(*this); }
mlir::LogicalResult AdjointOp::verify() { return inProgram(*this); }
mlir::LogicalResult TransposeOp::verify() { return inProgram(*this); }
mlir::LogicalResult ScaleOp::verify() { return inProgram(*this); } // its type is its operand's (AllTypesMatch)

mlir::LogicalResult TableOp::verifySymbolUses(mlir::SymbolTableCollection &symbols) {
  for (const mlir::Attribute entry : getEntries()) {
    MARBLE_CHECK_OK(detail::checkNames(*this, mlir::cast<ProgramOp>((*this)->getParentOp()), detail::formulaOf(entry),
                                       symbols, "an entry"));
  }
  return mlir::success();
}

} // namespace marble
