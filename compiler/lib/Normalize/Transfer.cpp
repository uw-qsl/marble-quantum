#include "Transfer.h"
#include "marble/Support/Check.h"

#include <array>
#include <format>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Sorting.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {
namespace {

Traversal<mlir::FailureOr<TermId>> importOf(Terms &terms, mlir::Value value,
                                            llvm::DenseMap<mlir::Value, TermId> &memo) {
  if (const auto found = memo.find(value); found != memo.end()) {
    co_return found->second;
  }
  mlir::Operation *op = value.getDefiningOp();
  const Terms::At at(terms, op->getLoc()); // the term comes from its operation
  MARBLE_CO_CHECK_OK(terms.chargeOperands(op->getNumOperands()));
  Term t{.type = mlir::cast<MatrixType>(value.getType())};
  if (auto comp = mlir::dyn_cast<CompOp>(op)) {
    t.kind = Kind::comp;
    t.formula = comp.getBody().getId();
    t.row = comp.getRow().str();
    t.col = comp.getCol().str();
  } else if (mlir::isa<AddOp, MatmulOp, KronOp>(op)) {
    t.kind = mlir::isa<AddOp>(op) ? Kind::add : mlir::isa<MatmulOp>(op) ? Kind::matmul : Kind::kron;
    for (const mlir::Value operand : op->getOperands()) {
      MARBLE_CO_CHECK(part, co_await visit(importOf, terms, operand, memo));
      t.operands.push_back(*part);
    }
  } else if (auto scale = mlir::dyn_cast<ScaleOp>(op)) {
    MARBLE_CO_CHECK(part, co_await visit(importOf, terms, scale.getOperand(), memo));
    t.kind = Kind::scale;
    t.formula = scale.getFactor().getId();
    t.operands.push_back(*part);
  } else if (mlir::isa<SumOp, DsumOp>(op)) {
    auto yield = mlir::cast<YieldOp>(op->getRegion(0).front().getTerminator());
    MARBLE_CO_CHECK(body, co_await visit(importOf, terms, yield.getValue(), memo));
    t.kind = mlir::isa<SumOp>(op) ? Kind::sum : Kind::dsum;
    t.var = mlir::isa<SumOp>(op) ? mlir::cast<SumOp>(op).getVar().str() : mlir::cast<DsumOp>(op).getVar().str();
    t.shape = mlir::isa<SumOp>(op) ? mlir::cast<SumOp>(op).getShape() : mlir::cast<DsumOp>(op).getShape();
    t.operands.push_back(*body);
  } else {
    op->emitOpError() << "is not normalized: --marble-unfold first pushes every adjoint and transpose down";
    co_return mlir::failure();
  }
  MARBLE_CO_CHECK(out, terms.make(std::move(t)));
  memo.try_emplace(value, *out);
  co_return *out;
}

// Exports terms as operations. Each block has an anchor, the binder being built in it, before which the block's new
// operations go, so that whatever a binder's body reads from the block is defined before the binder.
class Exporter {
public:
  Exporter(Terms &terms, ProgramOp program, KroneckerGroups groups)
      : terms_(terms), program_(program), groups_(groups) {}

  mlir::Value emit(TermId t) { return Traversal<mlir::Value>::run(visit(&Exporter::emitAt, this, t, nullptr)); }

private:
  // Each binder borrows the surrounding scope from its parent frame.
  struct Binder {
    mlir::Block *block;
    const std::string &index;
    const Binder *outer;
  };

  Traversal<mlir::Value> emitAt(TermId t, const Binder *scope) {
    const auto &free = terms_.indices(t);
    while (scope && !free.contains(scope->index)) {
      scope = scope->outer;
    }
    mlir::Block *block = scope ? scope->block : &program_.getBody().front();
    const auto key = std::make_pair(t.value, block);
    if (const auto found = made_.find(key); found != made_.end()) {
      co_return found->second;
    }
    const Term &term = terms_.at(t);
    llvm::SmallVector<mlir::Value> operands;
    if (term.kind != Kind::sum && term.kind != Kind::dsum) {
      // a Kronecker product by its factors, through its writer's groups, or as written (KroneckerGroups); any other
      // term's operands as they are, without a copy (a term stays where it is while others are made)
      llvm::SmallVector<TermId> factors;
      llvm::ArrayRef<TermId> written = term.operands;
      if (term.kind == Kind::kron && groups_ == KroneckerGroups::byTheirFactors) {
        factors = terms_.kroneckerFactors(t);
        written = factors;
      }
      for (const TermId operand : written) {
        operands.push_back(co_await visit(&Exporter::emitAt, this, operand, scope));
      }
    }
    mlir::OpBuilder builder = at(block);
    const mlir::Location loc = terms_.origin(t); // where it comes from: an operation of the program, or a rule's match
    mlir::Value out;
    switch (term.kind) {
    case Kind::comp:
      out = CompOp::create(builder, loc, term.type, term.row, term.col,
                           ScalarAttr::get(program_.getContext(), term.formula));
      break;
    case Kind::add:
      if (compilerFault(CompilerFault::summand_order_by_address)) { // by where they live, never by a rule
        marble::sort(operands,
                     [](mlir::Value a, mlir::Value b) { return a.getAsOpaquePointer() < b.getAsOpaquePointer(); });
      }
      out = AddOp::create(builder, loc, term.type, operands);
      break;
    case Kind::matmul:
      out = MatmulOp::create(builder, loc, term.type, operands);
      break;
    case Kind::kron:
      out = KronOp::create(builder, loc, term.type, operands);
      break;
    case Kind::scale:
      out = ScaleOp::create(builder, loc, term.type, ScalarAttr::get(program_.getContext(), term.formula),
                            operands.front());
      break;
    case Kind::sum:
    case Kind::dsum: {
      mlir::Operation *binder = term.kind == Kind::sum
                                    ? SumOp::create(builder, loc, term.type, term.var, term.shape).getOperation()
                                    : DsumOp::create(builder, loc, term.type, term.var, term.shape).getOperation();
      mlir::Block *body = builder.createBlock(&binder->getRegion(0));
      mlir::Operation *outer = anchors_.lookup(block);
      anchors_[block] = binder; // what its body reads of this block goes before it
      const Binder inner{.block = body, .index = term.var, .outer = scope};
      const mlir::Value result = co_await visit(&Exporter::emitAt, this, term.operands.front(), &inner);
      mlir::OpBuilder yield = at(body);
      YieldOp::create(yield, loc, result);
      anchors_[block] = outer;
      out = binder->getResult(0);
      break;
    }
    }
    made_.try_emplace(key, out);
    co_return out;
  }

  // A builder at the place new operations of `block` go: before its anchor, else before its terminator, else at its
  // end.
  mlir::OpBuilder at(mlir::Block *block) {
    mlir::OpBuilder builder(program_.getContext());
    if (mlir::Operation *anchor = anchors_.lookup(block)) {
      builder.setInsertionPoint(anchor);
    } else if (!block->empty() && block->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
      builder.setInsertionPoint(&block->back());
    } else {
      builder.setInsertionPointToEnd(block);
    }
    return builder;
  }

  Terms &terms_;
  ProgramOp program_;
  KroneckerGroups groups_;
  llvm::DenseMap<mlir::Block *, mlir::Operation *> anchors_;
  std::map<std::pair<std::uint32_t, mlir::Block *>, mlir::Value> made_;
};

} // namespace

mlir::LogicalResult renameApart(ProgramOp program) {
  std::set<std::string> families;
  std::set<std::string> taken;
  program.walk([&](mlir::Operation *op) {
    if (auto sum = mlir::dyn_cast<SumOp>(op)) {
      families.insert(sum.getVar().str());
    } else if (auto dsum = mlir::dyn_cast<DsumOp>(op)) {
      families.insert(dsum.getVar().str());
    } else if (auto comp = mlir::dyn_cast<CompOp>(op)) {
      taken.insert({comp.getRow().str(), comp.getCol().str()});
    }
  });
  taken.insert(families.begin(), families.end());
  std::map<std::string, std::string> renamed; // the same new name in every comprehension, which keeps them shared
  const auto apart = [&](const std::string &name) {
    const auto [at, made] = renamed.try_emplace(name);
    for (std::uint64_t k = 1; made && at->second.empty(); ++k) {
      if (std::string next = std::format("{}_{}", name, k); taken.insert(next).second) {
        at->second = std::move(next);
      }
    }
    return at->second;
  };
  MarbleDialect &dialect = MarbleDialect::of(program->getContext());
  const mlir::WalkResult walked = program.walk([&](CompOp comp) {
    std::vector<math::Substitution> renames;
    std::array<std::string, 2> names = {comp.getRow().str(), comp.getCol().str()};
    for (std::string &name : names) {
      if (!families.contains(name)) {
        continue;
      }
      std::string to = apart(name);
      const std::expected<math::ExprId, math::Error> image = math::formula(
          dialect.formulas(), math::Formula{.op = math::FormulaOp::variable, .name = to}, dialect.getBudget());
      if (!image.has_value()) {
        comp.emitOpError() << "cannot normalize: " << image.error().message;
        return mlir::WalkResult::interrupt();
      }
      renames.push_back(math::Substitution{.name = name, .image = *image});
      name = std::move(to);
    }
    if (renames.empty()) {
      return mlir::WalkResult::advance();
    }
    const std::expected<math::ExprId, math::Error> body =
        math::substitute(dialect.formulas(), comp.getBody().getId(), renames, dialect.getBudget());
    if (!body.has_value()) {
      comp.emitOpError() << "cannot normalize: " << body.error().message;
      return mlir::WalkResult::interrupt();
    }
    mlir::Builder builder(comp.getContext());
    comp.setRowAttr(builder.getStringAttr(names[0]));
    comp.setColAttr(builder.getStringAttr(names[1]));
    comp.setBodyAttr(ScalarAttr::get(comp.getContext(), *body));
    return mlir::WalkResult::advance();
  });
  return mlir::failure(walked.wasInterrupted());
}

mlir::FailureOr<TermId> importTerm(Terms &terms, mlir::Value value) {
  llvm::DenseMap<mlir::Value, TermId> memo;
  return Traversal<mlir::FailureOr<TermId>>::run(visit(importOf, terms, value, memo));
}

mlir::Value exportTerm(Terms &terms, TermId t, ProgramOp program, KroneckerGroups groups) {
  return Exporter(terms, program, groups).emit(t);
}

} // namespace marble::normalize
