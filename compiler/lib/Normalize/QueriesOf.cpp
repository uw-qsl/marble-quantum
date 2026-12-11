// Setting up the queries for one program (Queries.h): a marble_math Context of its own with the program's tables and
// consts declared there, and the names its binders take, which fresh names avoid.

#include "Queries.h"
#include "marble/Support/Check.h"

#include <memory>

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"

namespace marble::normalize {
namespace {

math::ExprId formulaOf(mlir::Attribute attr) {
  if (const auto index = mlir::dyn_cast<IndexAttr>(attr)) {
    return index.getId();
  }
  return mlir::cast<ScalarAttr>(attr).getId();
}

} // namespace

Queries::Queries(ProgramOp program, math::Context *ctx, MarbleDialect *dialect, Terms *terms)
    : program_(program.getOperation()), ctx_(ctx), dialect_(dialect), terms_(terms) {}

ProgramOp Queries::program() const { return mlir::cast<ProgramOp>(program_); }

mlir::FailureOr<Queries> Queries::of(ProgramOp program, Terms &terms, bool innerSumProduct) {
  MarbleDialect &dialect = MarbleDialect::of(program->getContext());
  // Each program gets its own Context, held by these queries, with its tables and consts declared there and the
  // compilation's meter shared. The injected fault answers in the verifier's Context instead, one per domain, where the
  // first program's tables would answer for the others.
  const bool shared = compilerFault(CompilerFault::shared_program_context);
  const auto refused = [&](const math::Error &error) {
    return reportInternalError(program.getOperation(), "preparing normalization", error, "cannot normalize: ");
  };
  std::unique_ptr<math::Context> own;
  math::Context *ctx = nullptr;
  if (shared) {
    const std::expected<math::Context *, math::Error> found = dialect.contextFor(program.getDomain());
    if (!found.has_value()) {
      return refused(found.error());
    }
    ctx = *found;
  } else {
    std::expected<math::Domain, math::Error> domain = math::Domain::parse(program.getDomain().str());
    if (!domain.has_value()) {
      return refused(domain.error());
    }
    own = std::make_unique<math::Context>(*std::move(domain), dialect.math());
    ctx = own.get();
  }
  Queries out(program, ctx, &dialect, &terms);
  out.own_ = std::move(own);
  out.innerSumProduct_ = innerSumProduct;
  program.walk([&](mlir::Operation *op) { // the names a rule's new variable avoids, so that it captures none
    if (auto comp = mlir::dyn_cast<CompOp>(op)) {
      out.taken_.insert(comp.getRow().str());
      out.taken_.insert(comp.getCol().str());
    } else if (auto sum = mlir::dyn_cast<SumOp>(op)) {
      out.taken_.insert(sum.getVar().str());
    } else if (auto dsum = mlir::dyn_cast<DsumOp>(op)) {
      out.taken_.insert(dsum.getVar().str());
    }
  });
  out.probes_ = {out.fresh("probe")};
  for (mlir::Operation &op : program.getBody().front()) {
    if (auto table = mlir::dyn_cast<TableOp>(op)) {
      if (shared && math::find_table(*ctx, table.getSymName().str()) != nullptr) { // another program's (the fault)
        continue;
      }
      math::Table declared{.name = table.getSymName().str(),
                           .sort = table.getScalar() ? math::Sort::scalar : math::Sort::index};
      MARBLE_CHECK(shape, out.extents(table.getShape()));
      declared.shape = *std::move(shape);
      if (!table.getScalar()) {
        for (const mlir::Attribute entry : table.getEntries()) {
          mlir::FailureOr<math::PolyId> value =
              out.answered(math::canonical(*ctx, dialect.formulas(), formulaOf(entry)));
          MARBLE_CHECK_OK(value);
          declared.entries.push_back(*value);
        }
      }
      MARBLE_CHECK_OK(out.answered(math::declare_table(*ctx, std::move(declared)).transform([] { return true; })));
    } else if (auto constant = mlir::dyn_cast<ConstOp>(op)) {
      const std::string name = constant.getSymName().str();
      mlir::FailureOr<math::ExprId> named =
          out.answered(math::formula(dialect.formulas(), math::Formula{.op = math::FormulaOp::constant, .name = name}));
      MARBLE_CHECK_OK(named);
      if (shared && math::check_declared(*ctx, dialect.formulas(), *named).has_value()) { // another's (the fault)
        continue;
      }
      MARBLE_CHECK_OK(out.answered(math::declare_const(*ctx, name).transform([] { return true; })));
    }
  }
  return out;
}

} // namespace marble::normalize
