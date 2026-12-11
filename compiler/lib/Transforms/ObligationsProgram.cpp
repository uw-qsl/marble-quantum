// The sites of a program (Obligations.h): the walk over every formula a comprehension, a scale or an index table
// writes (ObligationsWalk.cpp walks one formula), the declarations the formulas are read under, and the run.

#include "ObligationsAnalyzer.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Context.h"
#include "marble/math/ExactExpr.h"
#include <format>

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <tuple>

#include "marble/Dialect/Marble/DomainConstraints.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Dialect/Marble/MarbleTypes.h"
#include "marble/math/Formula.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::obligations {
namespace {

math::ExprId formulaOf(mlir::Attribute attr) {
  if (const auto index = mlir::dyn_cast<IndexAttr>(attr)) {
    return index.getId();
  }
  return mlir::cast<ScalarAttr>(attr).getId();
}

} // namespace

mlir::FailureOr<std::vector<math::PolyId>> Analyzer::extents(ShapeType shape) {
  std::vector<math::PolyId> out;
  for (const math::ExprId size : shape.getSizes()) {
    std::expected<math::PolyId, math::Error> p = math::canonical(*ctx_, *formulas_, size);
    if (!p.has_value()) {
      program_.emitOpError() << "cannot read a size: " << p.error().message;
      return mlir::failure();
    }
    out.push_back(*p);
  }
  return out;
}

// The domain the obligations are decided on: the program's, and the sizes it gives (a definition's F(8) has N = 8
// alone, which the program's domain leaves out for the growth verdicts), and a bound a suggestion tries.
std::string checkedDomain(ProgramOp program, const Options &options) {
  std::string out = program.getDomain().str();
  const auto also = [&](llvm::StringRef more) {
    if (!more.empty()) {
      out += (out.empty() ? "" : ", ") + more.str();
    }
  };
  if (const auto given = program->getAttrOfType<mlir::StringAttr>("given")) {
    also(given.getValue());
  }
  also(options.bound);
  return out;
}

mlir::LogicalResult Analyzer::setup() {
  dialect_ = &MarbleDialect::of(program_->getContext());
  formulas_ = &dialect_->formulas();
  std::expected<math::Domain, math::Error> domain = math::Domain::parse(checkedDomain(program_, options_));
  if (!domain.has_value()) {
    program_.emitOpError() << "has the domain \"" << program_.getDomain() << "\": " << domain.error().message;
    return mlir::failure();
  }
  own_ = std::make_unique<math::Context>(*std::move(domain), dialect_->math());
  ctx_ = own_.get();
  program_.walk([&](mlir::Operation *op) {
    if (auto comp = mlir::dyn_cast<CompOp>(op)) {
      written_.insert(comp.getRow().str());
      written_.insert(comp.getCol().str());
    } else if (auto sum = mlir::dyn_cast<SumOp>(op)) {
      written_.insert(sum.getVar().str());
      binderNumbers_.try_emplace(op, binderNumbers_.size() + 1);
    } else if (auto dsum = mlir::dyn_cast<DsumOp>(op)) {
      written_.insert(dsum.getVar().str());
      binderNumbers_.try_emplace(op, binderNumbers_.size() + 1);
    }
  });
  return declare();
}

mlir::LogicalResult Analyzer::declare() {
  for (mlir::Operation &op : program_.getBody().front()) {
    if (auto table = mlir::dyn_cast<TableOp>(op)) {
      math::Table declared{.name = table.getSymName().str(),
                           .sort = table.getScalar() ? math::Sort::scalar : math::Sort::index};
      MARBLE_CHECK(shape, extents(table.getShape()));
      declared.shape = *std::move(shape); // NOLINT(bugprone-unchecked-optional-access): checked above
      if (!table.getScalar()) {
        for (const mlir::Attribute entry : table.getEntries()) {
          std::expected<math::PolyId, math::Error> value = math::canonical(*ctx_, *formulas_, formulaOf(entry));
          if (!value.has_value()) {
            table.emitOpError() << "cannot read an entry: " << value.error().message;
            return mlir::failure();
          }
          declared.entries.push_back(*value);
        }
      }
      if (auto done = math::declare_table(*ctx_, std::move(declared)); !done.has_value()) {
        table.emitOpError() << done.error().message;
        return mlir::failure();
      }
      tables_[table.getSymName().str()] = &op;
    } else if (auto constant = mlir::dyn_cast<ConstOp>(op)) {
      if (auto done = math::declare_const(*ctx_, constant.getSymName().str()); !done.has_value()) {
        constant.emitOpError() << done.error().message;
        return mlir::failure();
      }
    }
  }
  return mlir::success();
}

mlir::LogicalResult Analyzer::walkTerms() {
  const auto scopeOf = [&](mlir::Operation *op, Site &frame) -> mlir::LogicalResult {
    std::vector<mlir::Operation *> binders;
    for (mlir::Operation *parent = op->getParentOp(); parent != nullptr; parent = parent->getParentOp()) {
      if (mlir::isa<SumOp, DsumOp>(parent)) {
        binders.push_back(parent);
      }
    }
    std::ranges::reverse(binders);
    for (mlir::Operation *binder : binders) {
      const auto [name, shape] =
          mlir::isa<SumOp>(binder)
              ? std::pair(mlir::cast<SumOp>(binder).getVar().str(), mlir::cast<SumOp>(binder).getShape())
              : std::pair(mlir::cast<DsumOp>(binder).getVar().str(), mlir::cast<DsumOp>(binder).getShape());
      MARBLE_CHECK(sizes, extents(shape));
      frame.scope.add({.name = name, .extents = *std::move(sizes)});
    }
    return mlir::success();
  };
  // A formula with sites (the caller checked) under the guards of its operation's matrix (ObligationsScaleGuards.cpp).
  const auto visitAt = [&](Site &frame, math::ExprId formula) -> mlir::LogicalResult {
    MARBLE_CHECK_OK(placeScaleGuards(frame));
    return Traversal<mlir::LogicalResult>::run(marble::visit(&Analyzer::visit, this, frame, formula));
  };
  mlir::LogicalResult status = mlir::success();
  program_.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (mlir::failed(status)) {
      return;
    }
    Site frame;
    frame.op = op;
    visited_.clear();
    if (auto comp = mlir::dyn_cast<CompOp>(op)) {
      if (!hasSites(comp.getBody().getId())) {
        return;
      }
      status = scopeOf(op, frame);
      if (mlir::failed(status)) {
        return;
      }
      for (const auto &[name, shape] : {std::pair(comp.getRow().str(), comp.getType().getRows()),
                                        std::pair(comp.getCol().str(), comp.getType().getCols())}) {
        mlir::FailureOr<std::vector<math::PolyId>> sizes = extents(shape);
        if (mlir::failed(sizes)) {
          status = mlir::failure();
          return;
        }
        frame.scope.add({.name = name, .extents = *std::move(sizes)});
      }
      status = mlir::failed(status) ? status : visitAt(frame, comp.getBody().getId());
    } else if (auto scale = mlir::dyn_cast<ScaleOp>(op)) {
      if (!hasSites(scale.getFactor().getId())) {
        return;
      }
      status = scopeOf(op, frame);
      status = mlir::failed(status) ? status : visitAt(frame, scale.getFactor().getId());
    } else if (auto table = mlir::dyn_cast<TableOp>(op)) {
      for (const mlir::Attribute entry : table.getEntries()) {
        status =
            mlir::failed(status)
                ? status
                : Traversal<mlir::LogicalResult>::run(marble::visit(&Analyzer::visit, this, frame, formulaOf(entry)));
      }
    }
  });
  return status;
}

mlir::FailureOr<Analysis> Analyzer::run() {
  if (mlir::failed(setup()) || mlir::failed(walkTerms())) {
    return mlir::failure();
  }
  // every constraint of the domain, a binder's extent inside a formula and a power's exponent in a size included, so
  // no witness lies outside the domain (Σ over Range (n − m) at n = m, a zero in Range (2^(n − m) + 1) at n < m);
  // those the box of the minima does not prove are checked at a witness, since the decider reads the minima only
  std::set<std::uint32_t> met;
  const auto addRoom = [&](const DomainConstraint &c) -> mlir::LogicalResult {
    const std::expected<math::PolyId, math::Error> room = roomOf(*ctx_, *formulas_, c);
    if (!room.has_value()) {
      return program_.emitOpError() << "cannot read a size: " << room.error().message;
    }
    if (!provedOnTheBox(*ctx_, *room) && met.insert(room->value()).second) {
      rooms_.push_back(*room);
    }
    return mlir::success();
  };
  MARBLE_CHECK(constraints, domainConstraints(program_));
  for (const DomainConstraint &c : *constraints) {
    MARBLE_CHECK_OK(addRoom(c));
  }
  for (const math::Domain::Constraint &c : ctx_->domain().constraints()) { // a given size's too: F(8) has no N = 9
    const std::expected<math::ExprId, math::Error> expr = math::parse_formula(*formulas_, c.expr);
    if (!expr.has_value()) {
      return program_.emitOpError() << "cannot read a size: " << expr.error().message;
    }
    MARBLE_CHECK_OK(addRoom(DomainConstraint{.expr = *expr, .bound = c.bound}));
  }
  std::vector<Obligation> out;
  out.reserve(sites_.size());
  for (const Site &site : sites_) {
    std::expected<Obligation, math::Error> decided = decide(site);
    if (!decided.has_value()) {
      // decide() makes a budget's refusal the site's state (refused); what reaches here is an undecided answer
      // (error.domain), which the program can be told, or a rule of the decision broken (a parse, misuse or internal
      // error of the formulas the analyzer itself wrote): the compiler's fault
      const math::Error &error = decided.error();
      if (error.code == math::ErrorCode::domain) {
        return reportInternalError(program_.getOperation(), "deciding the program's obligations", error,
                                   "cannot decide an obligation: ");
      }
      return reportInternalError(
          program_.getLoc(), "deciding the program's obligations",
          math::implementation_fault(error.code)
              ? error
              : math::internal_error(std::format("Deciding an obligation must break no rule, found: {}", error.message))
                    .error());
    }
    out.push_back(*std::move(decided));
  }
  return Analysis{.guards = std::move(guards_), .obligations = std::move(out)};
}

namespace {

// Marks the sites witnessed in `all`, with the values given, that the analysis without them (check's) does not witness.
mlir::LogicalResult markByData(ProgramOp program, Analysis &all) {
  Analyzer bare(program, Options{});
  MARBLE_CHECK(without, bare.run());
  std::set<SiteKey> witnessed;
  for (const Obligation &o : without->obligations) { // NOLINT(bugprone-unchecked-optional-access): checked above
    if (o.state == State::witnessed) {
      witnessed.insert(keyOf(o, without->guards)); // NOLINT(bugprone-unchecked-optional-access): checked above
    }
  }
  for (Obligation &o : all.obligations) {
    o.byData = o.state == State::witnessed && !witnessed.contains(keyOf(o, all.guards));
  }
  return mlir::success();
}

} // namespace

mlir::FailureOr<Analysis> obligationsOfValue(mlir::MLIRContext &context, math::ExprId value) {
  const mlir::Location at = mlir::UnknownLoc::get(&context);
  mlir::OpBuilder builder(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(at); // the value's program, released after
  builder.setInsertionPointToEnd(module->getBody());
  auto program = ProgramOp::create(builder, at, "");
  builder.createBlock(&program.getBody());
  const MatrixType entry = MatrixType::get(&context, ShapeType::get(&context, {}), ShapeType::get(&context, {}));
  ReturnOp::create(builder, at, CompOp::create(builder, at, entry, "i", "j", ScalarAttr::get(&context, value)));
  Analyzer analyzer(program, Options{});
  return analyzer.run();
}

mlir::FailureOr<Checked> check(ProgramOp program, const Options &options, const Policy &policy) {
  const math::MeterSite checking(MarbleDialect::of(program->getContext()).math(), {.stage = "checking obligations"});
  Analyzer analyzer(program, options);
  MARBLE_CHECK(found, analyzer.run());
  Analysis &all = *found; // NOLINT(bugprone-unchecked-optional-access): checked above
  if (policy.compile && (options.data || !options.consts.empty()) && mlir::failed(markByData(program, all))) {
    return mlir::failure();
  }
  suggest(program, options, policy, all);
  Policy lenient = policy;
  lenient.strict = false;
  return Checked{.report = reportJson(all),
                 .failed = emitDiagnostics(all, policy),
                 .rejected = std::ranges::any_of(
                     all.obligations, [&](const Obligation &o) { return severity(o, lenient) == Severity::error; }),
                 .sites = all.obligations.size(),
                 .pathGuards = analyzer.pathGuards(),
                 .pathSteps = analyzer.pathSteps(),
                 .guardTableSteps = analyzer.guardTableSteps(),
                 .pathReads = analyzer.pathReads(),
                 .mathSteps = analyzer.mathSteps()};
}

} // namespace marble::obligations
