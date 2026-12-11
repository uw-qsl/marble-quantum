#include "MarbleChecks.h"
#include "EqualityOperands.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <expected>
#include <format>

#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseSet.h"

#include "marble/math/Canonical.h"
#include "marble/math/Domain.h"

namespace marble::detail {

Reads readsOf(MarbleDialect &dialect, math::ExprId root) {
  Reads out;
  llvm::DenseSet<std::uint32_t> seen;
  llvm::SmallVector<math::ExprId> work = {root};
  while (!work.empty()) {
    const math::ExprId e = work.pop_back_val();
    if (!seen.insert(e.value()).second) {
      continue;
    }
    dialect.countVerificationVisits(1);
    const math::Formula &f = math::node(dialect.formulas(), e);
    if (f.op == math::FormulaOp::variable && f.bound == 0) {
      out.variables.push_back(Reads::Variable{.name = f.name, .path = f.path});
    } else if (f.op == math::FormulaOp::param) {
      out.params.push_back(f.name);
    } else if (f.op == math::FormulaOp::constant || f.op == math::FormulaOp::lookup ||
               f.op == math::FormulaOp::scalar_lookup) {
      out.names.push_back(Reads::Name{.name = f.name, .op = f.op, .arity = f.args.size()});
    }
    llvm::append_range(work, f.args);
    llvm::append_range(work, f.shape);
  }
  return out;
}

math::Context *contextOf(mlir::Operation *op, ProgramOp program) {
  const std::expected<math::Context *, math::Error> ctx =
      MarbleDialect::of(op->getContext()).contextFor(program.getDomain());
  if (!ctx.has_value()) {
    op->emitOpError() << "is in a program whose domain is malformed: " << ctx.error().message;
    return nullptr;
  }
  return *ctx;
}

mlir::LogicalResult checkParams(mlir::Operation *op, const math::Context &ctx, const std::vector<std::string> &params,
                                std::string_view what) {
  const auto minima = ctx.domain().minima();
  for (const std::string &param : params) {
    if (std::ranges::none_of(minima, [&](const math::Domain::Minimum &m) { return m.param == param; })) {
      return op->emitOpError() << what << " reads " << param << ", which is not a parameter of the program";
    }
  }
  return mlir::success();
}

mlir::LogicalResult checkFormula(mlir::Operation *op, const math::Context &ctx, math::ExprId e, const Bound &bound,
                                 std::string_view what) {
  auto &dialect = MarbleDialect::of(op->getContext());
  if (const auto error = equalityError(dialect.formulas(), e))
    return op->emitOpError() << what << ": " << *error;
  const Reads reads = readsOf(dialect, e);
  for (const Reads::Variable &variable : reads.variables) {
    const auto binder = bound.find(variable.name);
    if (binder == bound.end()) {
      return op->emitOpError() << what << " reads $" << variable.name << ", which no enclosing binder binds";
    }
    if (!math::path_names_component(variable.path, binder->second)) {
      return op->emitOpError() << what << " reads $" << variable.name << " with a path its " << binder->second
                               << " axes do not have";
    }
  }
  return checkParams(op, ctx, reads.params, what);
}

mlir::LogicalResult checkNames(mlir::Operation *op, ProgramOp program, math::ExprId e,
                               mlir::SymbolTableCollection &symbols, std::string_view what) {
  for (const Reads::Name &name : readsOf(MarbleDialect::of(op->getContext()), e).names) {
    mlir::Operation *symbol = symbols.lookupSymbolIn(program, mlir::StringAttr::get(op->getContext(), name.name));
    auto table = mlir::dyn_cast_or_null<TableOp>(symbol);
    const bool declared = name.op == math::FormulaOp::constant
                              ? mlir::isa_and_nonnull<ConstOp>(symbol)
                              : table && table.getScalar() == (name.op == math::FormulaOp::scalar_lookup) &&
                                    table.getShape().getSizes().size() == name.arity;
    if (!declared) {
      return op->emitOpError() << what << " names @" << name.name << ", which is not a declared "
                               << (name.op == math::FormulaOp::constant
                                       ? std::string("const")
                                       : std::format("{} table over {} axes",
                                                     name.op == math::FormulaOp::lookup ? "index" : "scalar",
                                                     name.arity));
    }
  }
  return mlir::success();
}

math::ExprId formulaOf(mlir::Attribute attr) {
  if (const auto index = mlir::dyn_cast<IndexAttr>(attr)) {
    return index.getId();
  }
  return mlir::cast<ScalarAttr>(attr).getId();
}

mlir::LogicalResult checkName(mlir::Operation *op, llvm::StringRef name, std::string_view what) {
  if (!math::is_identifier(std::string_view(name.data(), name.size()))) {
    return op->emitOpError() << what << " \"" << name << "\" is not an identifier";
  }
  return mlir::success();
}

namespace {

// Whether p is a constant past any number: integer coefficients times constant powers kept as atoms (2^16000000),
// one at least, reading no parameter.
bool pastAnyNumber(const math::Context &ctx, math::PolyId p) {
  bool kept = false; // a constant power kept as its power, no number
  for (const math::Term &t : ctx.terms(p)) {
    if (!t.coefficient.is_integer()) {
      return false;
    }
    for (const math::Factor &f : ctx.factors(t.monomial)) {
      const math::Symbol &s = ctx.data(f.symbol);
      const std::optional<math::Rational> e =
          s.kind == math::SymbolKind::power && s.name.empty() ? ctx.constant_value(s.args.front()) : std::nullopt;
      if (!e.has_value() || e->sign() <= 0) {
        return false;
      }
      kept = true;
    }
  }
  return kept;
}

} // namespace

mlir::LogicalResult checkEntries(TableOp table, math::Context &ctx) {
  MarbleDialect &dialect = MarbleDialect::of(table->getContext());
  // The product of the sizes is multiplied only while it is at most the entry count: each size is at least 1
  // (TableOp::verify), so the product only grows, and a table of many large sizes is never multiplied out or printed.
  const math::Integer entries(static_cast<std::int64_t>(table.getEntries().size()));
  math::Integer count(1);
  for (const math::ExprId size : table.getShape().getSizes()) {
    const std::expected<math::PolyId, math::Error> p = math::canonical(ctx, dialect.formulas(), size);
    const std::optional<math::Rational> value = p.has_value() ? ctx.constant_value(*p) : std::nullopt;
    if (!value.has_value() && p.has_value() && pastAnyNumber(ctx, *p)) {
      if (const std::span<const math::Term> terms = ctx.terms(*p);
          terms.size() != 1 || terms.front().coefficient.sign() <= 0) { // 2^16000000 - 1: not decided past them
        return table.emitOpError() << "has the size " << dialect.text(size)
                                   << ", a constant past any number not decided larger than its " << entries.text()
                                   << " entries";
      }
      count = entries + math::Integer(1); // 2^16000000: past any number, past the entries
      continue;
    }
    if (!value.has_value() || value->denominator() != math::Integer(1)) {
      return table.emitOpError() << "has the size " << dialect.text(size) << ", where a table's sizes are integers";
    }
    if (count <= entries) {
      count *= value->numerator();
    }
  }
  if (count > entries) {
    return table.emitOpError() << "has " << entries.text() << " entries, fewer than the indices of "
                               << table.getShape(); // its sizes as written: their product may be far longer
  }
  if (count != entries) {
    return table.emitOpError() << "has " << entries.text() << " entries for " << count.text() << " indices";
  }
  for (const mlir::Attribute entry : table.getEntries()) {
    if (table.getScalar() != mlir::isa<ScalarAttr>(entry)) {
      return table.emitOpError() << "is " << (table.getScalar() ? "a scalar" : "an index")
                                 << " table with an entry of the other sort";
    }
    const math::ExprId e = formulaOf(entry);
    const Reads reads = readsOf(dialect, e);
    const auto named = [&](bool constant) {
      return std::ranges::any_of(reads.names,
                                 [&](const Reads::Name &n) { return (n.op == math::FormulaOp::constant) == constant; });
    };
    if (!reads.variables.empty() || named(false) || (named(true) && !table.getScalar())) {
      return table.emitOpError() << "has the entry " << dialect.text(e)
                                 << ": an entry reads no variable and no table, and a const only in a scalar table";
    }
    MARBLE_CHECK_OK(checkFormula(table, ctx, e, {}, "an entry"));
  }
  return mlir::success();
}

} // namespace marble::detail
