#include "Queries.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <format>
#include <ranges>

#include "marble/math/BudgetStops.h"
#include "marble/math/Canonical.h"
#include "marble/math/Decide.h"
#include "marble/math/Formula.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Views.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "marble-normalize"

namespace marble::normalize {

void Queries::CheckScope::noteBudgetRefusal(const math::Error &error) {
  if (!cut()) {
    returnedRefusal_ = error;
  }
  math::BudgetStops::note(queries_.context(), error);
}

Queries::OptionalWorkScope::OptionalWorkScope(Queries &queries, math::MeterAllowance &allowance)
    : CheckScope(queries, allowance), attempt_(allowance.kind() == math::ScopeKind::attempt ||
                                               allowance.kind() == math::ScopeKind::independent_attempt),
      terms_(queries.terms()), diagnostics_(queries.terms().here().getContext(), [this](mlir::Diagnostic &diagnostic) {
        if (isCompilerFault(diagnostic)) {
          reportedFault_ = true;
          return mlir::failure(); // forward it to the enclosing handler
        }
        if (diagnostic.getSeverity() != mlir::DiagnosticSeverity::Error) {
          return mlir::failure();
        }
        if (pastBudget()) {
          return mlir::success();
        }
        if (attempt_) { // the attempt's own: it declines
          LLVM_DEBUG(llvm::dbgs() << "an attempt declines: " << diagnostic.str() << '\n');
          return mlir::success();
        }
        return mlir::failure();
      }) {
  if (attempt_) {
    terms_.holdRefusals();
  }
}

Queries::OptionalWorkScope::~OptionalWorkScope() {
  if (attempt_) {
    terms_.releaseRefusals();
  }
}

mlir::LogicalResult Queries::OptionalWorkScope::checkFault(mlir::Location where, std::string_view operation) const {
  if (reportedFault()) {
    return mlir::failure();
  }
  if (const auto &error = refusal(); error && math::implementation_fault(error->code)) {
    return reportInternalError(where, operation, *error);
  }
  return mlir::success();
}

OperandEnvs::OperandEnvs(Terms &terms, const Term &term, Env env) : base_(std::move(env)) {
  const bool product = term.kind == Kind::matmul || term.kind == Kind::kron; // @ or ⊗
  const std::vector<std::string> named =
      term.kind == Kind::scale
          ? math::free_variables(MarbleDialect::of(term.type.getContext()).formulas(), term.formula)
          : std::vector<std::string>();
  for (Family &family : base_) {
    if (!family.reachable) {
      readers_.emplace_back();
      continue;
    }
    Readers readers;
    if (term.kind == Kind::scale) {
      family.reachable = !llvm::is_contained(named, family.name);
    } else if (product) {
      for (std::size_t i = 0; i < term.operands.size(); ++i) {
        if (terms.indices(term.operands[i]).contains(family.name)) {
          readers.first = readers.count == 0 ? i : readers.first;
          ++readers.count;
        }
      }
    } else if (term.kind != Kind::add) {
      family.reachable = false; // a family cannot come down past another family
    }
    readers_.push_back(readers);
  }
  if (isFamily(term.kind)) {
    base_.push_back(Family{.name = term.var,
                           .shape = term.shape,
                           .direct = term.kind == Kind::sum && terms.at(term.operands.front()).kind == Kind::comp,
                           .sum = term.kind == Kind::sum});
  } else if (!base_.empty()) {
    base_.back().direct = false;
  }
}

Env OperandEnvs::at(std::size_t operand) const {
  Env out = base_;
  for (std::size_t k = 0; k < readers_.size(); ++k) { // in a chain: only where no other operand reads the index
    const Readers &r = readers_[k];
    out[k].reachable = out[k].reachable && (r.count == 0 || (r.count == 1 && r.first == operand));
  }
  return out;
}

mlir::FailureOr<std::vector<math::PolyId>> Queries::extents(ShapeType shape) {
  if (const auto found = extents_.find(shape); found != extents_.end()) {
    return found->second;
  }
  std::vector<math::PolyId> out;
  for (const math::ExprId size : shape.getSizes()) {
    MARBLE_CHECK(p, answered(math::canonical(*ctx_, formulas(), size)));
    out.push_back(*p);
  }
  return extents_.try_emplace(shape, std::move(out)).first->second;
}

bool Queries::parameterFree(MatrixType type) {
  for (const ShapeType shape : {type.getRows(), type.getCols()}) {
    const mlir::FailureOr<std::vector<math::PolyId>> sizes = extents(shape);
    if (mlir::failed(sizes) ||
        std::ranges::any_of(*sizes, [&](math::PolyId p) { return !context().constant_value(p); })) {
      return false;
    }
  }
  return true;
}

mlir::FailureOr<std::size_t> Queries::extendedScope(std::size_t scope, llvm::StringRef name, ShapeType shape,
                                                    ScopeVariable variable) {
  if (const auto found = scopeExtensions_.find(ScopeExtension(scope, name, shape.getAsOpaquePointer(), variable));
      found != scopeExtensions_.end()) {
    return found->second;
  }
  mlir::FailureOr<std::vector<math::PolyId>> sizes = extents(shape);
  if (mlir::failed(sizes)) {
    return mlir::failure();
  }
  math::Scope longer = scopes_[scope];
  longer.add(math::Scope::Variable{.name = name.str(), .extents = *std::move(sizes)});
  scopes_.push_back(std::move(longer));
  const std::size_t made = scopes_.size() - 1;
  // keyed by the name as the new scope holds it: the first variable of that name, whose text is `name`'s
  const llvm::StringRef held = scopes_.back().find(name)->name;
  scopeExtensions_.try_emplace(ScopeExtension(scope, held, shape.getAsOpaquePointer(), variable), made);
  return made;
}

mlir::FailureOr<std::uint32_t> Queries::scopeIndexOf(const Term &comp, const Env &env, CoordinateOrder order) {
  std::size_t scope = 0; // the empty scope
  if (comp.kind == Kind::comp) {
    const auto rows = comp.type.getRows();
    const auto columns = comp.type.getCols();
    MARBLE_CHECK(row, extendedScope(0, comp.row, rows, ScopeVariable::row));
    MARBLE_CHECK(both, extendedScope(*row, comp.col, columns, ScopeVariable::column));
    scope = *both;
    // The two views bind the same distinct names over the same shapes. Queries
    // that read values by name can share answers even when the views exchange roles.
    if (order == CoordinateOrder::interchangeable && comp.row != comp.col) {
      const auto first = scopeExtensions_.find({0, comp.col, columns.getAsOpaquePointer(), ScopeVariable::row});
      if (first != scopeExtensions_.end()) {
        const auto second =
            scopeExtensions_.find({first->second, comp.row, rows.getAsOpaquePointer(), ScopeVariable::column});
        if (second != scopeExtensions_.end()) {
          scope = std::min(scope, second->second);
        }
      }
    }
  }
  for (const Family &family : std::views::reverse(env)) {
    MARBLE_CHECK(longer, extendedScope(scope, family.name, family.shape, ScopeVariable::familyIndex));
    scope = *longer;
  }
  return static_cast<std::uint32_t>(scope); // a scope is held toward the compilation's memory: far fewer than 2^32
}

mlir::FailureOr<std::reference_wrapper<const math::Scope>> Queries::scopeOf(const Term &comp, const Env &env) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env));
  return std::cref(scopes_[*scope]);
}

mlir::FailureOr<math::ExprId> Queries::asRead(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(asReadMemory_, ScopedFormula(*scope, e.value()), [&] { return asReadOf(comp, env, e); });
}

mlir::FailureOr<math::ExprId> Queries::asReadOf(const Term &comp, const Env &env, math::ExprId e) {
  // Each axis e names but does not read is given 0, a value every Range holds: the result is equal on the scope and
  // keeps e's form, which its canonical form would remake (exp(-(x mod N)) as a product of three exps). A 0 can decide
  // a bracket and leave another named axis unread (N + a - a is [N - 1, N + 1] as written, N + 0 - 0 is [N, N]), so
  // this repeats until e names only what it reads; each round names fewer axes, so it ends. A variable over several
  // axes is named by component (path_names_component).
  MARBLE_CHECK(zero, answered(math::formula(formulas(),
                                            math::Formula{.op = math::FormulaOp::integer, .number = math::Rational(0)},
                                            dialect().getBudget())));
  for (;;) {
    std::vector<math::Axis> named;
    llvm::DenseSet<std::uint32_t> seen;
    std::vector<math::ExprId> work = {e};
    while (!work.empty()) {
      const math::ExprId x = work.back();
      work.pop_back();
      const math::Formula &f = math::node(formulas(), x);
      if (!seen.insert(x.value()).second) {
        continue;
      }
      if (f.op == math::FormulaOp::variable && f.bound == 0 &&
          !llvm::is_contained(named, math::Axis{.name = f.name, .path = f.path})) {
        assert((!f.path.empty() || axesOf(comp, env, f.name).value_or(1) == 1) && "a whole variable of several axes");
        named.push_back(math::Axis{.name = f.name, .path = f.path});
      }
      work.insert(work.end(), f.args.begin(), f.args.end());
    }
    mlir::FailureOr<std::vector<math::Axis>> read =
        named.empty() ? mlir::FailureOr<std::vector<math::Axis>>(std::vector<math::Axis>()) : reads(comp, env, e);
    MARBLE_CHECK_OK(read);
    std::vector<math::Substitution> zeros;
    for (const math::Axis &axis : named) {
      if (!llvm::is_contained(*read, axis)) {
        zeros.push_back(math::Substitution{.name = axis.name, .path = axis.path, .image = *zero});
      }
    }
    if (zeros.empty()) {
      return e;
    }
    if (read->empty()) { // closed: its value, written in the parameters
      return asCanonical(comp, env, e);
    }
    // pruned, so that i + j − j becomes i, not i + 0 − 0
    mlir::FailureOr<math::ExprId> next =
        answered(math::substitute(formulas(), e, zeros, dialect().getBudget()).and_then([&](math::ExprId substituted) {
          return math::pruned(formulas(), substituted, dialect().getBudget());
        }));
    MARBLE_CHECK_OK(next);
    e = *next;
  }
}

mlir::FailureOr<math::ExprId> Queries::asCanonical(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(asCanonicalMemory_, ScopedFormula(*scope, e.value()), [&]() -> mlir::FailureOr<math::ExprId> {
    MARBLE_CHECK(canonical, canonicalIn(comp, env, e));
    return answered(math::formula_of(*ctx_, formulas(), *canonical, dialect().getBudget()));
  });
}

mlir::FailureOr<math::ExprId> Queries::asPowers(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env));
  return remembered(asPowersMemory_, ScopedFormula(*scope, e.value()), [&] {
    return askedOfMath(math::as_powers(*ctx_, formulas(), e, scopes_[*scope], dialect().getBudget()));
  });
}

mlir::FailureOr<math::Reading> Queries::reading(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env));
  // From the axes e reads, remembered: the one question both ask.
  return remembered(readingMemory_, ScopedFormula(*scope, e.value()), [&]() -> mlir::FailureOr<math::Reading> {
    MARBLE_CHECK(axes, reads(comp, env, e));
    return math::reading_of(*axes, comp.row, comp.col);
  });
}

mlir::FailureOr<std::vector<math::Axis>> Queries::reads(const Term &comp, const Env &env, math::ExprId e) {
  // A formula with no free index has no coordinate extents to ask about.
  const bool namesAnAxis = math::reads_free(formulas(), e);
  MARBLE_CHECK(scope, namesAnAxis ? scopeIndexOf(comp, env, CoordinateOrder::interchangeable)
                                  : mlir::FailureOr<std::uint32_t>(0U));
  return remembered(readsMemory_, ScopedFormula(*scope, e.value()), [&]() -> mlir::FailureOr<std::vector<math::Axis>> {
    MARBLE_CHECK(bit, readBitComparison(comp, env, e));
    if (*bit) {
      return std::vector{std::move((*bit)->axis)};
    }
    MARBLE_CHECK(outer, namesAnAxis ? mlir::FailureOr<std::uint32_t>(*scope)
                                    : scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
    return askedOfMath(math::reads(*ctx_, formulas(), e, scopes_[*outer]));
  });
}

mlir::FailureOr<bool> Queries::even(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(evenMemory_, ScopedFormula(*scope, e.value()),
                    [&] { return askedOfMath(math::even(*ctx_, formulas(), e, scopes_[*scope])); });
}

mlir::FailureOr<std::vector<std::vector<math::ExprId>>>
Queries::components(const Term &comp, const Env &env, math::ExprId e, bool unimodular, bool parity, bool bySide) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env));
  const unsigned switches = (unimodular ? 1U : 0U) | (parity ? 2U : 0U) | (bySide ? 4U : 0U);
  return remembered(componentsMemory_, ScopedFlags(*scope, e.value(), switches), [&] {
    return askedOfMath(
        math::components(*ctx_, formulas(), e, scopes_[*scope],
                         math::Splitting{.sides = std::pair<std::string_view, std::string_view>(comp.row, comp.col),
                                         .unimodular = unimodular,
                                         .parity = parity,
                                         .by_side = bySide}));
  });
}

mlir::FailureOr<std::optional<math::Interval>> Queries::range(const Term &comp, const Env &env, math::ExprId e) {
  if (!math::index_up_to_conj(formulas(), e)) { // conj(i) − conj(j) has the range of i − j
    return std::optional<math::Interval>();     // a number that is no Index has no range
  }
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(rangeMemory_, ScopedFormula(*scope, e.value()),
                    [&] { return askedOfMath(math::interval(*ctx_, formulas(), e, scopes_[*scope])); });
}

mlir::FailureOr<std::shared_ptr<const math::FactoredInterval>> Queries::productRange(const Term &comp, const Env &env,
                                                                                     math::ExprId e) {
  using Handle = std::shared_ptr<const math::FactoredInterval>;
  if (!math::index_up_to_conj(formulas(), e) || !math::reads_as_product(formulas(), e)) {
    return Handle();
  }
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(productRangeMemory_, ScopedFormula(*scope, e.value()), [&]() -> mlir::FailureOr<Handle> {
    MARBLE_CHECK(range, askedOfMath(math::factored_interval(*ctx_, formulas(), e, scopes_[*scope])));
    return range->has_value() ? std::make_shared<const math::FactoredInterval>(std::move(**range)) : Handle();
  });
}

mlir::FailureOr<bool> Queries::atLeastZero(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(sign, nonnegative(comp, env, e));
  return *sign == math::Tri::true_;
}

mlir::FailureOr<math::Tri> Queries::nonnegative(const Term &comp, const Env &env, math::ExprId e) {
  if (!math::index_up_to_conj(formulas(), e)) {
    return math::Tri::unknown; // a number that is no Index has no range
  }
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(signMemory_, ScopedFormula(*scope, e.value()),
                    [&] { return askedOfMath(math::nonneg(*ctx_, formulas(), e, scopes_[*scope])); });
}

mlir::FailureOr<std::optional<math::ExprId>> Queries::comparisonSign(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(comparisonSignMemory_, ScopedFormula(*scope, e.value()),
                    [&] { return askedOfMath(math::comparison_as_sign_sum(*ctx_, formulas(), e, scopes_[*scope])); });
}

mlir::FailureOr<math::PolyId> Queries::canonicalIn(const Term &comp, const Env &env, math::ExprId e) {
  // A closed formula shares one question. The canonicalizer narrows the first
  // answer to the named axes, which also lets a larger formula reuse its form.
  const bool namesAnAxis = math::reads_free(formulas(), e);
  MARBLE_CHECK(scope, namesAnAxis ? scopeIndexOf(comp, env, CoordinateOrder::interchangeable)
                                  : mlir::FailureOr<std::uint32_t>(0U));
  return remembered(canonicalMemory_, ScopedFormula(*scope, e.value()), [&]() -> mlir::FailureOr<math::PolyId> {
    MARBLE_CHECK(outer, namesAnAxis ? mlir::FailureOr<std::uint32_t>(*scope)
                                    : scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
    return askedOfMath(math::canonical(*ctx_, formulas(), e, scopes_[*outer]));
  });
}

mlir::FailureOr<math::Tri> Queries::nonnegative(const Term &comp, const Env &env, math::PolyId p) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(nonnegativeMemory_, ScopedFormula(*scope, p.value()),
                    [&] { return askedOfMath(math::nonneg(*ctx_, p, scopes_[*scope])); });
}

mlir::FailureOr<bool> Queries::decidedNonnegative(const Term &comp, const Env &env, math::PolyId p) {
  MARBLE_CHECK(answer, nonnegative(comp, env, p));
  return *answer == math::Tri::true_;
}

mlir::FailureOr<bool> Queries::valueIsZero(const Term &comp, const Env &env, math::ExprId e) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(zeroMemory_, ScopedFormula(*scope, e.value()),
                    [&] { return askedOfMath(math::canonical_zero(*ctx_, formulas(), e, scopes_[*scope])); });
}

mlir::FailureOr<bool> Queries::equal(const Term &comp, const Env &env, math::ExprId a, math::ExprId b) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  return remembered(equalMemory_, ScopedPair(*scope, a.value(), b.value()),
                    [&] { return askedOfMath(math::equal(*ctx_, formulas(), a, b, scopes_[*scope])); });
}

std::optional<std::size_t> Queries::axesOf(const Term &comp, const Env &env, llvm::StringRef name) {
  if (name == comp.row) {
    return comp.type.getRows().getSizes().size();
  }
  if (name == comp.col) {
    return comp.type.getCols().getSizes().size();
  }
  const auto innermost = std::views::reverse(env);
  const auto family = std::ranges::find(innermost, name, &Family::name);
  if (family == innermost.end()) {
    return std::nullopt;
  }
  return family->shape.getSizes().size();
}

} // namespace marble::normalize
