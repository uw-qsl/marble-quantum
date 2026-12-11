// The walk that finds the sites of a formula, each with its path condition: the brackets that multiply it in
// one product, the condition of the `if` whose branch it is in, and, for a denominator, its numerator's
// brackets. A site is obliged only where its path holds, since elsewhere its value is multiplied by 0 or not
// chosen. A sum or product inside a formula is opened into a free variable of the scope, so that range
// analysis, which reads a whole formula, reads what is under it.

#include "ObligationsAnalyzer.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <algorithm>
#include <array>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/math/Formula.h"
#include "marble/math/GuardSupport.h"

namespace marble::obligations {
// Whether anything at or under e can be a site: an operation with a convention, or a binder; memoized. A subtree with
// none is not walked and gets no path, so a product of a thousand brackets with one site builds one path, not a
// thousand.
bool Analyzer::hasSites(math::ExprId e) {
  if (const auto found = sitesBelow_.find(e.value()); found != sitesBelow_.end()) {
    return found->second;
  }
  using Frame = TraversalFrame<math::ExprId, bool>;
  return Frame::run(e, [&](math::ExprId current) -> Frame {
    if (const auto found = sitesBelow_.find(current.value()); found != sitesBelow_.end()) {
      co_return found->second;
    }
    const math::Formula &f = math::node(*formulas_, current);
    using Op = math::FormulaOp;
    bool out = f.op == Op::quotient || f.op == Op::log || f.op == Op::pow || f.op == Op::div || f.op == Op::mod ||
               f.op == Op::phase || f.op == Op::shr || f.op == Op::shl || f.op == Op::parity || f.op == Op::lookup ||
               f.op == Op::scalar_lookup || f.op == Op::sum || f.op == Op::prod;
    for (std::size_t i = 0; !out && i < f.args.size(); ++i) {
      out = co_await f.args[i];
    }
    sitesBelow_.emplace(current.value(), out);
    co_return out;
  });
}

// `path` extended by the guards of `more` it lacks, in order, without duplicates: whether a guard is on the path is
// asked of the path's set, so the work is the guards of `more`, however long the path; counted in pathSteps_.
const SharedPath *Analyzer::joined(const SharedPath *path, std::span<const math::ExprId> more) {
  const SharedPath *out = path;
  llvm::SmallDenseSet<std::uint32_t, 8> appended;
  for (const math::ExprId guard : more) {
    ++pathSteps_;
    if ((path == nullptr || !path->guards.contains(guard.value())) && appended.insert(guard.value()).second) {
      out = extended(out, guard);
    }
  }
  return out;
}

mlir::FailureOr<std::vector<math::ExprId>> Analyzer::bracketsOf(math::ExprId e) {
  std::vector<math::ExprId> out;
  llvm::DenseSet<std::uint32_t> seen;
  llvm::DenseSet<std::uint32_t> conditions;
  llvm::SmallVector<math::ExprId> pending{e};
  while (!pending.empty()) {
    const math::ExprId factor = pending.pop_back_val();
    if (!seen.insert(factor.value()).second) {
      continue;
    }
    const math::Formula &value = math::node(*formulas_, factor);
    if (const auto support = math::as_guard_support(*formulas_, factor)) {
      math::ExprId condition = support->bracket;
      if (support->arithmeticComplement) {
        MARBLE_CHECK(complement, negated(condition));
        condition = *complement;
      }
      if (conditions.insert(condition.value()).second) {
        out.push_back(condition);
      }
    } else if (value.op == math::FormulaOp::mul) {
      pending.append(value.args.rbegin(), value.args.rend());
    }
  }
  return out;
}

mlir::FailureOr<math::ExprId> Analyzer::negated(math::ExprId bracket) {
  const math::Formula &f = math::node(*formulas_, bracket);
  if (f.op == math::FormulaOp::logical_not) {
    return f.args[0];
  }
  const std::expected<math::ExprId, math::Error> made = math::formula(
      *formulas_, math::Formula{.op = math::FormulaOp::logical_not, .args = {bracket}}, dialect_->getBudget());
  return refuse(made);
}

void Analyzer::record(const Site &frame, Convention convention, math::ExprId node, std::vector<math::ExprId> operands,
                      std::string table) {
  Site site = frame;
  site.convention = convention;
  site.node = node;
  site.operands = std::move(operands);
  site.table = std::move(table);
  sites_.push_back(std::move(site));
}

// A failure while reading the program fails the whole pass.
mlir::LogicalResult Analyzer::fail(const math::Error &error) {
  return reportInternalError(program_.getOperation(), "reading formulas for the program's obligations", error);
}

// A factor is guarded by the brackets of the factors beside it, since where one is 0 the factor's value does not
// matter. The product's brackets are listed once with how many factors hold each, so a factor's guards are that list
// less the brackets only it holds. A factor that holds no bracket alone is guarded by the whole list: that path is made
// once and shared; only a factor with a bracket of its own reads the list again.
Traversal<mlir::LogicalResult> Analyzer::visitProduct(Site &frame, std::span<const math::ExprId> factors) {
  const SharedPath *outer = frame.path;
  std::vector<std::vector<math::ExprId>> own(factors.size());
  std::vector<math::ExprId> all;
  llvm::DenseMap<std::uint32_t, std::uint32_t> holders;
  for (std::size_t i = 0; i < factors.size(); ++i) {
    MARBLE_CO_CHECK(guards, bracketsOf(factors[i]));
    own[i] = std::move(*guards);
    for (const math::ExprId guard : own[i]) {
      if (++holders[guard.value()] == 1) {
        all.push_back(guard);
      }
    }
    pathSteps_ += own[i].size();
  }
  std::optional<const SharedPath *> besideAll; // the path under every bracket of the product, made once
  for (std::size_t i = 0; i < factors.size(); ++i) {
    if (!hasSites(factors[i])) {
      continue;
    }
    pathSteps_ += own[i].size();
    if (llvm::all_of(own[i], [&](math::ExprId guard) { return holders[guard.value()] > 1; })) {
      // every bracket of this factor another holds too: guarded by them all, the path every such factor shares
      if (!besideAll.has_value()) {
        besideAll = joined(outer, all);
      }
      frame.path = *besideAll;
      MARBLE_CO_CHECK_OK(co_await marble::visit(&Analyzer::visit, this, frame, factors[i]));
      continue;
    }
    llvm::DenseSet<std::uint32_t> mine;
    for (const math::ExprId guard : own[i]) {
      mine.insert(guard.value());
    }
    std::vector<math::ExprId> beside;
    beside.reserve(all.size());
    for (const math::ExprId guard : all) {
      if (holders[guard.value()] > 1 || !mine.contains(guard.value())) { // another factor holds it too, or only others
        beside.push_back(guard);
      }
    }
    pathSteps_ += all.size();
    frame.path = joined(outer, beside);
    MARBLE_CO_CHECK_OK(co_await marble::visit(&Analyzer::visit, this, frame, factors[i]));
  }
  frame.path = outer;
  co_return mlir::success();
}

Traversal<mlir::LogicalResult> Analyzer::visit(Site &frame, math::ExprId e) {
  if (!hasSites(e)) {
    co_return mlir::success();
  }
  if (!visited_.insert({e.value(), frame.path}).second) { // a shared node under the same path is one site
    co_return mlir::success();
  }
  const math::Formula f = math::node(*formulas_, e); // a copy: building a formula may move the arena
  using Op = math::FormulaOp;
  if (f.op == Op::quotient) {
    MARBLE_CO_CHECK_OK(co_await marble::visit(&Analyzer::visit, this, frame, f.args[0]));
    const SharedPath *outer = frame.path;
    // An algebraic quotient is s * d^-1, so the brackets of s guard d. Python evaluates d even when s is 0.
    if (!program_->hasAttrOfType<mlir::UnitAttr>("marble.eager_division")) {
      MARBLE_CO_CHECK(guards, bracketsOf(f.args[0]));
      frame.path = joined(outer, *guards);
    }
    record(frame, Convention::zeroDenominator, e, {f.args[1]});
    const mlir::LogicalResult walked = co_await marble::visit(&Analyzer::visit, this, frame, f.args[1]);
    frame.path = outer;
    co_return walked;
  }
  if (f.op == Op::mul || f.op == Op::logical_and) { // where one operand of `and` is false, the other decides nothing
    co_return co_await marble::visit(&Analyzer::visitProduct, this, frame, std::span<const math::ExprId>(f.args));
  }
  if (f.op == Op::logical_or) { // likewise where one of `or` is true: each is guarded by the other's negation
    const SharedPath *outer = frame.path;
    mlir::LogicalResult walked = mlir::success();
    for (std::size_t k = 0; k < 2; ++k) {
      const mlir::FailureOr<math::ExprId> other = negated(f.args[1 - k]);
      if (mlir::failed(other)) {
        co_return mlir::failure();
      }
      const std::array<math::ExprId, 1> beside = {*other};
      frame.path = joined(outer, beside);
      walked = mlir::success(mlir::succeeded(walked) &&
                             mlir::succeeded(co_await marble::visit(&Analyzer::visit, this, frame, f.args[k])));
    }
    frame.path = outer;
    co_return walked;
  }
  if (f.op == Op::conditional) {
    const mlir::FailureOr<math::ExprId> otherwise = negated(f.args[0]);
    if (mlir::failed(otherwise) || mlir::failed(co_await marble::visit(&Analyzer::visit, this, frame, f.args[0]))) {
      co_return mlir::failure();
    }
    const SharedPath *outer = frame.path;
    const std::array<math::ExprId, 1> then = {f.args[0]};
    const std::array<math::ExprId, 1> else_ = {*otherwise}; // NOLINT(bugprone-unchecked-optional-access): checked above
    frame.path = joined(outer, then);
    mlir::LogicalResult walked = co_await marble::visit(&Analyzer::visit, this, frame, f.args[1]);
    frame.path = joined(outer, else_);
    walked = mlir::success(mlir::succeeded(walked) &&
                           mlir::succeeded(co_await marble::visit(&Analyzer::visit, this, frame, f.args[2])));
    frame.path = outer;
    co_return walked;
  }
  if (f.op == Op::sum || f.op == Op::prod) {
    co_return co_await marble::visit(&Analyzer::openBinder, this, frame, e);
  }
  if (f.op == Op::bit_and || f.op == Op::bit_xor) {
    MARBLE_CO_CHECK(handled, co_await marble::visit(&Analyzer::bitSite, this, frame, e));
    if (*handled) { // NOLINT(bugprone-unchecked-optional-access): checked above
      co_return mlir::success();
    }
  } else if (f.op == Op::log) {
    record(frame, Convention::logZero, e, {f.args[0]});
  } else if (f.op == Op::pow) {
    // a number power's 0^e for e below 0, or an Index power's own convention for e below 0
    const bool index = math::sort(*formulas_, e) == math::Sort::index;
    record(frame, index ? Convention::negativeIndexPower : Convention::zeroBasePower, e, {f.args[1], f.args[0]});
  } else if (f.op == Op::div) {
    record(frame, Convention::divZero, e, {f.args[1]});
  } else if (f.op == Op::mod) {
    record(frame, Convention::modZero, e, {f.args[1]});
  } else if (f.op == Op::phase) {
    record(frame, Convention::phaseZero, e, {f.args[1]});
  } else if (f.op == Op::shr || f.op == Op::shl) {
    record(frame, Convention::negativeShift, e, {f.args[1]});
  } else if (f.op == Op::parity) {
    record(frame, Convention::negativeParity, e, {f.args[0]});
  } else if (f.op == Op::lookup || f.op == Op::scalar_lookup) {
    record(frame, Convention::lookupOutside, e, f.args, f.name);
  }
  for (const math::ExprId arg : f.args) {
    MARBLE_CO_CHECK_OK(co_await marble::visit(&Analyzer::visit, this, frame, arg));
  }
  co_return mlir::success();
}

} // namespace marble::obligations
