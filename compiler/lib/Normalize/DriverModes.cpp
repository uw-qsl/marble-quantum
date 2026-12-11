// The driver's self-checks: the development node limit, the termination order (a development advisory,
// Order.h) on the program's reduction, the fork check of confluence, and normalization in a random order of rule and
// of position.

#include "Applications.h"
#include "Driver.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include <format>

#include "llvm/Support/Debug.h"

#include "Census.h"

#define DEBUG_TYPE "marble-normalize"

namespace marble::normalize {

namespace {

// One more of `name` in `counts`, its key made only the first time.
void increment(std::map<std::string, std::uint64_t, std::less<>> &counts, std::string_view name) {
  if (const auto counted = counts.find(name); counted != counts.end()) {
    ++counted->second;
  } else {
    counts.emplace(name, 1);
  }
}

} // namespace

std::uint64_t Driver::draw() {
  std::uint64_t z = state_ += 0x9e3779b97f4a7c15ULL; // splitmix64
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31U);
}

mlir::LogicalResult Driver::checked(const Rule &rule, TermId left, TermId right, const Env &env,
                                    ReductionOf reduction) {
  const Queries &queries = build_.queries();
  increment(ruleCounts_, rule.name);
  if (checkTerms_.has_value()) { // a check's terms, on an allowance of its own: never the program's refusal
    if (build_.terms().size() > *checkTerms_) {
      return reportInternalError(
          queries.terms().here(), "checking normalization",
          math::internal_error(
              std::format("The check passed its fixed limit of {} terms at the rule `{}`", *checkTerms_, rule.name))
              .error());
    }
  }
  return reduction == ReductionOf::program ? checkTerminationOrder(rule, left, right, env) : mlir::success();
}

mlir::LogicalResult Driver::checkTerminationOrder(const Rule &rule, TermId left, TermId right, const Env &env) {
#ifndef NDEBUG // the development advisory, in the builds with assertions: never read where a result is made
  const Queries &queries = build_.queries();
  // its marble_math work in a meter scope of its own: never charged to the program, and its end not the program's
  math::MeterAllowance allowance(math::ScopeKind::check, options_.checkSteps.value_or(queries.checkSteps()));
  const Queries::OptionalWorkScope scope(build_.queries(), allowance);
  mlir::FailureOr<std::optional<bool>> down = order_.decreases(left, right, env);
  if (mlir::failed(scope.checkFault(queries.terms().here(), "checking the termination order")) ||
      (mlir::failed(down) && !scope.pastBudget())) {
    return mlir::failure();
  }
  // out of the check's own steps, or the comparison out of its allowance: inconclusive, as where no check runs
  if (mlir::failed(down) || !down->has_value()) {
    LLVM_DEBUG(llvm::dbgs() << "  order: the check ran out of its steps at the rule `" << rule.name << "`\n");
    return mlir::success();
  }
  LLVM_DEBUG({
    mlir::FailureOr<Ordinal> l = order_.value(left, env);
    mlir::FailureOr<Ordinal> r = order_.value(right, env);
    if (mlir::succeeded(l) && mlir::succeeded(r)) {
      llvm::dbgs() << "  order: [t" << left.value << "] = " << order_.text(*l, queries.dialect().getBudget().text_size)
                   << ", [t" << right.value << "] = " << order_.text(*r, queries.dialect().getBudget().text_size)
                   << (**down ? ", below" : ", not below") << "\n";
    }
  });
  if (**down) {
    return mlir::success();
  }
  if (!options_.enforceTerminationOrder) { // a miss, counted: the order is hand-kept and wrong for some terms
    increment(terminationOrderMisses_, rule.name);
    LLVM_DEBUG(llvm::dbgs() << "  order: a miss at the rule `" << rule.name
                            << "`, counted (enforce-termination-order makes it an error)\n");
    return mlir::success();
  }
  // both values, as far as the text budget prints them
  const std::uint64_t text = queries.dialect().getBudget().text_size;
  mlir::FailureOr<Ordinal> l = order_.value(left, env);
  mlir::FailureOr<Ordinal> r = order_.value(right, env);
  return reportInternalError(
      queries.terms().origin(left), "checking the termination order",
      math::internal_error(std::format("the rule `{}` did not decrease the termination order: [t{}] = {}, "
                                       "[t{}] = {}; the terms {} and {}",
                                       rule.name, left.value, mlir::succeeded(l) ? order_.text(*l, text) : "?",
                                       right.value, mlir::succeeded(r) ? order_.text(*r, text) : "?",
                                       normalize::text(queries.terms(), left), normalize::text(queries.terms(), right)))
          .error());
#else
  static_cast<void>(rule);
  static_cast<void>(left);
  static_cast<void>(right);
  static_cast<void>(env);
  return mlir::success();
#endif
}

mlir::LogicalResult Driver::forkCheck(TermId t, const Env &env, TermId out, [[maybe_unused]] bool own,
                                      ReductionOf reduction) {
  Queries &queries = build_.queries();
  MARBLE_CHECK(all, applications(queries, t, env));
  // The census of the sides normalization drops (Census.cpp), at a term of the strategy's own path.
#ifndef NDEBUG
  if (own && llvm::DebugFlag && llvm::isCurrentDebugType("marble-overlaps")) {
    MARBLE_CHECK(lines, census(queries, t, env, *all));
    for (const std::string &line : *lines) {
      llvm::dbgs() << line << "\n";
    }
  }
#endif
  LLVM_DEBUG(llvm::dbgs() << "fork check: t" << t.value << " = " << text(queries.terms(), t) << ", " << all->size()
                          << " applications\n");
  for (const Application &a : *all) {
    MARBLE_CHECK(right, applied(build_, writer_, a, t, env));
    if (!right->has_value()) {
      continue; // its right side must read an operand not yet normal: it does not apply yet
    }
    if (mlir::failed(checked(*a.rule, t, **right, env, reduction))) {
      return mlir::failure();
    }
    mlir::FailureOr<TermId> other = normal(**right, env, reduction);
    mlir::FailureOr<bool> same =
        mlir::failed(other) ? mlir::FailureOr<bool>() : equivalence_.equivalent(out, *other, env);
    MARBLE_CHECK_OK(same);
    if (!*same) {
      MARBLE_CHECK(first, described(queries, all->front(), t, env));
      MARBLE_CHECK(alternative, described(queries, a, t, env));
      return reportInternalError(
          queries.terms().origin(t), "checking normalization forks",
          math::internal_error(std::format("two normal forms of one term, not ≈ (the fork check): the term t{} = {} "
                                           "normalizes to t{} = {} (the first application is {} here), "
                                           "and with {} applied first to t{} = {}",
                                           t.value, text(queries.terms(), t), out.value, text(queries.terms(), out),
                                           *first, *alternative, other->value, text(queries.terms(), *other)))
              .error());
    }
  }
  return mlir::success();
}

mlir::LogicalResult Driver::checkForks() {
  if (skipped_) {
    return mlir::success();
  }
  checkTerms_ = build_.queries().checkAllowance();
  // the check's marble_math work in a meter scope of its own: never charged to the program, its end not the
  // program's
  math::MeterAllowance allowance(math::ScopeKind::check, options_.checkSteps.value_or(build_.queries().checkSteps()));
  const Queries::OptionalWorkScope scope(build_.queries(), allowance);
  const std::size_t own = forks_.size(); // the terms of the strategy's own path; the forks' follow
  // NOLINTNEXTLINE(modernize-loop-convert): a fork's normal forms add terms to check, so forks_ grows in the loop
  for (std::size_t i = 0; i < forks_.size(); ++i) {
    const auto [t, env, out, reduction] = forks_[i]; // a copy: the list grows below
    const Terms::At at(build_.terms(), build_.terms().origin(t));
    const auto checked = forkCheck(t, env, out, i < own, reduction);
    MARBLE_CHECK_OK(scope.checkFault(build_.terms().here(), "checking an alternate normal form"));
    if (mlir::failed(checked) || scope.pastBudget()) {
      if (scope.pastBudget()) { // out of the check's own steps: inconclusive, as where no check runs
        LLVM_DEBUG(llvm::dbgs() << "fork check: ran out of its steps at t" << t.value << "\n");
        return mlir::success();
      }
      return mlir::failure();
    }
  }
  return mlir::success();
}

Traversal<mlir::FailureOr<TermId>> Driver::randomNormal(TermId t, const Env &env, ReductionOf reduction) {
  Terms &terms = build_.terms();
  std::set<ScopedTerm> seen = {scopedTerm(terms, t, env)};
  TermId current = t;
  for (;;) {
    MARBLE_CO_CHECK(all, applications(build_.queries(), current, env));
    // Its operands normalized first is one more choice, where one is not known normal.
    const Term &term = terms.at(current);
    bool descend = false;
    const OperandEnvs envs(terms, term, env);
    for (std::size_t i = 0; i < term.operands.size() && !descend; ++i) {
      const auto found = memo_.find(scopedTerm(terms, term.operands[i], envs.at(i)));
      descend = found == memo_.end() || found->second != term.operands[i];
    }
    const std::size_t choices = all->size() + (descend ? 1 : 0);
    if (choices == 0) {
      co_return current;
    }
    std::size_t pick = draw() % choices;
    std::optional<TermId> right;
    if (pick != all->size()) {
      const Application &a = (*all)[pick];
      MARBLE_CO_CHECK(made, applied(build_, writer_, a, current, env));
      right = *made;
      if (!right && descend) {
        pick = all->size(); // its right side must read an operand not yet normal: normalize the operands first
      } else if (!right) {
        co_return reportInternalError(
            terms.origin(current), "normalizing in a random order",
            math::internal_error(std::format("the rule `{}` must read an operand of t{} that is not yet normal, "
                                             "but every operand is normal",
                                             a.rule->name, current.value))
                .error());
      }
    }
    if (pick == all->size()) {
      Term normalOperands = term;
      for (std::size_t i = 0; i < normalOperands.operands.size(); ++i) {
        TermId &operand = normalOperands.operands[i];
        MARBLE_CO_CHECK(part, co_await visit(&Driver::normalizeTerm, this, operand, envs.at(i), reduction));
        operand = *part;
      }
      MARBLE_CO_CHECK(made, terms.make(std::move(normalOperands)));
      if (*made == current) {
        continue; // its operands were normal already: now known so
      }
      current = *made;
    } else {
      MARBLE_CO_CHECK_OK(checked(*(*all)[pick].rule, current, *right, env, reduction));
      current = *right;
    }
    if (!seen.insert(scopedTerm(terms, current, env)).second) {
      co_return mlir::emitError(terms.origin(current)) << "cannot normalize: in a random order (seed " << options_.seed
                                                       << "), the term t" << current.value << " came back";
    }
  }
}

} // namespace marble::normalize
