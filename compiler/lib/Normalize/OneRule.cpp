// Applying one rule outside the strategy, and checking that no rule applies (OneRule.h); the pieces check is in
// CheckPieces.cpp.

#include "OneRule.h"
#include "marble/Support/Check.h"

#include <array>
#include <map>
#include <set>
#include <string>

#include "llvm/ADT/StringExtras.h"

#include "Applications.h"
#include "Driver.h"
#include "RuleAction.h"
#include "RuleReads.h"
#include "Transfer.h"
#include "marble/math/Formula.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

std::string described(const Queries &queries, const Term &term) {
  static constexpr std::array<std::string_view, 7> kNames = {"a comprehension", "an add", "a matmul", "a kron",
                                                             "a sum",           "a dsum", "a scale"};
  std::string out(kNames.at(static_cast<std::size_t>(term.kind)));
  if (term.kind == Kind::comp || term.kind == Kind::scale) {
    out += " of " + math::text(queries.formulas(), term.formula);
  }
  return out;
}

mlir::LogicalResult onResult(ProgramOp program, bool innerSumProduct,
                             llvm::function_ref<mlir::LogicalResult(Queries &, TermId, ReturnOp)> fn) {
  auto result = mlir::cast<ReturnOp>(program.getBody().front().getTerminator());
  Terms terms(program.getLoc());
  const mlir::FailureOr<TermId> root =
      mlir::failed(renameApart(program)) ? mlir::FailureOr<TermId>() : importTerm(terms, result.getValue());
  mlir::FailureOr<Queries> queries =
      mlir::failed(root) ? mlir::FailureOr<Queries>() : Queries::of(program, terms, innerSumProduct);
  return mlir::failed(queries) ? mlir::failure() : fn(*queries, *root, result);
}

namespace {

// eachTerm's step on the shared frames: terms nest as deep as the program.
Traversal<mlir::LogicalResult>
walkStep(Terms &terms, TermId t, const Env &env, std::set<ScopedTerm> &seen,
         llvm::function_ref<mlir::LogicalResult(const Term &, TermId, const Env &)> visit) {
  if (!seen.insert(scopedTerm(terms, t, env)).second) {
    co_return mlir::success();
  }
  const Term term = terms.at(t);              // a copy: a visit may make terms
  const Terms::At at(terms, terms.origin(t)); // diagnostics from its queries point at it
  const OperandEnvs envs(terms, term, env);
  for (std::size_t i = 0; i < term.operands.size(); ++i) {
    MARBLE_CO_CHECK_OK(co_await marble::visit(walkStep, terms, term.operands[i], envs.at(i), seen, visit));
  }
  co_return visit(term, t, env);
}

} // namespace

mlir::LogicalResult eachTerm(Terms &terms, TermId t, const Env &env,
                             llvm::function_ref<mlir::LogicalResult(const Term &, TermId, const Env &)> visit) {
  std::set<ScopedTerm> seen;
  return Traversal<mlir::LogicalResult>::run(marble::visit(walkStep, terms, t, env, seen, visit));
}

namespace {

// Applies the rule once at each term, operands first, memoized by term and families so a shared term is visited once.
class Once {
public:
  Once(Build &build, const Rule &rule, std::size_t occurrence)
      : build_(build), rule_(rule), occurrence_(occurrence), writer_(build) {}

  mlir::FailureOr<TermId> at(TermId t, const Env &env) {
    return Traversal<mlir::FailureOr<TermId>>::run(visit(&Once::atStep, this, t, env));
  }
  [[nodiscard]] std::uint64_t applied() const { return applied_; }

private:
  // at's step on the shared frames: terms nest as deep as the program.
  Traversal<mlir::FailureOr<TermId>> atStep(TermId t, const Env &env) {
    Terms &terms = build_.terms();
    const ScopedTerm key = scopedTerm(terms, t, env);
    if (const auto found = done_.find(key); found != done_.end()) {
      co_return found->second;
    }
    Term term = terms.at(t); // a copy: terms grow below
    const Term before = term;
    const OperandEnvs envs(terms, before, env);
    for (std::size_t i = 0; i < term.operands.size(); ++i) {
      TermId &operand = term.operands[i];
      MARBLE_CO_CHECK(part, co_await visit(&Once::atStep, this, operand, envs.at(i)));
      operand = *part;
    }
    MARBLE_CO_CHECK(rebuilt, terms.make(std::move(term)));
    TermId out = *rebuilt;
    Queries &queries = build_.queries();
    // apply_rule applies the rule as the operands stand, outside reduction's order.
    MARBLE_CO_CHECK(found, rule_.match(queries, out, env, Operands::readAsTheyStand));
    if (occurrence_ < found->redexes.size()) {
      const Redex &redex = found->redexes[occurrence_];
      const Terms::At at(queries.terms(), matchedAt(queries, rule_, redex)); // new terms located as in the driver
      bool made = false; // run as an action, as the driver does, so a handler may skip it (RuleAction.h)
      mlir::FailureOr<TermId> right = mlir::failure();
      queries.program()->getContext()->executeAction<RuleApplication>(
          [&] {
            made = true;
            right = builtAsTheyStand(queries, redex, rule_.build(build_, redex, env));
            right = mlir::failed(right) ? right : writer_.written(*right, env); // as it reads, as the driver writes it
          },
          {mlir::IRUnit(queries.program().getOperation())}, rule_, t);
      if (made && mlir::failed(right)) {
        co_return mlir::failure();
      }
      if (made) {
        out = *right;
        ++applied_;
      }
    }
    done_.try_emplace(key, out);
    co_return out;
  }

  Build &build_;
  const Rule &rule_;
  std::size_t occurrence_;
  Writer writer_;
  std::map<ScopedTerm, TermId> done_;
  std::uint64_t applied_ = 0;
};

} // namespace

mlir::FailureOr<std::uint64_t> applyRule(ProgramOp program, std::string_view name, std::size_t occurrence) {
  const Rule *rule = normalize::rule(name);
  if (rule == nullptr) {
    llvm::SmallVector<std::string_view> names;
    for (const Rule *r : rules()) {
      names.push_back(r->name);
    }
    return program.emitOpError() << "has no rule `" << name << "`: the rules are " << llvm::join(names, ", ");
  }
  std::uint64_t applied = 0;
  const auto apply = [&](Queries &queries, TermId root, ReturnOp result) -> mlir::LogicalResult {
    Build build(queries);
    Once once(build, *rule, occurrence);
    MARBLE_CHECK(out, once.at(root, {}));
    result.getValueMutable().assign(exportTerm(queries.terms(), *out, program, KroneckerGroups::asWritten));
    applied = once.applied();
    return mlir::success();
  };
  MARBLE_CHECK_OK(onResult(program, /*innerSumProduct=*/true, apply));
  return applied;
}

mlir::LogicalResult verifyNormal(ProgramOp program, bool innerSumProduct) {
  return onResult(program, innerSumProduct, [](Queries &queries, TermId root, ReturnOp) {
    return eachTerm(queries.terms(), root, {}, [&](const Term &term, TermId t, const Env &env) -> mlir::LogicalResult {
      if (term.kind != Kind::comp) { // each operand's normal form known (irreducible() records it), as applications()
        const OperandEnvs envs(queries.terms(), term, env);
        for (std::size_t i = 0; i < term.operands.size(); ++i) {
          MARBLE_CHECK_OK(irreducible(queries, term.operands[i], envs.at(i)));
        }
      }
      for (const Level level : {Level::comprehension, Level::matrix}) {
        // A matrix rule reads an operand only once it is normal; one it cannot read yet is in a term the walk met.
        const Operands operands = level == Level::matrix ? Operands::readOnceNormal : Operands::readAsTheyStand;
        for (const Rule *rule : Driver::rules(level, queries)) { // the strategy's: a normal form may hold the others
          MARBLE_CHECK(found, rule->match(queries, t, env, operands));
          if (found->redexes.empty()) {
            continue;
          }
          MARBLE_CHECK(holds, normalize::holds(queries, *rule, found->redexes.front(), env));
          if (*holds) {
            return mlir::emitError(queries.terms().origin(t))
                   << "is not a normal form: the rule `" << rule->name << "` applies to " << described(queries, term);
          }
        }
      }
      return mlir::success();
    });
  });
}

} // namespace marble::normalize
