#include "Driver.h"
#include "marble/Support/Check.h"

#include "Applications.h"
#include "RuleAction.h"

#include "Transfer.h"
#include "marble/Dialect/Marble/MarbleOps.h"

#include <algorithm>
#include <array>
#include <ranges>
#include <string>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Debug.h"

// -debug-only=marble-normalize traces each rule applied, its left and right sides and what the termination order's
// check compared (DriverModes.cpp, a development advisory: a miss is a line of its own), and each that failed.
#define DEBUG_TYPE "marble-normalize"

namespace marble::normalize {

namespace {

// Whether every operand of t is irreducible under its families, asked in order until one is not. The strategy applies
// a matrix rule only over irreducible operands; the strategy has just normalized them, and asks here, after a rule's
// redex and before its condition.
mlir::FailureOr<bool> operandsIrreducible(Queries &queries, TermId t, const Env &env) {
  const Term term = queries.terms().at(t); // a copy: the questions below may make terms
  const OperandEnvs envs(queries.terms(), term, env);
  for (std::size_t i = 0; i < term.operands.size(); ++i) {
    MARBLE_CHECK(normal, irreducible(queries, term.operands[i], envs.at(i)));
    if (!*normal) {
      return false;
    }
  }
  return true;
}

// The operands an application used as they stood or carried as written while not known to be normal, ascending.
llvm::SmallVector<std::uint32_t, 2> notKnownNormal(Queries &queries, TermId t, const Env &env,
                                                   const OperandUses &uses) {
  llvm::SmallVector<std::uint32_t, 2> out;
  const Term &term = queries.terms().at(t);
  const OperandEnvs envs(queries.terms(), term, env);
  for (std::uint32_t i = 0; i < uses.size() && i < term.operands.size(); ++i) {
    const bool asItStood = uses[i] == OperandUse::carried || uses[i] == OperandUse::readAsWritten;
    if (asItStood && !queries.knownIrreducible(queries.irreducibleKey(term.operands[i], envs.at(i))).value_or(false)) {
      out.push_back(i);
    }
  }
  return out;
}

#ifndef NDEBUG
// "operands: 0 read, 1 read for its summands, 2 carried", for the trace.
std::string describedUses(const OperandUses &uses) {
  static constexpr std::array<std::string_view, 4> kWords = {"carried", "read for its summands", "read",
                                                             "read as written"};
  std::string out = uses.empty() ? "operands: none" : "operands:";
  for (const auto [position, use] : llvm::enumerate(uses)) {
    out += (position == 0 ? " " : ", ") + std::to_string(position) + " " +
           std::string(kWords.at(static_cast<std::size_t>(use)));
  }
  return out;
}
#endif

} // namespace

Traversal<mlir::FailureOr<std::optional<TermId>>> Driver::rewrite(Level level, TermId t, const Env &env,
                                                                  ReductionOf reduction) {
  Queries &queries = build_.queries();
  for (const Rule *r : rules(level, queries)) {
    const math::MeterSite site(queries.context(), {.ruleOrConstruction = r->name});
    const auto failedIn = [&]([[maybe_unused]] std::string_view part) {
      LLVM_DEBUG(llvm::dbgs() << "rule `" << r->name << "`: its " << part << " failed on t" << t.value << "\n");
      return mlir::failure();
    };
    // The matrix rules are asked only once the operands are normal (strategyNormal), the rules of a comprehension at
    // the comprehension as written by design: either way the operands are read as they stand.
    mlir::FailureOr<Matched> found = r->match(queries, t, env, Operands::readAsTheyStand);
    if (mlir::failed(found)) {
      co_return failedIn("match");
    }
    if (found->redexes.empty()) {
      continue;
    }
    if (queries.terms().at(t).kind == Kind::add) {
      co_return reportRuleAtASum(queries, *r, t);
    }
    const Redex &redex = found->redexes.front();
    if (level == Level::matrix) {
      MARBLE_CO_CHECK(normalOperands, operandsIrreducible(queries, t, env));
      if (!*normalOperands) {
        continue;
      }
    }
    mlir::FailureOr<bool> holds = normalize::holds(queries, *r, redex, env);
    if (mlir::failed(holds)) {
      co_return failedIn("condition");
    }
    if (!*holds) {
      continue;
    }
    const Terms::At at(queries.terms(), matchedAt(queries, *r, redex)); // its terms come from what it matched
    bool made = false;
    mlir::FailureOr<TermId> right = mlir::failure();
    OperandUses uses;
    queries.program()->getContext()->executeAction<RuleApplication>(
        [&] {
          made = true;
          mlir::FailureOr<Built> built = r->build(build_, redex, env);
          if (mlir::succeeded(built)) {
            uses = usesOfApplication(redex, *built);
          }
          right = builtAsTheyStand(queries, redex, std::move(built));
          right = mlir::failed(right) ? right : writer_.written(*right, env); // as it reads: part of every build
        },
        {mlir::IRUnit(queries.program().getOperation())}, *r, t);
    if (!made) {
      skipped_ = true; // an action handler did not run it (a debug counter's skip): the rule does not apply here
      continue;
    }
    if (mlir::failed(right)) {
      co_return failedIn("build");
    }
    LLVM_DEBUG({
      const Term &left = queries.terms().at(t);
      llvm::dbgs() << "rule `" << r->name << "`: t" << t.value << " -> t" << right->value;
      if (left.kind == Kind::comp) {
        llvm::dbgs() << ", a comprehension of " << queries.dialect().text(left.formula);
      }
      llvm::dbgs() << "\n  left  t" << t.value << " = " << text(queries.terms(), t) << "\n  right t" << right->value
                   << " = " << text(queries.terms(), *right) << "\n  " << describedUses(uses) << "\n";
    });
    MARBLE_CO_CHECK_OK(checked(*r, t, *right, env, reduction));
    MARBLE_CO_CHECK(out, co_await visit(&Driver::normalizeTerm, this, *right, env, reduction));
    if (level == Level::matrix && options_.earlyApplicationCheck) {
      llvm::SmallVector<std::uint32_t, 2> notNormal = notKnownNormal(queries, t, env, uses);
      if (!notNormal.empty()) {
        early_.push_back(EarlyApplication{.rule = r,
                                          .term = t,
                                          .env = env,
                                          .normalForm = *out,
                                          .uses = std::move(uses),
                                          .notNormal = std::move(notNormal),
                                          .reduction = reduction});
      }
    }
    co_return out;
  }
  co_return std::optional<TermId>();
}

ScopedTerm scopedTerm(Terms &terms, TermId t, const Env &env) {
  ScopedTerm out{.term = t.value, .direct = !env.empty() && env.back().direct};
  for (const std::string &name : terms.indices(t)) {
    const auto innermost = std::views::reverse(env);
    const auto family = std::ranges::find(innermost, name, &Family::name);
    out.families.push_back(family != innermost.end() ? FamilyKey::of(*family) : FamilyKey{.name = name});
  }
  return out;
}

mlir::FailureOr<TermId> Driver::normal(TermId t, const Env &env, ReductionOf reduction) {
  return Traversal<mlir::FailureOr<TermId>>::run(visit(&Driver::normalizeTerm, this, t, env, reduction));
}

Traversal<mlir::FailureOr<TermId>> Driver::normalizeTerm(TermId t, const Env &env, ReductionOf reduction) {
  const Terms::At at(build_.terms(), build_.terms().origin(t)); // its questions' refusals point at it
  const ScopedTerm memoKey = scopedTerm(build_.terms(), t, env);
  if (const auto found = memo_.find(memoKey); found != memo_.end()) {
    co_return found->second;
  }
  if (!open_.insert(memoKey).second) {
    mlir::emitError(build_.terms().origin(t)) << "cannot normalize: a rule's right side led back to its left side";
    co_return mlir::failure();
  }
  const llvm::scope_exit closed([&] { open_.erase(memoKey); }); // a side's refusal ends only that side
  const auto reduce = options_.seed == 0 ? &Driver::strategyNormal : &Driver::randomNormal;
  MARBLE_CO_CHECK(out, co_await visit(reduce, this, t, env, reduction));
  for (auto key : {memoKey, scopedTerm(build_.terms(), *out, env)}) { // a normal form is its own
    if (memo_.try_emplace(std::move(key), *out).second) {
      build_.queries().keepMemoEntry();
    }
  }
  if (options_.seed == 0) { // the strategy's: no rule applies anywhere in it
    build_.queries().recordIrreducible(build_.queries().irreducibleKey(*out, env), true);
  }
  // A comprehension directly under a Σ is forked at the Σ, its rules among the Σ's (applications()): its normal form
  // here waits on the Σ's rules (familyFirst), so another order's need not be, until the Σ takes it.
  const bool underFamily = build_.terms().at(t).kind == Kind::comp && !env.empty() && env.back().direct;
  if (options_.forkCheck && !underFamily) {
    forks_.emplace_back(t, env, *out, reduction);
  }
  co_return *out;
}

Traversal<mlir::FailureOr<TermId>> Driver::strategyNormal(TermId t, const Env &env, ReductionOf reduction) {
  Terms &terms = build_.terms();
  MARBLE_CO_CHECK_OK(terms.chargeOperands(2 * terms.at(t).operands.size()));
  const Term &term = terms.at(t); // Terms keeps a deque: the reference stays valid as terms grow below
  TermId out = t;
  if (term.kind == Kind::comp) {
    MARBLE_CO_CHECK(rewritten, co_await visit(&Driver::rewrite, this, Level::comprehension, t, env, reduction));
    out = rewritten->value_or(t);
  } else {
    if (isFamily(term.kind)) { // a family over a comprehension, with it first
      if (terms.at(term.operands.front()).kind == Kind::comp) {
        MARBLE_CO_CHECK(rewritten, co_await visit(&Driver::rewrite, this, Level::comprehension, t, env, reduction));
        if (rewritten->has_value()) {
          co_return **rewritten;
        }
      }
    }
    Term normalOperands = term;
    const OperandEnvs envs(terms, term, env);
    for (std::size_t i = 0; i < normalOperands.operands.size(); ++i) {
      TermId &operand = normalOperands.operands[i];
      MARBLE_CO_CHECK(part, co_await visit(&Driver::normalizeTerm, this, operand, envs.at(i), reduction));
      operand = *part;
    }
    MARBLE_CO_CHECK(combined, terms.make(std::move(normalOperands)));
    MARBLE_CO_CHECK(normalized, co_await visit(&Driver::combinedNormal, this, t, *combined, env, reduction));
    // The term its operands made is reached as any term is, so it is forked too; otherwise a family over the
    // comprehension a rule made under it, or a chain of operands just normalized, would never be forked.
    if (options_.forkCheck && *combined != t) {
      forks_.emplace_back(*combined, env, *normalized, reduction);
    }
    out = *normalized;
  }
  co_return out;
}

Traversal<mlir::FailureOr<TermId>> Driver::combinedNormal(TermId t, TermId combined, const Env &env,
                                                          ReductionOf reduction) {
  const Terms &terms = build_.terms();
  if (isFamily(terms.at(t).kind) && combined != t && terms.at(terms.at(combined).operands.front()).kind == Kind::comp) {
    // its comprehension normal, the family's rules with it again: the collapse or sum sinking may apply now
    MARBLE_CO_CHECK(again, co_await visit(&Driver::rewrite, this, Level::comprehension, combined, env, reduction));
    if (again->has_value()) {
      co_return **again;
    }
  }
  MARBLE_CO_CHECK(rewritten, co_await visit(&Driver::rewrite, this, Level::matrix, combined, env, reduction));
  co_return rewritten->value_or(combined);
}

} // namespace marble::normalize

MLIR_DEFINE_EXPLICIT_TYPE_ID(marble::normalize::RuleApplication)
