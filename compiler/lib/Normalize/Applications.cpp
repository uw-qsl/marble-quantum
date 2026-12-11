// Every rule application at a term, and the irreducibility test that a matrix rule's operands must pass.

#include "Applications.h"
#include "marble/Support/Check.h"

#include <cassert>

#include "llvm/ADT/StringExtras.h"

#include "Driver.h"
#include "Normalize/Declarations/Matching.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

namespace {

// Each redex of `rule` at t whose side condition holds, appended to `out`; none where the rule's answer is not known
// yet (it must read an operand not yet normal): it does not apply yet.
mlir::LogicalResult collect(Queries &queries, const Rule &rule, TermId t, const Env &env, bool body, Operands operands,
                            std::vector<Application> &out) {
  MARBLE_CHECK(found, rule.match(queries, t, env, operands));
  for (Redex &redex : found->redexes) {
    MARBLE_CHECK(holds, normalize::holds(queries, rule, redex, env));
    if (*holds) {
      out.push_back(Application{.rule = &rule, .redex = std::move(redex), .body = body});
    }
  }
  return mlir::success();
}

// A matrix rule reads an operand only once it is normal; a rule of a comprehension reads a family's comprehension as
// it stands, as the strategy does (Driver.h).
mlir::LogicalResult level(Queries &queries, Level at, TermId t, const Env &env, bool body,
                          std::vector<Application> &out) {
  const Operands operands = at == Level::matrix ? Operands::readOnceNormal : Operands::readAsTheyStand;
  for (const Rule *r : Driver::rules(at, queries)) {
    MARBLE_CHECK_OK(collect(queries, *r, t, env, body, operands, out));
  }
  return mlir::success();
}

} // namespace

std::size_t Queries::environmentKey(const Env &env) {
  std::size_t prefix = 0;
  for (const Family &family : env) {
    prefix = environmentPrefixes_.try_emplace(std::pair(prefix, FamilyKey::of(family)), environmentPrefixes_.size() + 1)
                 .first->second;
  }
  return prefix;
}

IrreducibleKey Queries::irreducibleKey(TermId term, const Env &env) {
  return {.term = term.value, .environment = environmentKey(env)};
}

namespace {

// irreducible's step on the shared frames: terms nest as deep as the program.
Traversal<mlir::FailureOr<bool>> irreducibleStep(Queries &queries, TermId t, const Env &env) {
  const IrreducibleKey key = queries.irreducibleKey(t, env);
  if (const std::optional<bool> known = queries.knownIrreducible(key)) {
    co_return *known;
  }
  const Term &term = queries.terms().at(t); // safe to hold: terms never move once made
  bool out = true;
  const OperandEnvs envs(queries.terms(), term, env);
  for (std::size_t i = 0; i < term.operands.size(); ++i) {
    MARBLE_CO_CHECK(below, co_await visit(irreducibleStep, queries, term.operands[i], envs.at(i)));
    out = out && *below;
  }
  if (out) {
    MARBLE_CO_CHECK(here, applications(queries, t, env));
    out = here->empty();
  }
  queries.recordIrreducible(key, out);
  co_return out;
}

} // namespace

mlir::FailureOr<bool> irreducible(Queries &queries, TermId t, const Env &env) {
  if (const std::optional<bool> known = queries.knownIrreducible(queries.irreducibleKey(t, env))) {
    return *known; // known before: no walk
  }
  return Traversal<mlir::FailureOr<bool>>::run(visit(irreducibleStep, queries, t, env));
}

mlir::FailureOr<std::vector<Application>> applications(Queries &queries, TermId t, const Env &env) {
  Terms &terms = queries.terms();
  const Term term = terms.at(t); // a copy: the questions below may make terms
  std::vector<Application> out;
  const bool overComprehension = isFamily(term.kind) && terms.at(term.operands.front()).kind == Kind::comp;
  if (term.kind == Kind::comp || overComprehension) {
    MARBLE_CHECK_OK(level(queries, Level::comprehension, t, env, false, out));
  }
  if (overComprehension) {
    const Env inner = operandEnv(terms, term, env, 0);
    MARBLE_CHECK_OK(level(queries, Level::comprehension, term.operands.front(), inner, true, out));
  }
  if (term.kind != Kind::comp) {
    // Each operand's normal form known or not (irreducible() records it), so that the matrix rules read those that are.
    const OperandEnvs envs(terms, term, env);
    for (std::size_t i = 0; i < term.operands.size(); ++i) {
      MARBLE_CHECK_OK(irreducible(queries, term.operands[i], envs.at(i)));
    }
    MARBLE_CHECK_OK(level(queries, Level::matrix, t, env, false, out));
  }
  return out;
}

mlir::FailureOr<std::optional<TermId>> applied(Build &build, Writer &writer, const Application &a, TermId t,
                                               const Env &env) {
  const Env at = a.body ? operandEnv(build.terms(), build.terms().at(t), env, 0) : env; // the redex's families
  const math::MeterSite site(build.queries().context(), {.ruleOrConstruction = a.rule->name});
  const Terms::At origin(build.terms(), matchedAt(build.queries(), *a.rule, a.redex));
  MARBLE_CHECK(built, a.rule->build(build, a.redex, at));
  if (!built->term) {
    return std::optional<TermId>(); // its right side must read an operand not yet normal
  }
  MARBLE_CHECK(right, writer.written(*built->term, at));
  if (!a.body) {
    return right;
  }
  const Term family = build.terms().at(t); // a copy: terms grow below
  MARBLE_CHECK(wrapped, build.family(family.kind, family.var, family.shape, *right));
  return writer.written(*wrapped, env);
}

mlir::FailureOr<std::string> described(Queries &queries, const Application &a, TermId term, const Env &env) {
  const Env at = a.body ? operandEnv(queries.terms(), queries.terms().at(term), env, 0) : env;
  MARBLE_CHECK(positions, declaration::applicationPositions(queries, a.redex, at));
  std::string out = "the rule `" + std::string(a.rule->name) + "`";
  if (!positions->empty()) {
    out += " at its positions " +
           llvm::join(llvm::map_range(*positions, [](std::uint32_t p) { return std::to_string(p); }), ", ");
  }
  return a.body ? out + ", in the family's comprehension" : out;
}

} // namespace marble::normalize
