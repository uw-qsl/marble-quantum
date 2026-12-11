// The census of the sides normalization drops: the overlapping applications at a term, and each rule held back there
// with the priority that holds it.

#include "Census.h"
#include "marble/Support/Check.h"

#include <array>
#include <format>

#include "Driver.h"
#include "Normalize/ReductionRules.h"
#include "Normalize/RuleAdapter.h"
#include "RuleReads.h"

namespace marble::normalize {

namespace {

template <class... Rules>
mlir::FailureOr<bool> anyApplies(Queries &queries, TermId term, const Env &env, RuleList<Rules...>) {
  return declaration::detail::Waits<declaration::Or<Rules...>>::holds(queries, term, env, Operands::readAsTheyStand);
}

template <class... Rules>
mlir::LogicalResult appendMultiplePositions(Queries &queries, TermId term, const Env &env, RuleList<Rules...>,
                                            std::string &out) {
  for (const Rule *rule : std::array{&ruleFor<Rules>...}) {
    if (rule->inspect) {
      MARBLE_CHECK(found, rule->inspect(queries, term, env, Operands::readAsTheyStand));
      if (!found->redexes.empty() && found->redexes.front().positions.size() >= 2) {
        out += std::format("M{}", found->redexes.front().positions.size());
      }
    }
  }
  return mlir::success();
}

// Which of the priorities of RuleList.h hold a comprehension's rules back: F a family's rule (a pin to collapse,
// sinking, the inner-sum product), S a formula sum's rule (the inner-sum product, lifting, collapse), E a mixed sum
// for entry sum or distribution, X an exponential split, C a constant, D the comprehension is a diagonal, W a factor
// scale extraction takes; and M with their count where two or more factors are mixed sums.
mlir::FailureOr<std::string> why(Queries &queries, TermId compId, const Env &env) {
  const auto &comp = queries.terms().at(compId);
  MARBLE_CHECK(factors, queries.factors(comp, env, comp.formula));
  std::string out;
  const auto flag = [&](char c, mlir::FailureOr<bool> on) -> mlir::LogicalResult {
    MARBLE_CHECK_OK(on);
    if (*on) {
      out += c;
    }
    return mlir::success();
  };
  if (mlir::failed(flag('F', familyFirst(queries, compId, env))) ||
      mlir::failed(flag('S', anyApplies(queries, compId, env, FormulaSumReductionRules{}))) ||
      mlir::failed(flag('E', anyApplies(queries, compId, env, EntrySumReductionRules{}))) ||
      mlir::failed(flag('X', anyApplies(queries, compId, env, ExponentialReductionRules{}))) ||
      mlir::failed(flag('C', anyApplies(queries, compId, env, ConstantReductionRules{}))) ||
      mlir::failed(flag('D', queries.isDiagonal(comp, env))) ||
      mlir::failed(flag('W', hasScaleFactors(queries, comp, env, *factors)))) {
    return mlir::failure();
  }
  MARBLE_CHECK_OK(appendMultiplePositions(queries, compId, env, EntrySumReductionRules{}, out));
  return out;
}

} // namespace

mlir::FailureOr<std::vector<std::string>> census(Queries &queries, TermId t, const Env &env,
                                                 const std::vector<Application> &all) {
  std::vector<std::string> out;
  const Term term = queries.terms().at(t); // a copy: the questions below may make terms
  const std::string shown = text(queries.terms(), t);
  for (std::size_t i = 1; i < all.size(); ++i) {
    MARBLE_CHECK(other, described(queries, all[i], t, env));
    out.push_back(std::format("overlap: {} | {} | {}", all.front().rule->name, *other, shown));
  }
  if (isFamily(term.kind)) {
    for (const Rule *rule : Driver::rules(Level::matrix, queries)) {
      if (rule->inspect) {
        MARBLE_CHECK(matches, rule->inspect(queries, t, env, Operands::readOnceNormal));
        for (const Redex &redex : matches->redexes) {
          if (redex.patternRefusal) {
            out.push_back(std::format("wait: {} | {} | {}", rule->name, *redex.patternRefusal, shown));
          }
        }
      }
    }
  }
  const bool overComprehension = isFamily(term.kind) && queries.terms().at(term.operands.front()).kind == Kind::comp;
  if (term.kind != Kind::comp && !overComprehension) {
    return out;
  }
  // the comprehension itself (a family over one: the comprehension is its operand, in the family's scope)
  const TermId compId = term.kind == Kind::comp ? t : term.operands.front();
  const Env inner = term.kind == Kind::comp ? env : operandEnv(queries.terms(), term, env, 0);
  std::optional<std::string> reason;
  for (const Rule *rule : Driver::rules(Level::comprehension, queries)) {
    MARBLE_CHECK(redexes, rule->inspect ? rule->inspect(queries, compId, inner, Operands::readAsTheyStand)
                                        : rule->match(queries, compId, inner, Operands::readAsTheyStand));
    for (const Redex &redex : redexes->redexes) {
      MARBLE_CHECK(holds, redex.patternRefusal ? mlir::FailureOr<bool>(false)
                                               : normalize::holds(queries, *rule, redex, inner));
      if (*holds) {
        continue;
      }
      if (!reason) {
        MARBLE_CHECK(r, why(queries, compId, inner));
        reason = *r;
      }
      out.push_back(std::format("wait: {} | {} | {}", rule->name, *reason, shown));
    }
  }
  return out;
}

} // namespace marble::normalize
