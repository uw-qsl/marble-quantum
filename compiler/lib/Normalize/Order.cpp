// The termination order (Order.h): each term's ordinal value, built bottom-up and memoized, and the comparison that
// checks a rule application decreases it.

#include "Order.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/TraversalFrame.h"

#include <algorithm>

#include "Applications.h"
#include "Measure.h"
#include "RuleReads.h"

namespace marble::normalize {

namespace {

// The measure as an ordinal: ω⁹·m₁ + ω⁸·m₂ + ⋯ + m₁₀, its components most significant first, each exact.
std::expected<Ordinal, math::Error> ordinalOf(Ordinals &pool, const Measure &m) {
  const std::array<const math::Integer *, 10> parts = {&m.debts, &m.binders, &m.liftable, &m.nonPiece, &m.splits,
                                                       &m.mixed, &m.parts,   &m.sinkable, &m.size,     &m.axes};
  std::vector<Ordinal> terms;
  terms.reserve(parts.size());
  for (std::size_t i = 0; i < parts.size(); ++i) {
    MARBLE_TRY(coefficient, pool.naturalIfNonnegative(*parts[i]));
    const auto exponent = static_cast<unsigned>(parts.size() - 1 - i);
    terms.push_back(pool.times(pool.omegaTo(pool.natural(exponent)), coefficient));
  }
  return pool.sum(terms);
}

} // namespace

Order::Key Order::key(TermId t, const Env &env) const {
  return {scopedTerm(queries_.terms(), t, env), debtsOf(queries_, env)};
}

mlir::FailureOr<bool> Order::settled(TermId comp, const Env &env) {
  const Key k = key(comp, env);
  if (const auto found = settled_.find(k); found != settled_.end()) {
    return found->second;
  }
  const auto done = [&](bool out) { return settled_.try_emplace(k, out).first->second; };
  if (debtsOf(queries_, env) != 0) {
    return done(false); // under a ⊕, which merges it
  }
  MARBLE_CHECK(rewrites, applications(queries_, comp, env));
  if (!rewrites->empty()) {
    return done(false);
  }
  // Not settled where a Σ around it would take it once standing directly over it, since sum narrowing can bring the Σ
  // there.
  const Term &term = queries_.terms().at(comp);
  MARBLE_CHECK(factors, queries_.factors(term, env, term.formula));
  for (const Family &family : env) {
    if (!family.sum || queries_.isProbe(family.name)) {
      continue;
    }
    mlir::FailureOr<std::optional<Collapse>> plan = collapse(queries_, term, env, family.name, family.shape, *factors);
    MARBLE_CHECK(sinks, mlir::failed(plan)
                            ? mlir::FailureOr<bool>()
                            : sinkingOn(queries_, comp, env, *factors, family.name, ScaleExtractionFirst::yes));
    MARBLE_CHECK(product, queries_.innerSumProduct()
                              ? familyProductOn(queries_, term, env, *factors, family.name, family.shape)
                              : mlir::FailureOr<bool>(false));
    if (plan->has_value() || *sinks || *product) {
      return done(false);
    }
  }
  return done(true);
}

mlir::FailureOr<Ordinal> Order::weight(TermId comp, const Env &env) {
  MARBLE_CHECK(isSettled, settled(comp, env));
  if (*isSettled) {
    return pool_.natural(3U);
  }
  MARBLE_CHECK(m, measureOf(queries_, comp, env));
  auto ordinal = ordinalOf(pool_, *m);
  if (!ordinal) {
    return reportInternalError(queries_.terms().origin(comp), "checking the termination order", ordinal.error());
  }
  return pool_.omegaTo(pool_.omegaTo(*ordinal));
}

mlir::FailureOr<Ordinal> Order::value(TermId t, const Env &env) {
  return Traversal<mlir::FailureOr<Ordinal>>::run(visit(&Order::readValue, this, t, env));
}

Traversal<mlir::FailureOr<Ordinal>> Order::readValue(TermId t, const Env &env) {
  const Key k = key(t, env);
  if (const auto found = values_.find(k); found != values_.end()) {
    co_return found->second;
  }
  const Term &term = queries_.terms().at(t);
  mlir::FailureOr<Ordinal> out;
  if (term.kind == Kind::comp) {
    out = weight(t, env);
  } else {
    std::vector<Ordinal> operands;
    const OperandEnvs envs(queries_.terms(), term, env);
    for (std::size_t i = 0; i < term.operands.size(); ++i) {
      MARBLE_CO_CHECK(v, co_await visit(&Order::readValue, this, term.operands[i], envs.at(i)));
      operands.push_back(*v);
    }
    Ordinal x;
    switch (term.kind) {
    case Kind::add: {
      const auto extra = pool_.naturalIfNonnegative(
          (math::Integer(static_cast<std::int64_t>(operands.size())) - math::Integer(1)) * math::Integer(2));
      if (!extra) {
        co_return reportInternalError(queries_.terms().origin(t), "checking a sum's termination order", extra.error());
      }
      operands.push_back(*extra);
      x = pool_.sum(operands);
      break;
    }
    case Kind::matmul:
      x = pool_.product(operands);
      break;
    case Kind::kron: { // Π([A_i] + 1) − 1, whose finite part is at least 1
      for (Ordinal &v : operands) {
        v = pool_.plus(v, pool_.natural(1U));
      }
      const std::optional<Ordinal> less = pool_.minus(pool_.product(operands), math::Integer(1));
      if (!less.has_value()) {
        co_return reportInternalError(
            queries_.terms().origin(t), "checking a product's termination order",
            math::internal_error("A ⊗'s value in the termination order must have a finite part, found none").error());
      }
      x = *less;
      break;
    }
    case Kind::scale:
      x = pool_.plus(operands.front(), pool_.natural(1U));
      break;
    case Kind::sum:
      x = pool_.plus(pool_.times(operands.front(), operands.front()), pool_.times(operands.front(), pool_.natural(2U)));
      break;
    case Kind::dsum:
      x = pool_.omegaTo(operands.front());
      break;
    case Kind::comp:
      break;
    }
    out = x;
  }
  MARBLE_CO_CHECK_OK(out);
  co_return values_.try_emplace(k, *out).first->second;
}

mlir::FailureOr<std::optional<bool>> Order::decreases(TermId left, TermId right, const Env &env) {
  mlir::FailureOr<Ordinal> l = value(left, env);
  MARBLE_CHECK(r, mlir::failed(l) ? l : value(right, env));
  // The comparison reads both sides' terms in decreasing order and stops at the first difference. Past the dev checks'
  // allowance (Queries::checkAllowance) it is inconclusive, like any check out of its own steps: the values of nested
  // products of sums, such as 2·((P + 3I) @ (P + 5I)), can share long runs of terms.
  // The check is dev-only, so a program's budget never lowers what it may read.
  const Ordinals::Compared compared = pool_.compare(*r, *l, queries_.checkAllowance(), kDevelopmentCheckNumberBits);
  steps_ += compared.steps;
  if (!compared.order.has_value()) {
    return std::optional<bool>();
  }
  return std::optional(*compared.order == std::strong_ordering::less);
}

} // namespace marble::normalize
