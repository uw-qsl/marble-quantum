// Computes a comprehension's measure (Measure.h) through the same queries the rules' side conditions ask, so each count
// sees a body exactly as the rules read and write it.

#include "Measure.h"
#include "marble/Support/Check.h"

#include <algorithm>

#include "BodyViews.h"
#include "MeasureCounts.h"
#include "RuleReads.h"
#include "marble/math/CompactViews.h"

namespace marble::normalize {

namespace {

// The body's mixed factors as one formula, 1 where none is mixed. Only these are counted for parts, because constant
// extraction takes the closed factors out first and scale extraction the one-sided ones, so index-map extraction never
// reads parts in them. Counting them would let a rule raise the count: the exponential split turns (−1)^(i.3 + i.1),
// one part, into (−1)^i.3·(−1)^i.1, two.
mlir::FailureOr<math::ExprId> mixedFactors(Queries &queries, const Term &comp, const Env &env) {
  math::Formulas &formulas = queries.formulas();
  mlir::FailureOr<std::vector<math::ExprId>> factors =
      viewOf(formulas, comp.formula) == View::product
          ? queries.writtenFactors(comp.formula)
          : mlir::FailureOr<std::vector<math::ExprId>>(std::vector<math::ExprId>{comp.formula});
  MARBLE_CHECK_OK(factors);
  std::vector<math::ExprId> kept;
  for (const math::ExprId f : *factors) {
    MARBLE_CHECK(read, queries.reading(comp, env, f));
    if (*read == math::Reading::mixed) {
      kept.push_back(f);
    }
  }
  if (kept.size() == factors->size()) {
    return comp.formula;
  }
  if (kept.size() == 1) {
    return kept.front();
  }
  return queries.answered(math::formula(formulas,
                                        kept.empty()
                                            ? math::Formula{.op = math::FormulaOp::integer, .number = math::Rational(1)}
                                            : math::Formula{.op = math::FormulaOp::mul, .args = std::move(kept)},
                                        queries.dialect().getBudget()));
}

} // namespace

mlir::FailureOr<Measure> measureOf(Queries &queries, TermId compId, const Env &env) {
  const auto &comp = queries.terms().at(compId);
  Measure out;
  const math::Formulas &formulas = queries.formulas();
  out.debts = math::Integer(static_cast<std::int64_t>(debtsOf(queries, env)));
  mlir::FailureOr<std::vector<math::Axis>> reads = queries.reads(comp, env, comp.formula);
  mlir::FailureOr<std::vector<math::ExprId>> factors =
      mlir::failed(reads) ? mlir::FailureOr<std::vector<math::ExprId>>() : queries.factors(comp, env, comp.formula);
  MARBLE_CHECK_OK(factors);
  for (const Family &family : env) { // a Σ index it reads is a binder, and sinkable where sum sinking would take it
    if (!family.sum || queries.isProbe(family.name) ||
        std::ranges::none_of(*reads, [&](const math::Axis &a) { return a.name == family.name; })) {
      continue;
    }
    out.binders += math::Integer(1);
    MARBLE_CHECK(sinks, sinkingOn(queries, compId, env, *factors, family.name, ScaleExtractionFirst::no));
    out.sinkable += math::Integer(*sinks ? 1 : 0);
  }
  for (const math::ExprId x : nodesOf(formulas, comp.formula)) { // every formula Σ in the body, each node once
    const math::Formula &f = math::node(formulas, x);
    if (f.op == math::FormulaOp::sum) {
      out.binders += math::Integer(1);
      if (math::free_bound(formulas, x) == 0) { // reads no outer binder, so a rule can move it out
        mlir::FailureOr<Queries::Opened> opened = queries.opened(x, env);
        mlir::FailureOr<math::Reading> read =
            mlir::failed(opened) ? mlir::FailureOr<math::Reading>() : queries.reading(comp, opened->env, opened->body);
        MARBLE_CHECK_OK(read);
        out.liftable += math::Integer(*read == math::Reading::mixed ? 1 : 0);
      }
    }
  }
  // Splits are counted on the factors as they read (Queries::factors: an axis a factor names but does not read is given
  // 0), the view every rule reads and writes. Counted as written, the Kronecker split would raise them: its input
  // (−1)^(2·(k.1 + 1 − N)·y − y·k.2) reads no k.1 yet has a mixed summand as written, while its output
  // (−1)^(2·(1 − N)·y − y·k) has a one-sided summand that is not bare, which counts more.
  llvm::DenseSet<std::uint32_t> read;
  for (const math::ExprId factor : *factors) {
    for (const math::ExprId x : nodesOf(formulas, factor)) {
      const math::Formula f = math::node(formulas, x); // a copy: the queries below may grow the arena
      const std::optional<std::size_t> at = splitOperand(f);
      if (!at || !read.insert(x.value()).second) {
        continue;
      }
      MARBLE_CHECK(s, splitsOf(queries, comp, env, f.args[*at], isSign(formulas, x)));
      out.splits += math::Integer(static_cast<std::int64_t>(*s));
    }
  }
  mlir::FailureOr<math::Integer> mixed = mixedWeight(queries, comp);
  mlir::FailureOr<bool> diagonal = mlir::failed(mixed) ? mlir::FailureOr<bool>() : queries.isDiagonal(comp, env);
  mlir::FailureOr<bool> map = mlir::failed(diagonal) ? diagonal : queries.isStrictMap(comp, env);
  mlir::FailureOr<math::Integer> size =
      mlir::failed(map) ? mlir::FailureOr<math::Integer>() : viewSize(queries, comp.formula);
  MARBLE_CHECK_OK(size);
  out.mixed = *mixed;
  out.nonPiece = math::Integer(*diagonal || *map ? 0 : 1);
  out.size = *size;
  out.axes = math::Integer(
      static_cast<std::int64_t>(comp.type.getRows().getSizes().size() + comp.type.getCols().getSizes().size()));
  if (!out.nonPiece.is_zero()) {
    mlir::FailureOr<math::ExprId> body = mixedFactors(queries, comp, env);
    mlir::FailureOr<std::uint64_t> parts =
        mlir::failed(body) ? mlir::FailureOr<std::uint64_t>() : partsOf(queries, comp, env, *body);
    MARBLE_CHECK_OK(parts);
    out.parts = math::Integer(static_cast<std::int64_t>(*parts));
  }
  return out;
}

std::uint64_t debtsOf(const Queries &queries, const Env &env) {
  return static_cast<std::uint64_t>(
      llvm::count_if(env, [&](const Family &f) { return !f.sum && !queries.isProbe(f.name); }));
}

} // namespace marble::normalize
