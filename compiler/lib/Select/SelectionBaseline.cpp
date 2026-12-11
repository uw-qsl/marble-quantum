// The baseline realization (Selection.h): the normal form as written, each piece its own leaf and each of the term's
// operations its combinator; it is kept among the root's candidates.

#include "Select/Combinators.h"
#include "Select/Selection.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

namespace marble::select {

mlir::FailureOr<RealizationRef> Selector::baseline(normalize::TermId t, const normalize::Env &env) {
  return Traversal<mlir::FailureOr<RealizationRef>>::run(visit(&Selector::baselineStep, this, t, env));
}

Traversal<mlir::FailureOr<RealizationRef>> Selector::baselineStep(normalize::TermId t, const normalize::Env &env) {
  // two writings of t in one class (scopes that differ only in families t does not read) are one matrix: either's
  // baseline serves both
  const std::pair key{t.value, seeded_.graph->find(seeded_.graph->add(t, env)).value};
  if (const auto found = baselines_.find(key); found != baselines_.end()) {
    co_return found->second;
  }
  mlir::FailureOr<RealizationRef> out = co_await visit(&Selector::writtenStep, this, t, env);
  if (mlir::succeeded(out)) {
    baselines_.emplace(key, *out);
  }
  co_return out;
}

Traversal<mlir::FailureOr<RealizationRef>> Selector::writtenStep(normalize::TermId t, const normalize::Env &env) {
  const normalize::Term term = seeded_.terms->at(t);
  const saturate::ClassId c = seeded_.graph->add(t, env);
  if (term.kind == normalize::Kind::comp) {
    Frontier set;
    MARBLE_CO_CHECK_OK(leaves(c, t, set));
    std::optional<RealizationRef> out = best(set.members(), false);
    if (!out) {
      co_return mlir::failure();
    }
    if (*out == nullptr) {
      co_return reportInternalError(
          seeded_.terms->origin(t), "building the baseline",
          math::internal_error("A piece must be built by at least 1 construction, found 0").error(),
          combine_.model.name(), targets_);
    }
    co_return std::move(*out);
  }
  std::vector<RealizationRef> parts;
  for (const normalize::TermId operand : term.operands) {
    normalize::Env inner = env;
    if (normalize::isFamily(term.kind)) {
      inner.push_back(
          normalize::Family{.name = term.var, .shape = term.shape, .sum = term.kind == normalize::Kind::sum});
    }
    std::optional<RealizationRef> p = co_await visit(&Selector::baselineStep, this, operand, inner);
    if (!p) {
      co_return mlir::failure();
    }
    parts.push_back(*p);
  }
  mlir::MLIRContext *ctx = term.type.getContext();
  switch (term.kind) {
  case normalize::Kind::scale: {
    Frontier set;
    MARBLE_CO_CHECK_OK(scaled(c, term, parts, set));
    co_return best(set.members(), false);
  }
  case normalize::Kind::sum:
  case normalize::Kind::dsum:
    co_return family(combine_, c, term.type, term.kind == normalize::Kind::sum, term.var, term.shape, parts[0]);
  case normalize::Kind::matmul:
  case normalize::Kind::kron: {
    RealizationRef acc = parts[0];
    for (std::size_t k = 1; k < parts.size(); ++k) {
      const RealizationRef &b = parts[k];
      const mlir::FailureOr<RealizationRef> next =
          term.kind == normalize::Kind::matmul
              ? matmul(combine_, c, MatrixType::get(ctx, acc->type.getRows(), b->type.getCols()), acc, b)
              : kron(combine_, c,
                     MatrixType::get(ctx, concat(acc->type.getRows(), b->type.getRows()),
                                     concat(acc->type.getCols(), b->type.getCols())),
                     {acc, b});
      MARBLE_CO_CHECK_OK(next);
      acc = *next;
    }
    co_return acc;
  }
  case normalize::Kind::add: {
    // the summands [lo, hi) as a balanced tree of binary sums, the left half first
    using TreeFrame = TraversalFrame<std::pair<std::size_t, std::size_t>, RealizationRef>;
    const auto tree = [&](std::pair<std::size_t, std::size_t> range) -> TreeFrame {
      const auto [lo, hi] = range;
      if (hi - lo == 1) {
        co_return parts[lo];
      }
      const std::size_t mid = lo + (hi - lo) / 2;
      const RealizationRef left = co_await std::pair(lo, mid);
      const RealizationRef right = co_await std::pair(mid, hi);
      co_return lcu(combine_, c, term.type, left, right);
    };
    co_return TreeFrame::run(std::pair(std::size_t{0}, parts.size()), tree);
  }
  case normalize::Kind::comp:
    break;
  }
  co_return mlir::failure();
}

} // namespace marble::select
