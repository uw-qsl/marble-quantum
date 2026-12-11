// What the path condition proves: guard recognition, the path's comparisons as assumptions, and the non-negativity of
// a quantity under them.

#include "ObligationsAnalyzer.h"

#include "marble/math/GuardSupport.h"
#include <algorithm>

#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::obligations {

using math::ExprId;
using math::FormulaOp;
using math::PolyId;

std::expected<std::optional<math::Interval>, math::Error> Analyzer::rangeOf(const Site &site, ExprId e) {
  if (!math::integral(*formulas_, e)) {
    return std::nullopt; // a number that is no integer by its form: range analysis is of integers only
  }
  MARBLE_TRY(written, data(e));
  return math::interval(*ctx_, *formulas_, written, site.scope);
}

std::expected<PolyId, math::Error> Analyzer::canon(const Site &site, ExprId e) { return canon(site.scope, e); }

std::expected<PolyId, math::Error> Analyzer::canon(const math::Scope &scope, ExprId e) {
  MARBLE_TRY(written, data(e));
  return math::canonical(*ctx_, *formulas_, written, scope);
}

std::vector<ExprId> Analyzer::wholePath(const Site &site) {
  std::vector<ExprId> out = guardsOf(site.path);
  pathReads_ += out.size();
  return out;
}

std::uint32_t Analyzer::scopeKey(const math::Scope &scope) {
  llvm::SmallVector<std::uint32_t, 1> &equalHashes = scopesByHash_[scope.hash()];
  for (const std::uint32_t key : equalHashes) {
    if (scopes_[key] == scope) {
      return key;
    }
  }
  scopes_.push_back(scope);
  equalHashes.push_back(static_cast<std::uint32_t>(scopes_.size() - 1));
  return equalHashes.back();
}

// The comparisons a guard holds (itself, a conjunction's parts at any depth) that say a - b is not 0: a != b, a < b,
// a > b over indices; as the differences a - b and b - a, each under the scope.
SharedIds Analyzer::ruledOut(const SharedPath *path, const SharedPath *outermost, SharedIds outer, std::uint32_t key) {
  llvm::SmallVector<const SharedPath *> unindexed; // innermost first, up to an indexed node or `outermost`
  for (const SharedPath *at = path; at != outermost; at = at->within) {
    if (const auto found = ruledOut_.find({at, key}); found != ruledOut_.end()) {
      outer = found->second;
      break;
    }
    unindexed.push_back(at);
  }
  for (const SharedPath *at : llvm::reverse(unindexed)) {
    ++pathSteps_;
    std::vector<ExprId> parts = {at->guard};
    for (std::size_t i = 0; i < parts.size(); ++i) {
      const math::Formula c = math::node(*formulas_, parts[i]);
      if (c.op == FormulaOp::logical_and) {
        parts.insert(parts.end(), c.args.begin(), c.args.end());
      }
    }
    for (const ExprId part : parts) {
      const auto guard = math::as_guard_support(*formulas_, part);
      if (!guard || !guard->comparison) {
        continue;
      }
      const auto comparison = *guard->comparison;
      if ((comparison.op != FormulaOp::ne && comparison.op != FormulaOp::lt && comparison.op != FormulaOp::gt) ||
          math::sort(*formulas_, comparison.left) != math::Sort::index) {
        continue;
      }
      const auto a = canon(scopes_[key], comparison.left);
      const auto b = canon(scopes_[key], comparison.right);
      if (!a || !b) {
        continue;
      }
      const std::expected<PolyId, math::Error> gap = ctx_->sub(*a, *b);
      const std::expected<PolyId, math::Error> flipped = gap.has_value() ? ctx_->neg(*gap) : gap;
      if (gap && flipped) {
        outer = sharedIds_.add(sharedIds_.add(outer, gap->value()), flipped->value());
      }
    }
    ruledOut_.try_emplace({at, key}, outer);
  }
  return outer;
}

// The guards: d is e and a condition says e != 0, e < 0 or e > 0; d is x - y or y - x and it says x != y, x < y or
// x > y; d is e^k, k a positive literal, and it guards e. A conjunction guards what any of its parts guards. Compared
// by canonical form, so that a guard written otherwise (2 * i != 2 * j) is the same. The differences the path's guards
// rule out are an index along the shared paths (ruledOut): the scales' part under the scope it was placed in, shared by
// every site of the operation, then the formula's own guards under the site's scope; each node is indexed once per
// scope, so a site's question costs its targets, not its path. (A guard of the scales reads no binder the formula
// opens, and a canonical form reads only the variables it reads, so the two scopes give the same differences.)
bool Analyzer::guardedBy(const Site &site, ExprId d) {
  std::vector<PolyId> targets;
  for (;;) {
    const auto target = canon(site, d);
    if (!target) {
      break;
    }
    targets.push_back(*target);
    const auto &value = math::node(*formulas_, d);
    if (value.op != FormulaOp::pow) {
      break;
    }
    const auto &exponent = math::node(*formulas_, value.args[1]);
    if (exponent.op != FormulaOp::integer || exponent.number.sign() <= 0) {
      break;
    }
    d = value.args[0];
  }
  if (targets.empty()) {
    return false;
  }
  const SharedIds scales = ruledOut(site.scalePath, nullptr, sharedIds_.getEmptySet(), site.scalePathScope);
  const SharedIds all = ruledOut(site.path, site.scalePath, scales, scopeKey(site.scope));
  return std::ranges::any_of(targets, [&](PolyId target) { return all.contains(target.value()); });
}

// The comparisons of the path condition as polynomials >= 0: a >= b is a - b, a > b is a - b - 1, and the negation of
// one is the other side; a conjunction gives its parts', an equality both directions (a condition p >= k raises
// p's minimum for the site; the others filter witnesses only).
std::vector<PolyId> Analyzer::assumptions(const Site &site) {
  std::vector<PolyId> out;
  out.insert(out.end(), rooms_.begin(), rooms_.end()); // the domain's constraints: Range (a − b) means a − b >= 1
  std::vector<ExprId> parts = wholePath(site);         // every assumption is tried
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto guard = math::as_guard_support(*formulas_, parts[i]);
    if (!guard) {
      continue;
    }
    const auto &predicate = math::node(*formulas_, guard->predicate);
    if (predicate.op == FormulaOp::logical_and && !guard->negated) {
      parts.insert(parts.end(), predicate.args.begin(), predicate.args.end());
      continue;
    }
    if (!guard->comparison || math::sort(*formulas_, guard->comparison->left) != math::Sort::index) {
      continue;
    }
    const auto comparison = *guard->comparison;
    // a - b >= shift (lt/gt: 1 for a strict one), from a to b or from b to a
    struct Edge {
      bool aFirst;
      int strict;
    };
    std::vector<Edge> edges;
    if (comparison.op == FormulaOp::lt) {
      edges = {{.aFirst = false, .strict = 1}};
    } else if (comparison.op == FormulaOp::gt) {
      edges = {{.aFirst = true, .strict = 1}};
    } else if (comparison.op == FormulaOp::le) {
      edges = {{.aFirst = false, .strict = 0}};
    } else if (comparison.op == FormulaOp::ge) {
      edges = {{.aFirst = true, .strict = 0}};
    } else if (comparison.op == FormulaOp::eq) {
      edges = {{.aFirst = true, .strict = 0}, {.aFirst = false, .strict = 0}};
    }
    std::expected<PolyId, math::Error> a = canon(site, comparison.left);
    std::expected<PolyId, math::Error> b = canon(site, comparison.right);
    if (!a.has_value() || !b.has_value()) {
      continue;
    }
    for (const Edge &edge : edges) {
      std::expected<PolyId, math::Error> gap = edge.aFirst ? ctx_->sub(*a, *b) : ctx_->sub(*b, *a);
      if (gap.has_value() && edge.strict != 0) {
        gap = ctx_->sub(*gap, ctx_->constant(math::Rational(edge.strict)));
      }
      if (gap.has_value()) {
        out.push_back(*gap);
      }
    }
  }
  return out;
}

std::expected<bool, math::Error> Analyzer::followsFromThePath(const Site &site, PolyId q) {
  for (const PolyId a : assumptions(site)) {
    MARBLE_TRY(rest, ctx_->sub(q, a));
    MARBLE_TRY(verdict, math::nonneg(*ctx_, rest, site.scope));
    if (verdict == math::Tri::true_) {
      return true;
    }
  }
  return false;
}

std::expected<bool, math::Error> Analyzer::provedNonneg(const Site &site, ExprId e) {
  MARBLE_TRY(range, rangeOf(site, e));
  if (range.has_value()) {
    MARBLE_TRY(low, math::nonneg(*ctx_, range->lo, site.scope));
    if (low == math::Tri::true_) {
      return true;
    }
  }
  if (closedNumber(e)) { // a closed value by its exact value: real and at least 0 (0^(exp(log(3)) - 3))
    MARBLE_TRY(value, exactly(e));
    if (value == Exactly::zero || value == Exactly::positive) {
      return true;
    }
  }
  MARBLE_TRY(p, canon(site, e));
  MARBLE_TRY(verdict, math::nonneg(*ctx_, p, site.scope));
  if (verdict == math::Tri::true_) {
    return true;
  }
  return followsFromThePath(site, p);
}

} // namespace marble::obligations
