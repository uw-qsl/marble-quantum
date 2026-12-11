// The counts of the measure that are read off a body's formula (MeasureCounts.h). Several choices below (which parts
// count, how closed summands count) exist so that a rule which should leave a count alone cannot raise it.

#include "MeasureCounts.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <ranges>

#include "llvm/ADT/DenseSet.h"

#include "RuleReads.h"
#include "marble/math/Views.h"

namespace marble::normalize {

// The nodes of e, each once.
std::vector<math::ExprId> nodesOf(const math::Formulas &formulas, math::ExprId e) {
  llvm::DenseSet<std::uint32_t> seen;
  std::vector<math::ExprId> out;
  std::vector<math::ExprId> work = {e};
  while (!work.empty()) {
    const math::ExprId x = work.back();
    work.pop_back();
    if (seen.insert(x.value()).second) {
      out.push_back(x);
      const math::Formula &f = math::node(formulas, x);
      work.insert(work.end(), f.args.begin(), f.args.end());
    }
  }
  return out;
}

// The number of index parts in comp's `body`: its maximal one-sided index subformulas that are not bare (index-map
// extraction's A), plus one for each product with two or more index factors that read the same side alone.
mlir::FailureOr<std::uint64_t> partsOf(Queries &queries, const Term &comp, const Env &env, math::ExprId body) {
  const math::Formulas &formulas = queries.formulas();
  // The operands a product's index factors are read through: ×, negation and a quotient's numerator (a denominator 1/x
  // is no index factor, nor is a bracket). The numerator counts because (i/2)·i holds i·i, which taking 1/2 out shows.
  const auto factorsOf = [&](math::ExprId e) -> llvm::ArrayRef<math::ExprId> {
    const math::Formula &f = math::node(formulas, e);
    return f.op == math::FormulaOp::mul || f.op == math::FormulaOp::neg ? llvm::ArrayRef(f.args)
           : f.op == math::FormulaOp::quotient                          ? llvm::ArrayRef(f.args).take_front()
                                                                        : llvm::ArrayRef<math::ExprId>();
  };
  const auto product = [&](math::ExprId e) { return !factorsOf(e).empty(); };
  const std::vector<math::ExprId> nodes = nodesOf(formulas, body);
  llvm::DenseSet<std::uint32_t> inner; // the products a product reads as factors
  for (const math::ExprId x : nodes) {
    for (const math::ExprId arg : factorsOf(x)) {
      if (product(arg)) {
        inner.insert(arg.value());
      }
    }
  }
  std::vector<math::ExprId> roots; // the outermost products reading no outer binder, each read whole
  for (const math::ExprId x : nodes) {
    if (product(x) && !inner.contains(x.value()) && math::free_bound(formulas, x) == 0) {
      roots.push_back(x);
    }
  }
  std::uint64_t out = 0;
  for (const auto &[side, name] :
       {std::pair{math::Reading::row_only, comp.row}, {math::Reading::column_only, comp.col}}) {
    MARBLE_CHECK(a, maximal(queries, comp, env, body, side));
    for (const math::ExprId part : *a) {
      // A part holding a binder is left out, as index-map extraction leaves out one reading a bound variable;
      // otherwise sum sinking, which makes a bare a + i into Σa. a + i, would raise the count.
      if (std::ranges::any_of(nodesOf(formulas, part), [&](math::ExprId x) {
            const math::FormulaOp op = math::node(formulas, x).op;
            return op == math::FormulaOp::sum || op == math::FormulaOp::prod;
          })) {
        continue;
      }
      MARBLE_CHECK(b, bare(queries, comp, env, part, name));
      out += *b ? 0 : 1;
    }
    // A product with two or more index factors that read the side alone (through nested products, negations and
    // numerators) counts one part, because a rule that takes the other factors out leaves them as one node: weight
    // extraction leaves ⟦j·j⟧ of j·j·(1 + i). A product that is itself such an index part was counted above.
    for (const math::ExprId root : roots) {
      MARBLE_CHECK(whole, queries.reading(comp, env, root));
      if (math::sort(formulas, root) == math::Sort::index && *whole == side) {
        continue;
      }
      std::uint64_t alone = 0;
      for (std::vector<math::ExprId> work = {root}; !work.empty();) {
        const math::ExprId e = work.back();
        work.pop_back();
        if (product(e)) {
          llvm::append_range(work, factorsOf(e));
          continue;
        }
        MARBLE_CHECK(read, math::sort(formulas, e) == math::Sort::index
                               ? queries.reading(comp, env, e)
                               : mlir::FailureOr<math::Reading>(math::Reading::closed));
        alone += *read == side ? 1 : 0;
      }
      out += alone >= 2 ? 1 : 0;
    }
  }
  return out;
}

// One exp's, phase's or power's share of the splits: its exponent's summands as the exponential split reads them less
// one, where those reading no axis count as one and a one-sided index part that is not bare counts twice. They are the
// units of the split's own groups (math::components, with the same grouping as ExponentialSplit): the distributed
// summands, and for a sign those of e where the exponent is e mod m with m even at every size, the even
// summands in no group. Counted as written, (−1)^((i·i + N) mod 2) would be one part that is no bare axis, as its piece
// (−1)^(i·i) is, and the split would not lower the count. The exponential split's groups partition the summands, with
// those reading no axis as one group, so it lowers the count by the number of groups less one. Index-map extraction
// never raises it: it writes a part A as k + lo, or as hi − k where A decreases, which is bare whatever surrounds it.
// Where A was not bare it counted two and lo's or hi's summands join the closed one; where A was bare, its closed
// summand is its image's. Counting each closed summand apart, or writing a decreasing A as k + lo, would let the count
// rise.
mlir::FailureOr<std::uint64_t> splitsOf(Queries &queries, const Term &comp, const Env &env, math::ExprId exponent,
                                        bool sign) {
  MARBLE_CHECK(groups, queries.components(comp, env, exponent, /*unimodular=*/false, /*parity=*/sign));
  const math::Formulas &formulas = queries.formulas();
  std::uint64_t open = 0; // the summands that read an axis
  bool closed = false;    // some summand reads none
  std::uint64_t parts = 0;
  for (const math::ExprId s : *groups | std::views::join) {
    MARBLE_CHECK(axes, queries.reads(comp, env, s));
    if (std::ranges::none_of(*axes, [&](const math::Axis &a) { return a.name == comp.row || a.name == comp.col; })) {
      closed = true; // the split's closed group, which also holds summands reading only a family's index
      continue;
    }
    ++open;
    if (math::sort(formulas, s) != math::Sort::index || math::free_bound(formulas, s) != 0) {
      continue;
    }
    MARBLE_CHECK(read, queries.reading(comp, env, s));
    if (*read != math::Reading::row_only && *read != math::Reading::column_only) {
      continue;
    }
    MARBLE_CHECK(b, bare(queries, comp, env, s, *read == math::Reading::row_only ? comp.row : comp.col));
    parts += *b ? 0 : 1;
  }
  return open + (closed ? 1 : 0) + parts - (open + (closed ? 1 : 0) > 0 ? 1 : 0);
}

} // namespace marble::normalize
