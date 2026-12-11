// A comprehension's entries as terms the witnesses' sums close (EntryTerms.h).

#include "Certify/EntryTerms.h"

#include <algorithm>
#include <set>

#include "Certify/EntryBrackets.h"
#include "Certify/Ring.h"
#include "Normalize/Build.h"
#include "marble/math/Canonical.h"
#include "marble/math/Formula.h"
#include "marble/math/Rewrite.h"

namespace marble::certify {
namespace {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using math::PolyId;
using math::Rational;

class Reader {
public:
  Reader(normalize::Queries &queries, Failures &failures, math::ExactExprs &x, const normalize::Term &comp,
         const normalize::Env &env, const Fixed &fixed)
      : q_(queries), failures_(failures), ring_(queries.context(), failures), x_(x), ctx_(queries.context()),
        f_(queries.formulas()), comp_(comp), env_(env), fixed_(fixed), memo_(ctx_),
        order_(queries, failures, comp, env, memo_) {}

  std::optional<Entries> read() {
    std::optional<std::vector<PolyId>> rows = q_.extents(comp_.type.getRows());
    std::optional<std::vector<PolyId>> cols = q_.extents(comp_.type.getCols());
    if (!rows || !cols) {
      return std::nullopt;
    }
    for (std::size_t k = 0; k < rows->size(); ++k) {
      if (!fixed_.contains({true, k})) {
        out_.rowComponents.push_back(k);
        out_.rowExtents.push_back((*rows)[k]);
      }
    }
    for (std::size_t k = 0; k < cols->size(); ++k) {
      if (!fixed_.contains({false, k})) {
        out_.colComponents.push_back(k);
        out_.colExtents.push_back((*cols)[k]);
      }
    }
    if (out_.rowComponents.size() != out_.colComponents.size()) {
      return std::nullopt; // a large component with nothing to pair or separate it with
    }
    std::optional<ExprId> formula = substituted();
    if (!formula) {
      return std::nullopt;
    }
    const std::optional<std::vector<Partial>> partials = expand(q_, failures_, x_, comp_, env_, *formula);
    if (!partials) {
      return std::nullopt;
    }
    Brackets brackets(q_, failures_, comp_, env_, order_, out_);
    for (const Partial &p : *partials) {
      if (term(p, brackets) == Outcome::declined) {
        return std::nullopt;
      }
    }
    return std::move(out_);
  }

private:
  // The formula with the small components at their values.
  std::optional<ExprId> substituted() {
    if (fixed_.empty()) {
      return comp_.formula;
    }
    normalize::FormulaBuilder build(q_);
    std::vector<math::Substitution> subs;
    for (const auto &[key, value] : fixed_) {
      const mlir::FailureOr<ExprId> image = build.integer(value);
      const std::size_t axes = q_.axesOf(comp_, env_, key.first ? comp_.row : comp_.col).value_or(1);
      if (mlir::failed(image)) {
        return std::nullopt;
      }
      subs.push_back(math::Substitution{.name = key.first ? comp_.row : comp_.col,
                                        .path = axes == 1 ? std::vector<std::uint32_t>{}
                                                          : std::vector{static_cast<std::uint32_t>(key.second + 1)},
                                        .image = *image});
    }
    const std::expected<ExprId, math::Error> out = math::substitute(f_, comp_.formula, subs, q_.dialect().getBudget());
    return out ? std::optional(*out) : std::nullopt;
  }

  // One term: its brackets read (pairings, inequalities), the intervals they cut, the pairing of each row component.
  Outcome term(const Partial &p, Brackets &brackets) {
    Pairs pairs;
    std::vector<Affine> inequalities;
    if (const Outcome o = collect(p, brackets, pairs, inequalities); o != Outcome::kept) {
      return o;
    }
    const std::size_t axes = out_.rowComponents.size();
    std::vector<Bounds> rows(axes);
    std::vector<Bounds> cols(axes);
    if (const Outcome o = cutIntervals(brackets, pairs, inequalities, rows, cols); o != Outcome::kept) {
      return o;
    }
    return emit(p, pairs, rows, cols);
  }

  // The term's equalities as pairings and its inequalities as affine forms.
  Outcome collect(const Partial &p, Brackets &brackets, Pairs &pairs, std::vector<Affine> &inequalities) {
    for (const ExprId b : p.brackets) {
      const math::Formula &node = math::node(f_, b);
      if (node.op == FormulaOp::eq) {
        if (const Outcome o = brackets.pairing(node, pairs, out_.from); o != Outcome::kept) {
          return o;
        }
        continue;
      }
      std::optional<Affine> a = brackets.inequality(node);
      if (!a) {
        return Outcome::declined;
      }
      inequalities.push_back(*std::move(a));
    }
    // each large column component paired once; a row component unpaired is separated from its own column
    std::set<std::size_t> columnsUsed;
    for (const auto &[row, pair] : pairs) {
      if (!columnsUsed.insert(pair.column).second) {
        return Outcome::declined; // two rows tied to one column
      }
    }
    for (std::size_t a = 0; a < out_.rowComponents.size(); ++a) {
      if (!pairs.contains(a) && columnsUsed.contains(a)) {
        return Outcome::declined; // its own column is taken
      }
    }
    return Outcome::kept;
  }

  // The candidate bounds of every component: its range, the range a pairing leaves inside the column's, and the
  // inequalities'.
  Outcome cutIntervals(Brackets &brackets, const Pairs &pairs, const std::vector<Affine> &inequalities,
                       std::vector<Bounds> &rows, std::vector<Bounds> &cols) {
    for (std::size_t a = 0; a < rows.size(); ++a) {
      rows[a].lowers = {ctx_.constant(Rational(0))};
      rows[a].uppers = {out_.rowExtents[a]};
      cols[a].lowers = {ctx_.constant(Rational(0))};
      cols[a].uppers = {out_.colExtents[a]};
      const auto pair = pairs.find(a);
      if (pair != pairs.end() && !pair->second.periodic) { // the column is the row plus d, and inside its range
        const Integer d = pair->second.offset;
        const std::optional<PolyId> end = ring_.sub(out_.colExtents[pair->second.column], ctx_.constant(Rational(d)));
        if (!end) {
          return Outcome::declined;
        }
        rows[a].lowers.push_back(ctx_.constant(Rational(-d)));
        rows[a].uppers.push_back(*end);
      }
    }
    for (const Affine &g : inequalities) {
      if (const Outcome o = brackets.cut(g, pairs, rows, cols); o != Outcome::kept) {
        return o;
      }
    }
    return Outcome::kept;
  }

  // The term over the cut intervals, one pairing per row component; zero where an interval is empty.
  Outcome emit(const Partial &p, const Pairs &pairs, const std::vector<Bounds> &rows, const std::vector<Bounds> &cols) {
    EntryTerm t{.coefficient = p.coefficient.empty() ? x_.number(Rational(1)) : x_.mul(p.coefficient), .pairings = {}};
    for (std::size_t a = 0; a < rows.size(); ++a) {
      const auto power = [&](bool row, std::size_t axis) {
        const auto found = p.powers.find({row, row ? out_.rowComponents[axis] : out_.colComponents[axis]});
        return found == p.powers.end() ? std::uint32_t{0} : found->second;
      };
      const auto pair = pairs.find(a);
      const std::size_t column = pair != pairs.end() ? pair->second.column : a;
      Pairing pairing{.paired = pair != pairs.end(),
                      .column = column,
                      .offset = pair != pairs.end() ? pair->second.offset : Integer(0),
                      .periodic = pair != pairs.end() && pair->second.periodic,
                      .lower = ctx_.constant(Rational(0)),
                      .upper = ctx_.constant(Rational(0)),
                      .colLower = ctx_.constant(Rational(0)),
                      .colUpper = ctx_.constant(Rational(0)),
                      .rowPower = power(true, a),
                      .colPower = power(false, column)};
      if (pairing.periodic && (pairing.rowPower != 0 || pairing.colPower != 0)) {
        return Outcome::declined; // a weight is no polynomial across the wrap
      }
      const std::optional<Ordering::Interval> rowsOf = order_.intersect(rows[a].lowers, rows[a].uppers, out_.from);
      if (!rowsOf) {
        return Outcome::declined;
      }
      if (rowsOf->span == Span::empty) {
        return Outcome::zero; // no row: a sum over an empty interval is 0, not Faulhaber's difference of the ends
      }
      pairing.lower = rowsOf->lower;
      pairing.upper = rowsOf->upper;
      if (!pairing.paired) {
        const std::optional<Ordering::Interval> colsOf = order_.intersect(cols[a].lowers, cols[a].uppers, out_.from);
        if (!colsOf) {
          return Outcome::declined;
        }
        if (colsOf->span == Span::empty) {
          return Outcome::zero;
        }
        pairing.colLower = colsOf->lower;
        pairing.colUpper = colsOf->upper;
      }
      t.pairings.push_back(std::move(pairing));
    }
    out_.terms.push_back(std::move(t));
    return Outcome::kept;
  }

  normalize::Queries &q_;
  Failures &failures_;
  Ring ring_;
  math::ExactExprs &x_;
  math::Context &ctx_;
  math::Formulas &f_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  const Fixed &fixed_;
  OrderMemo memo_;
  Ordering order_;
  Entries out_;
};

} // namespace

bool Entries::square() const {
  if (rowComponents != colComponents || !(rowExtents == colExtents)) {
    return false;
  }
  return std::ranges::all_of(terms, [](const EntryTerm &t) {
    for (std::size_t a = 0; a < t.pairings.size(); ++a) {
      if (t.pairings[a].column != a) {
        return false;
      }
    }
    return true;
  });
}

std::optional<Entries> readEntries(normalize::Queries &queries, Failures &failures, math::ExactExprs &x,
                                   const normalize::Term &comp, const normalize::Env &env, const Fixed &fixed) {
  return Reader(queries, failures, x, comp, env, fixed).read();
}

} // namespace marble::certify
