// The σ₁ certificate's entry bound (Certifier.h): σ₁ ≥ |M[p, q]| for every row p and column q, read at the positions
// of a comprehension of the class where an entry is nonzero by its form. Along a pin [row == f(col)] or
// [col == g(row)] among its factors, the support is the pin's graph and the entries are its weight on that line,
// valued where the line meets the matrix's edge (a shift's (1, 0), a diagonal's first and last); with no pin, at the
// corners, each side's components all at their first value or all at their last. The formula is valued with its
// variables put there as exact operations, so an entry that grows with a parameter (−(σ²N² + r), as N²) gives a bound
// that grows with it.

#include <algorithm>
#include <format>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "Certify/Certifier.h"
#include "Normalize/Build.h"
#include "marble/math/Affine.h"
#include "marble/math/Canonical.h"
#include "marble/math/CompactScalar.h"
#include "marble/math/CompactViews.h"
#include "marble/math/Decide.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::certify {
namespace {

// The substitutions that put `variable`'s components (over `shape`'s axes) at their first value or at their last.
std::optional<std::vector<math::Substitution>> corner(normalize::FormulaBuilder &build, const std::string &variable,
                                                      ShapeType shape, bool last) {
  const llvm::ArrayRef<math::ExprId> sizes = shape.getSizes();
  std::vector<math::Substitution> out;
  for (std::size_t j = 0; j < sizes.size(); ++j) {
    mlir::FailureOr<math::ExprId> zero = build.integer(0);
    mlir::FailureOr<math::ExprId> minusOne = build.integer(-1);
    if (mlir::failed(zero) || mlir::failed(minusOne)) {
      return std::nullopt;
    }
    mlir::FailureOr<math::ExprId> at = last ? build.sum({sizes[j], *minusOne}) : *zero;
    if (mlir::failed(at)) {
      return std::nullopt;
    }
    out.push_back(math::Substitution{.name = variable,
                                     .path = sizes.size() == 1 ? std::vector<std::uint32_t>{}
                                                               : std::vector{static_cast<std::uint32_t>(j + 1)},
                                     .image = *at});
  }
  return out;
}

// A comparison's truth where its sides, formulas in the parameters alone (the corner's), decide it: a side compared
// with itself, as written (a tuple's too: [(0, 0) == (0, 0)] is 1) or by its canonical form (one size on both sides:
// the last row's [i = j] reads [2^n − 1 = 2^n − 1], which must fold to 1 so the entry is α and pins σ₁); two numbers;
// or their difference's sign on the domain, an integer's (comparisons are of Indices), by the decider: a − b ≥ 1,
// b − a ≥ 1, or both a − b ≥ 0 and b − a ≥ 0. The decider needs no value at a target, where a corner's
// [2^b − 1 = 0 + 1] would build 2^b past the bits; [0 < 2^(n − 1)] is 1 for n ≥ 1. Otherwise a side with no canonical
// form (another tuple's, a budget's) decides nothing. An error of the decider's algebra that is no refusal is the
// certificate's own (Failures), not undecided.
std::optional<bool> compared(const normalize::Queries &queries, Failures &failures, const math::Formula &node) {
  using math::FormulaOp;
  math::Context &ctx = queries.context();
  const auto signOf = [&](math::ExprId left, math::ExprId right) -> std::optional<int> {
    if (left == right) {
      return 0;
    }
    const std::expected<math::PolyId, math::Error> a = math::canonical(ctx, queries.formulas(), left);
    const std::expected<math::PolyId, math::Error> b = math::canonical(ctx, queries.formulas(), right);
    if (!a || !b) {
      return std::nullopt;
    }
    const std::optional<math::Rational> va = ctx.constant_value(*a);
    const std::optional<math::Rational> vb = ctx.constant_value(*b);
    if (*a == *b) {
      return 0;
    }
    if (va && vb) {
      return *va < *vb ? -1 : *vb < *va ? 1 : 0;
    }
    if (ctx.sort(*a) != math::Sort::index || ctx.sort(*b) != math::Sort::index) {
      return std::nullopt;
    }
    if (const auto after = failures.keep(math::affine_difference_nonnegative(ctx, *a, *b, -1));
        after && *after && **after) {
      return 1;
    }
    if (const auto before = failures.keep(math::affine_difference_nonnegative(ctx, *b, *a, -1));
        before && *before && **before) {
      return -1;
    }
    const auto proved = [&](math::PolyId x, std::int64_t shift) { // x + shift ≥ 0 everywhere
      const std::optional<math::PolyId> moved = failures.keep(ctx.add(x, ctx.constant(math::Rational(shift))));
      const std::optional<math::Tri> holds = moved ? failures.keep(math::nonneg(ctx, *moved)) : std::nullopt;
      return holds && *holds == math::Tri::true_;
    };
    const std::optional<math::PolyId> d = failures.keep(ctx.sub(*a, *b));
    const std::optional<math::PolyId> back = failures.keep(ctx.sub(*b, *a));
    if (!d || !back) {
      return std::nullopt;
    }
    return proved(*d, -1)                      ? std::optional(1)
           : proved(*back, -1)                 ? std::optional(-1)
           : proved(*d, 0) && proved(*back, 0) ? std::optional(0)
                                               : std::nullopt;
  };
  const FormulaOp op = node.op;
  if (op == FormulaOp::eq || op == FormulaOp::ne) {
    // A single unequal component decides a tuple comparison. Keep index powers symbolic in each component,
    // just as in a scalar comparison, even if another component cannot be decided.
    std::vector<std::pair<math::ExprId, math::ExprId>> pending{{node.args[0], node.args[1]}};
    std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
    bool allEqual = true;
    while (!pending.empty()) {
      const auto [left, right] = pending.back();
      pending.pop_back();
      if (left == right || !seen.emplace(left.value(), right.value()).second) {
        continue;
      }
      if (const auto components = math::pair_tuple_components(queries.formulas(), left, right)) {
        pending.insert(pending.end(), components->begin(), components->end());
      } else if (const auto sign = signOf(left, right)) {
        if (*sign != 0) {
          return op == FormulaOp::ne;
        }
      } else {
        allEqual = false;
      }
    }
    return allEqual ? std::optional(op == FormulaOp::eq) : std::nullopt;
  }
  const std::optional<int> sign = signOf(node.args[0], node.args[1]);
  if (!sign) {
    return std::nullopt;
  }
  return op == FormulaOp::lt   ? *sign < 0
         : op == FormulaOp::le ? *sign <= 0
         : op == FormulaOp::gt ? *sign > 0
                               : *sign >= 0;
}

// A bracket's truth where it is decided: a comparison's by compared, a connective's by its operands' (not b's is b's
// negation; and is false where an operand is, true where both are; or the reverse). A bracket that reads a binder's
// variable is not decided here. Each node once, in `memo`.
// truth's step on the shared frames: connectives nested at any depth.
Traversal<std::optional<bool>> truthStep(const normalize::Queries &queries, Failures &failures, math::ExprId f,
                                         std::map<std::uint32_t, std::optional<bool>> &memo) {
  using math::FormulaOp;
  if (const auto found = memo.find(f.value()); found != memo.end()) {
    co_return found->second;
  }
  const math::Formula &node = math::node(queries.formulas(), f);
  std::optional<bool> out;
  if (math::free_bound(queries.formulas(), f) != 0 || !math::is_bracket(node.op)) {
    out = std::nullopt;
  } else if (node.op == FormulaOp::logical_not) {
    const std::optional<bool> b = (co_await marble::visit(truthStep, queries, failures, node.args[0], memo));
    out = b ? std::optional(!*b) : std::nullopt;
  } else if (node.op == FormulaOp::logical_and || node.op == FormulaOp::logical_or) {
    const bool absorbing = node.op == FormulaOp::logical_or; // or's true, and's false
    const std::optional<bool> b = (co_await marble::visit(truthStep, queries, failures, node.args[0], memo));
    const std::optional<bool> c = (co_await marble::visit(truthStep, queries, failures, node.args[1], memo));
    out = b == absorbing || c == absorbing ? std::optional(absorbing)
          : b && c                         ? std::optional(!absorbing)
                                           : std::nullopt;
  } else if (node.args.size() == 2) {
    out = compared(queries, failures, node);
  }
  memo.emplace(f.value(), out);
  co_return out;
}

std::optional<bool> truth(const normalize::Queries &queries, Failures &failures, math::ExprId f,
                          std::map<std::uint32_t, std::optional<bool>> &memo) {
  return Traversal<std::optional<bool>>::run(marble::visit(truthStep, queries, failures, f, memo));
}

// e with each decided bracket made its value (a corner puts integers where the variables were: [0 == 0 + 1] is 0), and
// its units left out, so that exact operations, not one opaque scalar, carry the entry (and growth reads it). A bracket
// is an operand of a connective, or an if's condition, where only a bracket goes: there a decided one decides the
// connective, or leaves it its other operand ([b and true] is b), or the if its branch, and no number takes a
// bracket's place, since that formula would be refused and the entry with it (a corner of [not 0 = N − 1] / (N − 1)).
// A bracket that reads a binder's variable is left as written, with its operands.
std::optional<math::ExprId> folded(const normalize::Queries &queries, normalize::FormulaBuilder &build,
                                   Failures &failures, math::ExprId e) {
  using math::FormulaOp;
  math::Formulas &formulas = queries.formulas();
  const math::Budget &budget = queries.dialect().getBudget();
  std::map<std::uint32_t, std::optional<bool>> memo;
  std::vector<std::pair<math::ExprId, math::ExprId>> images;
  std::set<std::uint32_t> seen;
  std::vector<math::ExprId> todo{e};
  while (!todo.empty()) { // each node once
    const math::ExprId f = todo.back();
    todo.pop_back();
    if (!seen.insert(f.value()).second) {
      continue;
    }
    const math::Formula node = math::node(formulas, f);
    std::vector<math::ExprId> next = node.args;
    const bool closed = math::free_bound(formulas, f) == 0;
    if (math::is_bracket(node.op) && !closed) {
      continue;
    }
    if (const std::optional<bool> holds = truth(queries, failures, f, memo)) {
      mlir::FailureOr<math::ExprId> value =
          build.formula({.op = FormulaOp::rational, .number = math::Rational(*holds ? 1 : 0)});
      if (mlir::failed(value)) {
        return std::nullopt;
      }
      images.emplace_back(f, *value);
      continue;
    }
    if (node.op == FormulaOp::logical_and || node.op == FormulaOp::logical_or) {
      const bool unit = node.op == FormulaOp::logical_and; // and's true, or's false: the other operand stays
      for (std::size_t k = 0; k < 2; ++k) {
        if (truth(queries, failures, node.args[k], memo) == unit) {
          images.emplace_back(f, node.args[1 - k]);
          next = {node.args[1 - k]};
          break;
        }
      }
    } else if (node.op == FormulaOp::conditional) {
      if (const std::optional<bool> holds = truth(queries, failures, node.args[0], memo); holds && closed) {
        const auto branch = node.args[*holds ? 1 : 2];
        mlir::FailureOr<math::ExprId> value = branch;
        if (math::sort(formulas, branch) == math::Sort::index) {
          // The conditional promotes its chosen branch to a scalar.
          const auto one = build.formula({.op = FormulaOp::rational, .number = math::Rational(1)});
          if (mlir::failed(one)) {
            return std::nullopt;
          }
          value = build.product({branch, *one});
          if (mlir::failed(value)) {
            return std::nullopt;
          }
        }
        images.emplace_back(f, *value);
        next = {branch};
      } else if (holds) {
        next = {node.args[1], node.args[2]}; // a binder's if keeps its condition, decided, as written
      }
    }
    todo.insert(todo.end(), next.begin(), next.end());
  }
  if (images.empty()) {
    return e;
  }
  const std::expected<math::ExprId, math::Error> replaced = math::replace(formulas, e, images, budget);
  const std::expected<math::ExprId, math::Error> out =
      replaced ? math::pruned(formulas, *replaced, budget)
               : std::expected<math::ExprId, math::Error>(std::unexpected(replaced.error()));
  return out ? std::optional(*out) : std::nullopt;
}

// Whether 0 <= e <= size − 1 is proved at every point of the domain, e and size formulas in the parameters alone. A
// canonical form refused (a budget's) is not proved, and the position is not read, as folded leaves a comparison
// it cannot read as written: an entry bound is optional, and the corners and the other rules remain.
bool inside(const normalize::Queries &queries, normalize::FormulaBuilder &build, math::ExprId e, math::ExprId size) {
  math::Context &ctx = queries.context();
  math::Formulas &formulas = queries.formulas();
  mlir::FailureOr<math::ExprId> minusOne = build.integer(-1);
  mlir::FailureOr<math::ExprId> negated = mlir::succeeded(minusOne) ? build.product({*minusOne, e}) : minusOne;
  mlir::FailureOr<math::ExprId> room = mlir::succeeded(negated) ? build.sum({size, *minusOne, *negated}) : negated;
  if (mlir::failed(room)) {
    return false;
  }
  for (const math::ExprId x : {e, *room}) {
    if (!math::free_variables(formulas, x).empty()) {
      return false;
    }
    const std::expected<math::PolyId, math::Error> p = math::canonical(ctx, formulas, x);
    const std::expected<math::Tri, math::Error> sign = p ? math::nonneg(ctx, *p) : std::unexpected(p.error());
    if (!sign || *sign != math::Tri::true_) {
      return false;
    }
  }
  return true;
}

// A position whose entry bounds σ₁ below, and its name in the bound's rule.
struct Position {
  std::vector<math::Substitution> at;
  std::string where;
};

// The positions along a pin `side` == f, side one variable and f a formula of the other (`along`, over one axis each):
// where the line meets the edge, the other variable at its first and last value (side = f there), and, where f is
// along ± b, the side at its first and last value (along solved); each kept where both lie in the matrix on the whole
// domain, so that it is an entry.
void line(normalize::Queries &queries, normalize::FormulaBuilder &build, const std::string &side, math::ExprId sideSize,
          const std::string &along, math::ExprId alongSize, math::ExprId f, bool sideIsRow,
          std::vector<Position> &out) {
  math::Formulas &formulas = queries.formulas();
  const math::Budget &budget = queries.dialect().getBudget();
  mlir::FailureOr<math::ExprId> zero = build.integer(0);
  mlir::FailureOr<math::ExprId> one = build.integer(1);
  mlir::FailureOr<math::ExprId> minusOne = build.integer(-1);
  mlir::FailureOr<math::ExprId> alongLast = mlir::succeeded(minusOne) ? build.sum({alongSize, *minusOne}) : minusOne;
  mlir::FailureOr<math::ExprId> sideLast = mlir::succeeded(minusOne) ? build.sum({sideSize, *minusOne}) : minusOne;
  if (mlir::failed(zero) || mlir::failed(one) || mlir::failed(alongLast) || mlir::failed(sideLast)) {
    return;
  }
  const auto at_along = [&](math::ExprId value) -> std::optional<math::ExprId> { // f with `along` at value
    const std::vector<math::Substitution> put{{.name = along, .path = {}, .image = value}};
    const std::expected<math::ExprId, math::Error> image = math::substitute(formulas, f, put, budget);
    return image ? std::optional(*image) : std::nullopt;
  };
  const auto keep = [&](math::ExprId sideAt, math::ExprId alongAt, std::string where) {
    if (!inside(queries, build, sideAt, sideSize) || !inside(queries, build, alongAt, alongSize)) {
      return;
    }
    const math::Substitution s{.name = side, .path = {}, .image = sideAt};
    const math::Substitution a{.name = along, .path = {}, .image = alongAt};
    out.push_back(Position{.at = sideIsRow ? std::vector{s, a} : std::vector{a, s}, .where = std::move(where)});
  };
  const char *alongName = sideIsRow ? "column" : "row";
  const char *sideName = sideIsRow ? "row" : "column";
  for (const bool last : {false, true}) {
    const math::ExprId value = last ? *alongLast : *zero;
    if (const std::optional<math::ExprId> image = at_along(value)) {
      keep(*image, value, std::format("its entry on its pin at the {} {}", last ? "last" : "first", alongName));
    }
  }
  // f = s·along + b with s = ±1: along = s·(side − b) at the side's first and last value
  const std::optional<math::ExprId> b = at_along(*zero);
  const std::optional<math::ExprId> f1 = at_along(*one);
  if (!b || !f1) {
    return;
  }
  mlir::FailureOr<math::ExprId> negB = build.product({*minusOne, *b});
  mlir::FailureOr<math::ExprId> slopeE = mlir::succeeded(negB) ? build.sum({*f1, *negB}) : negB;
  if (mlir::failed(slopeE)) {
    return;
  }
  math::Context &ctx = queries.context();
  const std::expected<math::PolyId, math::Error> slopeP = math::canonical(ctx, formulas, *slopeE);
  const std::optional<math::Rational> slope = slopeP ? ctx.constant_value(*slopeP) : std::nullopt;
  if (!slope || (*slope != math::Rational(1) && *slope != math::Rational(-1))) {
    return;
  }
  mlir::FailureOr<math::ExprId> variable = build.variable(along);
  mlir::FailureOr<math::ExprId> signed_ =
      mlir::succeeded(variable) ? build.product({*slope == math::Rational(1) ? *one : *minusOne, *variable}) : variable;
  mlir::FailureOr<math::ExprId> linear = mlir::succeeded(signed_) ? build.sum({*signed_, *b}) : signed_;
  if (mlir::failed(linear)) {
    return;
  }
  const std::expected<bool, math::Error> isLinear = math::equal(ctx, formulas, f, *linear);
  if (!isLinear || !*isLinear) {
    return;
  }
  for (const bool last : {false, true}) {
    const math::ExprId sideAt = last ? *sideLast : *zero;
    mlir::FailureOr<math::ExprId> diff = build.sum({sideAt, *negB}); // side − b
    mlir::FailureOr<math::ExprId> alongAt =
        mlir::succeeded(diff) ? (*slope == math::Rational(1) ? diff : build.product({*minusOne, *diff})) : diff;
    if (mlir::succeeded(alongAt)) {
      keep(sideAt, *alongAt, std::format("its entry on its pin at the {} {}", last ? "last" : "first", sideName));
    }
  }
}

// The positions whose entries the bound reads: along each pin of the formula, on one axis each side, and the corners.
// A pin is Queries::pinOn's, the one reader of [v = image]: an image that is no integer by its form pins no point
// ([i = j + 1/2] holds nowhere, so reading it as a line would value an entry that is not there). The corners stay
// beside the pins' positions, as a pin's may all be unproved inside the matrix ([i = j·j]·(j + 2) at N = 2: its corner
// (0, 0) is σ₁).
std::vector<Position> positions(normalize::Queries &queries, normalize::FormulaBuilder &build,
                                const normalize::Term &term) {
  math::Formulas &formulas = queries.formulas();
  std::vector<Position> out;
  const llvm::ArrayRef<math::ExprId> rows = term.type.getRows().getSizes();
  const llvm::ArrayRef<math::ExprId> cols = term.type.getCols().getSizes();
  if (rows.size() == 1 && cols.size() == 1) {
    const std::expected<std::vector<math::ExprId>, math::Error> parts =
        math::compact_factors(queries.context(), formulas, term.formula);
    for (const math::ExprId part : parts ? *parts : std::vector<math::ExprId>{}) {
      for (const bool rowSide : {true, false}) {
        const std::string &side = rowSide ? term.row : term.col;
        const std::optional<normalize::Queries::Pin> pin = queries.pinOn(part, side, 1);
        if (!pin || std::ranges::contains(math::free_variables(formulas, pin->image), side)) {
          continue;
        }
        line(queries, build, side, rowSide ? rows[0] : cols[0], rowSide ? term.col : term.row,
             rowSide ? cols[0] : rows[0], pin->image, rowSide, out);
      }
    }
  }
  for (const bool rowLast : {false, true}) {
    for (const bool colLast : {false, true}) {
      std::optional<std::vector<math::Substitution>> r = corner(build, term.row, term.type.getRows(), rowLast);
      std::optional<std::vector<math::Substitution>> c = corner(build, term.col, term.type.getCols(), colLast);
      if (!r || !c) {
        return out;
      }
      r->insert(r->end(), c->begin(), c->end());
      out.push_back(Position{.at = *std::move(r),
                             .where = std::format("its entry at the {} row and the {} column",
                                                  rowLast ? "last" : "first", colLast ? "last" : "first")});
    }
  }
  return out;
}
std::vector<Bound> cornerBounds(normalize::Queries &queries, normalize::FormulaBuilder &build, math::ExactExprs &exact,
                                Failures &failures, const normalize::Term &term) {
  math::Formulas &formulas = queries.formulas();
  std::set<std::uint32_t> seen; // a position two readings find
  std::vector<Bound> bounds;
  for (const Position &position : positions(queries, build, term)) {
    const std::expected<math::ExprId, math::Error> at =
        math::substitute(formulas, term.formula, position.at, queries.dialect().getBudget());
    if (!at || !math::free_variables(formulas, *at).empty()) {
      continue; // a family's index, which no position fixes
    }
    const std::optional<math::ExprId> value = folded(queries, build, failures, *at);
    if (!value || !seen.insert(value->value()).second) {
      continue;
    }
    bounds.push_back({.value = exact.abs(math::factored_scalar(exact, *value)), .rule = position.where, .from = {}});
  }
  return bounds;
}

} // namespace

void CertifierMemos::prepareCorners(select::Selector &selector, math::ExactExprs &exact) {
  normalize::Queries &queries = selector.queries();
  normalize::FormulaBuilder build(queries);
  auto &prepared = cornerBounds.emplace();
  const auto &graph = selector.graph();
  for (const auto cls : graph.classes()) {
    if (!queries.context().spend_ops(math::SaturatingCount(kLookupOps), "reading the classes' corner entries")) {
      return;
    }
    for (const auto node : graph.nodes(cls)) {
      if (!queries.context().spend_ops(math::SaturatingCount(kLookupOps), "looking up a comprehension")) {
        return;
      }
      const auto &member = graph.node(node);
      if (member.kind == normalize::Kind::comp) {
        prepared.try_emplace(cls.value,
                             certify::cornerBounds(queries, build, exact, failures, queries.terms().at(member.term)));
        break;
      }
    }
  }
}

void Certifier::entries(saturate::ClassId c, Facts &out) {
  const saturate::EGraph &graph = selector_.graph();
  normalize::Queries &queries = selector_.queries();
  for (const saturate::NodeId n : graph.nodes(c)) {
    const saturate::ENode &e = graph.node(n);
    if (e.kind != normalize::Kind::comp) {
      continue;
    }
    const normalize::Term &term = queries.terms().at(e.term);
    if (readEntryMass(term, e.scope, out)) {
      return;
    }
    if (cornerBounds_) {
      if (const auto found = cornerBounds_->find(selector_.canonical(c)); found != cornerBounds_->end()) {
        out.lo.insert(out.lo.end(), found->second.begin(), found->second.end());
      }
      return;
    }
    normalize::FormulaBuilder build(queries);
    auto bounds = cornerBounds(queries, build, x_, failures_, term);
    out.lo.insert(out.lo.end(), std::make_move_iterator(bounds.begin()), std::make_move_iterator(bounds.end()));
    return; // one comprehension: the class's matrix's entries
  }
}

} // namespace marble::certify
