// Recognizers for exclusive shifts (ExclusiveRead.h): residue guards, translations, and summands that combine them.

#include "ExclusiveRead.h"
#include "Support/PowerOfTwo.h"
#include "marble/Support/Check.h"

#include <algorithm>
#include <utility>
#include <variant>

#include "llvm/ADT/DenseMap.h"

#include "Assembly.h"
#include "Construct/Registers.h"
#include "Saturate/Coefficients.h"
#include "marble/math/Canonical.h"
#include "marble/math/TraversalFrame.h"

namespace marble::select {

using math::ExprId;
using math::FormulaOp;
using math::Integer;
using normalize::Kind;

namespace {

// Whether e is the variable `name` itself: free, with no component path.
bool bare(const math::Formulas &formulas, ExprId e, const std::string &name) {
  const math::Formula &f = math::node(formulas, e);
  return f.op == FormulaOp::variable && f.bound == 0 && f.name == name && f.path.empty();
}

// e's value where e is a closed rational constant that is an integer.
std::optional<Integer> integer(const math::Formulas &formulas, ExprId e) {
  const std::optional<math::Rational> v = saturate::rationalConstant(formulas, e);
  return v && v->is_integer() ? std::optional(v->numerator()) : std::nullopt;
}

// Whether e is [y = x], in either order.
bool diagonal(const math::Formulas &formulas, ExprId e, const std::string &row, const std::string &col) {
  const math::Formula &f = math::node(formulas, e);
  return f.op == FormulaOp::eq && f.args.size() == 2 &&
         ((bare(formulas, f.args[0], row) && bare(formulas, f.args[1], col)) ||
          (bare(formulas, f.args[0], col) && bare(formulas, f.args[1], row)));
}

} // namespace

std::optional<ResidueGuard> residueGuard(const math::Formulas &formulas, ExprId e) {
  const math::Formula &f = math::node(formulas, e);
  if (f.op != FormulaOp::eq || f.args.size() != 2) {
    return std::nullopt;
  }
  for (const auto &[a, c] : {std::pair{f.args[0], f.args[1]}, std::pair{f.args[1], f.args[0]}}) {
    const math::Formula &m = math::node(formulas, a);
    const std::optional<Integer> r = integer(formulas, c);
    if (m.op != FormulaOp::mod || m.args.size() != 2 || !r) {
      continue;
    }
    const math::Formula &v = math::node(formulas, m.args[0]);
    const std::optional<Integer> q = integer(formulas, m.args[1]);
    if (v.op != FormulaOp::variable || v.bound != 0 || !v.path.empty() || !q || *q < Integer(2) ||
        math::popcount(*q) != 1) {
      continue;
    }
    if (*r < Integer(0) || *r >= *q) {
      return std::nullopt;
    }
    return ResidueGuard{.var = v.name, .bits = static_cast<unsigned>(math::trailing_zeros(*q)), .residue = *r};
  }
  return std::nullopt;
}

std::optional<Translation> translation(const math::Formulas &formulas, ExprId e, const std::string &row,
                                       const std::string &col) {
  const math::Formula &f = math::node(formulas, e);
  if (f.op != FormulaOp::eq || f.args.size() != 2) {
    return std::nullopt;
  }
  for (const auto &[a, c] : {std::pair{f.args[0], f.args[1]}, std::pair{f.args[1], f.args[0]}}) {
    const math::Formula &m = math::node(formulas, c);
    if (!bare(formulas, a, row)) {
      continue;
    }
    if (bare(formulas, c, col)) {
      return Translation{.t = Integer(0), .modulus = std::nullopt}; // [y = x]
    }
    if (m.op != FormulaOp::mod || m.args.size() != 2) {
      continue;
    }
    if (bare(formulas, m.args[0], col)) {
      return Translation{.t = Integer(0), .modulus = m.args[1]}; // [y = x mod M]
    }
    const math::Formula &s = math::node(formulas, m.args[0]);
    if ((s.op != FormulaOp::add && s.op != FormulaOp::sub) || s.args.size() != 2) {
      continue;
    }
    const bool first = bare(formulas, s.args[0], col);
    const std::optional<Integer> t = integer(formulas, s.args[first ? 1 : 0]);
    if (!t || (!first && (s.op == FormulaOp::sub || !bare(formulas, s.args[1], col)))) {
      continue;
    }
    return Translation{.t = s.op == FormulaOp::sub ? -*t : *t, .modulus = m.args[1]};
  }
  return std::nullopt;
}

std::optional<GuardedTranslation> guardedTranslation(const saturate::EGraph &graph, const normalize::Terms &terms,
                                                     const math::Formulas &formulas, MatrixType type,
                                                     saturate::ClassId k, std::uint32_t outer) {
  // the comprehensions of a class
  const auto compsOf = [&](saturate::ClassId c) {
    std::vector<normalize::TermId> out;
    for (const saturate::NodeId n : graph.nodes(c)) {
      if (terms.at(graph.node(n).term).kind == Kind::comp && terms.at(graph.node(n).term).type == type) {
        out.push_back(graph.node(n).term);
      }
    }
    return out;
  };
  // splits a comprehension's two brackets into a residue guard on a variable `guardOn` accepts (its column, or either
  // variable of a diagonal D) and a bracket `other` accepts; none otherwise
  const auto pair = [&](const std::vector<ExprId> &brackets, const auto &guardOn,
                        const auto &other) -> std::optional<std::pair<ResidueGuard, ExprId>> {
    for (std::size_t g = 0; brackets.size() == 2 && g < 2; ++g) {
      const std::optional<ResidueGuard> guard = residueGuard(formulas, brackets[g]);
      if (guard && guardOn(guard->var) && other(brackets[1 - g])) {
        return std::pair{*guard, brackets[1 - g]};
      }
    }
    return std::nullopt;
  };
  // Each class is read once and memoized: its guarded translation with the scales below it, or none. Without the memo
  // a chain of classes with two scale nodes each would be read 2^depth times. A failed read that met the path (a
  // cycle) is not memoized, since it depends on the path.
  struct Read {
    std::optional<GuardedTranslation> found;
    bool cyclic = false;
  };
  std::vector<std::uint32_t> path{outer};
  llvm::DenseMap<std::uint32_t, std::optional<GuardedTranslation>> known;
  using ReadFrame = TraversalFrame<saturate::ClassId, Read>; // classes nested at any depth
  const auto read = [&](saturate::ClassId c) -> ReadFrame {
    const std::uint32_t root = graph.find(c).value;
    if (std::ranges::contains(path, root)) {
      co_return Read{.cyclic = true};
    }
    if (const auto it = known.find(root); it != known.end()) {
      co_return Read{.found = it->second};
    }
    path.push_back(root);
    Read out;
    for (const saturate::NodeId n : graph.nodes(c)) {
      const saturate::ENode &node = graph.node(n);
      if (node.kind == Kind::scale) {
        Read below = co_await node.children[0];
        out.cyclic = out.cyclic || below.cyclic;
        if (below.found) {
          below.found->scales.insert(below.found->scales.begin(), terms.at(node.term).formula);
          out.found = std::move(below.found);
        }
      } else if (node.kind == Kind::matmul && node.children.size() == 2) { // T @ D: D on the columns
        for (const normalize::TermId l : compsOf(node.children[0])) {
          const normalize::Term &map = terms.at(l);
          const std::vector<ExprId> lb = conjuncts(formulas, map.formula);
          const std::optional<Translation> shift =
              lb.size() == 1 ? translation(formulas, lb[0], map.row, map.col) : std::nullopt;
          for (const normalize::TermId r : shift ? compsOf(node.children[1]) : std::vector<normalize::TermId>{}) {
            const normalize::Term &d = terms.at(r);
            const auto guard = pair(
                conjuncts(formulas, d.formula), [&](const std::string &v) { return v == d.row || v == d.col; },
                [&](ExprId b) { return diagonal(formulas, b, d.row, d.col); });
            if (guard && !out.found) {
              out.found = GuardedTranslation{
                  .bits = guard->first.bits, .residue = guard->first.residue, .translation = *shift, .comp = l};
            }
          }
        }
      } else if (node.kind == Kind::comp && terms.at(node.term).type == type) { // both brackets; guard on column x
        const normalize::Term &t = terms.at(node.term);
        std::optional<Translation> shift;
        const auto guard = pair(
            conjuncts(formulas, t.formula), [&](const std::string &v) { return v == t.col; },
            [&](ExprId b) { return (shift = translation(formulas, b, t.row, t.col)).has_value(); });
        if (guard) {
          out.found = GuardedTranslation{
              .bits = guard->first.bits, .residue = guard->first.residue, .translation = *shift, .comp = node.term};
        }
      }
      if (out.found) {
        break;
      }
    }
    path.pop_back();
    if (out.found || !out.cyclic) {
      known.try_emplace(root, out.found);
    }
    co_return out;
  };
  return ReadFrame::run(k, read).found;
}

mlir::FailureOr<bool> onTheExtent(normalize::Queries &queries, const GuardedTranslation &r, math::PolyId extent) {
  math::Context &ctx = queries.context();
  if (r.translation.modulus) { // M must be the extent ([y = x] has none: the identity fits any extent)
    mlir::FailureOr<math::PolyId> modulus =
        queries.answered(math::canonical(ctx, queries.formulas(), *r.translation.modulus));
    MARBLE_CHECK_OK(modulus);
    MARBLE_CHECK(same, queries.answered(ctx.sub(*modulus, extent)));
    if (ctx.constant_value(*same) != math::Rational(0)) {
      return false;
    }
  }
  const std::optional<std::variant<Integer, math::PolyId>> p = compiler::exponentOfTwo(ctx, extent);
  if (!p) {
    return false;
  }
  if (std::holds_alternative<Integer>(*p)) {
    return std::get<Integer>(*p) >= Integer(static_cast<std::int64_t>(r.bits));
  }
  MARBLE_CHECK(past, queries.answered(ctx.sub(std::get<math::PolyId>(*p),
                                              ctx.constant(math::Rational(static_cast<std::int64_t>(r.bits))))));
  return queries.decidedNonnegative(queries.terms().at(r.comp), {}, *past);
}

} // namespace marble::select
