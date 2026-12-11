// Reads a comprehension as an operator on the few qubits it names (AnchoredEntry.h): its entry is expanded into terms,
// each a product of closed scalars, bits of j at positions (as indicators and as signs (−1)^bit), and one pin
// [i = j xor 1<<p xor …] or digit map.

#include "Construct/AnchoredEntry.h"
#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

using math::ExprId;
using math::Formula;
using math::FormulaOp;

EntryReader::Read EntryReader::multiply(const EntryTerms &a, const EntryTerms &b) const {
  EntryTerms out;
  for (const EntryTerm &s : a) {
    for (const EntryTerm &t : b) {
      if (!cx_.permitsNodes(math::SaturatingCount(out.size()) + 1, "anchored entry")) {
        return decline();
      }
      EntryTerm m = s;
      if (!cx_.permitsNodes(math::SaturatingCount(s.conds.size()) + s.signs.size() + s.prefixes.size() +
                                t.conds.size() + t.signs.size() + t.prefixes.size(),
                            "anchored entry")) {
        return decline(); // a product of shared factors doubles at each level
      }
      m.coef = multiplyUnlessOne(x_, s.coef, t.coef);
      m.conds.insert(m.conds.end(), t.conds.begin(), t.conds.end());
      m.signs.insert(m.signs.end(), t.signs.begin(), t.signs.end());
      m.prefixes.insert(m.prefixes.end(), t.prefixes.begin(), t.prefixes.end());
      if (s.digit || t.digit) {
        if ((s.digit && t.digit) || s.pin || t.pin) {
          return decline(); // two maps of i, or a map and a flip: not composed here
        }
        m.digit = s.digit ? s.digit : t.digit;
      }
      if (t.pin) {
        if (m.pin) { // two pins: equal masks (padded to the longer window), else the product is 0
          std::vector<bool> p = *m.pin;
          std::vector<bool> q = *t.pin;
          p.resize(std::max(p.size(), q.size()), false);
          q.resize(p.size(), false);
          if (p != q) {
            continue;
          }
          m.pin = p;
        } else {
          m.pin = t.pin;
        }
      }
      out.push_back(std::move(m));
    }
  }
  return std::optional(std::move(out));
}

Traversal<EntryReader::Read> EntryReader::productStep(const std::vector<ExprId> &factors) {
  EntryTerms all{unit()};
  for (const ExprId f : factors) {
    Read t = (co_await marble::visit(&EntryReader::termsStep, this, f));
    if (mlir::failed(t) || !t->has_value()) {
      co_return t;
    }
    Read next = multiply(all, **t);
    if (mlir::failed(next) || !next->has_value()) {
      co_return next;
    }
    all = std::move(**next);
  }
  co_return std::optional(std::move(all));
}

// [i = j xor …], [i = j], [bit = c]
EntryReader::Read EntryReader::bracket(const Formula &node) {
  for (std::size_t k = 0; k < 2; ++k) {
    const Formula &lhs = math::node(formulas(), node.args[k]);
    if (lhs.op == FormulaOp::variable && lhs.name == comp_.row && lhs.path.empty() && lhs.bound == 0) {
      MARBLE_CHECK(m, mask(node.args[1 - k]));
      if (!m->has_value()) {
        MARBLE_CHECK(digit, digitMap(node.args[1 - k]));
        if (!digit->has_value()) {
          return decline();
        }
        EntryTerm t = unit();
        t.digit = **digit;
        return single(std::move(t));
      }
      EntryTerm t = unit();
      t.pin = **m;
      return single(std::move(t));
    }
    const Formula &literal = math::node(formulas(), node.args[1 - k]);
    if (literal.op == FormulaOp::integer && (literal.number.is_zero() || literal.number == math::Rational(1))) {
      MARBLE_CHECK(p, bitPosition(node.args[k]));
      if (p->has_value()) {
        EntryTerm t = unit();
        t.conds.emplace_back(**p, !literal.number.is_zero());
        return single(std::move(t));
      }
    }
  }
  return decline();
}

// (−1)^e with e a bit, the parity of the qubits below a position, a closed part, or sums of them
EntryReader::Read EntryReader::sign(const Formula &node) {
  const math::Formula &base = math::node(formulas(), node.args[0]);
  if (base.op != FormulaOp::integer || base.number != math::Rational(-1)) {
    return decline();
  }
  const Formula &e = math::node(formulas(), node.args[1]);
  const std::vector<ExprId> parts = e.op == FormulaOp::add ? e.args : std::vector<ExprId>{node.args[1]};
  EntryTerm t = unit();
  std::vector<ExprId> rest;
  for (const ExprId part : parts) {
    if (closed(part)) {
      rest.push_back(part);
      continue;
    }
    MARBLE_CHECK(b, bitPosition(part));
    if (b->has_value()) {
      t.signs.push_back(**b);
      continue;
    }
    MARBLE_CHECK(pre, prefix(part));
    if (!pre->has_value()) {
      return decline();
    }
    t.prefixes.push_back(**pre);
  }
  if (!rest.empty()) {
    std::optional<ExprId> sum = cx_.build.sum(rest);
    std::optional<math::PolyId> poly = sum ? cx_.queries.canonicalIn(comp_, env_, *sum) : std::optional<math::PolyId>();
    if (!poly) {
      return mlir::failure();
    }
    t.coef = x_.pow(number(-1), x_.size(*poly));
  }
  return single(std::move(t));
}

EntryReader::Read EntryReader::terms(ExprId e) {
  return Traversal<EntryReader::Read>::run(marble::visit(&EntryReader::termsStep, this, e));
}

Traversal<EntryReader::Read> EntryReader::termsStep(ExprId e) {
  if (closed(e)) {
    EntryTerm t = unit();
    t.coef = x_.scalar(e);
    co_return single(std::move(t));
  }
  const Formula &node = math::node(formulas(), e);
  if (node.op == FormulaOp::mul) {
    co_return (co_await marble::visit(&EntryReader::productStep, this, node.args));
  }
  if (node.op == FormulaOp::add) {
    EntryTerms out;
    for (const ExprId a : node.args) {
      Read t = (co_await marble::visit(&EntryReader::termsStep, this, a));
      if (mlir::failed(t) || !t->has_value()) {
        co_return t;
      }
      if (!cx_.permitsNodes(math::SaturatingCount(out.size()) + (**t).size(), "anchored entry")) {
        co_return decline(); // a sum of shared summands doubles at each level
      }
      out.insert(out.end(), (**t).begin(), (**t).end());
    }
    co_return std::optional(std::move(out));
  }
  if (node.op == FormulaOp::eq) {
    co_return bracket(node);
  }
  if (node.op == FormulaOp::pow) {
    co_return sign(node);
  }
  mlir::FailureOr<std::optional<std::size_t>> b = bitPosition(e); // a bit as a number: the indicator [bit = 1]
  MARBLE_CO_CHECK_OK(b);
  if (b->has_value()) {
    EntryTerm t = unit();
    t.conds.emplace_back(**b, true);
    co_return single(std::move(t));
  }
  if (!math::is_defined(node.op)) {
    co_return decline();
  }
  std::optional<ExprId> unfolded = cx_.queries.answered(math::unfold(cx_.queries.formulas(), e));
  if (!unfolded) {
    co_return mlir::failure();
  }
  co_return (co_await marble::visit(&EntryReader::termsStep, this, *unfolded));
}

mlir::FailureOr<std::optional<Factor>> EntryReader::read(ExprId entry) {
  Read all = terms(entry);
  if (mlir::failed(all) || !all->has_value()) {
    MARBLE_CHECK_OK(all);
    return std::optional<Factor>();
  }
  // a position met after a term was read widens its pin
  for (EntryTerm &t : **all) {
    if (t.pin) {
      t.pin->resize(anchors_.size(), false);
    }
  }
  return window(**all);
}

mlir::FailureOr<std::optional<Factor>> readEntry(MatchContext &cx, const normalize::Term &comp,
                                                 const normalize::Env &env, ExprId entry, const Scope &scope,
                                                 math::PolyId width) {
  mlir::FailureOr<std::optional<Factor>> straight = EntryReader(cx, comp, env, scope, width).read(entry);
  if (mlir::failed(straight) || straight->has_value()) {
    return straight;
  }
  // a transposed comprehension (an adjoint: the bits read from the row variable, the column pinned) is the standard
  // form with the roles of i and j swapped, its core transposed
  normalize::Term swapped = comp;
  std::swap(swapped.row, swapped.col);
  mlir::FailureOr<std::optional<Factor>> flipped = EntryReader(cx, swapped, env, scope, width).read(entry);
  if (mlir::failed(flipped) || !flipped->has_value()) {
    return flipped;
  }
  if (auto *local = std::get_if<Local>(&**flipped)) {
    for (std::size_t r = 0; r < local->core.size(); ++r) {
      for (std::size_t c = r + 1; c < local->core.size(); ++c) {
        std::swap(local->core[r][c], local->core[c][r]);
      }
    }
  }
  return flipped;
}

} // namespace marble::construct
