// The terms of an anchored family read as monomials (Anchored.h): sums, scales, adds and products distributed, each
// comprehension an operator on the qubits at its anchors, the scalar sum that is a comprehension's body a family
// index of its own.

#include "marble/Support/Check.h"
#include <algorithm>
#include <ranges>

#include "Construct/AnchoredWalker.h"
#include "Construct/AnchoredWeight.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

using detail::Read;
using detail::Walker;

using math::ExprId;
using math::FormulaOp;
using normalize::Kind;
using normalize::TermId;

Traversal<Read> Walker::kronStep(const normalize::Term &t, const normalize::Env &env) {
  normalize::Terms &terms = cx_.queries.terms();
  math::Context &ctx = cx_.queries.context();
  const std::size_t count = t.operands.size();
  std::vector<math::PolyId> widths;
  for (const TermId operand : t.operands) {
    const normalize::Term &o = terms.at(operand);
    if (o.type.getRows() != o.type.getCols()) {
      co_return decline();
    }
    MARBLE_CO_CHECK(w, systemWidth(cx_, o.type.getRows()));
    if (!w->has_value()) {
      co_return decline();
    }
    widths.push_back(**w);
  }
  std::vector<Read> parts;
  math::PolyId above = ctx.constant(math::Rational(0)); // the qubits of the operands after this one
  std::vector<math::PolyId> offsets(count);
  for (std::size_t k = count; k-- > 0;) {
    offsets[k] = above;
    const std::optional<math::PolyId> next = cx_.queries.answered(ctx.add(above, widths[k]));
    if (!next) {
      co_return mlir::failure();
    }
    above = *next;
  }
  for (std::size_t k = 0; k < count; ++k) {
    Read part =
        (co_await marble::visit(&Walker::termStep, this, t.operands[k], normalize::operandEnv(terms, t, env, k)));
    if (mlir::failed(part) || !part->has_value()) {
      co_return part;
    }
    const bool lowest = ctx.constant_value(offsets[k]) == math::Rational(0);
    for (Monomial &m : **part) {
      fuseEarlierQubitSigns(cx_, m); // the operand's own pairs of signs cancel before the operand is moved
      for (Factor &f : m.factors) {
        if (std::holds_alternative<Tail>(f)) {
          if (!lowest) {
            co_return decline();
          }
          continue;
        }
        // an earlier-qubit sign below an anchor stops at the operand's own qubits: in an operand that is not the
        // lowest, the operator is the sign of the operand's register alone, which no one sign of the product's is
        if (std::get<Local>(f).earlierQubitSign && !lowest) {
          co_return decline();
        }
        for (Anchor &a : std::get<Local>(f).anchors) {
          const std::optional<math::PolyId> moved = cx_.queries.answered(ctx.add(a.base, offsets[k]));
          if (!moved) {
            co_return mlir::failure();
          }
          a.base = *moved;
        }
      }
    }
    parts.push_back(std::move(part));
  }
  co_return product(parts);
}

Read Walker::product(const std::vector<Read> &operands) const {
  std::vector<Monomial> all{Monomial{.comp = {}, .slots = {}, .coef = x_.number(math::Rational(1)), .factors = {}}};
  for (const Read &r : operands) {
    std::vector<Monomial> next;
    for (const Monomial &a : all) {
      for (const Monomial &b : **r) {
        if (!cx_.permitsNodes(greater(math::SaturatingCount(next.size()) + 1,
                                      math::SaturatingCount(a.factors.size()) + b.factors.size()),
                              "anchored expansion")) {
          return decline(); // more monomials, or a monomial of more factors (shared operands), than the budget
        }
        Monomial m = a;
        m.comp = b.comp;
        m.slots.insert(m.slots.end(), b.slots.begin(), b.slots.end());
        m.coef = x_.mul(a.coef, b.coef);
        m.weight = a.weight;
        if (b.weight && !weigh(cx_, m, *b.weight)) {
          return decline(); // one name read at two indices
        }
        m.factors.insert(m.factors.end(), b.factors.begin(), b.factors.end());
        next.push_back(std::move(m));
      }
    }
    all = std::move(next);
  }
  return std::optional(std::move(all));
}

mlir::FailureOr<std::optional<std::pair<Weight, math::ExprId>>> Walker::splitWeight(math::ExprId f) {
  using Split = std::optional<std::pair<Weight, math::ExprId>>;
  const math::Formulas &fs = cx_.queries.formulas();
  const math::Formula &top = math::node(fs, f);
  if (top.op != math::FormulaOp::mul) {
    return Split();
  }
  std::vector<math::ExprId> reading;
  std::vector<math::ExprId> rest;
  for (const math::ExprId a : top.args) {
    (math::reads_free(fs, a) ? reading : rest).push_back(a);
  }
  if (reading.empty() || rest.empty()) {
    return Split();
  }
  const std::optional<math::ExprId> weighted = cx_.build.product(reading);
  const std::optional<math::ExprId> closed = cx_.build.product(rest);
  if (!weighted || !closed) {
    return mlir::failure(); // the meter's refusal, after its diagnostic
  }
  std::optional<Weight> weight = weightOf(cx_, scope_, *weighted);
  return weight ? Split(std::pair(*std::move(weight), *closed)) : Split();
}

Read Walker::term(TermId id, const normalize::Env &env) {
  return Traversal<Read>::run(marble::visit(&Walker::termStep, this, id, env));
}

Traversal<Read> Walker::termStep(TermId id, const normalize::Env &env) {
  normalize::Terms &terms = cx_.queries.terms();
  const normalize::Term t = terms.at(id);
  const math::Formulas &fs = cx_.queries.formulas();
  switch (t.kind) {
  case Kind::comp:
    co_return comp(id, env);
  case Kind::scale: {
    if (math::free_bound(fs, t.formula) != 0) {
      co_return decline();
    }
    std::optional<Weight> weight;
    std::optional<math::ExprId> closed = t.formula; // the scale's part that reads no index: a coefficient
    if (math::reads_free(fs, t.formula)) {
      closed = std::nullopt;
      weight = weightOf(cx_, scope_, t.formula);
      if (!weight) {
        // A product whose factors that read no index are the coefficient's: a complex constant beside a real weight
        // ((x + 1)·(−i/2)) leaves the weight real. Tried only where the whole is no weight, so that every weight read
        // today keeps its formula.
        MARBLE_CO_CHECK(split, splitWeight(t.formula));
        if (!split->has_value()) {
          co_return decline(); // a scale that reads something but the family's indices, or may not be real
        }
        weight = (**split).first;
        closed = (**split).second;
      }
    }
    Read body =
        (co_await marble::visit(&Walker::termStep, this, t.operands[0], normalize::operandEnv(terms, t, env, 0)));
    if (mlir::failed(body) || !body->has_value()) {
      co_return body;
    }
    for (Monomial &m : **body) {
      if (weight && !weigh(cx_, m, *weight)) {
        co_return decline();
      }
      if (closed) {
        m.coef = x_.mul(x_.scalar(*closed), m.coef);
      }
    }
    co_return body;
  }
  case Kind::add: {
    std::vector<Monomial> all;
    for (std::size_t k = 0; k < t.operands.size(); ++k) {
      Read part =
          (co_await marble::visit(&Walker::termStep, this, t.operands[k], normalize::operandEnv(terms, t, env, k)));
      if (mlir::failed(part) || !part->has_value()) {
        co_return part;
      }
      if (!cx_.permitsNodes(math::SaturatingCount(all.size()) + (**part).size(), "anchored expansion")) {
        co_return decline(); // a sum of shared summands, doubling at each level
      }
      all.insert(all.end(), (**part).begin(), (**part).end());
    }
    co_return std::optional(std::move(all));
  }
  case Kind::matmul: {
    std::vector<Read> parts;
    for (std::size_t k = 0; k < t.operands.size(); ++k) {
      parts.push_back(
          (co_await marble::visit(&Walker::termStep, this, t.operands[k], normalize::operandEnv(terms, t, env, k))));
      if (mlir::failed(parts.back()) || !parts.back()->has_value()) {
        co_return std::move(parts.back());
      }
    }
    co_return product(parts);
  }
  case Kind::sum: {
    if (t.shape.getSizes().size() != 1) {
      co_return decline();
    }
    std::optional<std::vector<math::PolyId>> extents = cx_.queries.extents(t.shape);
    if (!extents) {
      co_return mlir::failure();
    }
    const IndexSlot slot{.id = next_++, .name = t.var, .extent = extents->front(), .size = t.shape.getSizes().front()};
    scope_.slots.push_back(slot);
    Read body =
        (co_await marble::visit(&Walker::termStep, this, t.operands[0], normalize::operandEnv(terms, t, env, 0)));
    scope_.slots.pop_back();
    if (mlir::failed(body) || !body->has_value()) {
      co_return body;
    }
    for (Monomial &m : **body) {
      m.slots.insert(m.slots.begin(), slot);
    }
    co_return body;
  }
  case Kind::kron:
    co_return (co_await marble::visit(&Walker::kronStep, this, t, env));
  case Kind::dsum:
    break;
  }
  co_return decline();
}

mlir::FailureOr<std::optional<std::vector<Monomial>>> readMonomials(MatchContext &cx, TermId t,
                                                                    const normalize::Env &env) {
  mlir::FailureOr<std::optional<std::vector<Monomial>>> read = Walker(cx).term(t, env);
  if (mlir::succeeded(read) && read->has_value()) {
    for (Monomial &m : **read) {
      fuseEarlierQubitSigns(cx, m);
      separateEarlierQubitSigns(cx, m); // last: a sign fused away is no Tail, and a Tail fuses with nothing
    }
  }
  return read;
}

} // namespace marble::construct
