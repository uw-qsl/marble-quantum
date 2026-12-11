// A product as powers of its distinct factors (FormulaPowers.h). Scale floating builds a scale's factor as products of
// products; counting multiplicities over the shared graph makes a factor shared k levels deep one power, not a tree of
// 2^k copies.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "FormulaPowers.h"

#include "FormulaArena.h"
#include "marble/math/Context.h"
#include "marble/math/FactorMultiplicities.h"

namespace marble::math::detail {
namespace {

// An edge of a product's graph: the factor a node passes on, with its weight (x^k passes x k times), and whether it
// crosses to the other side of a quotient (a divisor's factors are the divisors' side).
struct Edge {
  ExprId child;
  Integer weight;
  bool flips = false;
};

// A leaf of a product's graph (a node `edges_of` gives no edges) with the weighted number of paths from the top to it
// on each side: the product's, and the divisors'.
struct Reached {
  ExprId leaf;
  Integer up;
  Integer down;
};

// The leaves of e's graph through `edges_of`, each node read once (preorder, the first operand next), in the order
// first met, each with its weighted paths from e on each side (an edge that flips crossing sides). Paths are passed
// down once all of a node's parents have passed theirs (the graph is acyclic), so that a node shared k levels deep is
// reached 2^k times without 2^k visits. `charge` is told the nodes and edges of each node before they are read.
template <class EdgesOf, class Charge>
std::expected<std::vector<Reached>, Error> reach(ExprId e, const EdgesOf &edges_of, const Charge &charge) {
  ankerl::unordered_dense::map<std::uint32_t, std::uint64_t> incoming;
  ankerl::unordered_dense::set<std::uint32_t> products; // the nodes with edges
  std::vector<ExprId> leaves;
  ankerl::unordered_dense::set<std::uint32_t> seen;
  for (std::vector<ExprId> work = {e}; !work.empty();) {
    const ExprId x = work.back();
    work.pop_back();
    if (!seen.insert(x.value()).second) {
      continue;
    }
    const std::vector<Edge> out = edges_of(x);
    MARBLE_RETURN_IF_ERROR(charge(1 + out.size()));
    if (out.empty()) {
      leaves.push_back(x);
      continue;
    }
    products.insert(x.value());
    for (const Edge &edge : out) {
      ++incoming[edge.child.value()];
    }
    for (const Edge &edge : std::views::reverse(out)) { // the first operand next: the tree's order
      work.push_back(edge.child);
    }
  }
  struct Sides {
    Integer up{0};
    Integer down{0};
  };
  ankerl::unordered_dense::map<std::uint32_t, Sides> paths = {{e.value(), Sides{.up = Integer(1)}}};
  for (std::vector<ExprId> ready = {e}; !ready.empty();) {
    const ExprId x = ready.back();
    ready.pop_back();
    if (!products.contains(x.value())) {
      continue;
    }
    const Sides here = paths.at(x.value()); // a copy: the map may grow below
    for (const Edge &edge : edges_of(x)) {
      Sides &child = paths[edge.child.value()];
      child.up += (edge.flips ? here.down : here.up) * edge.weight;
      child.down += (edge.flips ? here.up : here.down) * edge.weight;
      if (--incoming[edge.child.value()] == 0 && products.contains(edge.child.value())) {
        ready.push_back(edge.child);
      }
    }
  }
  std::vector<Reached> out;
  out.reserve(leaves.size());
  for (const ExprId leaf : leaves) {
    const Sides &sides = paths.at(leaf.value());
    out.push_back(Reached{.leaf = leaf, .up = sides.up, .down = sides.down});
  }
  return out;
}

// The factors a product node passes on, each with its weight: a product's operands, a negation's −1 and operand, a
// power's base where its exponent is a positive integer literal (x^k is k factors x). Empty for a factor.
std::vector<Edge> edges(const Formulas &formulas, ExprId e, ExprId minus_one) {
  const Formula &f = formulas.arena().at(e).formula;
  if (f.op == FormulaOp::mul) {
    std::vector<Edge> out;
    out.reserve(f.args.size());
    for (const ExprId a : f.args) {
      out.push_back(Edge{.child = a, .weight = Integer(1)});
    }
    return out;
  }
  if (f.op == FormulaOp::neg) {
    return {Edge{.child = minus_one, .weight = Integer(1)}, Edge{.child = f.args[0], .weight = Integer(1)}};
  }
  if (f.op == FormulaOp::pow) {
    const Formula &k = formulas.arena().at(f.args[1]).formula;
    if (k.op == FormulaOp::integer && k.number.sign() > 0) {
      return {Edge{.child = f.args[0], .weight = k.number.numerator()}};
    }
  }
  return {};
}

// A literal's bits as written: its numerator's and its denominator's, a denominator of 1 adding none.
std::uint64_t bits_of(const Rational &c) { return c.numerator_bits() + c.denominator_bits() - 1; }

// c^m's value where it takes no more bits than c and m do as c ^ m (0 and ±1 always), else nullopt. A lower bound on
// its bits, m·(b − 1) + 1 for b the bits of c, rules out the large powers before any is computed.
std::expected<std::optional<Rational>, Error> folded(const Rational &c, const Integer &m, const Budget &budget) {
  if (c.is_zero() || c == Rational(1)) {
    return std::optional(c);
  }
  if (c == Rational(-1)) {
    return std::optional(remove_prime(m, Integer(2)).exponent == 0 ? Rational(-1) : Rational(1));
  }
  const Integer b(static_cast<std::int64_t>(bits_of(c)));
  const Integer limit = b + Integer(static_cast<std::int64_t>(m.bits()));
  if (m * (b - Integer(1)) + Integer(1) > limit) {
    return std::optional<Rational>();
  }
  const std::optional<std::uint64_t> k =
      m.as_natural_at_most(std::numeric_limits<std::uint64_t>::max()); // m ≤ limit, a few bits
  if (!k.has_value()) {
    return fail(ErrorCode::internal, "as_powers: a folding multiplicity past 64 bits");
  }
  MARBLE_TRY(power, pow(c, *k, budget));
  return Integer(static_cast<std::int64_t>(bits_of(power))) <= limit ? std::optional(power) : std::optional<Rational>();
}

// The literal c, an integer one (a decimal where `decimal`) or a quotient of two.
std::expected<ExprId, Error> literal_of(Formulas &formulas, const Rational &c, bool decimal, const Budget &budget) {
  if (c.is_integer()) {
    return formula(formulas, Formula{.op = decimal ? FormulaOp::rational : FormulaOp::integer, .number = c}, budget);
  }
  MARBLE_TRY(num, formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(c.numerator())}, budget));
  MARBLE_TRY(den, formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(c.denominator())}, budget));
  return formula(formulas, Formula{.op = FormulaOp::quotient, .args = {num, den}}, budget);
}

} // namespace

std::optional<Rational> literal(const Formulas &formulas, ExprId e) {
  using Walk = TraversalFrame<ExprId, std::optional<Rational>>;
  return Walk::run(e, [&](ExprId value) -> Walk {
    const Formula &f = formulas.arena().at(value).formula;
    if (f.op == FormulaOp::integer || f.op == FormulaOp::rational) {
      co_return f.number;
    }
    if (f.op == FormulaOp::quotient) {
      const std::optional<Rational> a = (co_await f.args[0]);
      const std::optional<Rational> b = a.has_value() ? (co_await f.args[1]) : std::nullopt;
      if (b.has_value()) {
        co_return b->is_zero() ? Rational(0) : *divide(*a, *b);
      }
    }
    co_return std::nullopt;
  });
}

bool is_product(const Formulas &formulas, ExprId e) {
  const Formula &f = formulas.arena().at(e).formula;
  if (f.op == FormulaOp::mul || f.op == FormulaOp::neg) {
    return true;
  }
  const Formula *k = f.op == FormulaOp::pow ? &formulas.arena().at(f.args[1]).formula : nullptr;
  return k != nullptr && k->op == FormulaOp::integer && k->number.sign() > 0;
}

std::expected<Powers, Error> powers_of(Formulas &formulas, ExprId e, const Budget &budget) {
  MARBLE_TRY(minus_one, formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(-1)}, budget));
  // The factors in the order first met, each with its multiplicity (reach: no divisors here, and nothing charged).
  MARBLE_TRY(factors, reach(
                          e, [&](ExprId x) { return edges(formulas, x, minus_one); },
                          [](std::size_t) -> std::expected<void, Error> { return {}; }));
  Powers powers;
  for (const Reached &reached : factors) {
    const ExprId f = reached.leaf;
    const Integer &m = reached.up;
    const std::optional<Rational> c = literal(formulas, f);
    if (c.has_value()) {
      MARBLE_TRY(power, folded(*c, m, budget));
      if (power.has_value()) {
        powers.coefficient *= *power;
        continue;
      }
    }
    powers.factors.emplace_back(f, m);
  }
  return powers;
}

std::expected<ExprId, Error> product_of(Formulas &formulas, const Powers &powers, bool scalar, const Budget &budget) {
  std::vector<ExprId> out;
  out.reserve(powers.factors.size() + 1);
  for (const auto &[f, m] : powers.factors) {
    if (m == Integer(1)) {
      out.push_back(f);
      continue;
    }
    MARBLE_TRY(k, formula(formulas, Formula{.op = FormulaOp::integer, .number = Rational(m)}, budget));
    MARBLE_ASSIGN_OR_RETURN(out.emplace_back(),
                            formula(formulas, Formula{.op = FormulaOp::pow, .args = {f, k}}, budget));
  }
  const Rational &c = powers.coefficient;
  const bool decimal =
      scalar && (c.is_zero() || std::ranges::none_of(out, [&](ExprId w) { return sort(formulas, w) == Sort::scalar; }));
  if (c.is_zero() || c != Rational(1) || decimal || out.empty()) {
    MARBLE_TRY(number, literal_of(formulas, c, decimal, budget));
    if (c.is_zero()) {
      return number;
    }
    out.insert(out.begin(), number);
  }
  if (out.size() == 1) {
    return out.front();
  }
  return formula(formulas, Formula{.op = FormulaOp::mul, .args = std::move(out)}, budget);
}

} // namespace marble::math::detail

namespace marble::math {

std::expected<std::vector<WrittenFactor>, Error>
detail::signed_written_factors(const Context &ctx, const Formulas &formulas, ExprId e, std::optional<ExprId> minusOne) {
  // A product's operands, a quotient's numerator and (across) its divisor, a negation's operand; any other formula,
  // a power among them, is a factor as written.
  const auto edges_of = [&](ExprId x) {
    const Formula &f = formulas.arena().at(x).formula;
    std::vector<detail::Edge> out;
    if (f.op == FormulaOp::neg && minusOne) {
      return std::vector{detail::Edge{.child = *minusOne, .weight = Integer(1)},
                         detail::Edge{.child = f.args.front(), .weight = Integer(1)}};
    }
    if (f.op == FormulaOp::mul || f.op == FormulaOp::neg) {
      out.reserve(f.args.size());
      for (const ExprId a : f.args) {
        out.push_back(detail::Edge{.child = a, .weight = Integer(1)});
      }
    } else if (f.op == FormulaOp::quotient) {
      out = {detail::Edge{.child = f.args[0], .weight = Integer(1)},
             detail::Edge{.child = f.args[1], .weight = Integer(1), .flips = true}};
    }
    return out;
  };
  const auto charge = [&](std::size_t read) { return ctx.spend_ops(SaturatingCount(read), "a product's factors"); };
  MARBLE_TRY(reached, detail::reach(e, edges_of, charge));
  std::vector<WrittenFactor> out;
  out.reserve(reached.size());
  for (const detail::Reached &r : reached) {
    const Formula &f = formulas.arena().at(r.leaf).formula;
    const Formula *k = f.op == FormulaOp::pow ? &formulas.arena().at(f.args[1]).formula : nullptr;
    const bool power = k != nullptr && k->op == FormulaOp::integer && k->number.sign() > 0;
    out.push_back(WrittenFactor{.written = r.leaf,
                                .base = power ? f.args[0] : r.leaf,
                                .count = power ? k->number.numerator() : Integer(1),
                                .up = r.up,
                                .down = r.down});
  }
  return out;
}

std::expected<std::vector<WrittenFactor>, Error> written_factors(const Context &ctx, const Formulas &formulas,
                                                                 ExprId e) {
  return detail::signed_written_factors(ctx, formulas, e, std::nullopt);
}

} // namespace marble::math
