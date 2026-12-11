// A pin written solved: a bracket [a = b] over an index rewritten as [x = r] for an axis x of the comprehension, so
// that every reader sees which axis the bracket determines. Two readings:
// isolatedPin inverts the path from the bracket's side to x through the operations that are bijections of the
// integers in it (+, −, negation, ·(−1), xor), and through a mod at the top where ranges decide it, keeping every
// other subterm as written; solvedPin, for the brackets a collapse leaves, falls back to the canonical difference a − b
// where x is read once with the coefficient 1 or −1 (a cancellation: [i − j + i = i]).

#include "marble/Support/Check.h"
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include "RuleReads.h"
#include "marble/math/Canonical.h"
#include "marble/math/Context.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

namespace {

// Inverting a side's path to the axis x: each step is a bijection of the integers in the operand on x's path, so
// [side = target] is [operand = its inverse at target], and at x itself [x = target].
class Isolator {
public:
  Isolator(Queries &queries, const Term &comp, const Env &env, math::ExprId x)
      : queries_(queries), comp_(comp), env_(env), make_(queries), x_(x) {}

  // r with [side = target] = [x = r] at every point, where side names x and target does not; nullopt where a step on
  // the path is no such bijection (or x is named twice).
  mlir::FailureOr<std::optional<math::ExprId>> isolate(math::ExprId side, math::ExprId target) {
    return Traversal<mlir::FailureOr<std::optional<math::ExprId>>>::run(
        visit(&Isolator::isolateStep, this, side, target));
  }

private:
  // isolate's step on the shared frames, a mod's operand isolated as a child: mods nested at any depth.
  Traversal<mlir::FailureOr<std::optional<math::ExprId>>> isolateStep(math::ExprId side, math::ExprId target) {
    using Out = std::optional<math::ExprId>;
    const math::Formula &top = node(side);
    if (top.op == math::FormulaOp::mod && !names(top.args[1])) {
      co_return co_await visit(&Isolator::modularStep, this, top.args[0], top.args[1], target);
    }
    for (math::ExprId e = side;;) {
      if (e == x_) {
        co_return Out(target);
      }
      const math::Formula &f = node(e);
      if (math::sort(formulas(), e) != math::Sort::index) {
        co_return Out();
      }
      const std::optional<std::size_t> on = path(f.args);
      if (!on.has_value()) {
        co_return Out();
      }
      std::vector<math::ExprId> rest;
      for (std::size_t k = 0; k < f.args.size(); ++k) {
        if (k != *on) {
          rest.push_back(f.args[k]);
        }
      }
      mlir::FailureOr<math::ExprId> next = mlir::failure();
      if (f.op == math::FormulaOp::add) { // t = a + rest: a = t − rest
        mlir::FailureOr<math::ExprId> others = make_.sum(rest);
        next = mlir::failed(others) ? others : op(math::FormulaOp::sub, {target, *others});
      } else if (f.op == math::FormulaOp::sub) { // t = a − b: a = t + b; t = b − a: a = b − t
        next = *on == 0 ? op(math::FormulaOp::add, {target, rest[0]}) : op(math::FormulaOp::sub, {rest[0], target});
      } else if (f.op == math::FormulaOp::neg ||
                 (f.op == math::FormulaOp::mul && rest.size() == 1 && minusOne(rest[0]))) {
        next = op(math::FormulaOp::neg, {target});
      } else if (f.op == math::FormulaOp::bit_xor) { // t = a xor b: a = t xor b
        next = op(math::FormulaOp::bit_xor, {target, rest[0]});
      } else {
        co_return Out();
      }
      MARBLE_CO_CHECK_OK(next);
      target = *next;
      e = f.args[*on];
    }
  }

  // [a mod m = t] is [a ≡ t (mod m)]·[0 <= t < m] for m >= 1; with 0 <= t < m decided and a = ±x + r by ring steps
  // (+, −, negation), a ≡ t is x ≡ s, s the integers' solution, which for x in [0, m) is x = s mod m.
  Traversal<mlir::FailureOr<std::optional<math::ExprId>>> modularStep(math::ExprId a, math::ExprId m, math::ExprId t) {
    using Out = std::optional<math::ExprId>;
    for (math::ExprId e = a; e != x_;) {
      const math::Formula &f = node(e);
      const bool ring = f.op == math::FormulaOp::add || f.op == math::FormulaOp::sub || f.op == math::FormulaOp::neg ||
                        f.op == math::FormulaOp::mul;
      const std::optional<std::size_t> on = path(f.args);
      if (!ring || !on.has_value()) {
        co_return Out();
      }
      e = f.args[*on];
    }
    MARBLE_CO_CHECK(one, make_.integer(1));
    mlir::FailureOr<math::ExprId> last = op(math::FormulaOp::sub, {m, *one}); // m − 1
    MARBLE_CO_CHECK_OK(last);
    mlir::FailureOr<math::ExprId> room = op(math::FormulaOp::sub, {*last, t});    // m − 1 − t
    mlir::FailureOr<math::ExprId> within = op(math::FormulaOp::sub, {*last, x_}); // m − 1 − x
    if (mlir::failed(room) || mlir::failed(within)) {
      co_return mlir::failure();
    }
    for (const math::ExprId nonnegative : {*last, t, *room, x_, *within}) {
      MARBLE_CO_CHECK(decided, queries_.atLeastZero(comp_, env_, nonnegative));
      if (!*decided) {
        co_return Out();
      }
    }
    mlir::FailureOr<std::optional<math::ExprId>> s = co_await visit(&Isolator::isolateStep, this, a, t);
    if (mlir::failed(s) || !s->has_value()) {
      co_return s;
    }
    const mlir::FailureOr<math::ExprId> reduced = op(math::FormulaOp::mod, {**s, m});
    co_return mlir::failed(reduced) ? mlir::FailureOr<Out>(mlir::failure()) : Out(reduced);
  }

  // The one argument that names x, where the others do not.
  std::optional<std::size_t> path(llvm::ArrayRef<math::ExprId> args) {
    std::optional<std::size_t> on;
    for (std::size_t k = 0; k < args.size(); ++k) {
      if (names(args[k])) {
        if (on.has_value()) {
          return std::nullopt;
        }
        on = k;
      }
    }
    return on;
  }

  bool names(math::ExprId root) {
    if (const auto it = names_.find(root.value()); it != names_.end()) {
      return it->second;
    }
    using Frame = TraversalFrame<math::ExprId, bool>; // formulas nested at any depth, each remembered
    return Frame::run(root, [&](math::ExprId e) -> Frame {
      if (const auto it = names_.find(e.value()); it != names_.end()) {
        co_return it->second;
      }
      bool out = e == x_;
      for (std::size_t k = 0; !out && k < node(e).args.size(); ++k) {
        out = co_await node(e).args[k];
      }
      names_.try_emplace(e.value(), out);
      co_return out;
    });
  }

  bool minusOne(math::ExprId e) {
    const math::Formula &f = node(e);
    return f.op == math::FormulaOp::integer && f.number == math::Rational(-1);
  }
  mlir::FailureOr<math::ExprId> op(math::FormulaOp kind, std::vector<math::ExprId> args) {
    return make_.formula(math::Formula{.op = kind, .args = std::move(args)});
  }
  [[nodiscard]] math::Formulas &formulas() const { return queries_.formulas(); }
  [[nodiscard]] const math::Formula &node(math::ExprId e) const { return math::node(formulas(), e); }

  Queries &queries_;
  const Term &comp_;
  const Env &env_;
  FormulaBuilder make_;
  math::ExprId x_;
  llvm::DenseMap<std::uint32_t, bool> names_;
};

// The term of `d` that is exactly one axis of `side`, with the coefficient ±1: its symbol, else nullopt.
std::optional<std::pair<math::SymbolId, math::Rational>> unitAxis(const math::Context &ctx, math::PolyId d,
                                                                  std::string_view side) {
  for (const math::Term &term : ctx.terms(d)) {
    const std::span<const math::Factor> factors = ctx.factors(term.monomial);
    if (factors.size() != 1 || factors.front().exponent != 1) {
      continue;
    }
    const math::Symbol &symbol = ctx.data(factors.front().symbol);
    const math::Rational &c = term.coefficient;
    if (symbol.kind == math::SymbolKind::var && symbol.name == side &&
        (c == math::Rational(1) || c == math::Rational(-1))) {
      return std::pair(factors.front().symbol, c);
    }
  }
  return std::nullopt;
}

} // namespace

mlir::FailureOr<std::optional<math::ExprId>> solvedFor(Queries &queries, const Term &comp, const Env &env,
                                                       math::ExprId x, math::ExprId a, math::ExprId b) {
  using Out = std::optional<math::ExprId>;
  Isolator isolator(queries, comp, env, x);
  MARBLE_CHECK(r, isolator.isolate(a, b));
  if (!r->has_value()) {
    return Out();
  }
  // as it reads: what cancels is gone ((j − j) mod N is 0, i xor i is 0)
  MARBLE_CHECK(image, queries.asRead(comp, env, **r));
  MARBLE_CHECK(read, queries.reads(comp, env, *image));
  const math::Formula &v = math::node(queries.formulas(), x);
  return llvm::is_contained(*read, math::Axis{.name = v.name, .path = v.path}) ? Out() : Out(image);
}

mlir::FailureOr<math::ExprId> isolatedPin(Queries &queries, const Term &comp, const Env &env, math::ExprId f) {
  const math::Formula bracket = math::node(queries.formulas(), f);
  // Both sides must be integers: each step's inverse is then one (+, −, ·(−1), xor), while xor floors a Value, so
  // [i xor j = 1/2], identically 0, must not become [i = 1/2 xor j].
  if (bracket.op != math::FormulaOp::eq || math::sort(queries.formulas(), bracket.args[0]) != math::Sort::index ||
      math::sort(queries.formulas(), bracket.args[1]) != math::Sort::index) {
    return f;
  }
  const std::size_t rows = comp.type.getRows().getSizes().size();
  const std::size_t cols = comp.type.getCols().getSizes().size();
  // a pin of some variable already (an axis's, or a sum's opened index, which pinned-sum collapse reads): a side that
  // is the variable, which the other side does not name ([j = (i + j) mod N] is no pin of j: it is [i = 0])
  const auto pinned = [&](math::ExprId side, math::ExprId other) {
    const math::Formula &v = math::node(queries.formulas(), side);
    return v.op == math::FormulaOp::variable && v.bound == 0 &&
           !llvm::is_contained(math::free_variables(queries.formulas(), other), v.name);
  };
  if (pinned(bracket.args[0], bracket.args[1]) || pinned(bracket.args[1], bracket.args[0])) {
    return f;
  }
  FormulaBuilder make(queries);
  MARBLE_CHECK(read, queries.reads(comp, env, f)); // only an axis the bracket reads can be its pin
  for (const auto &[side, axes] : {std::pair(comp.row, rows), std::pair(comp.col, cols)}) { // the rows' first
    for (std::uint32_t k = 0; k < axes; ++k) {
      std::vector<std::uint32_t> path = axes == 1 ? std::vector<std::uint32_t>{} : std::vector<std::uint32_t>{k + 1};
      if (!llvm::is_contained(*read, math::Axis{.name = std::string(side), .path = path})) {
        continue;
      }
      mlir::FailureOr<math::ExprId> x = make.variable(side, std::move(path));
      MARBLE_CHECK_OK(x);
      for (const auto &[a, b] :
           {std::pair(bracket.args[0], bracket.args[1]), std::pair(bracket.args[1], bracket.args[0])}) {
        MARBLE_CHECK(r, solvedFor(queries, comp, env, *x, a, b));
        if (r->has_value()) {
          return make.pin(*x, **r);
        }
      }
    }
  }
  return f;
}

mlir::FailureOr<math::ExprId> solvedPin(Queries &queries, const normalize::Term &comp, const Env &env, math::ExprId f) {
  const math::Formula &bracket = math::node(queries.formulas(), f);
  if (bracket.op != math::FormulaOp::eq || math::sort(queries.formulas(), bracket.args[0]) != math::Sort::index) {
    return f;
  }
  const std::size_t rows = comp.type.getRows().getSizes().size();
  const std::size_t cols = comp.type.getCols().getSizes().size();
  if (queries.pinOn(f, comp.row, rows).has_value() || queries.pinOn(f, comp.col, cols).has_value()) {
    return f; // solved already
  }
  FormulaBuilder make(queries);
  mlir::FailureOr<math::ExprId> gap =
      make.formula(math::Formula{.op = math::FormulaOp::sub, .args = {bracket.args[0], bracket.args[1]}});
  const auto scope = queries.scopeOf(comp, env);
  if (mlir::failed(gap) || mlir::failed(scope)) {
    return mlir::failure();
  }
  math::Context &ctx = queries.context();
  MARBLE_CHECK(d, queries.answered(math::canonical(ctx, queries.formulas(), *gap, *scope)));
  if (ctx.sort(*d) != math::Sort::index || ctx.is_constant(*d)) {
    return f; // a bracket over scalars, or one decided
  }
  for (const std::string &side : {comp.row, comp.col}) { // the rows' axis first: [x = y] rather than [y = x]
    const std::optional<std::pair<math::SymbolId, math::Rational>> axis = unitAxis(ctx, *d, side);
    if (!axis.has_value()) {
      continue;
    }
    // d = c·x + rest, so [d = 0] is [x = -c·rest] for c = ±1, whatever rest is, when rest does not read x.
    const auto [symbol, c] = *axis;
    const math::Symbol &x = ctx.data(symbol);
    MARBLE_CHECK(term, queries.answered(ctx.scale(ctx.symbol(symbol), c)));
    MARBLE_CHECK(rest, queries.answered(ctx.sub(*d, *term)));
    MARBLE_CHECK(image, queries.answered(ctx.scale(*rest, -c)));
    mlir::FailureOr<math::ExprId> written =
        queries.answered(math::formula_of(ctx, queries.formulas(), *image, queries.dialect().getBudget()));
    MARBLE_CHECK_OK(written);
    MARBLE_CHECK(read, queries.reads(comp, env, *written));
    if (llvm::is_contained(*read, math::Axis{.name = x.name, .path = x.path})) {
      continue;
    }
    MARBLE_CHECK(variable, make.variable(x.name, x.path));
    MARBLE_CHECK(solved, make.pin(*variable, *written));
    // only where it prints no longer: the polynomial's own spelling writes a mod as x - N·(x div N), a power expanded
    if (!math::text_size(queries.formulas(), *solved).tree.exceeds(math::text_size(queries.formulas(), f).tree)) {
      return *solved;
    }
  }
  return isolatedPin(queries, comp, env, f); // what the polynomial does not solve, or not as briefly: xor, mod
}

} // namespace marble::normalize
