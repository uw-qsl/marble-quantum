// Rewriting terms so that every formula in them is written as it reads (Written.h).

#include "Written.h"
#include "marble/Support/Check.h"
#include "marble/math/CompactScalar.h"

#include <set>
#include <vector>

#include "llvm/ADT/DenseMap.h"

#include "marble/math/FactorMultiplicities.h"
#include "marble/math/Formula.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"
#include "marble/math/Views.h"

namespace marble::normalize {

mlir::FailureOr<bool> Writer::namesUnread(const Term &comp, const Env &env, math::ExprId e) {
  const math::Formulas &formulas = build_.queries().formulas();
  llvm::DenseSet<std::uint32_t> seen;
  std::set<std::string> indices; // the families' indices it names
  for (std::vector<math::ExprId> work = {e}; !work.empty();) {
    const math::ExprId x = work.back();
    work.pop_back();
    if (!seen.insert(x.value()).second) {
      continue;
    }
    const math::Formula &f = math::node(formulas, x);
    if (f.op == math::FormulaOp::variable && f.bound == 0) {
      if (f.name == comp.row || f.name == comp.col) {
        return true; // e is closed: it reads no axis
      }
      if (llvm::any_of(env, [&](const Family &family) { return family.name == f.name; })) {
        indices.insert(f.name);
      }
    }
    work.insert(work.end(), f.args.begin(), f.args.end());
  }
  if (indices.empty()) {
    return false;
  }
  MARBLE_CHECK(reads, build_.queries().reads(comp, env, e));
  return llvm::any_of(indices, [&](const std::string &name) {
    return llvm::none_of(*reads, [&](const math::Axis &a) { return a.name == name; });
  });
}

namespace {

// Whether e is a number or a bracket, which no cancellation touches: a number is folded where a scale is written, and
// a bracket is 0 or 1, read by the rules as it stands.
bool numberOrBracket(const math::Formulas &formulas, math::ExprId e) {
  const math::Formula &f = math::node(formulas, e);
  return f.op == math::FormulaOp::integer || f.op == math::FormulaOp::rational || math::is_bracket(f.op);
}

// Whether e is a sum as the summands view reads one: +, −, or a negated one.
bool isSum(const math::Formulas &formulas, math::ExprId e) {
  const math::Formula *f = &math::node(formulas, e);
  if (f->op == math::FormulaOp::neg) {
    f = &math::node(formulas, f->args.front());
  }
  return f->op == math::FormulaOp::add || f->op == math::FormulaOp::sub;
}

// Whether e is the top of a product region: a product, a quotient or a negation.
bool isProduct(const math::Formulas &formulas, math::ExprId e) {
  const math::FormulaOp op = math::node(formulas, e).op;
  return op == math::FormulaOp::mul || op == math::FormulaOp::quotient || op == math::FormulaOp::neg;
}

} // namespace

mlir::FailureOr<bool> Writer::groupable(const Term &comp, const Env &env, math::ExprId e) {
  Queries &queries = build_.queries();
  if (!isSum(queries.formulas(), e) || math::free_bound(queries.formulas(), e) != 0) {
    return false;
  }
  MARBLE_CHECK(read, queries.reading(comp, env, e));
  return *read != math::Reading::mixed;
}

mlir::FailureOr<bool> Writer::provedNonzero(const Term &comp, const Env &env, math::ExprId e) {
  Queries &queries = build_.queries();
  if (math::free_bound(queries.formulas(), e) != 0) {
    return false; // a binder's variable ranges where the scope does not say
  }
  MARBLE_CHECK(bounds, queries.range(comp, env, e));
  if (!bounds->has_value()) {
    return false;
  }
  math::Context &ctx = queries.context();
  MARBLE_CHECK(aboveOne, queries.answered(ctx.sub((*bounds)->lo, ctx.constant(math::Rational(1), math::Sort::index))));
  MARBLE_CHECK(positive, queries.decidedNonnegative(comp, env, *aboveOne));
  if (*positive) {
    return true;
  }
  MARBLE_CHECK(belowMinusOne,
               queries.answered(ctx.sub(ctx.constant(math::Rational(-1), math::Sort::index), (*bounds)->hi)));
  return queries.decidedNonnegative(comp, env, *belowMinusOne);
}

mlir::FailureOr<std::optional<math::ExprId>> Writer::asPowers(const Term &comp, const Env &env, math::ExprId e) {
  using Out = std::optional<math::ExprId>;
  Queries &queries = build_.queries();
  math::Formulas &formulas = queries.formulas();
  if (!isProduct(formulas, e)) {
    return Out();
  }
  // The region read once (math::written_factors): each base once, in the order first met, with its multiplicity and
  // the factors it stands in, in the product and among the divisors, counted over the graph.
  MARBLE_CHECK(factors, queries.answered(math::written_factors(queries.context(), formulas, e)));
  struct Grouping {
    math::ExprId base;
    math::Integer up{0};    // its multiplicity in the product
    math::Integer down{0};  // among the divisors
    math::Integer ups{0};   // the factors it stands in, in the product (x and x^3 are two)
    math::Integer downs{0}; // among the divisors
    bool cancels = false;   // x^up / x^down is one power, x proved nonzero
    bool groupsUp = false;  // the product's factors x are one power
    bool groupsDown = false;
  };
  llvm::DenseMap<std::uint32_t, std::size_t> baseAt;
  std::vector<Grouping> bases;
  for (const math::WrittenFactor &factor : *factors) {
    const auto [at, fresh] = baseAt.try_emplace(factor.base.value(), bases.size());
    if (fresh) {
      bases.push_back(Grouping{.base = factor.base});
    }
    Grouping &b = bases[at->second];
    b.up += factor.up * factor.count;
    b.down += factor.down * factor.count;
    b.ups += factor.up;
    b.downs += factor.down;
  }
  const math::Integer one(1);
  bool changed = false;
  for (Grouping &b : bases) {
    if (b.ups.sign() > 0 && b.downs.sign() > 0 && !numberOrBracket(formulas, b.base)) {
      MARBLE_CHECK(nonzero, provedNonzero(comp, env, b.base));
      b.cancels = *nonzero;
    }
    if (!b.cancels && b.ups > one && b.downs.is_zero() && math::is_bracket(math::node(formulas, b.base).op)) {
      // a bracket is 0 or 1: its copies in the product are one bracket
      b.up = one;
      b.groupsUp = true;
    } else if (!b.cancels && (b.ups > one || b.downs > one)) {
      MARBLE_CHECK(may, groupable(comp, env, b.base));
      b.groupsUp = *may && b.ups > one;
      b.groupsDown = *may && b.downs > one;
    }
    changed = changed || b.cancels || b.groupsUp || b.groupsDown;
  }
  if (!changed) {
    return Out();
  }
  // The region rewritten with the grouped factors taken out, each node once for each side it is read on (a shared
  // node can stand in the product and among the divisors), and every other factor as it stands: copies stay copies.
  // A written factor's base, as math::written_factors reads it: x of x^k for a positive integer literal k.
  const auto baseOf = [&](math::ExprId written) {
    const math::Formula &f = math::node(formulas, written);
    if (f.op == math::FormulaOp::pow) {
      const math::Formula &k = math::node(formulas, f.args[1]);
      if (k.op == math::FormulaOp::integer && k.number.sign() > 0) {
        return f.args[0];
      }
    }
    return written;
  };
  const auto taken = [&](math::ExprId written, bool divisor) {
    const auto found = baseAt.find(baseOf(written).value());
    if (found == baseAt.end()) {
      return false;
    }
    const Grouping &b = bases[found->second];
    return b.cancels || (divisor ? b.groupsDown : b.groupsUp);
  };
  const auto unit = [&](math::ExprId of) {
    const bool scalar = math::sort(formulas, of) == math::Sort::scalar;
    return build_.formula(math::Formula{.op = scalar ? math::FormulaOp::rational : math::FormulaOp::integer,
                                        .number = math::Rational(1)});
  };
  const auto isUnit = [&](math::ExprId x) {
    const math::Formula &f = math::node(formulas, x);
    return (f.op == math::FormulaOp::integer || f.op == math::FormulaOp::rational) && f.number == math::Rational(1);
  };
  llvm::DenseMap<std::uint64_t, math::ExprId> rewritten; // by node and side
  using Frame = TraversalFrame<std::pair<math::ExprId, bool>, mlir::FailureOr<math::ExprId>>;
  const auto rewrite = [&](std::pair<math::ExprId, bool> request) -> Frame {
    const auto [x, divisor] = request;
    const std::uint64_t key = (std::uint64_t{x.value()} << 1U) | std::uint64_t{divisor};
    if (const auto found = rewritten.find(key); found != rewritten.end()) {
      co_return found->second;
    }
    const math::Formula node = math::node(formulas, x); // a copy: the arena grows below
    mlir::FailureOr<math::ExprId> out = x;
    if (!isProduct(formulas, x)) {
      out = taken(x, divisor) ? unit(x) : mlir::FailureOr<math::ExprId>(x);
    } else if (node.op == math::FormulaOp::quotient) {
      MARBLE_CO_CHECK(numerator, co_await std::pair(node.args[0], divisor));
      MARBLE_CO_CHECK(divisorOf, co_await std::pair(node.args[1], !divisor));
      if (isUnit(*divisorOf)) { // s / 1 is s, its sort kept by a scalar 1
        MARBLE_CO_CHECK(scalarOne,
                        build_.formula(math::Formula{.op = math::FormulaOp::rational, .number = math::Rational(1)}));
        out = queries.answered(
            math::without_units(formulas, math::Formula{.op = math::FormulaOp::mul, .args = {*numerator, *scalarOne}},
                                queries.dialect().getBudget()));
      } else if (*numerator != node.args[0] || *divisorOf != node.args[1]) {
        out = build_.formula(math::Formula{.op = math::FormulaOp::quotient, .args = {*numerator, *divisorOf}});
      }
    } else {
      math::Formula copy = node;
      bool changedHere = false;
      for (math::ExprId &arg : copy.args) {
        MARBLE_CO_CHECK(part, co_await std::pair(arg, divisor));
        changedHere = changedHere || *part != arg;
        arg = *part;
      }
      if (changedHere) {
        out = queries.answered(math::without_units(formulas, std::move(copy), queries.dialect().getBudget()));
      }
    }
    MARBLE_CO_CHECK_OK(out);
    co_return rewritten.try_emplace(key, *out).first->second;
  };
  MARBLE_CHECK(rest, Frame::run({e, false}, rewrite));
  // and the grouped factors after it, in the order their bases were first met: a cancelled base's power on the side it
  // is left on, a grouped one's on its side
  const auto power = [&](math::ExprId base, const math::Integer &k) -> mlir::FailureOr<math::ExprId> {
    if (k == one) {
      return base;
    }
    MARBLE_CHECK(exponent, build_.integer(k));
    return build_.formula(math::Formula{.op = math::FormulaOp::pow, .args = {base, *exponent}});
  };
  std::vector<math::ExprId> products = {*rest};
  std::vector<math::ExprId> divisors;
  for (const Grouping &b : bases) {
    if (b.cancels) {
      const math::Integer left = b.up - b.down;
      if (!left.is_zero()) {
        MARBLE_CHECK(over, power(b.base, left.sign() > 0 ? left : -left));
        (left.sign() > 0 ? products : divisors).push_back(*over);
      }
      continue;
    }
    if (b.groupsUp) {
      MARBLE_CHECK(over, power(b.base, b.up));
      products.push_back(*over);
    }
    if (b.groupsDown) {
      MARBLE_CHECK(under, power(b.base, b.down));
      divisors.push_back(*under);
    }
  }
  if (!divisors.empty()) {
    MARBLE_CHECK(divisor, divisors.size() == 1
                              ? mlir::FailureOr<math::ExprId>(divisors.front())
                              : build_.formula(math::Formula{.op = math::FormulaOp::mul, .args = divisors}));
    MARBLE_CHECK(oneOver, build_.integer(1));
    MARBLE_CHECK(reciprocal,
                 build_.formula(math::Formula{.op = math::FormulaOp::quotient, .args = {*oneOver, *divisor}}));
    products.push_back(*reciprocal);
  }
  // The entry's sort is kept: a scalar entry whose divisors all cancelled keeps a scalar 1, which leaving out units
  // carries to a literal factor or keeps (math::without_units).
  const auto scalar = [&](math::ExprId a) { return math::sort(formulas, a) == math::Sort::scalar; };
  if (scalar(e) && llvm::none_of(products, scalar)) {
    MARBLE_CHECK(scalarUnit,
                 build_.formula(math::Formula{.op = math::FormulaOp::rational, .number = math::Rational(1)}));
    products.push_back(*scalarUnit);
  }
  return queries.answered(math::without_units(
      formulas, math::Formula{.op = math::FormulaOp::mul, .args = std::move(products)}, queries.dialect().getBudget()));
}

mlir::FailureOr<math::ExprId> Writer::formula(const Term &comp, const Env &env, math::ExprId e) {
  Queries &queries = build_.queries();
  // The entry's factors as powers before anything reads them: a reading multiplies k copies out (the canonical form of
  // their product), where it keeps their power open (Written.h).
  MARBLE_CHECK(asOne, asPowers(comp, env, e));
  const math::ExprId root = asOne->value_or(e);
  // x's canonical form where it is closed and a bracket or names a variable it does not read; else nullopt.
  const auto asRead = [&](math::ExprId x) -> mlir::FailureOr<std::optional<math::ExprId>> {
    const math::Formula &f = math::node(queries.formulas(), x);
    if (math::free_bound(queries.formulas(), x) != 0 || f.args.empty() ||
        math::sort(queries.formulas(), x) == math::Sort::tuple) { // a tuple is read by its components
      return std::optional<math::ExprId>();
    }
    // A formula of parameters alone names nothing it could leave unread, so it is asked about only as a bracket: its
    // reading would canonicalize it, which expands a power of a sum (such as a scale's (N + 1)^4096).
    if (!math::reads_free(queries.formulas(), x) && !math::is_bracket(f.op)) {
      return std::optional<math::ExprId>();
    }
    MARBLE_CHECK(read, queries.reading(comp, env, x));
    if (*read != math::Reading::closed) {
      return std::optional<math::ExprId>();
    }
    mlir::FailureOr<bool> unread = math::is_bracket(f.op) ? mlir::FailureOr<bool>(true) : namesUnread(comp, env, x);
    const mlir::FailureOr<math::ExprId> out =
        mlir::failed(unread) || !*unread ? mlir::FailureOr<math::ExprId>(x) : queries.asCanonical(comp, env, x);
    MARBLE_CHECK_OK(out);
    if (*unread) {
      return out;
    }
    return std::optional<math::ExprId>();
  };
  llvm::DenseMap<std::uint32_t, math::ExprId> made; // each node once: a formula is a graph
  // The node x written, `whole` false where it must stay a bracket (requires_bracket): the largest subformula that
  // reads as closed first, and a node again once its arguments are written, which can make it read so (a collapse's [j
  // − j + N = (…) mod N] is [N = (…) mod N], and the product it stands in 0).
  using Frame = TraversalFrame<std::pair<math::ExprId, bool>, mlir::FailureOr<math::ExprId>>;
  const auto write = [&](std::pair<math::ExprId, bool> request) -> Frame {
    const auto [x, whole] = request;
    if (const auto found = made.find(x.value()); whole && found != made.end()) {
      co_return found->second;
    }
    mlir::FailureOr<std::optional<math::ExprId>> read = whole ? asRead(x) : std::optional<math::ExprId>();
    if (mlir::failed(read) || read->has_value()) {
      co_return mlir::failed(read) ? mlir::FailureOr<math::ExprId>()
                                   : made.try_emplace(x.value(), **read).first->second;
    }
    const math::Formula &f = math::node(queries.formulas(), x);
    math::Formula copy = f; // its arguments written
    bool changed = false;
    for (std::size_t i = 0; i < copy.args.size(); ++i) {
      MARBLE_CO_CHECK(arg, co_await std::pair(copy.args[i], !math::requires_bracket(copy.op, i)));
      changed = changed || *arg != copy.args[i];
      copy.args[i] = *arg;
    }
    // made without the units its arguments now are: ⟦i·[i < N]⟧ on Range N is ⟦i⟧, not ⟦i·1⟧
    mlir::FailureOr<math::ExprId> out =
        changed
            ? queries.answered(math::without_units(queries.formulas(), std::move(copy), queries.dialect().getBudget()))
            : mlir::FailureOr<math::ExprId>(x);
    // A complemented bracket as the one bracket it reads as, before any rule reads its sum (Written.h).
    if (mlir::succeeded(out)) {
      MARBLE_CO_CHECK(asBracket,
                      queries.answered(math::complement_as_one_bracket(queries.context(), queries.formulas(), *out)));
      if (asBracket->has_value()) {
        out = **asBracket;
        changed = true;
      }
    }
    if (mlir::succeeded(out) && !changed) {
      co_return whole ? made.try_emplace(x.value(), x).first->second : x;
    }
    if (mlir::succeeded(out) && x == root) { // the entry again, its operands written, which can make two of them equal
      MARBLE_CO_CHECK(regrouped, asPowers(comp, env, *out));
      out = regrouped->value_or(*out);
    }
    mlir::FailureOr<std::optional<math::ExprId>> again =
        mlir::failed(out) || !whole ? mlir::FailureOr<std::optional<math::ExprId>>(std::optional<math::ExprId>())
                                    : asRead(*out);
    if (mlir::failed(out) || mlir::failed(again)) {
      co_return mlir::failure();
    }
    const math::ExprId result = again->value_or(*out);
    co_return whole ? made.try_emplace(x.value(), result).first->second : result;
  };
  // and the whole without its units, those the program wrote too ([1·i < j] is [i < j], whose part is
  // bare): no formula holds x·1, x + 0 or x − 0
  mlir::FailureOr<math::ExprId> out = Frame::run({root, true}, write);
  return mlir::failed(out) ? out
                           : queries.answered(math::pruned(queries.formulas(), *out, queries.dialect().getBudget()));
}

mlir::FailureOr<TermId> Writer::written(TermId t, const Env &env) {
  return Traversal<mlir::FailureOr<TermId>>::run(visit(&Writer::writeTerm, this, t, env));
}

void Writer::remember(ScopedTerm key, TermId written) {
  if (done_.try_emplace(std::move(key), written).second) {
    build_.queries().keepMemoEntry();
  }
}

Traversal<mlir::FailureOr<TermId>> Writer::writeTerm(TermId t, const Env &env) {
  Terms &terms = build_.terms();
  // diagnostics from its queries, and the terms it makes, take t's location (at the import too)
  const Terms::At at(terms, terms.origin(t));
  const ScopedTerm key = scopedTerm(terms, t, env);
  if (const auto found = done_.find(key); found != done_.end()) {
    co_return found->second;
  }
  const Term &before = terms.at(t);
  Term term = before;
  bool changed = false;
  const OperandEnvs envs(terms, before, env);
  for (std::size_t i = 0; i < term.operands.size(); ++i) {
    TermId &operand = term.operands[i];
    MARBLE_CO_CHECK(part, co_await visit(&Writer::writeTerm, this, operand, envs.at(i)));
    changed = changed || *part != operand;
    operand = *part;
  }
  if (term.kind == Kind::comp || term.kind == Kind::scale) {
    // A scale's factor reads no axis: it is asked about as a formula of a comprehension with none.
    const ShapeType unit = build_.shape({});
    if (term.kind == Kind::scale && unitRow_.empty()) {
      unitRow_ = build_.fresh("w");
      unitCol_ = build_.fresh("w");
    }
    const Term scope =
        term.kind == Kind::comp
            ? term
            : Term{.kind = Kind::comp, .type = build_.type(unit, unit), .row = unitRow_, .col = unitCol_};
    std::optional<math::ExprId> compact;
    if (term.kind == Kind::scale) {
      Queries &queries = build_.queries();
      MARBLE_CO_CHECK(product, queries.answered(
                                   math::compact_literal_product(queries.context(), queries.formulas(), term.formula)));
      compact = *product;
    }
    mlir::FailureOr<math::ExprId> f =
        compact ? mlir::FailureOr<math::ExprId>(*compact) : formula(scope, env, term.formula);
    // A scale's factor as its distinct factors' powers, each in its canonical form where no larger, its literals
    // folded (math::as_powers). As built, scale floating's products of products (2·2·…·2 over a shared chain) print
    // exponentially and a factor keeps 1 + 2; the whole product's canonical form would expand a power of a sum such
    // as (a + … + h)^10 past the text budget.
    if (mlir::succeeded(f) && !compact && term.kind == Kind::scale) {
      f = build_.queries().asPowers(scope, env, *f);
    }
    MARBLE_CO_CHECK_OK(f);
    changed = changed || *f != term.formula;
    term.formula = *f;
    if (term.kind == Kind::scale) { // a factor whose literals fold to one scales nothing
      const math::Formula &g = math::node(build_.queries().formulas(), *f);
      const bool literal = g.op == math::FormulaOp::integer || g.op == math::FormulaOp::rational;
      if (literal && g.number == math::Rational(1)) {
        remember(key, term.operands.front());
        co_return term.operands.front();
      }
    }
  }
  MARBLE_CO_CHECK(built, changed ? terms.make(std::move(term)) : mlir::FailureOr<TermId>(t));
  const TermId out = *built;
  remember(key, out);
  if (out != t) { // what it made is written too
    remember(scopedTerm(terms, out, env), out);
  }
  co_return out;
}

} // namespace marble::normalize
