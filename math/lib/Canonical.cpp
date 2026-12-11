// Canonical forms of formulas (Canonical.h): the driver, index operations, binders and index powers, and formula
// equality, which is equality of canonical forms. Brackets are Brackets.cpp's, scalar atoms Scalar.cpp's.

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "EqualPaths.h"
#include "FactoredProducts.h"
#include "FastPathChecks.h"
#include "PointValues.h"
#include "Predicates.h"
#include "ProductFactors.h"
#include "marble/math/Decide.h"
#include "marble/math/Faults.h"
#include "marble/math/Interval.h"
#include "marble/math/PolynomialPower.h"
#include "marble/math/Views.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::math {
namespace detail {
namespace {

// The opaque operation of op's row (FormulaOps.def), for the rows that name one.
std::expected<OpaqueOp, Error> opaque_of(FormulaOp op) {
  const std::optional<OpaqueOp> out = info(op).opaque;
  if (!out.has_value()) {
    return internal_error(std::format("{} names no opaque operation", name(op)));
  }
  return *out;
}

} // namespace

Canonicalizer::Canonicalizer(Context *ctx, Formulas *formulas, const Scope *scope, Meter *meter,
                             IndexPowers indexPowers)
    : ctx_(*ctx), formulas_(*formulas), scope_id_(intern_scope(*ctx, *scope)), meter_(*meter),
      indexPowers_(indexPowers), ranges_(ctx, formulas, scope, meter, this) {}

std::expected<PolyId, Error> Canonicalizer::of(ExprId e) { return answerOf(form_of(e)); }

std::expected<std::variant<PolyId, Canonicalizer::Question>, Error> Canonicalizer::question(ExprId e) {
  if (!scope_id_) {
    return std::unexpected(scope_id_.error());
  }
  const Formulas::Arena::Entry &entry = formulas_.arena().at(e);
  if (entry.sort == Sort::tuple) {
    return fail(ErrorCode::misuse, "a tuple has no canonical form; its components do");
  }
  // A formula that reads a bound variable is this call's question under the binders around it; one that reads none is
  // the Context's, under the scope.
  const FormulaUnderBinders asked = ranges_.under_binders(e);
  auto &shared = ctx_.store().canonical_memo;
  const std::uint64_t in_scope = pair_key(e.value(), *scope_id_);
  const bool local = indexPowers_ == IndexPowers::expand || asked.reads_a_binder();
  if (local) {
    if (const auto found = open_memo_.find(asked); found != open_memo_.end()) {
      return PolyId(found->second);
    }
  } else if (const auto found = shared.find(in_scope); found != shared.end()) {
    return PolyId(found->second);
  }
  // The form reads the scope's extents only where e names an axis: under the scope narrowed to those axes, it is the
  // same formula's in another comprehension that differs only in axes e leaves unnamed (bracket signs' alternatives,
  // each a loader with one comparison less, its other components numbered again).
  auto &narrowed = ctx_.store().narrowed_canonical_memo;
  const std::optional<std::uint32_t> narrowed_id =
      local ? std::nullopt : narrowed_scope(ctx_, formulas_, e, ctx_.store().scopes[*scope_id_].scope);
  const std::optional<std::uint64_t> in_narrowed =
      narrowed_id ? std::optional(pair_key(e.value(), *narrowed_id)) : std::nullopt;
  if (in_narrowed) {
    if (const auto found = narrowed.find(*in_narrowed); found != narrowed.end()) {
      const std::uint32_t form = found->second;
      shared.memoize(in_scope, form);
      return PolyId(form);
    }
  }
  return Question{.asked = asked, .local = local, .in_scope = in_scope, .in_narrowed = in_narrowed};
}

Canonicalizer::Step<PolyId> Canonicalizer::computed_form(ExprId e, Question asked) {
  const Formulas::Arena::Entry &entry = formulas_.arena().at(e);
  MARBLE_CO_RETURN_IF_ERROR(meter_.spend(1, "a canonical form"));
  MARBLE_CO_TRY(written, (co_await visit(&Canonicalizer::compute, this, e)));
  if (const auto &refusal = ctx_.meter_refusal()) {
    co_return std::unexpected(*refusal);
  }
  MARBLE_CO_TRY(single, (co_await one_value(written)));
  const PolyId computed = single.value_or(written);
  // The form has the formula's sort: a scalar formula's index form is embedded (x / 1, 2.0 * 1); an index formula's
  // scalar form is a broken rule.
  if (entry.sort == Sort::index && ctx_.sort(computed) == Sort::scalar) {
    co_return internal_error(std::format("the index formula {} has a scalar canonical form", text(formulas_, e)));
  }
  PolyId out = computed;
  if (entry.sort == Sort::scalar) {
    MARBLE_CO_ASSIGN_OR_RETURN(out, scalar_within(ctx_, computed, &meter_));
  }
  if (meter_.exhausted()) { // a form some decision gave up on depends on the budget: refused, never memoized
    co_return meter_.work_refusal("a canonical form");
  }
  if (asked.local) {
    open_memo_.emplace(asked.asked, out.value());
  } else {
    ctx_.store().canonical_memo.memoize(asked.in_scope, out.value());
    if (asked.in_narrowed) {
      ctx_.store().narrowed_canonical_memo.memoize(*asked.in_narrowed, out.value());
    }
  }
  co_return out;
}

Canonicalizer::Step<PolyId> Canonicalizer::compute(ExprId e) {
  const Formula &f = node(formulas_, e); // the arena never moves what it holds
  if (f.op == FormulaOp::rational) {     // defined forms, kept as a literal and atoms rather than unfolded
    co_return ctx_.constant(f.number, Sort::scalar);
  }
  if (f.op == FormulaOp::im || f.op == FormulaOp::pi) {
    co_return opaque(f.op == FormulaOp::im ? OpaqueOp::im : OpaqueOp::pi, {});
  }
  if (f.op == FormulaOp::mod) { // folded before its definition below keeps div(a, m) (CanonicalPowers.cpp)
    MARBLE_CO_TRY(residue, (co_await visit(&Canonicalizer::constant_mod, this, f.args[0], f.args[1])));
    if (residue.has_value()) {
      co_return *residue;
    }
  }
  if (is_defined(f.op)) { // a defined form is its definition's (definitions, folded or unfolded)
    MARBLE_CO_TRY(definition, unfold(formulas_, e));
    co_return (co_await form_of(definition));
  }
  std::vector<PolyId> args;
  if (f.op != FormulaOp::pow && f.op != FormulaOp::project && f.op != FormulaOp::eq && f.op != FormulaOp::lt &&
      f.op != FormulaOp::sum && f.op != FormulaOp::prod) {
    args.reserve(f.args.size());
    for (const ExprId arg : f.args) {
      MARBLE_CO_TRY(value, (co_await form_of(arg)));
      args.push_back(value);
    }
  }
  switch (f.op) {
  case FormulaOp::variable:
    co_return variable(f);
  case FormulaOp::integer:
    co_return ctx_.constant(f.number);
  case FormulaOp::param:
    co_return ctx_.symbol(param_symbol(ctx_, f.name));
  case FormulaOp::add:
    co_return sum_within(ctx_, args, &meter_);
  case FormulaOp::mul:
    co_return product_of(std::move(args));
  case FormulaOp::div:
    co_return (co_await visit(&Canonicalizer::divided, this, args[0], args[1]));
  case FormulaOp::bit_and:
  case FormulaOp::shr:
  case FormulaOp::shl:
  case FormulaOp::parity: {
    MARBLE_CO_TRY(op, opaque_of(f.op));
    co_return opaque(op, args); // a number operand is floored in the formula (Formulas.cpp)
  }
  case FormulaOp::pow: // the integer power where the node is one (its base and exponent), else the number power
    co_return sort(formulas_, e) == Sort::index
        ? co_await visit(&Canonicalizer::index_power, this, f.args[0], f.args[1])
        : co_await visit(&Canonicalizer::scalar_power, this, f.args[0], f.args[1]);
  case FormulaOp::project:
    co_return (co_await form_of(node(formulas_, f.args[0]).args[f.path[0] - 1]));
  case FormulaOp::lookup:
  case FormulaOp::scalar_lookup:
  case FormulaOp::constant:
    co_return declared(f, args);
  case FormulaOp::sum:
  case FormulaOp::prod:
    co_return (co_await visit(&Canonicalizer::binder, this, f));
  case FormulaOp::eq:
    co_return (co_await visit(&Canonicalizer::equality, this, f.args[0], f.args[1]));
  case FormulaOp::lt:
    co_return (co_await visit(&Canonicalizer::less, this, f.args[0], f.args[1]));
  case FormulaOp::quotient:
    co_return (co_await visit(&Canonicalizer::quotient, this, args[0], args[1]));
  case FormulaOp::exp:
  case FormulaOp::log:
  case FormulaOp::sqrt: {
    MARBLE_CO_TRY(op, opaque_of(f.op));
    co_return transcendental(op, args[0]);
  }
  case FormulaOp::conj:
    co_return conjugate(args[0]);
  case FormulaOp::tuple:
    co_return fail(ErrorCode::misuse, "a tuple has no canonical form; its components do");
    // The defined forms, unfolded above: listed from the table, so that -Wswitch-enum sees every enumerator.
#define MARBLE_CASE_primitive(op)
#define MARBLE_CASE_defined(op) case FormulaOp::op:
#define MARBLE_FORMULA_OP(op, syntax, spelling, level, low, high, operands, result, form, opaque) MARBLE_CASE_##form(op)
#include "marble/math/FormulaOps.def"
#undef MARBLE_CASE_primitive
#undef MARBLE_CASE_defined
    break;
  }
  co_return internal_error(std::format("canonical: {}", name(f.op)));
}

std::expected<PolyId, Error> Canonicalizer::variable(const Formula &f) {
  if (f.bound == 0) {
    MARBLE_TRY(symbol, ctx_.var(f.name, f.path));
    return ctx_.symbol(symbol);
  }
  // A bound variable keeps its de Bruijn index: a formula's binders are its canonical form's isum and iprod, one for
  // one, so the indices mean the same there.
  return ctx_.symbol(
      intern_symbol(ctx_, Symbol{.kind = SymbolKind::var, .name = std::to_string(f.bound), .path = f.path}));
}

// A const or a table's entry: an atom named by it (answer_for checked that the Context declares it, of the node's sort
// and arity).
std::expected<PolyId, Error> Canonicalizer::declared(const Formula &f, std::span<const PolyId> args) {
  const OpaqueOp op = f.op == FormulaOp::constant ? OpaqueOp::value
                      : f.op == FormulaOp::lookup ? OpaqueOp::lookup
                                                  : OpaqueOp::slookup;
  return subscripted(op, args, f.name);
}

// A sum or product over a shape, of the canonical body over its extents' canonical forms: a sum by linearity
// (CanonicalSums.cpp), a product as the atom iprod.
Canonicalizer::Step<PolyId> Canonicalizer::binder(const Formula &f) {
  std::vector<PolyId> shape;
  shape.reserve(f.shape.size());
  for (const ExprId extent : f.shape) {
    MARBLE_CO_TRY(size, (co_await form_of(extent)));
    MARBLE_CO_RETURN_IF_ERROR(extent_checked(ctx_, name(f.op), Owner::binder, size, meter_));
    shape.push_back(size);
  }
  ranges_.enter(shape);
  std::expected<PolyId, Error> body = co_await form_of(f.args[0]);
  ranges_.leave();
  if (!body.has_value()) {
    co_return body;
  }
  co_return f.op == FormulaOp::sum ? linear_sum(shape, *body) : bound(OpaqueOp::iprod, shape, *body);
}

std::expected<PolyId, Error> Canonicalizer::difference(PolyId a, PolyId b) {
  MARBLE_TRY(minus, scale(ctx_, b, Rational(-1), &meter_));
  const std::array parts = {a, minus};
  return sum_within(ctx_, parts, &meter_);
}

// The product of the operands of a *. Single terms are multiplied at once (monomials_product), sorting the factors
// once instead of rebuilding the monomial so far at each operand; otherwise one product at a time, each reduced.
std::expected<PolyId, Error> Canonicalizer::product_of(std::vector<PolyId> parts) {
  if (parts.size() > 1 && std::ranges::all_of(parts, [&](PolyId p) { return ctx_.terms(p).size() == 1; })) {
    MARBLE_TRY(out, monomials_product(ctx_, std::move(parts), meter_));
    return reduce(out);
  }
  PolyId out = ctx_.constant(Rational(1));
  for (const PolyId part : parts) {
    MARBLE_ASSIGN_OR_RETURN(out, product(out, part));
  }
  return out;
}

std::expected<PolyId, Error> Canonicalizer::product(PolyId a, PolyId b) {
  MARBLE_TRY(out, mul_within(ctx_, a, b, meter_));
  return reduce(out);
}

std::expected<PolyId, Error> Canonicalizer::opaque(OpaqueOp op, std::span<const PolyId> args, std::string_view name) {
  return opaque_within(ctx_, op, args, name, meter_, indexPowers_);
}

} // namespace detail

std::expected<PolyId, Error> canonical(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  return detail::metered(ctx, [&]() -> std::expected<PolyId, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
    detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
    return canonicalizer.of(e);
  });
}

namespace detail {

std::expected<bool, Error> even(Context &ctx, PolyId p, const Scope &scope) {
  if (ctx.sort(p) != Sort::index) {
    return false;
  }
  for (const Term &t : ctx.terms(p)) {
    if (!t.coefficient.is_integer()) {
      return false;
    }
    bool two = trailing_zeros(t.coefficient.numerator()) > 0;
    for (const Factor &f : ctx.factors(t.monomial)) { // 2^k, k >= 1 decided
      const Symbol s = ctx.data(f.symbol);            // a copy: the store grows below
      if (!two && s.kind == SymbolKind::power && s.name.empty() && s.prime == Integer(2)) {
        MARBLE_TRY(past, ctx.sub(s.args.front(), ctx.constant(Rational(1), Sort::index)));
        MARBLE_TRY(decided, nonneg(ctx, past, scope));
        two = decided == Tri::true_;
      }
    }
    if (!two) {
      return false;
    }
  }
  return true;
}

} // namespace detail

std::expected<bool, Error> even(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  MARBLE_TRY(p, canonical(ctx, formulas, e, scope));
  return detail::even(ctx, p, scope);
}

namespace {

// Products with the same factors (the factors view, Views.h: the operands of * flattened, s / t as s · (1 / t)) are
// equal by commutativity and associativity. Checked before a canonical product would expand the factors' sums: k
// sums multiplied out cost about k² terms, their factors k (a weight pulled out of an entry, Π (b + m) · [i = j],
// against the entry [i = j] · Π (b + m)).
std::expected<bool, Error> same_product_factors(const Context &ctx, Formulas &formulas, ExprId a, ExprId b) {
  if (a == b) {
    return true;
  }
  if (!reads_as_product(formulas, a) || !reads_as_product(formulas, b)) {
    return false;
  }
  MARBLE_TRY(left, detail::count_product_factors(ctx, formulas, a));
  MARBLE_TRY(right, detail::count_product_factors(ctx, formulas, b));
  if (left.size() != right.size()) {
    return false;
  }
  for (const auto &[factor, copies] : left) {
    const auto found = right.find(factor);
    if (found == right.end() || found->second != copies) {
      return false;
    }
  }
  return true;
}

// Whether a product is proved to differ from a number c ≥ 0 at every point by its factors' ranges alone: every factor
// of the factors view (Views.h) an integer at least a constant lo ≥ 1, and the product of those lo past c. It is then
// at least that product everywhere. Read before the canonical product, which multiplies the factors' sums out: k sums
// cost about k² terms there (a weight Π (a + m) asked whether it is 1), their ranges k.
std::expected<bool, Error> product_past_number(Context &ctx, Formulas &formulas, ExprId product, ExprId number,
                                               const Scope &scope) {
  const Formula &literal = node(formulas, number);
  if ((literal.op != FormulaOp::integer && literal.op != FormulaOp::rational) || literal.number.sign() < 0 ||
      !reads_as_product(formulas, product)) {
    return false;
  }
  MARBLE_TRY(parts, detail::count_product_factors(ctx, formulas, product));
  // each number built and each product below charged by its operands' sizes before it is computed
  detail::Meter &meter = detail::meter_of(ctx);
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::built_ops(literal.number), "a product's bound"));
  const Integer target = floor(literal.number);
  const auto multiply = [&](Integer &into, const Integer &by) -> std::expected<void, Error> {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::product_ops(detail::limbs(into.bits()), detail::limbs(by.bits())) +
                                               detail::limbs(target.bits()),
                                           "a product's bound"));
    into *= by;
    return {};
  };
  Integer least(1);
  bool exceeds = least > target;
  for (const auto &[factor, copies] : parts) {
    const ExprId part(factor);
    if (!integral(formulas, part)) {
      return false;
    }
    MARBLE_TRY(range, interval(ctx, formulas, part, scope));
    auto lo = range ? ctx.constant_value(range->lo) : std::nullopt;
    if ((!lo || *lo < Rational(1)) && is_bracket(node(formulas, part).op)) {
      // A bracket's interval may be [0, 1] even where its comparison is proved.
      MARBLE_TRY(decided, canonical(ctx, formulas, part, scope));
      lo = ctx.constant_value(decided);
    }
    if (!lo || *lo < Rational(1)) {
      return false;
    }
    Integer power = -floor(-*lo);
    if (exceeds || power == Integer(1)) {
      continue;
    }
    // At least 2^copies. Once above the target, the remaining factors only need to be at least 1.
    const auto exponent = copies.as_natural_at_most(target.bits());
    if (!exponent) {
      exceeds = true;
      continue;
    }
    for (std::uint64_t remaining = *exponent; remaining != 0 && !exceeds; remaining >>= 1U) {
      if (power > target) {
        exceeds = true;
        break;
      }
      if ((remaining & 1U) != 0) {
        MARBLE_RETURN_IF_ERROR(multiply(least, power));
        exceeds = least > target;
      }
      if (remaining > 1 && !exceeds) {
        MARBLE_RETURN_IF_ERROR(multiply(power, power)); // FLINT's product takes an operand that is its output
      }
    }
  }
  return exceeds;
}

// a and b with the terms their summands share taken out: each summand read as c · t (the summands view and
// `coefficient`, Views.h), each term t's coefficients netted between the sides, and what is left written as two sums,
// the terms netted above 0 on a's side and those below 0 on b's (an empty side is 0). Canonical forms add, so a and b
// are equal exactly where what is left is, and every question after this one is asked of that alone: q against q + d
// asks 0 against d, where q's canonical form would multiply its k factors out into about k² terms. nullopt where the
// two share no term. Work linear in the summands and their numbers.
std::expected<std::optional<std::pair<ExprId, ExprId>>, Error>
without_shared_summands(const Context &ctx, Formulas &formulas, ExprId a, ExprId b) {
  const auto sum = [&](ExprId e) {
    const FormulaOp op = node(formulas, e).op;
    return op == FormulaOp::add || op == FormulaOp::sub || op == FormulaOp::neg;
  };
  if (!sum(a) && !sum(b)) {
    return std::nullopt;
  }
  detail::Meter &meter = detail::meter_of(ctx);
  std::vector<ExprId> terms; // each term once, in the order first read
  llvm::DenseMap<std::uint32_t, std::pair<Rational, std::array<bool, 2>>> netted; // its coefficient, the sides it is on
  for (std::size_t side = 0; side < 2; ++side) {
    MARBLE_TRY(parts, summands(formulas, side == 0 ? a : b));
    for (const ExprId part : parts) {
      auto [c, term] = coefficient(formulas, part);
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::built_ops(c) + detail::kVectorEntryOps, "a sum's shared terms"));
      auto [at, added] = netted.try_emplace(term.value(), Rational(0), std::array<bool, 2>{false, false});
      if (added) {
        terms.push_back(term);
      }
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::sum_ops(at->second.first, c), "a sum's shared terms"));
      at->second.first = side == 0 ? at->second.first + c : at->second.first - c;
      at->second.second.at(side) = true;
    }
  }
  if (llvm::none_of(netted, [](const auto &entry) { return entry.second.second[0] && entry.second.second[1]; })) {
    return std::nullopt;
  }
  std::array<std::vector<ExprId>, 2> left_over;
  for (const ExprId term : terms) {
    const Rational &c = netted.find(term.value())->second.first;
    if (c.is_zero()) {
      continue;
    }
    const std::size_t side = c.sign() > 0 ? 0 : 1;
    const Rational magnitude = c.sign() > 0 ? c : -c;
    if (magnitude == Rational(1)) {
      left_over.at(side).push_back(term);
      continue;
    }
    // the literals netted are integers and decimals, whose sums are too; a sum no literal can write leaves the two
    // as they are
    const std::expected<ExprId, Error> number = formula(
        formulas, Formula{.op = magnitude.is_integer() ? FormulaOp::integer : FormulaOp::rational, .number = magnitude},
        ctx.budget());
    if (!number.has_value()) {
      return number.error().code == ErrorCode::misuse ? std::expected<std::optional<std::pair<ExprId, ExprId>>, Error>()
                                                      : std::unexpected(number.error());
    }
    MARBLE_TRY(scaled, formula(formulas, Formula{.op = FormulaOp::mul, .args = {*number, term}}, ctx.budget()));
    left_over.at(side).push_back(scaled);
  }
  std::array<ExprId, 2> written{};
  for (std::size_t side = 0; side < 2; ++side) {
    std::vector<ExprId> &parts = left_over.at(side);
    if (parts.empty()) {
      MARBLE_ASSIGN_OR_RETURN(written.at(side), formula(formulas, Formula{.number = Rational(0)}, ctx.budget()));
    } else if (parts.size() == 1) {
      written.at(side) = parts.front();
    } else {
      MARBLE_ASSIGN_OR_RETURN(written.at(side),
                              formula(formulas, Formula{.op = FormulaOp::add, .args = std::move(parts)}, ctx.budget()));
    }
  }
  return std::optional(std::pair(written[0], written[1]));
}

// Whether two products are equal by their factors' canonical forms (the factors view, Views.h): equal normal forms
// (FactoredProducts.h), so that factors spelled apart ((17 + x) for (x + 17)), scaled (2·x + 2 for x + 1) or reordered
// are found equal from k small forms, where the canonical product would multiply k sums out. False where the normal
// forms differ, which does not make the products unequal: the caller decides that.
std::expected<bool, Error> same_normal_products(Context &ctx, Formulas &formulas, detail::Canonicalizer &canonicalizer,
                                                ExprId a, ExprId b) {
  if (!reads_as_product(formulas, a) || !reads_as_product(formulas, b)) {
    return false;
  }
  std::array<detail::NormalProduct, 2> normal;
  for (std::size_t side = 0; side < 2; ++side) {
    MARBLE_TRY(parts, detail::count_product_factors(ctx, formulas, side == 0 ? a : b));
    std::vector<std::pair<PolyId, std::uint64_t>> factors;
    factors.reserve(parts.size());
    for (const auto &[factor, copies] : parts) {
      // multiplicities a product's graph can double at each level: past 2^32 each, the canonical forms decide
      const std::optional<std::uint64_t> count = copies.as_natural_at_most(UINT32_MAX);
      if (!count.has_value()) {
        return false;
      }
      MARBLE_TRY(form, canonicalizer.of(ExprId(factor)));
      factors.emplace_back(form, *count);
    }
    MARBLE_TRY(product, detail::normal_product(ctx, factors, detail::meter_of(ctx)));
    if (!product.has_value()) {
      return false;
    }
    normal.at(side) = *product;
  }
  return normal[0] == normal[1];
}

} // namespace

namespace {

// The canonical forms of a and b compared: an index value equals its scalar embedding (the embedding lemma), so two of
// different sorts compare as scalars.
std::expected<bool, Error> same_canonical_forms(Context &ctx, detail::Canonicalizer &canonicalizer, ExprId a,
                                                ExprId b) {
  MARBLE_TRY(x, canonicalizer.of(a));
  MARBLE_TRY(y, canonicalizer.of(b));
  if (ctx.sort(x) == ctx.sort(y)) {
    return x == y;
  }
  MARBLE_TRY(scalar_x, detail::scalar_within(ctx, x, &detail::meter_of(ctx)));
  MARBLE_TRY(scalar_y, detail::scalar_within(ctx, y, &detail::meter_of(ctx)));
  return scalar_x == scalar_y;
}

using detail::EqualAnswer;
using detail::EqualPath;

// equal's paths in order, on a scope sized for a and b.
std::expected<EqualAnswer, Error> answer_by_paths(Context &ctx, Formulas &formulas, ExprId first, ExprId second,
                                                  const Scope &scope) {
  ExprId a = first;
  ExprId b = second;
  MARBLE_TRY(same_factors, same_product_factors(ctx, formulas, a, b));
  if (same_factors) {
    return EqualAnswer{.equal = true, .path = EqualPath::same_factors};
  }
  // Values that differ at a point of the scope refute equal forms (PointValues.h), in work linear in the formulas;
  // the point is moved into the domain's constraints first, and asked only where they hold there.
  detail::PointValues point(&ctx, &formulas, &scope, &detail::meter_of(ctx));
  MARBLE_TRY(in_domain, point.lies_in_domain());
  if (in_domain) {
    MARBLE_TRY(at_a, point.modular(a));
    if (at_a.has_value()) {
      MARBLE_TRY(at_b, point.modular(b));
      if (at_b.has_value() && *at_a != *at_b) {
        return EqualAnswer{.equal = false, .path = EqualPath::point};
      }
    }
  }
  // Where the point refutes nothing (values that agree, or none), the terms the two share cancel before any
  // canonical form reads them: q against q + 2^61 - 1 agrees at the point and is decided on 0 against 2^61 - 1.
  MARBLE_TRY(left_over, without_shared_summands(ctx, formulas, a, b));
  const bool cancelled = left_over.has_value();
  if (cancelled) {
    std::tie(a, b) = *left_over;
    MARBLE_TRY(same_left_over, same_product_factors(ctx, formulas, a, b));
    if (same_left_over) {
      return EqualAnswer{.equal = true, .path = EqualPath::same_factors, .cancelled = true};
    }
  }
  MARBLE_TRY(a_past_b, product_past_number(ctx, formulas, a, b, scope));
  MARBLE_TRY(b_past_a, product_past_number(ctx, formulas, b, a, scope));
  if (a_past_b || b_past_a) {
    return EqualAnswer{.equal = false, .path = EqualPath::product_past_number, .cancelled = cancelled};
  }
  detail::Canonicalizer canonicalizer(&ctx, &formulas, &scope, &detail::meter_of(ctx));
  MARBLE_TRY(same_normal, same_normal_products(ctx, formulas, canonicalizer, a, b));
  if (same_normal) {
    return EqualAnswer{.equal = true, .path = EqualPath::normal_products, .cancelled = cancelled};
  }
  MARBLE_TRY(compact, detail::equal_comparison_products(ctx, formulas, canonicalizer, a, b));
  if (compact) {
    return EqualAnswer{.equal = *compact, .path = EqualPath::comparison_products, .cancelled = cancelled};
  }
  MARBLE_TRY(same, same_canonical_forms(ctx, canonicalizer, a, b));
  return EqualAnswer{.equal = same, .path = EqualPath::canonical_forms, .cancelled = cancelled};
}

} // namespace

namespace detail {

std::string_view path_name(EqualPath path) {
  switch (path) {
  case EqualPath::same_factors:
    return "the same factors";
  case EqualPath::point:
    return "a value at a point";
  case EqualPath::product_past_number:
    return "a product past a number";
  case EqualPath::normal_products:
    return "normal products";
  case EqualPath::comparison_products:
    return "comparison products";
  case EqualPath::canonical_forms:
    return "canonical forms";
  }
  std::unreachable();
}

std::expected<EqualAnswer, Error> equal_answer(Context &ctx, Formulas &formulas, ExprId a, ExprId b,
                                               const Scope &scope) {
  return metered(ctx, [&]() -> std::expected<EqualAnswer, Error> {
    MARBLE_TRY(sized, answer_for(ctx, formulas, {a, b}, scope));
    return answer_by_paths(ctx, formulas, a, b, sized->scope);
  });
}

std::expected<bool, Error> equal_canonical_forms(Context &ctx, Formulas &formulas, ExprId a, ExprId b,
                                                 const Scope &scope) {
  return metered(ctx, [&]() -> std::expected<bool, Error> {
    MARBLE_TRY(sized, answer_for(ctx, formulas, {a, b}, scope));
    Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &meter_of(ctx));
    return same_canonical_forms(ctx, canonicalizer, a, b);
  });
}

} // namespace detail

std::expected<bool, Error> equal(Context &ctx, Formulas &formulas, ExprId a, ExprId b, const Scope &scope) {
  return detail::metered(ctx, [&]() -> std::expected<bool, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {a, b}, scope));
    MARBLE_TRY(answer, answer_by_paths(ctx, formulas, a, b, sized->scope));
    if constexpr (detail::kChecksFastPaths) {
      if (answer.path != EqualPath::canonical_forms && a != b) { // a formula is equal to itself: nothing to check
        const std::optional<bool> reference = detail::checked_reference(ctx, [&] {
          detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
          return same_canonical_forms(ctx, canonicalizer, a, b);
        });
        if (reference.has_value() && *reference != answer.equal) {
          return detail::fast_path_fault(
              "equal",
              std::format("{}{}", path_name(answer.path), answer.cancelled ? ", the shared summands cancelled" : ""),
              answer.equal ? "equal" : "unequal", *reference ? "equal" : "unequal",
              std::format("{} against {}", text(formulas, a, ctx.budget()), text(formulas, b, ctx.budget())));
        }
      }
    }
    return answer.equal;
  });
}

namespace {

bool has_unexpanded_size_power(const Context &ctx, PolyId value) {
  std::vector<PolyId> pending{value};
  ankerl::unordered_dense::set<std::uint32_t> seen;
  while (!pending.empty()) {
    const PolyId next = pending.back();
    pending.pop_back();
    if (!seen.insert(next.value()).second) {
      continue;
    }
    for (const Term &term : ctx.terms(next)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &symbol = ctx.data(factor.symbol);
        if (symbol.kind == SymbolKind::opaque && symbol.op == OpaqueOp::pow && ctx.terms(symbol.args[0]).size() > 1) {
          const std::optional<Rational> exponent = ctx.constant_value(symbol.args[1]);
          if (exponent && exponent->numerator().as_natural_at_most(detail::kMaxExponent)) {
            return true;
          }
        }
        pending.insert(pending.end(), symbol.args.begin(), symbol.args.end());
      }
    }
  }
  return false;
}

} // namespace

std::expected<bool, Error> equal_sizes(Context &ctx, Formulas &formulas, ExprId a, ExprId b) {
  return detail::metered(ctx, [&]() -> std::expected<bool, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {a, b}));
    detail::Meter &meter = detail::meter_of(ctx);
    detail::Canonicalizer compact(&ctx, &formulas, &sized->scope, &meter);
    MARBLE_TRY(x, compact.of(a));
    MARBLE_TRY(y, compact.of(b));
    if (x == y) {
      return true;
    }
    if (!has_unexpanded_size_power(ctx, x) && !has_unexpanded_size_power(ctx, y)) {
      return false;
    }
    // A type comparison needs the old polynomial proof where compact representations differ.
    detail::Canonicalizer expanded(&ctx, &formulas, &sized->scope, &meter, detail::IndexPowers::expand);
    MARBLE_TRY(full_x, expanded.of(a));
    MARBLE_TRY(full_y, expanded.of(b));
    return full_x == full_y;
  });
}

} // namespace marble::math
