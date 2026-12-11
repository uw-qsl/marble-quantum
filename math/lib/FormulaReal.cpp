// Whether a formula is real by its form (Formula.h, real_by_form), and its conjugate pushed to the leaves
// (FormulaArena.h, conjugated). Both walk the graph operands first, each node once, since a shared formula can be
// exponentially larger as a tree: x·x squared 30 times is 2^30 nodes.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "FormulaArena.h"
#include "marble/math/Formula.h"

namespace marble::math {
namespace {

// Whether a formula is real, and whether it is at least 0, by its form. One memoized walk computes both facts for each
// node once, since a fresh walk at each √, log and power would be exponential in the depth of an alternating graph.
// `realTable` says whether a scalar table's entries are real.
class Signs {
public:
  Signs(const Formulas &formulas, std::function<bool(std::string_view)> realTable)
      : formulas_(formulas), realTable_(std::move(realTable)) {}

  bool real(ExprId e) { return facts(e).real; }
  bool nonnegative(ExprId e) { return facts(e).nonnegative; }

private:
  struct Facts {
    bool real = false;
    bool nonnegative = false;
  };

  Facts facts(ExprId e) {
    using Walk = TraversalFrame<ExprId, Facts>;
    return Walk::run(e, [this](ExprId value) -> Walk {
      if (const auto it = memo_.find(value.value()); it != memo_.end()) {
        co_return it->second;
      }
      const Formula &f = node(formulas_, value);
      using enum FormulaOp;
      const auto among = [&](std::initializer_list<FormulaOp> ops) {
        return std::ranges::find(ops, f.op) != ops.end();
      };
      // an index, a bracket, π and a literal are real; a const, i, a phase and a table's entry (unless real) are not
      Facts out{.real = sort(formulas_, value) == Sort::index || is_bracket(f.op) || among({rational, pi}),
                .nonnegative = is_bracket(f.op) || among({param, variable, pi, parity})};
      // Ask only for the facts the operation needs, in the same operand order.
      if (among({integer, rational})) {
        out.nonnegative = f.number.sign() >= 0;
      } else if (f.op == scalar_lookup) {
        out.real = realTable_ && realTable_(f.name);
      } else if (f.op == project) { // a variable's component, a natural
        out.nonnegative = node(formulas_, f.args[0]).op == variable;
      } else if (among({add, sub, mul, neg, quotient, conditional, div, bit_and, bit_xor, shr, shl, mod, sum, prod})) {
        // Compute both facts on the same operands. A failed conjunction needs no further operands.
        const bool realBySort = f.op != conditional && out.real;
        out.real = true;
        out.nonnegative = f.op != sub && f.op != neg;
        for (std::size_t i = f.op == conditional ? 1 : 0; i < f.args.size(); ++i) {
          if ((realBySort || !out.real) && !out.nonnegative) {
            break;
          }
          const Facts child = co_await f.args[i];
          out.real = out.real && (realBySort || child.real);
          out.nonnegative = out.nonnegative && child.nonnegative;
        }
      } else if (f.op == exp) { // e^x of a real x, positive
        out.real = out.nonnegative = (co_await f.args[0]).real;
      } else if (f.op == sqrt || f.op == log) { // of a number at least 0, real
        out.real = (co_await f.args[0]).nonnegative;
        out.nonnegative = f.op == sqrt && out.real;
      } else if (f.op == pow) { // a real's integer power, or a power of a number at least 0 to a real exponent
        const Facts base = (co_await f.args[0]);
        const Facts exponent = (co_await f.args[1]);
        out.nonnegative = base.nonnegative && exponent.real;
        out.real =
            out.real || out.nonnegative || (exponent.real && sort(formulas_, f.args[1]) == Sort::index && base.real);
      }
      memo_.emplace(value.value(), out);
      co_return out;
    });
  }

  const Formulas &formulas_;
  std::function<bool(std::string_view)> realTable_;
  ankerl::unordered_dense::map<std::uint32_t, Facts> memo_;
};

// conj of each operand: x / 0 = 0 = conj x / conj 0; a mod m = a − m·⌊Re(a/m)⌋, and Re(conj z) = Re z
bool distributes(FormulaOp op) {
  using enum FormulaOp;
  return op == add || op == sub || op == mul || op == neg || op == quotient || op == mod || op == exp ||
         op == conditional || op == sum || op == prod;
}

} // namespace

bool real_by_form(const Formulas &formulas, ExprId e, const std::function<bool(std::string_view)> &realTable) {
  return Signs(formulas, realTable).real(e);
}

namespace detail {

// Checks a node's arguments against its operation's signature and gives the node's sort (FormulaCheck.cpp).
std::expected<Sort, Error> check(const Formulas &formulas, const Formula &f);

// The conjugate is pushed through the operand's nodes on one explicit stack (TraversalFrame.h): formula() asks for
// the conjugate of conj's operand, and the conjugate of a node is made of its operands', each asked of the walk, which
// formulas nest as deeply as kMaxFormulaDepth.
std::expected<std::optional<ExprId>, Error> conjugated(Formulas &formulas, ExprId a, const Budget &budget) {
  Formulas::Arena &arena = formulas.arena();
  if (const auto it = arena.conjugates.find(a.value()); it != arena.conjugates.end()) {
    return it->second ? std::optional(ExprId(*it->second)) : std::nullopt;
  }
  using Walk = TraversalFrame<ExprId, std::expected<std::optional<ExprId>, Error>>;
  return Walk::run(a, [&](ExprId at) -> Walk {
    if (const auto it = arena.conjugates.find(at.value()); it != arena.conjugates.end()) {
      co_return it->second ? std::optional(ExprId(*it->second)) : std::nullopt;
    }
    const Formula &f = node(formulas, at); // the arena is a deque, so the reference survives interning
    Signs signs(formulas, {});
    std::optional<ExprId> out;
    // conj(e) as formula() makes it, once it is checked and e's conjugate `pushed` is in hand: that conjugate where e
    // has one, else the node conj(e) (formula() finds e's none kept)
    const auto conj_of = [&](ExprId e,
                             std::expected<std::optional<ExprId>, Error> pushed) -> std::expected<ExprId, Error> {
      if (!pushed.has_value()) {
        return std::unexpected(std::move(pushed).error());
      }
      if (pushed->has_value()) {
        return **pushed;
      }
      return formula(formulas, Formula{.op = FormulaOp::conj, .args = {e}}, budget);
    };
    if (signs.real(at)) { // its own conjugate
      out = at;
    } else if (f.op == FormulaOp::conj) {
      // A conjugated Index is real but scalar. Removing its scalar sort under a power can change its value.
      out = sort(formulas, f.args[0]) == Sort::index ? at : f.args[0];
    } else if (f.op == FormulaOp::im) { // conj i = −i
      MARBLE_CO_ASSIGN_OR_RETURN(out, formula(formulas, Formula{.op = FormulaOp::neg, .args = {at}}, budget));
    } else if (f.op == FormulaOp::phase) { // conj e^(2πi·e/m) = e^(−2πi·conj e / conj m), phase(x, 0) = 1 either way
      MARBLE_CO_RETURN_IF_ERROR(check(formulas, Formula{.op = FormulaOp::conj, .args = {f.args[0]}}));
      MARBLE_CO_TRY(e, conj_of(f.args[0], co_await f.args[0]));
      MARBLE_CO_RETURN_IF_ERROR(check(formulas, Formula{.op = FormulaOp::conj, .args = {f.args[1]}}));
      MARBLE_CO_TRY(m, conj_of(f.args[1], co_await f.args[1]));
      MARBLE_CO_TRY(minus, formula(formulas, Formula{.op = FormulaOp::neg, .args = {e}}, budget));
      MARBLE_CO_ASSIGN_OR_RETURN(out, formula(formulas, Formula{.op = FormulaOp::phase, .args = {minus, m}}, budget));
    } else if (f.op == FormulaOp::pow) { // conj(s^k) = (conj s)^k for an integer k; conj(s^t) = s^(conj t) for s ≥ 0
      const bool integer = sort(formulas, f.args[1]) == Sort::index;
      if (integer || signs.nonnegative(f.args[0])) { // else the branch cut: conj((−1)^(1/2)) = −i
        Formula made = f;
        const ExprId operand = f.args[integer ? 0 : 1];
        MARBLE_CO_RETURN_IF_ERROR(check(formulas, Formula{.op = FormulaOp::conj, .args = {operand}}));
        MARBLE_CO_ASSIGN_OR_RETURN(made.args[integer ? 0 : 1], conj_of(operand, co_await operand));
        MARBLE_CO_ASSIGN_OR_RETURN(out, formula(formulas, std::move(made), budget));
      }
    } else if (distributes(f.op)) { // a conditional's condition a bracket, real; a binder's variables keep their levels
      Formula made = f;
      for (std::size_t k = f.op == FormulaOp::conditional ? 1 : 0; k < f.args.size(); ++k) {
        MARBLE_CO_RETURN_IF_ERROR(check(formulas, Formula{.op = FormulaOp::conj, .args = {f.args[k]}}));
        MARBLE_CO_ASSIGN_OR_RETURN(made.args[k], conj_of(f.args[k], co_await f.args[k]));
      }
      MARBLE_CO_ASSIGN_OR_RETURN(out, formula(formulas, std::move(made), budget));
    } // else a const or a scalar table's entry: conj stays at a
    arena.conjugates.memoize(at.value(), out ? std::optional(out->value()) : std::nullopt);
    co_return out;
  });
}

std::expected<std::optional<ExprId>, Error> scalar_conjugate(Formulas &formulas, ExprId a, const Budget &budget) {
  Formulas::Arena &arena = formulas.arena();
  const auto ring = [&](ExprId e) {
    const FormulaOp op = arena.at(e).formula.op;
    return op == FormulaOp::add || op == FormulaOp::sub || op == FormulaOp::neg || op == FormulaOp::mul;
  };
  if (!ring(a)) {
    return std::nullopt;
  }
  // Every node reached is an Index: an Index sum, difference, negation or product has Index operands alone.
  using Walk = TraversalFrame<ExprId, std::expected<ExprId, Error>>;
  std::expected<ExprId, Error> pushed = Walk::run(a, [&](ExprId at) -> Walk {
    if (const auto it = arena.scalar_conjugates.find(at.value()); it != arena.scalar_conjugates.end()) {
      co_return ExprId(it->second);
    }
    ExprId out = at; // an integer literal, real, its own conjugate in a scalar sum or product
    if (ring(at)) {
      Formula made = node(formulas, at); // a copy: the operands are replaced by their conjugates
      for (ExprId &operand : made.args) {
        MARBLE_CO_ASSIGN_OR_RETURN(operand, (co_await operand));
      }
      MARBLE_CO_ASSIGN_OR_RETURN(out, formula(formulas, std::move(made), budget));
    } else if (node(formulas, at).op != FormulaOp::integer) { // formula() keeps conj at a non-ring node
      MARBLE_CO_ASSIGN_OR_RETURN(out, formula(formulas, Formula{.op = FormulaOp::conj, .args = {at}}, budget));
    }
    arena.scalar_conjugates.memoize(at.value(), out.value());
    co_return out;
  });
  if (!pushed.has_value()) {
    return std::unexpected(std::move(pushed).error());
  }
  return *pushed;
}

} // namespace detail
} // namespace marble::math
