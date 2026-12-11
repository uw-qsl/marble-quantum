// PointValues (PointValues.h): a formula's value at one point of its scope, modulo 2^61 - 1.

#include "PointValues.h"

#include <array>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "Cost.h"
#include "FormulaArena.h"
#include "Residues.h"
#include "marble/math/PointValue.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {
namespace {

// FNV-1a: an offset fixed by a name, the same on every platform.
std::uint64_t name_hash(std::string_view text) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const char c : text) {
    hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
  }
  return hash;
}
// Small offsets keep the point's values a few bits long, so that a comparison's sides stay cheap; two names rarely
// share one, which keeps the point generic.
constexpr std::uint64_t kOffsets = 29;

bool comparison(FormulaOp op) {
  return op == FormulaOp::eq || op == FormulaOp::ne || op == FormulaOp::lt || op == FormulaOp::le ||
         op == FormulaOp::gt || op == FormulaOp::ge;
}

} // namespace

std::expected<const Integer *, Error> PointValues::parameter(const std::string &name) {
  if (const auto found = parameters_.find(name); found != parameters_.end()) {
    return &found->second;
  }
  const Integer minimum = ctx_.domain().minimum(name);
  MARBLE_RETURN_IF_ERROR(
      meter_.spend_ops(SaturatingCount(limbs(minimum.bits())) * kBuiltLimbOps, "a value at a point"));
  const Integer value = minimum + Integer(static_cast<std::int64_t>(1 + (name_hash(name) % kOffsets)));
  return &parameters_.emplace(name, value).first->second;
}

std::expected<bool, Error> PointValues::lies_in_domain() {
  const std::span<const Domain::Constraint> constraints = ctx_.domain().constraints();
  if (constraints.empty()) {
    return true;
  }
  std::vector<PolyId> sides;
  sides.reserve(constraints.size());
  for (const Domain::Constraint &constraint : constraints) {
    std::expected<PolyId, Error> side = ctx_.parse(constraint.expr);
    if (!side.has_value()) {
      // A constraint that is no polynomial in the parameters (3 - 2 * 0^n) has no value read here: the point is not
      // placed, and nothing is refuted at it. Only a stop of the work or a fault ends the question.
      if (side.error().code == ErrorCode::parse || side.error().code == ErrorCode::domain) {
        return false;
      }
      return std::unexpected(std::move(side).error());
    }
    sides.push_back(*side);
  }
  // a parameter's value at the point: its minimum plus the offset its name fixes, kept for the values read after
  const auto value_of = [&](const std::string &name) -> Integer & {
    if (const auto found = parameters_.find(name); found != parameters_.end()) {
      return found->second;
    }
    const Integer value =
        ctx_.domain().minimum(name) + Integer(static_cast<std::int64_t>(1 + (name_hash(name) % kOffsets)));
    return parameters_.emplace(name, value).first->second;
  };
  for (std::size_t round = 0; round <= 2 * constraints.size(); ++round) {
    bool hold = true;
    for (std::size_t i = 0; i < constraints.size(); ++i) {
      Rational value;
      std::optional<std::pair<std::string, Rational>> raisable; // a parameter p of a term c·p with c > 0
      for (const Term &term : ctx_.terms(sides[i])) {
        const std::span<const Factor> powers = ctx_.factors(term.monomial);
        MARBLE_RETURN_IF_ERROR(
            meter_.spend_ops((SaturatingCount(powers.size()) + 1) * kVectorEntryOps, "a point in the domain"));
        Rational monomial = term.coefficient;
        for (const Factor &power : powers) {
          const Symbol &symbol = ctx_.data(power.symbol);
          if (symbol.kind != SymbolKind::param) {
            return false; // a constraint on anything but parameters: the point is not placed
          }
          MARBLE_TRY(at_point, pow_charged(value_of(symbol.name), power.exponent, meter_));
          MARBLE_RETURN_IF_ERROR(meter_.spend_ops(product_ops(monomial, Rational(at_point)), "a point in the domain"));
          monomial *= Rational(at_point);
        }
        if (powers.size() == 1 && powers.front().exponent == 1 && term.coefficient.sign() > 0) {
          raisable.emplace(ctx_.data(powers.front().symbol).name, term.coefficient);
        }
        MARBLE_RETURN_IF_ERROR(meter_.spend_ops(sum_ops(value, monomial), "a point in the domain"));
        value += monomial;
      }
      const Rational bound(constraints[i].bound);
      if (value >= bound) {
        continue;
      }
      hold = false;
      if (!raisable.has_value()) {
        return false;
      }
      MARBLE_TRY(quotient, divide(bound - value, raisable->second));
      Integer &raised = value_of(raisable->first);
      raised = raised - floor(-quotient); // up by the deficit over c, rounded up
    }
    if (hold) {
      return true;
    }
  }
  return false;
}

std::expected<std::optional<Integer>, Error> PointValues::variable(const Formula &f) {
  std::string key = f.name;
  for (const std::uint32_t component : f.path) {
    key += "." + std::to_string(component);
  }
  if (const auto found = variables_.find(key); found != variables_.end()) {
    return found->second;
  }
  const std::uint64_t offset = 2 + (name_hash(key) % kOffsets);
  std::optional<Integer> value = Integer(static_cast<std::int64_t>(offset));
  if (const Scope::Variable *bound = scope_.find(f.name); bound != nullptr) {
    const bool one = f.path.empty() && bound->extents.size() == 1;
    const bool component = f.path.size() == 1 && f.path.front() >= 1 && f.path.front() <= bound->extents.size();
    if (!one && !component) {
      return std::nullopt; // a whole variable of several axes is a tuple
    }
    const PolyId extent = bound->extents[one ? 0 : f.path.front() - 1];
    // The first of a small number, 1 and 0 proved below the extent at every point of the box, the point among them.
    // Where not even 0 is (an extent n - m, or (N - 13)^2, can be at most 0 there), the variable has no value: the
    // point may lie outside the scope, where a comparison the scope proves need not hold.
    value.reset();
    for (const std::uint64_t candidate : {offset, std::uint64_t{1}, std::uint64_t{0}}) {
      MARBLE_TRY(slack,
                 sub_within(ctx_, extent, ctx_.constant(Rational(static_cast<std::int64_t>(candidate + 1))), &meter_));
      MARBLE_TRY(below, nonneg_within(ctx_, slack, meter_));
      if (below == Tri::true_) {
        value = Integer(static_cast<std::int64_t>(candidate));
        break;
      }
    }
  }
  variables_.emplace(key, value);
  return value;
}

std::expected<std::optional<Rational>, Error> PointValues::exact(ExprId root) {
  using Walk = TraversalFrame<ExprId, std::expected<Exact, Error>>;
  return Walk::run(root, [&](ExprId e) -> Walk {
    if (const auto found = exact_.find(e.value()); found != exact_.end()) {
      co_return found->second;
    }
    MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(kVectorEntryOps), "a value at a point"));
    const Formula &f = node(formulas_, e);
    const FormulaOp op = f.op;
    Exact value;
    if (op == FormulaOp::integer || op == FormulaOp::rational) {
      MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(built_ops(f.number), "a value at a point")); // its copy
      value = f.number;
    } else if (op == FormulaOp::param) {
      MARBLE_CO_TRY(at, parameter(f.name));
      MARBLE_CO_RETURN_IF_ERROR(
          meter_.spend_ops(SaturatingCount(limbs(at->bits())) * kBuiltLimbOps, "a value at a point"));
      value = Rational(*at);
    } else if (op == FormulaOp::variable && f.bound == 0) {
      MARBLE_CO_TRY(v, variable(f));
      if (v.has_value()) {
        value = Rational(*v);
      }
    } else if (op == FormulaOp::conj && sort(formulas_, f.args.front()) == Sort::index) {
      // an Index's conjugate is its value (conj is kept elsewhere only at a const or a table's entry)
      MARBLE_CO_ASSIGN_OR_RETURN(value, (co_await f.args.front()));
    } else if (op == FormulaOp::add || op == FormulaOp::sub || op == FormulaOp::neg) {
      Rational total;
      bool known = true;
      for (std::size_t i = 0; i < f.args.size() && known; ++i) {
        MARBLE_CO_TRY(x, (co_await f.args[i]));
        known = x.has_value();
        if (known) {
          MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(sum_ops(total, *x), "a value at a point"));
          const bool minus = op == FormulaOp::neg || (op == FormulaOp::sub && i == 1);
          total = minus ? total - *x : total + *x;
        }
      }
      if (known) {
        value = total;
      }
    } else if (op == FormulaOp::mul) {
      std::vector<Rational> parts;
      parts.reserve(f.args.size());
      bool known = true;
      for (std::size_t i = 0; i < f.args.size() && known; ++i) {
        MARBLE_CO_TRY(x, (co_await f.args[i]));
        known = x.has_value();
        if (known) {
          parts.push_back(*x);
        }
      }
      // a balanced product tree: pairs of equal size, so that k factors of b bits cost about M(kb) log k, where one
      // factor at a time would cost k² b²
      while (known && parts.size() > 1) {
        std::vector<Rational> next;
        next.reserve((parts.size() + 1) / 2);
        for (std::size_t i = 0; i + 1 < parts.size(); i += 2) {
          MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(product_ops(parts[i], parts[i + 1]), "a value at a point"));
          next.push_back(parts[i] * parts[i + 1]);
        }
        if (parts.size() % 2 == 1) {
          next.push_back(parts.back());
        }
        parts = std::move(next);
      }
      if (known && !parts.empty()) {
        value = parts.front();
      }
    } else if (op == FormulaOp::pow) { // to a literal natural exponent, within the budget's bits for a number
      const Formula &exponent = node(formulas_, f.args[1]);
      const std::optional<std::uint64_t> k =
          exponent.op == FormulaOp::integer ? exponent.number.numerator().as_natural_at_most(UINT32_MAX) : std::nullopt;
      std::optional<Rational> base;
      if (k.has_value()) {
        MARBLE_CO_ASSIGN_OR_RETURN(base, (co_await f.args[0]));
      }
      // past the bits, no value here: the caller decides by other means; within them, charged before it is built
      if (base.has_value() && (SaturatingCount(base->numerator_bits() + base->denominator_bits()) * *k)
                                  .atMost(meter_.budget().number_bits)
                                  .has_value()) {
        MARBLE_CO_ASSIGN_OR_RETURN(value, pow_charged(*base, *k, meter_));
      }
    }
    exact_.emplace(e.value(), value);
    co_return value;
  });
}

std::expected<std::optional<bool>, Error> PointValues::holds(const Formula &f) {
  if (sort(formulas_, f.args[0]) == Sort::tuple || sort(formulas_, f.args[1]) == Sort::tuple) {
    return std::nullopt;
  }
  MARBLE_TRY(a, exact(f.args[0]));
  if (!a.has_value()) {
    return std::nullopt;
  }
  MARBLE_TRY(b, exact(f.args[1]));
  if (!b.has_value()) {
    return std::nullopt;
  }
  MARBLE_RETURN_IF_ERROR(meter_.spend_ops(sum_ops(*a, *b), "a value at a point")); // a comparison, a difference's cost
  const FormulaOp op = f.op;
  if (op == FormulaOp::eq || op == FormulaOp::ne) {
    return (*a == *b) == (op == FormulaOp::eq);
  }
  if (op == FormulaOp::lt || op == FormulaOp::ge) {
    return (*a < *b) == (op == FormulaOp::lt);
  }
  if (op == FormulaOp::le || op == FormulaOp::gt) {
    return (*a <= *b) == (op == FormulaOp::le);
  }
  return std::nullopt;
}

std::expected<std::optional<std::uint64_t>, Error> PointValues::modular(ExprId root) {
  using Walk = TraversalFrame<ExprId, std::expected<Modular, Error>>;
  return Walk::run(root, [&](ExprId e) -> Walk {
    if (const auto found = modular_.find(e.value()); found != modular_.end()) {
      co_return found->second;
    }
    MARBLE_CO_RETURN_IF_ERROR(meter_.spend_ops(SaturatingCount(kVectorEntryOps), "a value at a point"));
    const Formula &f = node(formulas_, e);
    const FormulaOp op = f.op;
    Modular value;
    if (comparison(op)) {
      MARBLE_CO_TRY(truth, holds(f));
      if (truth.has_value()) {
        value = *truth ? 1 : 0;
      }
    } else if (op == FormulaOp::integer || op == FormulaOp::rational) {
      MARBLE_CO_ASSIGN_OR_RETURN(value, residue(f.number, meter_));
    } else if (op == FormulaOp::param) {
      MARBLE_CO_TRY(at, parameter(f.name));
      MARBLE_CO_ASSIGN_OR_RETURN(value, residue(*at, meter_));
    } else if (op == FormulaOp::variable && f.bound == 0) {
      MARBLE_CO_TRY(v, variable(f));
      if (v.has_value()) {
        MARBLE_CO_ASSIGN_OR_RETURN(value, residue(*v, meter_));
      }
    } else if (op == FormulaOp::conj && sort(formulas_, f.args.front()) == Sort::index) {
      MARBLE_CO_ASSIGN_OR_RETURN(value, (co_await f.args.front()));
    } else if (op == FormulaOp::add || op == FormulaOp::sub || op == FormulaOp::neg || op == FormulaOp::mul ||
               op == FormulaOp::logical_and || op == FormulaOp::logical_or) {
      const bool product = op == FormulaOp::mul || op == FormulaOp::logical_and;
      std::uint64_t total = product ? 1 : 0;
      bool known = true;
      for (std::size_t i = 0; i < f.args.size() && known; ++i) {
        MARBLE_CO_TRY(x, (co_await f.args[i]));
        known = x.has_value();
        if (!known) {
          continue;
        }
        if (op == FormulaOp::logical_or) {
          total = (total != 0 || *x != 0) ? 1 : 0; // its arguments are brackets: 0 or 1
        } else if (product) {
          total = residue_product(total, *x);
        } else {
          const bool minus = op == FormulaOp::neg || (op == FormulaOp::sub && i == 1);
          total = minus ? residue_difference(total, *x) : residue_sum(total, *x);
        }
      }
      if (known) {
        value = total;
      }
    } else if (op == FormulaOp::logical_not) {
      MARBLE_CO_TRY(x, (co_await f.args.front()));
      if (x.has_value()) {
        value = *x == 0 ? 1 : 0;
      }
    } else if (op == FormulaOp::conditional) {
      MARBLE_CO_TRY(condition, (co_await f.args[0]));
      if (condition.has_value()) {
        MARBLE_CO_ASSIGN_OR_RETURN(value, (co_await f.args[*condition != 0 ? 1 : 2]));
      }
    } else if (op == FormulaOp::pow) { // b^e for an e whose value is a natural: the same in either sort
      MARBLE_CO_TRY(exponent, exact(f.args[1]));
      if (exponent.has_value() && exponent->is_integer() && exponent->sign() >= 0) {
        MARBLE_CO_TRY(base, (co_await f.args[0]));
        if (base.has_value()) {
          MARBLE_CO_ASSIGN_OR_RETURN(value, residue_power(*base, exponent->numerator(), meter_));
        }
      }
    } else if (op == FormulaOp::quotient) { // s / t, with s / 0 = 0
      MARBLE_CO_TRY(divisor, (co_await f.args[1]));
      if (divisor.has_value() && *divisor == 0) { // 0 exactly, or a multiple of the prime: the exact value tells
        MARBLE_CO_TRY(whole, exact(f.args[1]));
        if (whole.has_value() && whole->is_zero()) {
          value = 0;
        }
      } else if (divisor.has_value()) {
        MARBLE_CO_TRY(dividend, (co_await f.args[0]));
        if (dividend.has_value()) {
          value = residue_product(*dividend, residue_inverse(*divisor));
        }
      }
    }
    modular_.emplace(e.value(), value);
    co_return value;
  });
}

} // namespace marble::math::detail

namespace marble::math {

std::expected<std::optional<std::uint64_t>, Error> value_at_scope_point(Context &ctx, Formulas &formulas, ExprId e,
                                                                        const Scope &scope) {
  return detail::metered(ctx, [&] {
    detail::PointValues point(&ctx, &formulas, &scope, &detail::meter_of(ctx));
    return point.modular(e);
  });
}

} // namespace marble::math
