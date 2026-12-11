// Reads (Canonical.h): the axes free in a formula's canonical form, not in the tree as written, so x - x + 2 reads
// no axis.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <set>
#include <span>
#include <string>
#include <string_view>

#include "Canonicalizer.h"
#include "FactoredProducts.h"
#include "FactoredReads.h"
#include "FastPathChecks.h"
#include "Predicates.h"
#include "ProductFactors.h"
#include "Store.h"
#include "marble/math/CompactScalar.h"
#include "marble/math/Faults.h"
#include "marble/math/Sorting.h"

namespace marble::math {
namespace {

// The free variables of p, in opaque arguments and binder bodies too, each once.
void collect(const Context &ctx, PolyId polynomial, std::vector<SymbolId> &out,
             ankerl::unordered_dense::set<std::uint32_t> &seen) {
  using Walk = TraversalFrame<PolyId, std::monostate>;
  (void)Walk::run(polynomial, [&](PolyId p) -> Walk {
    for (const Term &term : ctx.terms(p)) {
      for (const Factor &factor : ctx.factors(term.monomial)) {
        if (!seen.insert(factor.symbol.value()).second) {
          continue;
        }
        const Symbol &data = ctx.data(factor.symbol);
        if (data.kind == SymbolKind::var && ctx.store().symbols[factor.symbol.value()].free_bound == 0) { // not bound
          out.push_back(factor.symbol);
        } else if (data.kind == SymbolKind::opaque) {
          for (const PolyId arg : data.args) {
            co_await arg;
          }
        }
      }
    }
    co_return std::monostate{};
  });
}

// A weight times distinct comparisons, as 3 * [i < N] * (1 - [j == 0]). The weight has one representation, the
// product of the polynomials in `weight` (none: 1), and a writer replaces the whole list: a product's factors are kept
// apart where every one is over free indeterminates (FactoredProducts.h), so that the weight is not zero and reads what
// they read; any other product's weight is one polynomial, multiplied out; a sum's is one polynomial, its summands'
// weights added.
struct FactoredComparisonProduct {
  bool zero = false;
  ankerl::unordered_dense::map<std::uint32_t, detail::ComparisonWeights> weights_by_predicate;
  std::vector<PolyId> weight;
  std::vector<PolyId> differences;
  ankerl::unordered_dense::set<std::uint32_t> weight_predicates;
};

// In the canonical polynomial, a rational function of one comparison b has two values, at b = 0 and b = 1.
// Multiply those values separately and extract their first nonzero value as a common weight. Distinct comparison
// atoms are formal idempotents, so the highest product of the remaining comparisons has nonzero coefficient.
std::expected<std::optional<FactoredComparisonProduct>, Error>
read_comparison_product(Context &ctx, const Formulas &formulas, detail::Canonicalizer &canonicalizer, ExprId e) {
  const auto product = [](FormulaOp op) { return op == FormulaOp::mul || op == FormulaOp::logical_and; };
  const Formula &root = node(formulas, e);
  if (!product(root.op)) {
    return std::nullopt;
  }
  // Multiplication is flat, so a product of ordinary arithmetic can go straight to its canonical form.
  if (root.op == FormulaOp::mul && std::ranges::none_of(root.args, [&](ExprId part) {
        const auto op = node(formulas, part).op;
        return is_bracket(op) || op == FormulaOp::add || op == FormulaOp::sub;
      })) {
    return std::nullopt;
  }

  std::vector<ExprId> pending = {e};
  ankerl::unordered_dense::set<std::uint32_t> visitedProducts;
  FactoredComparisonProduct result;
  bool shared_product = false;
  bool has_weighted_comparison = false;
  std::vector<PolyId> weights;
  while (!pending.empty()) {
    const ExprId part = pending.back();
    pending.pop_back();
    const Formula &written = node(formulas, part);
    if (product(written.op)) {
      if (visitedProducts.insert(part.value()).second) {
        MARBLE_RETURN_IF_ERROR(
            detail::meter_of(ctx).spend_ops(SaturatingCount(written.args.size()), "a canonical form"));
        pending.insert(pending.end(), written.args.rbegin(), written.args.rend());
      } else {
        shared_product = true;
      }
      continue;
    }
    MARBLE_TRY(value, canonicalizer.of(part));
    if (const auto constant = ctx.constant_value(value)) {
      result.zero |= constant->is_zero();
      if (*constant != Rational(1)) {
        weights.push_back(value);
      }
      continue;
    }
    if (const auto comparison = detail::comparison_weights(ctx, value)) {
      const auto &[predicate, scales] = *comparison;
      const auto boolean = [](const Rational &weight) { return weight == Rational(0) || weight == Rational(1); };
      has_weighted_comparison |= !boolean(scales.when_false) || !boolean(scales.when_true);
      auto &held = result.weights_by_predicate[predicate.value()];
      held.when_false *= scales.when_false;
      held.when_true *= scales.when_true;
      result.zero |= held.when_false.is_zero() && held.when_true.is_zero();
      continue;
    }
    for (const auto &term : ctx.terms(value)) {
      for (const auto &factor : ctx.factors(term.monomial)) {
        const Symbol &symbol = ctx.data(factor.symbol);
        if (symbol.kind != SymbolKind::opaque) {
          continue;
        }
        if (symbol.op == OpaqueOp::inv) {
          return std::nullopt;
        }
        if (symbol.op == OpaqueOp::eq || symbol.op == OpaqueOp::lt) {
          result.weight_predicates.insert(factor.symbol.value());
        }
      }
    }
    weights.push_back(value);
  }
  if (result.weights_by_predicate.empty() || (shared_product && (!weights.empty() || has_weighted_comparison))) {
    return std::nullopt;
  }
  if (!result.zero) {
    for (auto at = result.weights_by_predicate.begin(); at != result.weights_by_predicate.end();) {
      auto &[predicate, scales] = *at;
      if (result.weight_predicates.contains(predicate)) {
        // Multiply overlapping predicates into the weight, leaving independent comparisons factored.
        auto &meter = detail::meter_of(ctx);
        MARBLE_TRY(branch,
                   detail::scale(ctx, ctx.symbol(SymbolId{predicate}), scales.when_true - scales.when_false, &meter));
        MARBLE_TRY(factor, ctx.add(ctx.constant(scales.when_false), branch));
        weights.push_back(factor);
        at = result.weights_by_predicate.erase(at);
        continue;
      }
      const Rational common = scales.when_false.is_zero() ? scales.when_true : scales.when_false;
      if (common != Rational(1)) {
        weights.push_back(ctx.constant(common));
        MARBLE_TRY(when_false, divide(scales.when_false, common));
        MARBLE_TRY(when_true, divide(scales.when_true, common));
        scales = {.when_false = when_false, .when_true = when_true};
      }
      if (scales.when_false == scales.when_true) {
        at = result.weights_by_predicate.erase(at);
      } else {
        result.differences.push_back(ctx.data(SymbolId{predicate}).args.front());
        ++at;
      }
    }
  }
  if (!result.zero && !weights.empty()) {
    bool free = true;
    for (const PolyId part : weights) {
      MARBLE_TRY(over_free, detail::over_free_indeterminates(ctx, part, detail::meter_of(ctx)));
      free = free && over_free;
    }
    if (free) { // nonzero factors (a zero number made `zero` above) in an integral domain: kept apart
      result.weight = std::move(weights);
      return result;
    }
    MARBLE_TRY(weight, canonicalizer.product_of(std::move(weights)));
    result.zero = ctx.constant_value(weight) == Rational(0);
    result.weight = {weight};
  }
  return result;
}

// The weight multiplied out, for a question about the product itself; 1 where there is none.
std::expected<PolyId, Error> weight_of(Context &ctx, detail::Canonicalizer &canonicalizer,
                                       const FactoredComparisonProduct &product) {
  if (product.weight.empty()) {
    return ctx.constant(Rational(1));
  }
  if (product.weight.size() == 1) {
    return product.weight.front();
  }
  return canonicalizer.product_of(product.weight);
}

// A sum of products with the same predicates retains their product and adds only its weights. In particular,
// distributing a signed comparison changes the weights of its two branches and leaves the other brackets shared.
std::expected<std::optional<FactoredComparisonProduct>, Error>
read_comparison_form(Context &ctx, const Formulas &formulas, detail::Canonicalizer &canonicalizer, ExprId e) {
  const Formula &written = node(formulas, e);
  if (written.op != FormulaOp::add && written.op != FormulaOp::sub) {
    return read_comparison_product(ctx, formulas, canonicalizer, e);
  }
  std::optional<FactoredComparisonProduct> common;
  std::vector<PolyId> weights;
  auto &meter = detail::meter_of(ctx);
  for (std::size_t index = 0; index < written.args.size(); ++index) {
    std::optional<FactoredComparisonProduct> product;
    MARBLE_ASSIGN_OR_RETURN(product, read_comparison_product(ctx, formulas, canonicalizer, written.args[index]));
    if (!product) {
      return std::nullopt;
    }
    if (product->zero) {
      continue;
    }
    if (common && common->weights_by_predicate != product->weights_by_predicate) {
      return std::nullopt;
    }
    MARBLE_TRY(weight, weight_of(ctx, canonicalizer, *product));
    weights.push_back(weight);
    if (common) {
      common->weight_predicates.insert(product->weight_predicates.begin(), product->weight_predicates.end());
    } else {
      common = std::move(product);
    }
    if (written.op == FormulaOp::sub && index == 1) {
      MARBLE_ASSIGN_OR_RETURN(weights.back(), detail::scale(ctx, weights.back(), Rational(-1), &meter));
    }
  }
  if (!common) {
    return FactoredComparisonProduct{.zero = true};
  }
  MARBLE_TRY(weight, detail::sum_within(ctx, weights, &meter));
  common->weight = {weight}; // the sum replaces the first summand's weight, factors and all
  common->zero = ctx.constant_value(weight) == Rational(0);
  return common;
}

// The injected fault reads-syntactic: the variables of the tree as written, so x - x + 2 reads x.
void written(Context &ctx, const Formulas &formulas, ExprId expression, std::vector<SymbolId> &out) {
  using Walk = TraversalFrame<ExprId, std::monostate>;
  (void)Walk::run(expression, [&](ExprId e) -> Walk {
    const Formula &f = node(formulas, e);
    if (f.op == FormulaOp::variable && f.bound == 0) {
      if (const std::expected<SymbolId, Error> symbol = ctx.var(f.name, f.path);
          symbol.has_value() && std::ranges::find(out, *symbol) == out.end()) {
        out.push_back(*symbol);
      }
    }
    for (const ExprId arg : f.args) {
      co_await arg;
    }
    co_return std::monostate{};
  });
}

} // namespace

namespace detail {
namespace {

// The free variables the degree argument proves read (FactoredReads.h), kept per formula and scope for a formula that
// reads no bound variable (its answer then depends on nothing else); none where the argument cannot decide.
std::expected<std::optional<FactoredAxes>, Error> proven_factored_axes(Context &ctx, const Formulas &formulas,
                                                                       Canonicalizer &canonicalizer, ExprId e) {
  const std::expected<std::uint32_t, Error> &scope = canonicalizer.scope_id();
  if (!scope) {
    return std::unexpected(scope.error());
  }
  auto &saved = ctx.store().factored_reads;
  const std::uint64_t key = pair_key(e.value(), *scope);
  const bool keep = formulas.arena().at(e).free_bound == 0;
  if (const auto found = saved.find(key); keep && found != saved.end()) {
    return found->second;
  }
  std::optional<FactoredAxes> factored;
  MARBLE_ASSIGN_OR_RETURN(factored, factored_reads(ctx, formulas, canonicalizer, e));
  if (factored && keep) {
    saved.memoize(key, *factored);
  }
  return factored;
}

} // namespace

std::expected<std::optional<bool>, Error> equal_comparison_products(Context &ctx, const Formulas &formulas,
                                                                    Canonicalizer &canonicalizer, ExprId a, ExprId b) {
  MARBLE_TRY(left, read_comparison_form(ctx, formulas, canonicalizer, a));
  if (!left) {
    return std::nullopt;
  }
  MARBLE_TRY(right, read_comparison_form(ctx, formulas, canonicalizer, b));
  if (!right) {
    return std::nullopt;
  }
  if (left->zero || right->zero) {
    return left->zero == right->zero;
  }
  // The nonconstant comparison factors have unit value on their first nonzero branch. The canonical
  // polynomial determines each such normalized factor and the separate common weight uniquely.
  if (left->weights_by_predicate != right->weights_by_predicate) {
    // A separable predicate in one written form can be part of the other form's weight.
    return left->weight_predicates.empty() && right->weight_predicates.empty() ? std::optional(false) : std::nullopt;
  }
  // A weight of several factors compares first by its normal form (FactoredProducts.h), which proves equality from the
  // factors alone; where the normal forms differ, values at a point of the weights' free ring that differ refute it;
  // only then are the weights multiplied out. Weights of one polynomial each compare as those polynomials below.
  if (left->weight.size() > 1 || right->weight.size() > 1) {
    const auto factors_of = [](const FactoredComparisonProduct &side) {
      std::vector<std::pair<PolyId, std::uint64_t>> factors;
      factors.reserve(side.weight.size());
      for (const PolyId part : side.weight) {
        factors.emplace_back(part, 1);
      }
      return factors;
    };
    MARBLE_TRY(leftNormal, normal_product(ctx, factors_of(*left), meter_of(ctx)));
    MARBLE_TRY(rightNormal, normal_product(ctx, factors_of(*right), meter_of(ctx)));
    if (leftNormal.has_value() && rightNormal.has_value() && *leftNormal == *rightNormal) {
      return true;
    }
    // Weights over free indeterminates that differ at a point of their ring differ (FactoredProducts.h), and so do the
    // products, whose predicates are the same.
    const auto at_a_point =
        [&](const FactoredComparisonProduct &side) -> std::expected<std::optional<std::uint64_t>, Error> {
      std::vector<std::pair<PolyId, std::uint64_t>> factors = factors_of(side);
      for (auto &factor : factors) {
        MARBLE_TRY(free, over_free_indeterminates(ctx, factor.first, meter_of(ctx)));
        if (!free) {
          return std::nullopt;
        }
        // an index weight is compared as its embedding, as below
        MARBLE_ASSIGN_OR_RETURN(factor.first, scalar_within(ctx, factor.first, &meter_of(ctx)));
      }
      return free_ring_value(ctx, factors, meter_of(ctx));
    };
    MARBLE_TRY(leftValue, at_a_point(*left));
    MARBLE_TRY(rightValue, at_a_point(*right));
    if (leftValue.has_value() && rightValue.has_value() && *leftValue != *rightValue) {
      return false;
    }
  }
  MARBLE_TRY(leftProduct, weight_of(ctx, canonicalizer, *left));
  MARBLE_TRY(rightProduct, weight_of(ctx, canonicalizer, *right));
  MARBLE_TRY(leftWeight, scalar_within(ctx, leftProduct, &meter_of(ctx)));
  MARBLE_TRY(rightWeight, scalar_within(ctx, rightProduct, &meter_of(ctx)));
  return leftWeight == rightWeight;
}

std::expected<std::vector<SymbolId>, Error> read_symbols(Context &ctx, const Formulas &formulas,
                                                         Canonicalizer &canonicalizer, ExprId e,
                                                         std::string_view *fast_path) {
  std::vector<SymbolId> out;
  if (fault_on(Fault::reads_syntactic)) {
    written(ctx, formulas, e, out);
    return out;
  }
  std::optional<FactoredAxes> factored;
  MARBLE_ASSIGN_OR_RETURN(factored, proven_factored_axes(ctx, formulas, canonicalizer, e));
  if (factored) {
    if (fast_path != nullptr) {
      *fast_path = "factored reads";
    }
    return std::move(factored->variables);
  }
  ankerl::unordered_dense::set<std::uint32_t> seen;
  // before the comparison form, whose weight is one polynomial (a product's multiplied out unless every factor is over
  // free indeterminates): the summands' shared factors are read apart from what is left of them
  MARBLE_TRY(shared, shared_factor_reads(ctx, formulas, canonicalizer, e));
  if (shared) {
    if (fast_path != nullptr) {
      *fast_path = "shared factors";
    }
    if (!shared->zero) {
      collect(ctx, shared->rest, out, seen);
      for (const SymbolId variable : shared->variables) {
        if (seen.insert(variable.value()).second) {
          out.push_back(variable);
        }
      }
    }
    return out;
  }
  MARBLE_TRY(product, read_comparison_form(ctx, formulas, canonicalizer, e));
  if (!product) {
    MARBLE_TRY(independent, independent_factors(ctx, formulas, canonicalizer, e));
    if (independent) {
      if (fast_path != nullptr) {
        *fast_path = "independent factors";
      }
      for (const PolyId group : independent->groups) { // none when the product is zero
        collect(ctx, group, out, seen);
      }
      return out;
    }
    MARBLE_TRY(p, canonicalizer.of(e));
    collect(ctx, p, out, seen);
    return out;
  }
  if (fast_path != nullptr) {
    *fast_path = "comparison products";
  }
  if (!product->zero) {
    for (const PolyId part : product->differences) {
      collect(ctx, part, out, seen);
    }
    for (const PolyId part : product->weight) {
      collect(ctx, part, out, seen);
    }
  }
  return out;
}

} // namespace detail

std::expected<std::vector<Axis>, Error> reads(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  return detail::metered(ctx, [&]() -> std::expected<std::vector<Axis>, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
    detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
    std::vector<SymbolId> symbols;
    std::string_view fast_path;
    MARBLE_ASSIGN_OR_RETURN(symbols, detail::read_symbols(ctx, formulas, canonicalizer, e, &fast_path));
    if constexpr (detail::kChecksFastPaths) { // a fast path's reads against the reference's (FastPathChecks.h)
      if (!fast_path.empty()) {
        const std::optional<std::set<std::uint32_t>> reference =
            detail::checked_reference(ctx, [&]() -> std::expected<std::set<std::uint32_t>, Error> {
              detail::Canonicalizer reference_forms(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
              MARBLE_TRY(p, reference_forms.of(e));
              std::vector<SymbolId> read;
              ankerl::unordered_dense::set<std::uint32_t> seen;
              collect(ctx, p, read, seen);
              std::set<std::uint32_t> out;
              for (const SymbolId symbol : read) {
                out.insert(symbol.value());
              }
              return out;
            });
        std::set<std::uint32_t> found;
        for (const SymbolId symbol : symbols) {
          found.insert(symbol.value());
        }
        if (reference.has_value() && *reference != found) {
          const auto names = [&](const std::set<std::uint32_t> &ids) {
            std::string out;
            for (const std::uint32_t id : ids) {
              out += (out.empty() ? "" : ", ") + ctx.text(SymbolId{id});
            }
            return "{" + out + "}";
          };
          return detail::fast_path_fault("reads", fast_path, names(found), names(*reference),
                                         text(formulas, e, ctx.budget()));
        }
      }
    }
    marble::sort(symbols, [&](SymbolId a, SymbolId b) { return ctx.compare(a, b) < 0; });
    std::vector<Axis> out;
    out.reserve(symbols.size());
    for (const SymbolId s : symbols) {
      out.push_back(Axis{.name = ctx.data(s).name, .path = ctx.data(s).path});
    }
    return out;
  });
}

std::expected<bool, Error> proves_nonlinear_index(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  if (sort(formulas, e) != Sort::index || !reads_free(formulas, e)) {
    return false;
  }
  return detail::metered(ctx, [&]() -> std::expected<bool, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
    detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
    MARBLE_TRY(factored, detail::proven_factored_axes(ctx, formulas, canonicalizer, e));
    return factored && factored->readsAboveDegreeOne;
  });
}

std::expected<bool, Error> canonical_zero(Context &ctx, Formulas &formulas, ExprId e, const Scope &scope) {
  return detail::metered(ctx, [&]() -> std::expected<bool, Error> {
    MARBLE_TRY(sized, detail::answer_for(ctx, formulas, {e}, scope));
    detail::Canonicalizer canonicalizer(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
    // a fast path's answer, against the reference's in the builds with assertions (FastPathChecks.h)
    const auto checked = [&](bool zero, std::string_view path) -> std::expected<bool, Error> {
      if constexpr (detail::kChecksFastPaths) {
        const std::optional<bool> reference = detail::checked_reference(ctx, [&]() -> std::expected<bool, Error> {
          detail::Canonicalizer reference_forms(&ctx, &formulas, &sized->scope, &detail::meter_of(ctx));
          MARBLE_TRY(value, reference_forms.of(e));
          return ctx.constant_value(value) == Rational(0);
        });
        if (reference.has_value() && *reference != zero) {
          return detail::fast_path_fault("canonical_zero", path, zero ? "zero" : "not zero",
                                         *reference ? "zero" : "not zero", text(formulas, e, ctx.budget()));
        }
      }
      return zero;
    };
    MARBLE_TRY(product, read_comparison_form(ctx, formulas, canonicalizer, e));
    if (product) {
      return checked(product->zero, "comparison products");
    }
    const FormulaOp op = node(formulas, e).op;
    if (op == FormulaOp::pow || op == FormulaOp::quotient) {
      // The compact form records every zero factor before constructing any power.
      MARBLE_TRY(literalPower, compact_literal_product(ctx, formulas, e));
      if (literalPower) {
        const Formula &compact = node(formulas, *literalPower);
        return (compact.op == FormulaOp::integer || compact.op == FormulaOp::rational) && compact.number.is_zero();
      }
    }
    if (op == FormulaOp::mul) {
      MARBLE_TRY(factors, detail::count_product_factors(ctx, formulas, e));
      bool ordinaryPolynomials = true;
      for (const auto &[factor, multiplicity] : factors) {
        MARBLE_TRY(part, canonicalizer.of(ExprId(factor)));
        if (ctx.constant_value(part) == Rational(0)) {
          return true;
        }
        MARBLE_TRY(free, detail::over_free_indeterminates(ctx, part, detail::meter_of(ctx)));
        ordinaryPolynomials = ordinaryPolynomials && free;
      }
      if (ordinaryPolynomials) {
        return false;
      }
      MARBLE_TRY(independent, detail::independent_factors(ctx, formulas, canonicalizer, e));
      if (independent) {
        return checked(independent->zero, "independent factors");
      }
    }
    MARBLE_TRY(value, canonicalizer.of(e));
    return ctx.constant_value(value) == Rational(0);
  });
}

std::expected<Reading, Error> reading(Context &ctx, Formulas &formulas, ExprId e, std::string_view row,
                                      std::string_view column, const Scope &scope) {
  MARBLE_TRY(axes, reads(ctx, formulas, e, scope));
  return reading_of(axes, row, column);
}

Reading reading_of(std::span<const Axis> axes, std::string_view row, std::string_view column) {
  const bool rows = std::ranges::any_of(axes, [&](const Axis &axis) { return axis.name == row; });
  const bool columns = std::ranges::any_of(axes, [&](const Axis &axis) { return axis.name == column; });
  return rows ? (columns ? Reading::mixed : Reading::row_only) : (columns ? Reading::column_only : Reading::closed);
}

} // namespace marble::math
