// The decider: the sign of a polynomial over the domain, by exactly these steps, in order, and no other method:
//   1 constants; 1b powers by their order, read off the terms before any expansion (MonotonePowers.cpp); 2 shift
//   p = k_p + p'; 3 powers by lower bounds (PowerBounds.cpp); 4 coefficients; 5c squares, a positive semidefinite form
//   after step 3 (Squares.cpp); 5 one parameter (Roots.cpp); 5b bounded atoms (AtomBounds.cpp, the atom table); 6
//   witness search on {k_p, ..., k_p + 4}^P (sign only; Witness.cpp); 7 unknown.
// Every step charges the compilation's meter, and a budget a step meets refuses the decision instead of answering
// unknown. So unknown depends only on the question and the domain; the decider's fixed constants (the witness box,
// the witness search's size, kMaxSplitDegree) are part of its definition.

#include "marble/math/Decide.h"
#include "marble/math/Affine.h"
#include "marble/math/BudgetCuts.h"

#include <algorithm>
#include <bit>
#include <format>

#include "Evaluator.h"
#include "LocalForm.h"
#include "Monomials.h"
#include "MonotonePowers.h"
#include "Predicates.h"
#include "Roots.h"
#include "Squares.h"
#include "Store.h"
#include "WitnessBox.h"
#include "marble/math/Faults.h"
#include "marble/math/Searching.h"

namespace marble::math {
namespace {

using detail::LocalPoly;
using detail::LocalVariables;

// The steps a decision runs, each set inside the next: steps 1 to 5 on polynomials; and 5b, bounded atoms; and 6, the
// witness search, which only sign() asks for.
enum class Steps : std::uint8_t { polynomial, bounded, witness };

// Step 5: when e, after step 2, is a polynomial in one parameter, its sign at every integer, from its real roots;
// nullopt when e is not such a polynomial; refused over the degree budget, or when the isolation is over the work. For
// a variable, nonneg and neg only: its witness may lie past its extent, which step 6 checks.
std::expected<std::optional<Sign>, Error> one_parameter(const LocalPoly &shifted, const LocalVariables &variables,
                                                        const std::vector<Integer> &minima, detail::Meter &meter) {
  const std::vector<bool> occurring = shifted.occurring();
  if (!variables.powers.empty() || std::ranges::count(occurring, true) != 1) {
    return std::nullopt;
  }
  const auto var = static_cast<std::size_t>(std::ranges::find(occurring, true) - occurring.begin());
  // The degree first: a polynomial is dense in FLINT, so N^4000000000 - 1 would take 32 GB.
  std::uint32_t degree = 0;
  for (const auto &[exponents, c] : shifted.terms()) {
    degree = std::max(degree, LocalPoly::exponent_at(exponents, var));
  }
  if (degree > meter.budget().decider_degree) {
    return meter.over("math.degree", knobName(Knob::decider_degree), degree, meter.budget().decider_degree,
                      std::format("a polynomial of degree {} in one parameter, more than {} (the budget)", degree,
                                  meter.budget().decider_degree));
  }
  detail::IntPoly poly;
  for (const auto &[exponents, c] : shifted.terms()) {
    fmpz_poly_set_coeff_fmpz(poly.get(), static_cast<slong>(LocalPoly::exponent_at(exponents, var)), c.raw());
  }
  const std::optional<detail::UnivariateAnswer> answer = detail::univariate_sign(std::move(poly), meter);
  if (!answer.has_value()) {
    return meter.work_refusal("step 5's search"); // the search was cut short by the work budget
  }
  switch (answer->sign) {
  case detail::UnivariateSign::nonneg:
    return Sign{.kind = SignKind::nonneg};
  case detail::UnivariateSign::neg:
    return Sign{.kind = SignKind::neg};
  case detail::UnivariateSign::mixed:
    if (answer->witness.has_value() && !variables.variable(var)) {
      std::vector<Integer> values = minima;
      values[var] += *answer->witness;
      return Sign{.kind = SignKind::mixed, .witness = detail::witness_at(variables, values)};
    }
    return std::nullopt; // univariate_sign answers mixed only with a witness
  }
  return std::nullopt; // a value that is not an enumerator
}

std::expected<std::optional<Sign>, Error> affine_parameter_sign(const Context &ctx, PolyId expression,
                                                                detail::Meter &meter, Steps steps) {
  MARBLE_TRY(affine, detail::affine_at_minima(ctx, expression, meter));
  if (!affine) {
    return std::nullopt;
  }
  if (!affine->decreases && affine->value.sign() >= 0) {
    return Sign{.kind = SignKind::nonneg};
  }
  if (!affine->increases && affine->value.sign() < 0) {
    return Sign{.kind = SignKind::neg};
  }
  // With no additional constraints, a nonzero affine direction is unbounded above the minima.
  // A sign query still searches for its witness through the usual path.
  if (steps != Steps::witness && ctx.domain().constraints().empty()) {
    return Sign{};
  }
  return std::nullopt;
}

std::expected<bool, Error> quadratic_form(Context &context, const LocalPoly &form) {
  const MeterScope account(context, ScopeKind::decision, context.budget().decision_steps);
  const auto result = detail::squares(form, detail::meter_of(context));
  if (!result && result.error().resource() && result.error().resource()->name == knobName(Knob::decision_steps)) {
    return false;
  }
  return result;
}

std::expected<std::optional<Sign>, Error> polynomial_sign(Context &ctx, PolyId e,
                                                          const detail::LocalVariables &variables,
                                                          const std::vector<Integer> &minima, detail::Meter &meter,
                                                          bool quadratic) {
  // 2. Shift; refused over the term budget.
  const std::expected<LocalPoly, Error> shifted =
      detail::to_local(ctx, e, variables, ctx.content(e).denominator(), meter).and_then([&](LocalPoly local) {
        return quadratic ? detail::shift_quadratic(std::move(local), minima, meter)
                         : detail::shift(std::move(local), variables, minima, meter);
      });
  if (!shifted.has_value()) {
    return meter.refuse(shifted.error());
  }
  // 3. Powers, and 4. coefficients: with the growth bounds, then the positive ones where they differ.
  detail::PowerBounds bounds(&ctx, &variables, &minima, &meter);
  for (const detail::Bound bound : {detail::Bound::growth, detail::Bound::positive}) {
    if (bound == detail::Bound::positive) {
      MARBLE_TRY(differs, bounds.differs());
      if (!differs) {
        break;
      }
    }
    std::optional<LocalPoly> replaced;
    if (!variables.powers.empty()) {
      MARBLE_ASSIGN_OR_RETURN(replaced, bounds.replace(*shifted, bound));
    }
    const LocalPoly &form = replaced ? *replaced : *shifted;
    {
      const auto negatives = std::ranges::count_if(form.terms(), [](const auto &t) { return t.second.sign() < 0; });
      if (negatives == 0 || (fault_on(Fault::coeff_sign) && negatives == 1)) {
        return Sign{.kind = SignKind::nonneg};
      }
      const auto positives = std::ranges::count_if(form.terms(), [](const auto &t) { return t.second.sign() > 0; });
      const auto constant = form.terms().find({});
      if (positives == 0 && constant != form.terms().end() && constant->second.sign() < 0) {
        return Sign{.kind = SignKind::neg};
      }
    }
    // 5c. Squares: a positive semidefinite form, every variable at least 0 here.
    MARBLE_TRY(square, quadratic ? detail::squares(form, meter) : quadratic_form(ctx, form));
    if (square) {
      return Sign{.kind = SignKind::nonneg};
    }
  }
  // 5. One parameter, after step 2 and before step 3.
  return one_parameter(*shifted, variables, minima, meter);
}

std::expected<Sign, Error> decide(Context &ctx, PolyId e, detail::Meter &meter, Steps steps,
                                  const detail::IndexedScope &indexed) {
  const Scope &scope = indexed.scope;
  const Domain &domain = ctx.domain();
  // 1. Constants.
  if (const std::optional<Rational> c = ctx.constant_value(e); c.has_value()) {
    return Sign{.kind = c->sign() >= 0 ? SignKind::nonneg : SignKind::neg};
  }
  // e's variables and the content of its coefficients: a pass over its terms, a gcd each.
  SaturatingCount pass(0);
  bool quadratic = true;
  for (const Term &term : ctx.terms(e)) {
    if (quadratic) {
      std::uint64_t degree = 0;
      for (const Factor &factor : ctx.factors(term.monomial)) {
        degree += factor.exponent;
        if (degree > 2) {
          quadratic = false;
          break;
        }
      }
    }
    pass = pass + detail::kDecideTermOps +
           detail::gcd_ops(detail::limbs(term.coefficient.numerator_bits()),
                           detail::limbs(term.coefficient.denominator_bits()));
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(pass, "the decider"));
  if (!fault_on(Fault::coeff_sign)) {
    MARBLE_TRY(affine, affine_parameter_sign(ctx, e, meter, steps));
    if (affine) {
      return *affine;
    }
  }
  MARBLE_TRY(variables, detail::local_variables_of(ctx, e, indexed)); // the scope checked against e's variables
  if (!fault_on(Fault::coeff_sign) && !variables.other) {
    // 1b. Powers by their order: N^(2^20) - N without the 2^20 + 1 terms of step 2's shift.
    MARBLE_TRY(ordered, detail::sign_by_monotone_powers(ctx, e, meter));
    if (ordered) {
      return Sign{.kind = *ordered};
    }
  }
  std::vector<Integer> minima;
  minima.reserve(variables.params.size());
  for (std::size_t i = 0; i < variables.params.size(); ++i) { // a variable's least value is 0
    minima.push_back(variables.variable(i) ? Integer(0) : domain.minimum(ctx.data(variables.params[i]).name));
  }
  if (!variables.other) {
    std::expected<std::optional<Sign>, Error> answer;
    if (quadratic && variables.powers.empty()) {
      // Preparing the quadratic and proving it draw from the same decision allowance.
      const MeterScope account(ctx, ScopeKind::decision, ctx.budget().decision_steps);
      answer = polynomial_sign(ctx, e, variables, minima, detail::meter_of(ctx), true);
      if (!answer) {
        const auto &resource = answer.error().resource();
        if (resource && resource->name == knobName(Knob::decision_steps))
          answer = std::nullopt;
      }
    } else {
      answer = polynomial_sign(ctx, e, variables, minima, meter, false);
    }
    if (!answer) {
      return std::unexpected(answer.error());
    }
    if (*answer) {
      return **answer;
    }
  }
  // 5b. Bounded atoms: e affine in atoms the atom table bounds (a variable among them, below its extent), each replaced
  // by its end.
  if ((variables.other || variables.params.size() > variables.parameters) && steps != Steps::polynomial) {
    MARBLE_TRY(answer, detail::bounded_atoms(ctx, e, scope, meter));
    if (answer.has_value()) {
      return *answer;
    }
  }
  // 6. Witness search.
  if (steps == Steps::witness) {
    MARBLE_TRY(at, detail::witness_search(ctx, e, variables, scope, meter));
    if (at.has_value()) {
      return Sign{.kind = SignKind::mixed, .witness = at};
    }
  }
  // 7. Unknown, unless a budget cut a step short.
  if (meter.exhausted()) {
    return meter.work_refusal("the decider");
  }
  return Sign{};
}

Tri as_tri(const Sign &answer) {
  switch (answer.kind) {
  case SignKind::nonneg:
    return Tri::true_;
  case SignKind::neg:
    return Tri::false_;
  case SignKind::mixed:
  case SignKind::unknown:
    return Tri::unknown;
  }
  return Tri::unknown; // a value that is not an enumerator
}

} // namespace

// The scope's extents are checked and taken as index values (index_scope), as canonical forms take them, so the decider
// and canonical forms agree on a fractional extent such as 7/2.
std::expected<Sign, Error> sign(Context &ctx, PolyId e, const Scope &scope) {
  return detail::metered(ctx, [&] {
    return detail::index_scope(ctx, scope, detail::meter_of(ctx)).and_then([&](const detail::IndexedScope *sized) {
      return decide(ctx, e, detail::meter_of(ctx), Steps::witness, *sized);
    });
  });
}

std::expected<Tri, Error> nonneg(Context &ctx, PolyId e, const Scope &scope) {
  return detail::metered(ctx, [&]() -> std::expected<Tri, Error> {
    detail::Meter &meter = detail::meter_of(ctx);
    MARBLE_TRY(sized, detail::index_scope(ctx, scope, meter));
    // The decision reads the extents of the variables e reads alone (step 5b's ends): memoized under the scope, and
    // under the scope narrowed to those variables, where that is another (Canonical.cpp's rule for forms).
    auto &store = ctx.store();
    MARBLE_TRY(scope_id, detail::intern_scope(ctx, sized->scope));
    const std::uint64_t in_scope = detail::pair_key(e.value(), scope_id);
    if (const auto found = store.scoped_sign_memo.find(in_scope); found != store.scoped_sign_memo.end()) {
      return found->second;
    }
    const std::optional<std::uint32_t> narrowed = detail::narrowed_scope(ctx, e, sized->scope);
    const std::optional<std::uint64_t> in_narrowed =
        narrowed ? std::optional(detail::pair_key(e.value(), *narrowed)) : std::nullopt;
    if (in_narrowed) {
      if (const auto found = store.narrowed_sign_memo.find(*in_narrowed); found != store.narrowed_sign_memo.end()) {
        const Tri sign = found->second;
        store.scoped_sign_memo.memoize(in_scope, sign);
        return sign;
      }
    }
    const BudgetCuts cuts(ctx);
    MARBLE_TRY(decided, decide(ctx, e, meter, Steps::bounded, *sized));
    const Tri sign = as_tri(decided);
    if (!cuts.seen()) { // a decision the meter cut short depends on the budget: never memoized
      store.scoped_sign_memo.memoize(in_scope, sign);
      if (in_narrowed) {
        store.narrowed_sign_memo.memoize(*in_narrowed, sign);
      }
    }
    return sign;
  });
}

std::expected<std::optional<bool>, Error> affine_difference_nonnegative(Context &context, PolyId left, PolyId right,
                                                                        std::int64_t offset) {
  if (fault_on(Fault::coeff_sign)) {
    return std::nullopt;
  }
  return detail::metered(context, [&]() -> std::expected<std::optional<bool>, Error> {
    auto &meter = detail::meter_of(context);
    MARBLE_TRY(a, detail::affine_at_minima(context, left, meter));
    MARBLE_TRY(b, detail::affine_at_minima(context, right, meter));
    if (!a || !b) {
      return std::nullopt;
    }
    const auto signAtMinima = (a->value - b->value + Rational(offset)).sign();
    const bool needNonnegative = signAtMinima >= 0;
    const auto &higher = needNonnegative ? *a : *b;
    const auto &lower = needNonnegative ? *b : *a;
    const auto higherForm = needNonnegative ? left : right;
    const auto lowerForm = needNonnegative ? right : left;
    if (!higher.decreases && !lower.increases) {
      return needNonnegative;
    }
    const auto coefficient = [&](std::span<const Term> terms, MonomialId monomial) -> Rational {
      const auto found = marble::lower_bound(
          terms, monomial,
          [&](MonomialId first, MonomialId second) { return detail::compare_monomials(context, first, second) < 0; },
          &Term::monomial);
      return found != terms.end() && found->monomial == monomial ? found->coefficient : Rational(0);
    };
    if (!higher.decreases) {
      const auto reference = context.terms(higherForm);
      const auto check = context.terms(lowerForm);
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(check.size()) * std::bit_width(reference.size()),
                                             "comparing affine coefficients"));
      if (std::ranges::all_of(check, [&](const Term &term) {
            return context.factors(term.monomial).empty() || term.coefficient.sign() <= 0 ||
                   coefficient(reference, term.monomial) >= term.coefficient;
          })) {
        return needNonnegative;
      }
    } else if (!lower.increases) {
      const auto reference = context.terms(lowerForm);
      const auto check = context.terms(higherForm);
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(check.size()) * std::bit_width(reference.size()),
                                             "comparing affine coefficients"));
      if (std::ranges::all_of(check, [&](const Term &term) {
            return context.factors(term.monomial).empty() || term.coefficient.sign() >= 0 ||
                   coefficient(reference, term.monomial) <= term.coefficient;
          })) {
        return needNonnegative;
      }
    }
    return std::nullopt;
  });
}

namespace detail {

namespace {

std::expected<Tri, Error> decided(Context &ctx, PolyId e, Meter &meter, Steps steps) {
  const IndexedScope none; // the decider's own questions: no scope
  return decide(ctx, e, meter, steps, none).transform(as_tri);
}

} // namespace

std::expected<bool, Error> proved_nonneg(Context &ctx, PolyId e, Meter &meter) {
  if (trivially_nonneg(ctx, e)) {
    return true;
  }
  return nonneg_within(ctx, e, meter).transform([](Tri answer) { return answer == Tri::true_; });
}

std::expected<Tri, Error> nonneg_within(Context &ctx, PolyId e, Meter &meter) {
  return decided(ctx, e, meter, Steps::bounded);
}

std::expected<Tri, Error> nonneg_polynomial(Context &ctx, PolyId e, Meter &meter) {
  return decided(ctx, e, meter, Steps::polynomial);
}

} // namespace detail

} // namespace marble::math
