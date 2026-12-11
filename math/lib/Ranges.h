#pragma once

// Range analysis over a formula tree (Interval.h), for interval() and for the brackets canonical forms prove
// (Brackets.cpp): the driver in Ranges.cpp, the leaves that read the scope in RangeBinders.cpp, the arithmetic rules
// in RangeRules.cpp, the bit operations in RangeBits.cpp, sizes in RangeSizes.cpp. Internal to math/lib.

#include <optional>
#include <span>
#include <vector>

#include "FormulaArena.h"
#include "marble/math/Interval.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math::detail {

class Canonicalizer; // Canonicalizer.h: the one that owns these Ranges, which read extents as canonical forms

// bits(x): the qubits for the values 0, ..., x - 1 (RangeSizes.cpp).
std::expected<std::optional<PolyId>, Error> bits_of(Context &ctx, PolyId x, Meter &meter);

// A question about a formula as it is asked under the binders around it: the key of every memo of answers about
// formulas under one scope (their ranges, their values that read no variable, their canonical forms). A formula that
// reads a bound variable means what the binders around it give that variable, so its key holds which binders those
// are; one that reads none means the same under every binder, and its key is the formula. Only Ranges::under_binders
// makes one, so no memo can key an answer about a formula by the formula alone. Example: in
// (sum $k : Range 1. d) + (sum $k : Range 2. d) with d = (1 + [$k < 1]) div 1, d is asked twice: under Range 1 its
// value is 2, under Range 2 it reads $k.
class FormulaUnderBinders {
public:
  friend bool operator==(FormulaUnderBinders, FormulaUnderBinders) = default;
  // Whether the formula reads a bound variable, so that the answer belongs to the binders around it.
  [[nodiscard]] bool reads_a_binder() const { return reads_a_binder_; }
  struct Hash {
    using is_avalanching = void;
    std::uint64_t operator()(FormulaUnderBinders question) const noexcept {
      return ankerl::unordered_dense::hash<std::uint64_t>{}(pair_key(question.formula_, question.binders_));
    }
  };

private:
  friend class Ranges;
  FormulaUnderBinders(ExprId formula, bool reads_a_binder, std::uint32_t binders)
      : formula_(formula.value()), binders_(reads_a_binder ? binders : 0), reads_a_binder_(reads_a_binder) {}
  std::uint32_t formula_;
  std::uint32_t binders_; // where it reads one, the innermost binder's serial (each binder entered has its own)
  bool reads_a_binder_;
};

// A memo of answers about formulas, keyed by the question as asked (FormulaUnderBinders).
template <class Answer>
using AnswersUnderBinders = ankerl::unordered_dense::map<FormulaUnderBinders, Answer, FormulaUnderBinders::Hash>;

// Its readings are steps on the explicit stack its Canonicalizer's share (Canonicalizer.h): a range asks for its
// operands' ranges and for extents' forms with co_await.
class Ranges {
public:
  template <class Value> using Step = Traversal<std::expected<Value, Error>>;

  Ranges(Context *ctx, Formulas *formulas, const Scope *scope, Meter *meter, Canonicalizer *forms)
      : ctx_(*ctx), formulas_(*formulas), scope_(*scope), meter_(*meter), forms_(*forms) {}

  // Keep each end's written form (Interval.h): interval() asks, before its first question, and the bracket proofs of
  // canonical forms do not.
  void keep_forms() { forms_kept_ = true; }

  // The range of an index formula; nullopt where there is no rule or a comparison is not decided.
  std::expected<std::optional<Interval>, Error> of(ExprId e);
  // of(e) as a request of a step (CanonicalRequests.h): a range the memo keeps is known at once.
  auto range_of(ExprId e);

  // The binders a caller walking a tree is under, innermost last: their bound variables range over their shapes.
  void enter(std::vector<PolyId> shape);
  void leave();
  // The question about e as it is asked here, under the binders entered: the key of an answer about e.
  [[nodiscard]] FormulaUnderBinders under_binders(ExprId e) const {
    return {e, formulas_.arena().at(e).free_bound > 0, frames_.empty() ? 0 : frames_.back()};
  }

  // e >= 0 on the domain, decided by the decider under the meter (unknown once the meter is exhausted).
  Tri nonneg(PolyId e);
  // A binder's extents as sizes: each a formula of literals and parameters, at least 1 on the domain with its
  // powers' exponents at least 0, decided; nullopt when one is not.
  Step<std::optional<std::vector<PolyId>>> extents(std::span<const ExprId> shape);
  // An extent's value a size on the domain, decided: at least 1, its powers' exponents at least 0.
  bool is_size(PolyId extent);
  // The value of a formula that reads no variable, as it is asked here: its canonical form, the one reader of extents
  // and divisors; nullopt for a formula that reads one. A formula can read a bound variable and yet have a value that
  // reads none under one binder ((1 + [$k < 1]) div 1 is 2 on Range 1). A request: a value the memo keeps is known.
  auto parameters_only(ExprId e);

private:
  using Range = std::optional<Interval>;

  // e's range computed under the question `key`, kept for it.
  Step<Range> computed_range(ExprId e, FormulaUnderBinders key);
  Step<Range> compute(ExprId e);
  // parameters_only's value made: e's form, where it reads no variable.
  Step<std::optional<PolyId>> parameters_form(ExprId e, FormulaUnderBinders key);
  std::expected<Range, Error> variable(const Formula &f);
  Step<Range> sum(const Formula &f);
  Step<Range> lookup(const Formula &f);
  // RangeRules.cpp; the bit operations in RangeBits.cpp.
  Step<Range> product(std::span<const ExprId> factors);
  std::expected<Range, Error> times(const Interval &a, const Interval &b);
  // A range's sign, decided on its own two ends: at least 0, at most 0, across 0 (its low end at most 0 and its high
  // end at least 0), or not decided.
  enum class Sign : std::uint8_t { nonnegative, nonpositive, across, undecided };
  Sign sign_of(const Interval &r);
  // a b for ranges whose signs are known (Moore's case table): each end is one corner, picked by the signs, so no
  // comparison is decided on the products; across times across, and an undecided sign, are times().
  std::expected<Range, Error> times_by_signs(const Interval &a, Sign as, const Interval &b, Sign bs);
  Step<Range> power(const Formula &f);
  std::expected<Range, Error> literal_power(const Range &base, std::uint32_t k);
  Step<Range> modulo(const Formula &f);
  Step<Range> quotient(const Formula &f);
  Step<Range> bitwise_and(const Formula &f);
  Step<Range> bitwise_xor(const Formula &f);
  Step<Range> shift(const Formula &f);
  // RangeSizes.cpp.
  bool decide_size(PolyId extent); // is_size, not memoized

  // The least (greatest) of `xs`, decidably at most (at least) every other; nullopt when none is. The place of it in
  // `xs`, for a caller whose candidates have forms.
  enum class End : std::uint8_t { least, greatest };
  std::optional<std::size_t> extreme_at(std::span<const PolyId> xs, End end);
  std::optional<PolyId> extreme(std::span<const PolyId> xs, End end) {
    const std::optional<std::size_t> at = extreme_at(xs, end);
    return at.has_value() ? std::optional(xs[*at]) : std::nullopt;
  }

  // The written forms of Interval.h: absent when not kept, or when a form could not be made within the budget (a form
  // is never a reason to refuse). `join` is absent if an operand's is.
  using Form = std::optional<ExprId>;
  Form make(Formula f);
  Form join(FormulaOp op, std::initializer_list<Form> args);
  Form number(std::int64_t n);
  Form poly_form(PolyId p); // formula_of
  Form end_form(const Interval &r, bool hi);
  // a - b, a - 1 and -a under the meter. A ring operation fails by a budget or a broken rule, either the meter's
  // refusal (another error is a broken rule too), and of() refuses once it is exhausted, so the zero standing in is
  // never an answer.
  PolyId minus(PolyId a, PolyId b) { return settled(sub_within(ctx_, a, b, &meter_)); }
  PolyId less_one(PolyId a) { return minus(a, ctx_.constant(Rational(1))); }
  PolyId negated(PolyId a) { return settled(scale(ctx_, a, Rational(-1), &meter_)); }
  PolyId settled(const std::expected<PolyId, Error> &value) {
    if (!value.has_value()) {
      const ErrorCode code = value.error().code;
      (void)meter_.refuse(code == ErrorCode::budget_exceeded || code == ErrorCode::internal
                              ? value.error()
                              : internal_error("ranges: a ring operation failed: " + value.error().message).error());
      return PolyId(0);
    }
    return *value;
  }
  std::expected<PolyId, Error> mul(PolyId a, PolyId b) { return mul_within(ctx_, a, b, meter_); }
  // 2^e as an index value, for e >= 0 (a shift's amount, a width): the power where e is in parameters and decided >= 0,
  // else pow(2, e), exact for e >= 0, so an amount such as 2^n or n div 2 is taken too.
  std::expected<PolyId, Error> two_to(PolyId exponent) {
    return index_power_within(ctx_, ctx_.constant(Rational(2)), exponent, meter_);
  }

  Context &ctx_;
  Formulas &formulas_;
  const Scope &scope_;
  Meter &meter_;
  Canonicalizer &forms_;
  bool forms_kept_ = false;
  std::vector<std::vector<PolyId>> binders_;
  std::vector<std::uint32_t> frames_; // per binder entered, a serial (under_binders)
  std::uint32_t next_frame_ = 1;
  AnswersUnderBinders<Range> memo_;
  AnswersUnderBinders<std::optional<PolyId>> parameters_; // parameters_only's
  // is_size's, by extent: a value that reads no variable, a size or not on the domain alone; a binder and its range ask
  // it both
  ankerl::unordered_dense::map<std::uint32_t, bool> sizes_;
};

} // namespace marble::math::detail
