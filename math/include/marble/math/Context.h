#pragma once

// A Context owns symbols, monomials and polynomials. Values are hash-consed: equal values are one id, so == on ids is
// equality of values. Every order the Context exposes is the structural canonical order, never an order of ids, so no
// result depends on the order in which values were created.
//
// Lifetimes: ids, and the spans and references the accessors return, stay valid as long as the Context lives, because
// the arenas never move what they hold. A Context is not copyable or movable and is not shared between threads.

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "marble/math/ApartTable.h"
#include "marble/math/Assignment.h"
#include "marble/math/Budget.h"
#include "marble/math/Domain.h"
#include "marble/math/Error.h"
#include "marble/math/Ids.h"
#include "marble/math/Rational.h"
#include "marble/math/Sort.h"
#include "marble/math/Symbol.h"

namespace marble::math {

// One Context holds the values of one domain, since powers are created and decided on it; a cut is another domain,
// so another Context, its values read from the text of this one's.
//
// Contexts of a compilation share one meter. Each operation charges the work allowance of its active scope or the
// compilation's allowance when no scope is active.
class Context;
struct Names;

// The meter is a guard: it never decides what is built, it stops what runs away. A meter scope's kind says what its
// steps are charged to:
enum class ScopeKind : std::uint8_t {
  // a check that runs in one build and not another (the dev checks): charged to no meter, so that a program's refusals
  // are the same in both, and leaving nothing behind: what it makes is kept apart and what it memoizes is computed
  // again outside (ApartTable.h; development_check_running says whether one runs)
  check,
  // A construction candidate or exploration rule side has attempt_steps of its own.
  // Its work also debits the enclosing operation. A refusal local to the attempt ends that attempt.
  attempt,
  // A construction offered from within another candidate has its own attempt_steps and debits the compilation.
  independent_attempt,
  // An optional exact decision or search uses decision_steps. A local stop leaves its answer undecided
  // (Context::undecided).
  decision,
  // Pricing and circuit production use the enclosing work account. Certification can stop at its own per-size limit.
  pricing,
  certificate,
  circuit,
  // An independent read within the active phase's remaining steps.
  optional_read,
};

// The cumulative allowance of an operation, including work below one step. Its scopes may reopen it. A certificate's
// allowance (one size's certificate_steps_per_size) that refuses a charge, made in its scope or in any scope within,
// refuses every charge after, in every scope opened on it: once a size's certificate is cut nothing more is computed
// for it, so that what it shows is what was made before the cut, the same work at every larger allowance.
namespace detail {
class Meter;
}

class MeterAllowance {
public:
  explicit MeterAllowance(ScopeKind kind);
  MeterAllowance(ScopeKind kind, std::uint64_t steps);
  [[nodiscard]] ScopeKind kind() const { return kind_; }

private:
  friend class MeterScope;
  friend class detail::Meter;
  ScopeKind kind_;
  std::uint64_t steps_;
  std::uint64_t spent_ = 0;
  std::uint64_t fraction_ = 0;
  std::optional<Error> refusal_; // a certificate's: the refusal that ended it
};

// A meter scope: while it lives, every operation of `ctx`'s compilation charges a meter of its own, allowed `steps`
// of work, not the compilation's. A refusal inside ends only the scope's operations (refusal(), sticky within it) and
// the compilation goes on; what they make stays. Scopes nest. Not moved; one compilation's scopes on one thread.
class MeterScope {
public:
  MeterScope(Context &ctx, ScopeKind kind, std::uint64_t steps);
  MeterScope(Context &ctx, MeterAllowance &allowance);
  ~MeterScope();
  MeterScope(const MeterScope &) = delete;
  MeterScope &operator=(const MeterScope &) = delete;
  MeterScope(MeterScope &&) = delete;
  MeterScope &operator=(MeterScope &&) = delete;

  [[nodiscard]] const std::optional<Error> &refusal() const;
  // Whether it stopped at its own limit of work, not at a refusal it inherited nor at another budget's.
  [[nodiscard]] bool stopped() const;
  // The steps it has spent.
  [[nodiscard]] std::uint64_t spent() const;

private:
  struct State;
  std::unique_ptr<State> state_;
};

// The compiler's location in its work, borrowed while it is active. Nested sites can supply a more specific
// stage, owner or target while inheriting the other fields.
struct WorkSite {
  std::string_view stage;
  std::string_view ruleOrConstruction;
  const Names *target = nullptr;
};

class MeterSite {
public:
  MeterSite(const Context &context, WorkSite site);
  ~MeterSite();
  MeterSite(const MeterSite &) = delete;
  MeterSite &operator=(const MeterSite &) = delete;
  MeterSite(MeterSite &&) = delete;
  MeterSite &operator=(MeterSite &&) = delete;

private:
  detail::Meter &meter_;
  WorkSite site_;
  const WorkSite *previous_;
};

class Context {
public:
  explicit Context(Domain domain = Domain(), const Budget &budget = {});
  // A cut's Context: its own domain and values, and `sharing`'s meter.
  Context(Domain domain, Context &sharing);
  ~Context();
  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;

  // The domain the values live on, with its minima and the constraints added since.
  [[nodiscard]] const Domain &domain() const;
  // The compilation's budget; the steps of work it has done so far, its sizes' scopes' included (all but the dev
  // checks'); and how many recipes with optional answers stopped at their limits, undecided (ScopeKind::decision).
  [[nodiscard]] const Budget &budget() const;
  [[nodiscard]] std::uint64_t work_spent() const;
  // Ends the step begun by operations short of one, so that work counted from here (work_spent's difference) starts at
  // a step: two compilations whose work from here is the same count the same steps, whatever came before.
  void settle_work() const;
  [[nodiscard]] std::uint64_t undecided() const;
  // Of those, the stops no BudgetStops observer collected (its caller reports them; the enclosing phase reports
  // these), and the remedies of these stops made after an earlier such count.
  [[nodiscard]] std::uint64_t uncollected_decision_stops() const;
  [[nodiscard]] std::vector<BudgetRemedy> decision_remedies_since(std::uint64_t before) const;
  // Charges `count` products of numbers of `bits_a` and `bits_b` bits (Cost.h's model) to the meter in force (the
  // innermost scope's, else the compilation's): exact work done outside marble_math on its numbers, as the
  // compiler's Gram–Schmidt over Q. Every count a charge takes is a SaturatingCount (Budget.h), so that a count built
  // from the program's sizes saturates rather than wraps to one a budget lets through.
  [[nodiscard]] std::expected<void, Error> spend_products(SaturatingCount count, std::uint64_t bits_a,
                                                          std::uint64_t bits_b, std::string_view what) const;
  // Whether spend_products would pass now, charging nothing: a construction's precheck of the work it would do,
  // declining before any of it (a construction that spends until its refusal leaves the work spent).
  [[nodiscard]] bool affords_products(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b) const;
  // Whether spend_products(count, bits_a, bits_b) and then spend_ops(ops) would both pass now, charging nothing: the
  // precheck of a charge of both kinds (a choice between two ways of one answer, before it takes the one charged
  // first).
  [[nodiscard]] bool affords_products_and_ops(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                                              SaturatingCount ops) const;
  // The same, but where the products do not fit, the meter records the refusal their charge would have made (`what`):
  // a recipe's precheck that stops before doing any of the work, and is reported as running into its limit.
  [[nodiscard]] bool fits_products(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                                   std::string_view what) const;
  // The same for `count` gcds of numbers of those bits (Cost.h's gcd_ops): an exact elimination's contents and
  // denominators, charged before it computes them.
  [[nodiscard]] std::expected<void, Error> spend_gcds(SaturatingCount count, std::uint64_t bits_a, std::uint64_t bits_b,
                                                      std::string_view what) const;
  // Charges `ops` operations (Cost.h's unit, a step being 1,024 of them) to the meter in force. Call this before
  // doing work outside marble_math that is not otherwise counted.
  [[nodiscard]] std::expected<void, Error> spend_ops(SaturatingCount ops, std::string_view what) const;
  // Whether spend_ops(ops) would pass now, charging nothing: a precheck that declines before any of the work.
  [[nodiscard]] bool affords_ops(SaturatingCount ops) const;
  // A preflight estimate. Records a refusal if it does not fit, without charging the estimate.
  [[nodiscard]] bool fits_ops(SaturatingCount ops, std::string_view what) const;
  // Counts `nodes` stored outside the math arenas (the compiler's terms) among the nodes the compilation holds, until
  // release_nodes gives them back. It limits nothing: the memory net is what stops a compilation that holds too much.
  void hold_nodes(std::uint64_t nodes) const;
  void release_nodes(std::uint64_t nodes) const;
  // Storage the compiler keeps outside the math arenas and its terms (a memo's entries, a frontier's members), named
  // where it is kept. It is charged to no meter and refuses nothing (charge_storage); the memory net is its ceiling.
  void keep_storage(std::uint64_t nodes) const;
  [[nodiscard]] std::expected<void, Error> try_keep_storage(std::uint64_t words) const;
  // The nodes the compilation's Contexts hold: each value interned, a node and one more for each of its parts (a
  // factor, an argument, a limb of a coefficient), and those of hold_nodes. The report's work.held; it limits nothing.
  [[nodiscard]] std::uint64_t nodes_held() const;
  // The steps of work left to the meter in force: the innermost scope's, else the compilation's (0 left once it
  // refused). An optional candidate's scope takes a share of what the scope around it has, never more.
  [[nodiscard]] std::uint64_t work_left() const;
  // Whether the meter in force (the innermost scope's, else the compilation's) has refused. A refusal is final there
  // and nothing made after it is an answer, so a value from an operation that returns no error (ExactExprs' builders,
  // which hold their node and record the refusal) is one only where this is still false after it.
  [[nodiscard]] bool meter_refused() const;
  [[nodiscard]] const std::optional<Error> &meter_refusal() const;

  // ---- Symbols. Names are identifiers; a var path is a list of positive integers.
  std::expected<SymbolId, Error> param(std::string_view name);
  std::expected<SymbolId, Error> var(std::string_view name, std::span<const std::uint32_t> path = {});
  // c^m, for a literal base c >= 1 or a parameter base, and an exponent m that is a polynomial in parameters with
  // integer coefficients: a Laurent power, scalar. A literal base gives one for every m (1/c^-m below 0), and so does a
  // parameter d nonzero on the domain (its minimum at least 1); a d that may be 0 gives d^m only where m >= 0 is
  // decided on the domain (error.domain otherwise, or error.budget_exceeded when deciding needs more work than the
  // budget). A literal c >= 2 is split into primes, so the result is a monomial: 12^n is 2^(2n) * 3^n (error.domain
  // where c does not split); 1^m is 1, and a constant m gives a number.
  std::expected<PolyId, Error> power(const PowerBase &base, PolyId exponent);
  // op(args): mod, div, xor, and, shr, shl (two arguments), parity (one), pow (two), lookup (one or more, with the
  // table's name). Constant arguments fold by the denotation; pow(c, m) is the power c^m when m >= 0 for every natural
  // value of its parameters. Error.misuse for a wrong arity, or isum and iprod, which bind() builds.
  std::expected<PolyId, Error> opaque(OpaqueOp op, std::span<const PolyId> args, std::string_view table = {});
  // isum or iprod of `body` over `variable`, ranging over the product of Range(extent) for each extent: the variable
  // is $variable for one extent and $variable.1, $variable.2, ... for several. The variable is replaced by a bound
  // variable (a de Bruijn index), so sums that differ only in the bound variable's name are one value.
  std::expected<PolyId, Error> bind(OpaqueOp op, std::string_view variable, std::span<const PolyId> extents,
                                    PolyId body);

  // ---- Polynomials. Each returns the canonical value, of a sort (Sort.h): index or scalar, as the operation that
  // built it says; an index polynomial is an integer at every point of the domain by construction. The ring
  // operations are the language's joint ones: index when every operand is, else scalar, the index operands embedded.
  //
  // A literal: index for an integer, scalar for a fraction, as the language's literals; or of `sort` (an index
  // literal is an integer).
  PolyId constant(const Rational &value);
  PolyId constant(const Rational &value, Sort sort);
  // A symbol alone: index for a parameter, a variable or an index operation; scalar for a scalar operation or a
  // prime's power; a binder's, its body's.
  PolyId symbol(SymbolId symbol);
  // p's scalar embedding (the language's Index -> Value): the same terms, each index binder of them the scalar binder
  // of its body's embedding, so a scalar value has one form whichever sort its parts were built in.
  PolyId to_scalar(PolyId p);
  std::expected<PolyId, Error> add(PolyId a, PolyId b);
  // The sum of all of `parts`, canonicalized once: for many summands, adding them one at a time would canonicalize
  // every partial sum.
  std::expected<PolyId, Error> sum(std::span<const PolyId> parts);
  std::expected<PolyId, Error> sub(PolyId a, PolyId b);
  std::expected<PolyId, Error> neg(PolyId a);
  // The product, refused over the budget's work, terms or bits: a product of Laurent powers can be a large number
  // (2^(n + K) * 2^-n is 2^K).
  std::expected<PolyId, Error> mul(PolyId a, PolyId b);
  std::expected<PolyId, Error> scale(PolyId a, const Rational &factor);
  // The expansion of base^k, refused (error.budget_exceeded) over the budget's terms, bits or work.
  std::expected<PolyId, Error> pow(PolyId base, std::uint32_t k);
  // Replaces each symbol by its polynomial, everywhere it occurs (in exponents and opaque arguments too).
  std::expected<PolyId, Error> substitute(PolyId p, std::span<const std::pair<SymbolId, PolyId>> map);
  // The exact value, with every parameter and variable given in `values`, opaque symbols evaluated by the denotation,
  // and lookups through `lookup`. Error.misuse for a symbol without a value, or a lookup without a callback.
  [[nodiscard]] std::expected<Rational, Error> evaluate(PolyId p, const Assignment &values,
                                                        TableLookup lookup = {}) const;

  // ---- Inspection.
  [[nodiscard]] std::span<const Term> terms(PolyId p) const;         // in canonical order
  [[nodiscard]] std::span<const Factor> factors(MonomialId m) const; // in canonical symbol order
  [[nodiscard]] const Symbol &data(SymbolId s) const;
  // Distinct names in the canonical polynomial, including power bases, exponents and operation arguments.
  // The names and their order of first occurrence are kept for this Context's lifetime.
  [[nodiscard]] std::span<const std::string_view> parameter_names(PolyId p) const;
  [[nodiscard]] std::uint64_t degree(PolyId p) const; // total degree; a power symbol counts 1
  [[nodiscard]] std::uint64_t degree_in(PolyId p, SymbolId s) const;
  // Whether s is read below a symbol of p other than itself: in an operation's arguments, a power's exponent or as a
  // power's base, at any depth. Then p is no polynomial in s whose coefficients are free of s: (s + 1)^k for a k too
  // large to expand reads s below its power, and 3·s + 2^N does not. Each symbol under p is looked at once.
  [[nodiscard]] bool reads_below_a_symbol(PolyId p, SymbolId s) const;
  [[nodiscard]] bool is_constant(PolyId p) const;
  [[nodiscard]] std::optional<Rational> constant_value(PolyId p) const;
  [[nodiscard]] Rational content(PolyId p) const; // the gcd of the coefficients; 0 for 0
  [[nodiscard]] bool is_integral(PolyId p) const; // every coefficient is an integer
  [[nodiscard]] Sort sort(PolyId p) const;
  [[nodiscard]] std::optional<SymbolId> as_symbol(PolyId p) const;      // p, when p is exactly one symbol
  [[nodiscard]] std::strong_ordering compare(PolyId a, PolyId b) const; // the canonical order
  [[nodiscard]] std::strong_ordering compare(SymbolId a, SymbolId b) const;

  // ---- Text form.
  // Past the budget's text nodes, the marker `unprinted` gives.
  [[nodiscard]] std::string text(PolyId p) const;
  [[nodiscard]] std::string text(SymbolId s) const;
  [[nodiscard]] TextSize text_size(PolyId p) const; // the text's size, counted on its graph (Budget.h, TextSize.cpp)
  [[nodiscard]] TextSize text_size(SymbolId s) const;
  // Reads any expression of the syntax, building it through the operations above; powers are decided on the domain.
  // The value's sort is as written (an integer literal is index, a fraction scalar, the ring operations joint), unless
  // `sort` is given. Index text's value must be an integer at every point (the binomial-basis test where it divides),
  // error.parse naming a point where it is not, error.domain when that is not decided; scalar text's value is embedded
  // (Index -> Value). So text(p) read as sort(p) is p: the scalar 0 prints as 0, which as written is the index 0.
  std::expected<PolyId, Error> parse(std::string_view text, std::optional<Sort> sort = std::nullopt);

  // The first broken invariant met by an operation that returns a plain value: such operations
  // record it here and return a well-formed value; callers that cannot see it otherwise (the bindings, the dialect)
  // check it.
  [[nodiscard]] const std::optional<Error> &internal_error() const;

  // The library's own code (math/lib) reaches the arenas through this.
  struct Store;
  Store &store() { return *store_; }
  [[nodiscard]] const Store &store() const { return *store_; }

private:
  // The arenas, behind a compile-time firewall. Owned for the Context's whole life and never moved.
  std::unique_ptr<Store> store_;
};

} // namespace marble::math
