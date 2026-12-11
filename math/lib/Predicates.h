#pragma once

// What a value is, read off its form or decided (Predicates.cpp, Integrality.cpp, Declarations.cpp): its parameters,
// whether it is a size or an exponent, and whether it is an integer, which index values are by sort. Internal to
// math/lib.

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>

#include "Store.h"

namespace marble::math::detail {

// The value and directions of a parameter-only affine form on the domain with the minima shifted to zero.
std::expected<std::optional<AffineAtMinima>, Error> affine_at_minima(const Context &ctx, PolyId expression,
                                                                     Meter &meter);

// The form of a bracket after its own operands and bounds have been read.
struct Comparison {
  SymbolId predicate;
  bool is_complemented;
};

struct ComparisonWeights {
  Rational when_false{1};
  Rational when_true{1};
  friend bool operator==(const ComparisonWeights &, const ComparisonWeights &) = default;
};

// a + b · [predicate], with rational a and b, read as the values at 0 and 1.
std::optional<std::pair<SymbolId, ComparisonWeights>> comparison_weights(const Context &ctx, PolyId value);
std::optional<Comparison> comparison_of(const Context &ctx, PolyId value);
// p is a polynomial in parameters only.
bool in_parameters(const Context &ctx, PolyId p);
// p is a power's exponent: a polynomial in parameters with integer coefficients.
bool is_exponent(const Context &ctx, PolyId p);
// b as a power's base (Context::power): a positive integer literal or a parameter, else nullopt.
std::optional<PowerBase> power_base_of(const Context &ctx, PolyId b);
// p is a size: a polynomial in parameters and powers with integer coefficients, as 2^n + 1.
bool is_size(const Context &ctx, PolyId p);
// p >= 0 at every natural value of its parameters, read off its form: only parameters, no negative coefficient.
bool trivially_nonneg(const Context &ctx, PolyId p);
// Records `name` used as a table of `sort` over `axes` (a const: a scalar over none), or error.misuse when it was used
// or declared as another kind (Declarations.cpp). The entry is valid until the next name is recorded.
std::expected<Context::Store::NameUse *, Error> use_name(Context &ctx, std::string_view name, Sort sort,
                                                         std::size_t axes);
// p as an index value (Integrality.cpp): itself when index; retagged index when it is an integer at every integer
// value of its atoms (the binomial-basis test), its atoms integers (no scalar operation, primes' powers decided >= 0);
// else error.misuse naming a point of the domain where it is not an integer, or error.domain when none is found.
std::expected<PolyId, Error> as_index(Context &ctx, PolyId p, Meter &meter);
// as_index's tests without its search for a point: p as an index value, or nullopt where it is not decided an integer
// (a scalar atom, a fraction somewhere, a power's exponent not decided >= 0). The integer operations' arguments are
// read by it.
std::expected<std::optional<PolyId>, Error> integer_form(Context &ctx, PolyId p, Meter &meter);
// x as numerator / denominator: an index value over the least common denominator of x's coefficients, 1 where x is an
// integer (integer_form), where that multiple of x is an integer; else nullopt (an atom that is no integer: a const, a
// root, a number power). A floor, a comparison and a subscript of a fraction over a constant are then integers'.
struct OverConstant {
  PolyId numerator;
  Integer denominator;
};
std::expected<std::optional<OverConstant>, Error> over_constant(Context &ctx, PolyId x, Meter &meter);
// A Range's extent, a scope variable's or a binder's (`owner` names whose, a scope's variable by its name, written $i
// in a refusal, which alone formats it): reading no variable, and not empty on the whole domain, as no constant below
// 1 is (neither -n nor 1 - n on n >= 1 passes), which steps 1 to 5 decide; else error.misuse, the same for a scope, a
// formula's binder and Context::bind. A variable is then a natural below it, which canonical forms and the decider
// take as given (Integrality.cpp).
enum class Owner : std::uint8_t { variable, binder }; // a scope's variable, written $i, or a binder by its operation
std::expected<void, Error> extent_checked(Context &ctx, std::string_view owner, Owner kind, PolyId extent,
                                          Meter &meter);
// The scope's entry in the Context's store (Canonical.cpp): canonical forms and questions under equal scopes share it.
std::expected<std::uint32_t, Error> intern_scope(Context &ctx, const Scope &scope);
// The scope narrowed to the axes `e` names, interned in the Context's store: the extents of the axes it names, and of
// nothing else, which is all its canonical form reads of the scope. nullopt where e names every axis of the scope, or
// names a variable by a path of several numbers or by a component past its axes, which the narrowing does not keep
// apart. A formula in two comprehensions that differ only in axes it does not name (a loader with one comparison less,
// whose other components are numbered again) has one narrowed scope in both.
std::optional<std::uint32_t> narrowed_scope(Context &ctx, const Formulas &formulas, ExprId e, const Scope &scope);
// The same for a polynomial: the extents of the variables it reads, in its terms and its atoms' arguments.
std::optional<std::uint32_t> narrowed_scope(Context &ctx, PolyId p, const Scope &scope);
// `scope` with its extents index values (as_index): sizes, whichever sort the caller read them in, none empty on the
// whole domain, its names identifiers (Integrality.cpp). Checked once for the Context, on the scope's entry, rather
// than by steps 1 to 5 on every extent at every question.
std::expected<const IndexedScope *, Error> index_scope(Context &ctx, const Scope &scope, Meter &meter);
// Extents (a binder's, a table's shape) as index values (as_index), so that a size is one value whichever sort it was
// read in, and a fraction is refused (the text of isum[1/2] would not read back).
std::expected<std::vector<PolyId>, Error> index_extents(Context &ctx, std::span<const PolyId> extents, Meter &meter);
// The sum of `terms` is an integer at every integer value of its atoms (Integrality.cpp): by its form, integer
// coefficients once each prime's power takes its coefficient's valuation in that prime, each such exponent then decided
// >= 0 (2^n / 2 on n >= 1), and no scalar atom; else exactly, by the binomial basis or the residues (integer_valued):
// (N^2 - N) / 2 is one.
std::expected<bool, Error> integer_everywhere(Context &ctx, std::span<const Term> terms, Meter &meter);
// check_declared, each formula once in the Context's life (Declarations.cpp).
std::expected<void, Error> names_declared(Context &ctx, const Formulas &formulas, ExprId e);

} // namespace marble::math::detail
