#pragma once

// The arenas behind a Context and the library-internal operations on them. Not installed: only math/lib includes it.
//
// Every value is hash-consed, so equal values share one id: an arena is a deque (stable addresses, so spans into it
// stay valid) plus an index from structural hash to the first id with that hash, chained through `next`. The indexes
// are only looked up, never iterated, so their hash order cannot leak into any result.

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cstdlib> // ankerl::unordered_dense calls abort() without including it, under -fno-exceptions

#include <ankerl/unordered_dense.h>

#include "Cost.h"
#include "FactoredReads.h"
#include "ProductRanges.h"
#include "marble/math/ApartTable.h"
#include "marble/math/Context.h"
#include "marble/math/Formula.h"
#include "marble/math/Hash.h"
#include "marble/math/Interval.h"
#include "marble/math/Sign.h"

namespace marble::math {

namespace detail {

struct Metering; // Metered.h
// A number no Store of the process had before (Context.cpp): the first is 1.
std::uint64_t fresh_store_serial();
struct AffineAtMinima {
  Rational value;
  bool increases = false;
  bool decreases = false;
};
// A scope with its extents checked and its index values, built once for the Context (index_scope), on the index of the
// scope it extends.
struct IndexedScope {
  Scope scope;
};

} // namespace detail

struct Context::Store {
  // This Store's number, which no other Store of the process has (never 0): a scope keeps the id a Context gave it with
  // this number, so that no other Context reads that id (ScopeNodes.h).
  const std::uint64_t serial = detail::fresh_store_serial();
  // The compilation's budget and the work spent against it, shared by the Contexts of its domain cuts.
  // One meter per compilation, so a refusal anywhere ends it.
  std::shared_ptr<detail::Metering> metering;
  // The nodes this Context holds among the compilation's (detail::count_held, Context::hold_nodes), given back when it
  // goes.
  mutable std::uint64_t held = 0;
  // The memo tables of metered work, a development check's entries forgotten at its end (ApartTable.h).
  template <class Map> using Memo = detail::Journaled<Map>;
  struct SymbolEntry {
    Symbol symbol;
    std::uint64_t hash = 0;
    std::uint32_t free_bound = 0; // the largest de Bruijn index free in the symbol; 0 when none
    std::uint32_t depth = 1;      // 1 + the depth of its deepest argument
    bool reads_free = false;      // a named (free) variable occurs in it
  };
  struct MonomialEntry {
    std::vector<Factor> factors;
    std::uint64_t hash = 0;
    std::uint64_t degree = 0;
    bool has_power = false; // a factor is a power symbol
  };
  struct PolyEntry {
    std::vector<Term> terms;
    Sort sort = Sort::index; // part of the value: its hash-cons key has it
    std::uint64_t hash = 0;
    std::uint32_t free_bound = 0;
    bool reads_free = false; // a named (free) variable occurs in it
    std::uint32_t depth = 0; // the depth of its deepest symbol; 0 for a number
    bool integral = true;
    bool has_power = false;

    // a variable occurs free in it: a named one, or a bound one outside its binder
    [[nodiscard]] bool reads_a_variable() const { return reads_free || free_bound != 0; }
  };

  // The values by structural hash, a development check's kept apart (ApartTable.h).
  detail::ApartTable<SymbolEntry> symbols{"symbols"};
  detail::ApartTable<MonomialEntry> monomials{"monomials"};
  detail::ApartTable<PolyEntry> polys{"polynomials"};
  // On demand by polynomial id. Views refer to names in the stable symbol arena.
  ankerl::unordered_dense::map<std::uint32_t, std::vector<std::string_view>> polynomial_parameter_names;

  // Memo tables for sums and products, keyed by their arguments' ids, which hash-consing makes unique per value.
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::uint32_t>> add_memo;
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::uint32_t>> mul_memo;
  // A sum's power by the pair of its base's id and its exponent (Pow.cpp's pow_within).
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::uint32_t>> pow_memo;
  // Products of two canonical monomials, by the pair of their ids (Monomial.cpp): a coefficient and a monomial.
  struct MonomialProduct {
    Rational coefficient;
    std::uint32_t monomial = 0;
  };
  Memo<ankerl::unordered_dense::map<std::uint64_t, MonomialProduct>> monomial_products;
  // A monomial with powers of primes, read once (PowerTerms.cpp): its base, the monomial with each such power's
  // exponent without its constant, and those constants by prime, ascending. 2^(n + 3) * m has base 2^n * m and
  // the constant 3 at the prime 2.
  struct MonomialBase {
    std::uint32_t base = 0;
    std::vector<std::pair<Integer, Integer>> constants;
  };
  Memo<ankerl::unordered_dense::map<std::uint32_t, MonomialBase>> monomial_bases;
  mutable Memo<ankerl::unordered_dense::map<std::uint64_t, std::int8_t>> symbol_order_memo;
  mutable Memo<ankerl::unordered_dense::map<std::uint64_t, std::int8_t>> poly_order_memo;

  // The program's declarations that formulas read (Formula.h), looked up by name, never iterated; and the one arena of
  // formulas this Context answers for, since its memo is keyed by their ids.
  struct NameHash {
    using is_transparent = void;
    using is_avalanching = void;
    std::uint64_t operator()(std::string_view name) const noexcept {
      return ankerl::unordered_dense::hash<std::string_view>{}(name);
    }
  };
  // The declared tables, in a deque so that find_table's pointers stay valid as more are declared (a map's values move
  // when it grows), and their indexes by name.
  std::deque<Table> tables;
  ankerl::unordered_dense::map<std::string, std::size_t, NameHash, std::equal_to<>> table_index;
  // Each index table's least and greatest entries, when all are constants, once asked (table_extremes).
  Memo<ankerl::unordered_dense::map<std::string, std::optional<std::pair<Rational, Rational>>, NameHash,
                                    std::equal_to<>>>
      table_extremes;
  // The kind of table each name was first used as, by an atom or a declaration: one name, one kind, so that a lookup's
  // entries are integers exactly where its table is an index table (an index value). A const is a scalar of no axes;
  // `declared` once declare_table or declare_const named it, each name once.
  struct NameUse {
    Sort sort = Sort::index;
    std::size_t axes = 0;
    bool declared = false;
  };
  ankerl::unordered_dense::map<std::string, NameUse, NameHash, std::equal_to<>> name_uses;
  // Each index polynomial's scalar embedding, once computed (Context::to_scalar).
  Memo<ankerl::unordered_dense::map<std::uint32_t, std::uint32_t>> scalar_of;
  // Whether an exponent shifted (index_shift) is decided >= 0, by its id: a polynomial in parameters, so its answer is
  // the domain's alone, asked again by every sum of the terms that keep a fraction (n (n + 1) / 2 * 2^n).
  Memo<ankerl::unordered_dense::map<std::uint32_t, bool>> shift_decisions;
  mutable Memo<ankerl::unordered_dense::map<std::uint32_t, detail::AffineAtMinima>> affine_minima;
  std::uint64_t arena_serial = 0; // the one arena of formulas it answers for; 0 before the first question
  // The formulas of that arena whose consts and tables it declares, all of them: declarations only grow, so each
  // formula is checked once (Declarations.cpp).
  Memo<ankerl::unordered_dense::map<std::uint32_t, bool>> declared_formulas;
  // The scopes canonical forms were computed and questions asked under, interned, and the canonical forms of the
  // formulas without free bound variables, by the pair of formula and scope ids (Canonical.cpp). A scope's entry is
  // keyed by its last variable and the entry of the scope before it (`parent`; none for one variable, and for the
  // empty scope), so that registering a scope one variable longer than a registered one costs that variable
  // (Scopes.cpp). Never erased: a scope keeps the id its entry has (Scope.h).
  struct ScopeEntry {
    Scope scope;
    std::optional<std::uint32_t> parent;
    std::uint64_t hash = 0;
  };
  detail::ApartTable<ScopeEntry> scopes{"scopes"}; // a development check's kept apart (ApartTable.h)
  // The extents found to be extents (extent_checked): an index that reads no variable and is not empty on the whole
  // domain. The check reads the extent alone, so each is checked once, not once per scope or binder over it (bracket
  // signs' alternatives each have a scope of the same few extents in another order).
  Memo<ankerl::unordered_dense::map<std::uint32_t, bool>> checked_extents;
  // Each scope's index once asked for (index_scope), by its id: owned, so its names stay valid as the table grows.
  Memo<ankerl::unordered_dense::map<std::uint32_t, std::unique_ptr<detail::IndexedScope>>> indexed_scopes;
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::uint32_t>> canonical_memo;
  // The free variables a product of sums reads, proved by its degrees without its expansion (FactoredReads.h), by the
  // pair of formula and scope ids, for formulas without free bound variables (Reads.cpp).
  Memo<ankerl::unordered_dense::map<std::uint64_t, detail::FactoredAxes>> factored_reads;
  // A product's factors' signs and ranges (ProductRanges.h), by the pair of factor and scope ids, for factors without
  // free bound variables: the products that share a factor read it once.
  Memo<ankerl::unordered_dense::map<std::uint64_t, detail::SignedFactor>> signed_factors;
  // Whether a quotient's divisor (its canonical form written back, without free bound variables) is proved nonzero, by
  // the pair of formula and scope ids, where no budget cut the answer (Meadow.cpp): each quotient over an equal divisor
  // asks the same question.
  Memo<ankerl::unordered_dense::map<std::uint64_t, bool>> nonzero_divisors;
  // The scopes narrowed to the axes a formula names (narrowed_scope), interned: each a sequence of a named axis's
  // symbol and its extents, by symbol; and the canonical forms memoized under them, by the pair of formula and
  // narrowed scope ids, beside canonical_memo's.
  struct NarrowedScopeHash {
    using is_avalanching = void;
    std::uint64_t operator()(const std::vector<std::uint32_t> &key) const noexcept {
      std::uint64_t hash = key.size();
      for (const std::uint32_t part : key) {
        hash = ankerl::unordered_dense::hash<std::uint64_t>{}(hash ^ part);
      }
      return hash;
    }
  };
  // Each narrowed scope by its id, a development check's kept apart (ApartTable.h).
  detail::ApartTable<std::vector<std::uint32_t>> narrowed_scopes{"narrowed scopes"};
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::uint32_t>> narrowed_canonical_memo;
  // The ranges interval() answered, by the pair of formula and scope ids, and by formula and narrowed scope ids
  // (Ranges.cpp).
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::optional<Interval>>> interval_memo;
  Memo<ankerl::unordered_dense::map<std::uint64_t, std::optional<Interval>>> narrowed_interval_memo;
  // nonneg's answers under a scope, by the pair of polynomial and scope ids, and of polynomial and narrowed scope ids
  // (Decide.cpp).
  Memo<ankerl::unordered_dense::map<std::uint64_t, Tri>> scoped_sign_memo;
  Memo<ankerl::unordered_dense::map<std::uint64_t, Tri>> narrowed_sign_memo;

  std::optional<Error> internal_error;        // the first broken invariant met
  std::optional<Error> latest_internal_error; // and the latest, with their count: an operation reports its own
  std::uint64_t internal_errors = 0;
  Domain domain; // the Context's, set at its creation
};

namespace detail {

// A term before canonicalization: factors in any order, possibly repeating a symbol.
struct RawTerm {
  Rational coefficient;
  std::vector<Factor> factors;
};

inline std::uint64_t pair_key(std::uint32_t a, std::uint32_t b) { return (std::uint64_t{a} << 32U) | b; }

// Counts `nodes` more held by ctx among its compilation's (Context::nodes_held): an entry stored is a node, and each of
// its parts (a factor, an argument), a coefficient a node a limb. It limits nothing.
void count_held(const Context &ctx, std::uint64_t nodes);
// Storage the compilation keeps is charged to no meter (the memory net is its ceiling): this refuses nothing.
std::expected<void, Error> charge_storage(const Context &ctx, std::uint64_t words);
// A development check's entries of the hash-consed tables are kept apart (ApartTable.h) and counted nothing: its nodes
// are not the compilation's, as its steps are not, and the compilation counts the same value where it makes it.
inline std::uint64_t held_nodes(const Rational &c) { return limbs(c.numerator_bits() + c.denominator_bits()); }

// The deepest nesting of symbols in arguments: as deep as the reader reads, so that every value prints as text that
// reads back, and the recursive passes over values (printing, order, evaluation) stay well within the stack.
inline constexpr std::uint32_t kMaxDepth = 200;
// The deepest formula tree, built or read: one limit, so that every formula formula() builds prints a text the reader
// reads back (the printer nests no deeper than the tree), and the recursive passes over trees stay within the stack.
inline constexpr std::uint32_t kMaxFormulaDepth = 400;
// error.budget_exceeded when a symbol with these arguments would nest deeper than kMaxDepth.
std::expected<void, Error> within_depth(const Context &ctx, std::span<const PolyId> args);

// The largest exponent of a factor (a count, kept in 32 bits): products and powers that would pass it are refused over
// the budget by mul_within and pow_within, and saturate with an internal error elsewhere.
inline constexpr std::uint64_t kMaxExponent = 0xFFFF'FFFFULL;

// The largest step between two like powers' constants that merges them into one term (canonical_powers,
// PowerTerms.cpp): 2^(n + 1) + 2^n is 3 * 2^n, its coefficient growing by at most this many bits a step; past it the
// terms stay apart (2^(n + 100) + 2^n), so no coefficient's size is linear in a constant's value. Part of the canonical
// form's definition, not a budget: it never refuses. The value is a judgment call: one machine word.
inline constexpr std::uint32_t kMergeShift = 64;

// a + b for two exponents of one symbol; past kMaxExponent, records an internal error and saturates.
std::uint32_t add_exponents(Context &ctx, std::uint32_t a, std::uint32_t b);

SymbolId intern_symbol(Context &ctx, Symbol symbol);
// The parameter `name`, a name already read (a formula's, a symbol's): unmetered, so an operation that reads it after
// a refusal still gets a symbol, and returns the refusal at its next charge.
SymbolId param_symbol(Context &ctx, std::string_view name);
// The polynomial of one monomial with coefficient 1, of `sort`, its factors distinct symbols in any order
// (Normalize.cpp).
PolyId monomial_poly(Context &ctx, std::vector<Factor> factors, Sort sort);
// The id of `symbol` if the Context has it, without adding it.
std::optional<SymbolId> find_symbol(const Context &ctx, const Symbol &symbol);
// `factors` are canonical: distinct symbols in canonical order, power symbols merged.
MonomialId intern_monomial(Context &ctx, std::vector<Factor> factors);
// `terms` are canonical: nonzero coefficients, distinct monomials in canonical order. An index
// polynomial is one the caller has built so that it is an integer at every point of the domain.
PolyId intern_poly(Context &ctx, std::vector<Term> terms, Sort sort);
// A Context's zero of `sort`, its own whatever runs: interned first, at the ids detail::zero reads (Context.cpp).
PolyId intern_zero(Context &ctx, Sort sort);
// The sort of a symbol alone (Context::symbol): index for a parameter, a variable or an index operation; scalar for a
// power (a Laurent power, an integer where its exponent is decided >= 0) or a scalar operation; a binder's, its body's
// (Normalize.cpp).
Sort symbol_sort(const Context &ctx, const Symbol &data);
// The zero polynomial of `sort`: PolyId(0) for index, PolyId(1) for scalar (the Context interns both first).
constexpr PolyId zero(Sort sort) { return sort == Sort::index ? PolyId(0) : PolyId(1); }
inline bool is_zero(PolyId p) { return p == PolyId(0) || p == PolyId(1); }
class Meter;

// The canonical polynomial of raw terms, of `sort` (Normalize.cpp).
PolyId build(Context &ctx, std::vector<RawTerm> raw, Sort sort);
// The same, its monomials and its sum charged to `meter` (if any).
std::expected<PolyId, Error> build_within(Context &ctx, std::vector<RawTerm> raw, Sort sort, Meter *meter);
// The canonical sum of terms whose monomials are canonical, in any order and with repeats, of `sort`: one collection
// and one sort for the whole sum (Normalize.cpp).
PolyId sum_terms(Context &ctx, std::vector<Term> terms, Sort sort);
// The same, each addition of like terms charged to `meter` as it is done.
std::expected<PolyId, Error> sum_terms(Context &ctx, std::vector<Term> terms, Sort sort, Meter *meter);
// That sum's terms, canonical and in order, before they are a polynomial: for a caller that still changes every
// coefficient alike (a product made over its sides' common denominators divides by them once).
std::expected<std::vector<Term>, Error> collected_terms(Context &ctx, std::vector<Term> terms, Sort sort, Meter *meter);
// The sum of `values`, pairwise in a balanced tree, each addition charged to `meter` (if any) before it is done.
// Fractions with distinct denominators make a sum's denominator grow to theirs combined, so adding them one at a time
// costs the square of their number; the tree, their size times a log.
std::expected<Rational, Error> balanced_sum(std::vector<Rational> values, Meter *meter);

// The opaque symbol op(args), with a lookup's table, interned as it is, without folding (Symbols.cpp).
std::expected<PolyId, Error> opaque_symbol(Context &ctx, OpaqueOp op, std::vector<PolyId> args, std::string table);

// The constant term of p.
Rational constant_term(const Context &ctx, PolyId p);

// Records the first broken invariant of an operation that returns a plain value.
void record_internal(Context &ctx, Error error);
void record_internal(Context::Store &store, Error error);
// The value of an unmetered operation, which fails only by a broken invariant: that is recorded, and 0 returned.
PolyId recorded(Context &ctx, std::expected<PolyId, Error> value);

} // namespace detail
} // namespace marble::math

#include "Metered.h" // the operations under a Meter, which every user of the store needs
