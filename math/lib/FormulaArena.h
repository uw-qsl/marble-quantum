#pragma once

// The arena behind Formulas (Formula.h), and the rows of FormulaOps.def as data. Internal to math/lib.

#include <array>
#include <cstdint>
#include <deque>
#include <expected>
#include <optional>
#include <span>
#include <string_view>

#include "Store.h"
#include "marble/math/Formula.h"
#include "marble/math/GuardSupport.h"

namespace marble::math {

namespace detail {
// A serial for a new arena: 1, 2, ..., never reused (Formulas.cpp).
std::uint64_t next_arena_serial();
} // namespace detail

struct Formulas::Arena {
  // A serial no other arena has had, so a Context bound to this arena never mistakes another for it, as an address
  // would: an address can be reused once an arena is freed, and changes when an arena is moved.
  std::uint64_t serial = detail::next_arena_serial();
  struct Entry {
    Formula formula;
    std::uint64_t hash = 0;
    Sort sort = Sort::index;
    bool integral = false;            // an integer by its form (Interval.h)
    std::uint32_t free_bound = 0;     // the largest de Bruijn index free in the formula; 0 when none
    bool reads_free = false;          // it reads a free variable
    bool has_product_of_sums = false; // a product of two sums at its root or among its signed summands: (x+1)*(x+2)
    bool index_up_to_conj = false;    // an Index, or +, −, negation, · and conj of such (Interval.h)
    bool integer_polynomial = false;  // the same, whole decimals also among them (Interval.h)
    std::uint32_t depth = 1;
  };
  // Every formula by structural hash, a development check's kept apart (ApartTable.h: what it holds never moves, so
  // references survive interning).
  detail::ApartTable<Entry> entries{"formulas"};
  // The answers below are memos, a development check's forgotten at its end (ApartTable.h).
  template <class Map> using Memo = detail::Journaled<Map>;
  // conjugated()'s answers by operand: the conjugate pushed to the leaves, or none where conj stays at the operand
  Memo<ankerl::unordered_dense::map<std::uint32_t, std::optional<std::uint32_t>>> conjugates;
  // scalar_conjugate()'s answers by Index node: its conjugate pushed through its ring operations
  Memo<ankerl::unordered_dense::map<std::uint32_t, std::uint32_t>> scalar_conjugates;

  // Exact unit coefficients of arithmetic guards, proved without target values.
  Memo<ankerl::unordered_dense::map<std::uint32_t, bool>> exact_ones;

  // Negation normal forms by polarity and formula. A shared condition may occur under both polarities.
  std::array<Memo<ankerl::unordered_dense::map<std::uint32_t, ExprId>>, 2> condition_forms;

  // Arithmetic complements proved without target values.
  Memo<ankerl::unordered_dense::map<std::uint32_t, std::optional<BracketComplement>>> excluded_brackets;

  [[nodiscard]] const Entry &at(ExprId e) const { return entries[e.value()]; }
};

namespace detail {

// The precedence levels, tightest first; the binder forms (sum, prod, if) are never an operand.
inline constexpr int kAtom = 1;
inline constexpr int kPower = 2;
inline constexpr int kUnary = 3;
inline constexpr int kProduct = 4;
inline constexpr int kSum = 5;
inline constexpr int kShift = 6;
inline constexpr int kAnd = 7;
inline constexpr int kXor = 8;
inline constexpr int kBinder = 13;

// A row's `high` when the arguments have no bound above `low` (add, mul, tuple, the lookups).
inline constexpr std::uint32_t kAny = UINT32_MAX;

enum class OpSyntax : std::uint8_t { leaf, infix, prefix, call, comparison, connective, special };
enum class Operands : std::uint8_t { none, index, number, bracket, special };
enum class Result : std::uint8_t { index, scalar, joint, special };
enum class Form : std::uint8_t { primitive, defined };

// An operation's row of FormulaOps.def.
struct OpInfo {
  FormulaOp op;
  std::string_view name;
  OpSyntax syntax;
  std::string_view spelling;
  int level;
  std::uint32_t low;
  std::uint32_t high; // kAny: no bound
  Operands operands;
  Result result;
  Form form;
  std::optional<OpaqueOp> opaque; // the opaque operation of its canonical form (Canonical.cpp)
};

[[nodiscard]] const OpInfo &info(FormulaOp op);
[[nodiscard]] std::span<const OpInfo> operations();
// The words of the text form, which no parameter may be named.
[[nodiscard]] bool is_keyword(std::string_view word);
// The words of the text form that are not an operation's spelling.
inline constexpr std::string_view kThenWord = "then";
inline constexpr std::string_view kElseWord = "else";
inline constexpr std::string_view kRangeWord = "Range";

// conj(a) with the conjugate pushed to the leaves (FormulaReal.cpp), the form formula() interns for it: a real formula
// (real by form, a table's entries excepted) is its own conjugate; conj distributes over +, −, ·, /, mod, exp, a
// conditional's branches and a binder's body; conj i = −i, conj conj s = s, conj phase(e, m) = phase(−conj e, conj m),
// conj(s^k) = (conj s)^k for an integer k and s^(conj t) for s ≥ 0. nullopt where conj stays at a: a const, a scalar
// table's entry, and √, log and a non-integer power off the reals at least 0 (their branch cuts). For a scalar a.
std::expected<std::optional<ExprId>, Error> conjugated(Formulas &formulas, ExprId a, const Budget &budget);

// conj(a) for an Index a, the form formula() interns for it (FormulaReal.cpp): a is real, so its conjugate is its
// value with the Scalar sort of conj. Pushed through +, −, negation and · as a scalar's conjugate
// is, so the summand and factor views read its parts as a's: conj(a + b) = conj a + conj b, conj(−a) = −conj a,
// conj(a·b) = conj a·conj b, an integer literal among them its own conjugate; the node conj(x) at any other Index node
// x (a variable, a parameter, div, mod, a power, a shift, a lookup), whose operation reads its operands' sort. nullopt
// where a is no ring operation: conj stays at a. Each node once, memoized in the arena: linear in a's graph, not its
// tree.
std::expected<std::optional<ExprId>, Error> scalar_conjugate(Formulas &formulas, ExprId a, const Budget &budget);

// A finite decimal as the program writes it: q times 10^k an integer, "2.0" for an integer (FormulaDecimal.cpp).
std::string decimal(const Rational &q);

} // namespace detail
} // namespace marble::math
