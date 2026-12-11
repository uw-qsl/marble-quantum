#pragma once

// Formula trees: the index and scalar formulas of a program as it writes them, hash-consed in a Formulas arena. A
// formula is never stored as its expansion: (i + 1) * (j + 2) stays a product of two sums, so a rule can match its
// structure. The arena knows no domain and no declarations, so reading a formula needs only its text (@a and @t[...]
// name a program's const and table). Questions about a formula (its canonical form, equality, reads, its range) are
// asked of a Context, which holds the domain and the declarations (Canonical.h, Interval.h).

#include <compare>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "marble/math/Budget.h"
#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Ids.h"
#include "marble/math/Rational.h"
#include "marble/math/Scope.h"
#include "marble/math/Sort.h"

namespace marble::math {

// The primitives and the defined forms, kept by name so that a rule can match them: one row each
// in FormulaOps.def, which says how each is written, its signature, and whether unfold() defines it.
enum class FormulaOp : std::uint8_t {
#define MARBLE_FORMULA_OP(op, ...) op,
#include "marble/math/FormulaOps.def"
};

// The operation's name, its enumerator's ("bit_and", "logical_not", ...).
std::string_view name(FormulaOp op);
// The brackets: the comparisons and the connectives, whose arguments are brackets.
bool is_bracket(FormulaOp op);
// The precedence recorded in FormulaOps.def for the named operation.
std::optional<int> formula_precedence(std::string_view operation);
// A defined form: unfold() gives its definition.
bool is_defined(FormulaOp op);

// A node of a formula tree. Which fields are used depends on the operation; the others keep their defaults.
struct Formula {
  FormulaOp op = FormulaOp::integer;
  std::vector<ExprId> args;
  std::string name;                // a free variable's, a param's, a const's, a lookup's table's
  std::uint32_t bound = 0;         // a bound variable's de Bruijn index, 1 for the innermost binder; 0 when free
  std::vector<std::uint32_t> path; // a variable's components (1-based); a projection's component
  Rational number;                 // integer and rational literals
  std::vector<ExprId> shape;       // sum and prod: the extents of the bound variable's axes, formulas in parameters

  [[nodiscard]] auto fields() const { return std::tie(op, args, name, bound, path, number, shape); }
  friend bool operator==(const Formula &a, const Formula &b) { return a.fields() == b.fields(); }
};

// An arena of formula trees: each tree once, its sorts checked when it is made. Ids are valid as long as the arena
// lives. One arena serves any number of Contexts (one per domain); a Context answers for one arena. Not shared between
// threads.
class Formulas {
public:
  Formulas();
  ~Formulas();
  Formulas(Formulas &&) noexcept;
  Formulas &operator=(Formulas &&) noexcept;
  Formulas(const Formulas &) = delete;
  Formulas &operator=(const Formulas &) = delete;

  struct Arena; // math/lib/FormulaArena.h
  [[nodiscard]] Arena &arena() { return *arena_; }
  [[nodiscard]] const Arena &arena() const { return *arena_; }

private:
  std::unique_ptr<Arena> arena_;
};

// A variable over `axes` axes is named with no path over one axis, and by one component, 1 to `axes`, over several:
// the reader's rule, formula()'s, bind's and the marble dialect's verifier's.
inline bool path_names_component(std::span<const std::uint32_t> path, std::size_t axes) {
  return axes == 1 ? path.empty() : path.size() == 1 && path[0] >= 1 && path[0] <= axes;
}

// The node, checked and interned. error.misuse for arguments of the wrong number or sort (an index argument that is a
// scalar formula, a tuple where a number is needed, tuples of different lengths compared, a leaf with any), a field its
// operation does not read, a literal that is not an integer (or, for a rational literal, has no finite decimal
// expansion of at most 10^6 places), a name that is not an identifier, a var path with a 0, a binder's variable named
// by a component its axes do not have, or a sum's extent that reads a variable or is a constant below 1;
// error.budget_exceeded for nesting past 400 levels. Nested sums, products and tuples flatten: (a + b) + c is
// a + b + c, and a chain past budget.value_size arguments is error.budget_exceeded. A negated literal is a literal:
// neg(3) is -3, so the text -3 reads back as the node it prints. xor folds its group's identities: a xor a is 0, and a
// xor 0 and (a xor b) xor b are a where a is an integer by its sort (j xor j xor 1 << p is 1 << p: a pin that reads no
// column; of a number they are its floor, which stays an xor). conj is pushed to the leaves (conj(a + b)
// is conj a + conj b, conj phase(e, m) is phase(−conj e, conj m)), so that a real formula is its own conjugate and a
// conjugate reads as its parts do: kept only at a const, a scalar table's entry, and a branch cut (FormulaArena.h).
std::expected<ExprId, Error> formula(Formulas &formulas, Formula node, const Budget &budget = {});
[[nodiscard]] const Formula &node(const Formulas &formulas, ExprId e);
[[nodiscard]] Sort sort(const Formulas &formulas, ExprId e);
// The largest de Bruijn index free in e: 0 when e reads no variable of a binder around it, so that it means the same
// wherever it occurs.
[[nodiscard]] std::uint32_t free_bound(const Formulas &formulas, ExprId e);
// Whether e names a free variable ($x): one bit the arena keeps, so asking costs nothing (free_variables lists them).
[[nodiscard]] bool reads_free(const Formulas &formulas, ExprId e);
// Whether e is the whole free variable `name` ($name), not a component of it ($name.1) nor a bound one.
[[nodiscard]] bool is_free_variable(const Formulas &formulas, ExprId e, std::string_view name);
// A size of the language: whole-number literals and parameters with +, -, * and c^m, c a positive literal or a
// parameter and m a polynomial, whose powers take whole-number literal exponents; and s^k, a size to a whole-number
// literal power ((n - 1)^500 + 1, not its expansion). This is what the front end reads as a size, and so what a
// shape's size is. Each node of the graph is visited once.
[[nodiscard]] bool is_size(const Formulas &formulas, ExprId e);
// e is the literal 1, the unit the views leave out of a product (Views.h).
[[nodiscard]] bool is_one(const Formulas &formulas, ExprId e);
// e is real by its form: an index formula, a bracket, a rational or π (not a const: a complex number); a sum,
// difference, product, negation, quotient, conditional (its branches) or binder's sum or product of real ones; e^x of a
// real x; a real's integer power and a real power of a number at least 0; √ and log of a number at least 0; a scalar
// table's lookup where `realTable` says its entries are real (a table of real literals). At least 0 by its form: a
// literal at least 0, a natural (a parameter, a variable's value or component), π, a bracket, parity; sums, products,
// quotients, floors, &, xor, shifts, mods, conditionals and binders' sums and products of such; their real powers and
// roots; e^x of a real x. One walk of the graph for both, each node once (FormulaReal.cpp).
[[nodiscard]] bool real_by_form(const Formulas &formulas, ExprId e,
                                const std::function<bool(std::string_view)> &realTable = {});

// The text form: the program syntax, ASCII, with marble_math's variables $x.2, bound
// variables named by their binder's depth ($1 the outermost of the printed formula; $^k the k-th binder out from it),
// consts as @a, and lookups as @t[...] for an index table and @u{...} for a scalar one. Printing is deterministic, and
// reading what it prints returns the same id.
// Past budget.text_size nodes of its tree, the marker `unprinted` gives.
[[nodiscard]] std::string text(const Formulas &formulas, ExprId e, const Budget &budget = {});
// The order of two formulas by their forms, that is by how each is written, never by what it is worth
// (FormOrder.cpp): in turn their operations, as FormulaOps.def lists them; their names; their bound variables'
// indices; their paths; their numbers; how many arguments and how many extents they have; then their arguments and
// their extents in order, at the first place they differ. Equal only for one formula. A formula is one node wherever
// it is read, so equal arguments are seen at once and the order follows one path down the two formulas, charged to
// ctx's meter as it is read: nothing is written out, and no text budget enters it.
[[nodiscard]] std::strong_ordering order_by_forms(const Context &ctx, const Formulas &formulas, ExprId a, ExprId b);
// The names a message gives free variables instead of their own: a variable the program does not write, such as one
// the obligations pass opens a binder into (`sum#1`, its binder's kind and level).
using VariableNames = std::map<std::string, std::string, std::less<>>;
// The same formula as the program writes it, for a message: variables as x (or as `names` has them), consts as a,
// lookups as t[...] for both kinds of table, and bound variables as _1 (the outermost of the printed formula): it does
// not read back.
[[nodiscard]] std::string source_text(const Formulas &formulas, ExprId e, const Budget &budget = {},
                                      const VariableNames &names = {});
// e's text size, counted on the arena's graph (Budget.h).
[[nodiscard]] TextSize text_size(const Formulas &formulas, ExprId e);
// Reads a formula: error.parse with the offset for malformed text, as text(Context, PolyId)'s reader does, and the
// errors of formula() at the offending operation.
std::expected<ExprId, Error> parse_formula(Formulas &formulas, std::string_view text, const Budget &budget = {});

// The one-line definition of a defined form, one level: a primitive is its own.
std::expected<ExprId, Error> unfold(Formulas &formulas, ExprId e);

// A table of the program, declared in the Context that answers questions about formulas reading it: its sort,
// the extents of its shape's axes, and an index table's entries in the order of its indices (sizes, for range
// analysis).
struct Table {
  std::string name;
  Sort sort = Sort::index;
  std::vector<PolyId> shape;
  std::vector<PolyId> entries;
};

// Declares a table or a const of the program, each name once. error.misuse for a name declared before, a name that is
// not an identifier, a scalar table with entries, or an index table whose entries are not as many as its shape's
// indices (when that number is a constant) or not sizes.
std::expected<void, Error> declare_table(Context &ctx, Table table);
std::expected<void, Error> declare_const(Context &ctx, std::string_view name);
// The declared table named `name`, or null; valid as long as the Context lives.
const Table *find_table(const Context &ctx, std::string_view name);
// Every const and table `e` names is declared in `ctx`, a lookup with its table's sort and number of axes: what a
// program's verifier checks. error.misuse naming the first that is not.
std::expected<void, Error> check_declared(const Context &ctx, const Formulas &formulas, ExprId e);

} // namespace marble::math
