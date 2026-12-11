// The arena of formula trees (Formula.h): the operations' table, the checked constructor, flattening and interning.
// Every node is interned, so equal formulas share one ExprId and a formula is a graph with shared subformulas.

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <utility>
#include <variant>
#include <vector>

#include "FormulaArena.h"
#include "ankerl/unordered_dense.h"
#include "marble/math/Faults.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::math {
namespace detail {
namespace {

// A row's opaque operation (FormulaOps.def's last column), or none.
namespace opaque_column {
using enum OpaqueOp;
constexpr std::nullopt_t none = std::nullopt;
} // namespace opaque_column

constexpr std::array kOperations = {
#define MARBLE_FORMULA_OP(op, syntax, spelling, level, low, high, operands, result, form, opaque)                      \
  OpInfo{FormulaOp::op,  #op,        OpSyntax::syntax,     spelling, level, low, high, Operands::operands,             \
         Result::result, Form::form, opaque_column::opaque},
#include "marble/math/FormulaOps.def"
};

constexpr std::array kOtherWords = {kThenWord, kElseWord, kRangeWord};

} // namespace

const OpInfo &info(FormulaOp op) { return kOperations[static_cast<std::size_t>(op)]; }

std::span<const OpInfo> operations() { return kOperations; }

std::uint64_t next_arena_serial() {
  static std::atomic<std::uint64_t> last{0}; // a Formulas may be made on any thread, though each is used on one
  return ++last;
}

bool is_keyword(std::string_view word) {
  return std::ranges::contains(kOtherWords, word) ||
         std::ranges::any_of(kOperations, [&](const OpInfo &row) { return row.spelling == word; });
}

// Checks a node's arguments against its operation's signature and gives the node's sort (FormulaCheck.cpp).
std::expected<Sort, Error> check(const Formulas &formulas, const Formula &f);

} // namespace detail

namespace {

using Arena = Formulas::Arena;

// Nested sums, products and tuples are one; a lookup's tuple index is its components; a negated literal is a literal.
// A flattened chain is as long as its text, which a shared chain makes exponential (e * e, e a product, nested k deep,
// has 2^k arguments), so past budget.value_size arguments it is refused before it is made, as the reader counts nodes.
std::expected<void, Error> flatten(const Arena &arena, Formula &f, const Budget &budget) {
  const auto splice = [&](FormulaOp op) -> std::expected<void, Error> {
    std::uint64_t length = 0;
    for (const ExprId arg : f.args) {
      const Formula &inner = arena.at(arg).formula;
      length += inner.op == op ? inner.args.size() : 1; // each at most budget.value_size: no overflow
    }
    if (length > budget.value_size) {
      return over_resource(
          "math.nodes", knobName(Knob::value_size), length, budget.value_size,
          std::format("a chain of {} arguments, past the budget of {} nodes", length, budget.value_size));
    }
    std::vector<ExprId> out;
    out.reserve(length);
    for (const ExprId arg : f.args) {
      const Formula &inner = arena.at(arg).formula;
      if (inner.op == op) {
        out.insert(out.end(), inner.args.begin(), inner.args.end());
      } else {
        out.push_back(arg);
      }
    }
    f.args = std::move(out);
    return {};
  };
  if (f.op == FormulaOp::add || f.op == FormulaOp::mul || f.op == FormulaOp::tuple) {
    return splice(f.op);
  }
  if (f.op == FormulaOp::lookup || f.op == FormulaOp::scalar_lookup) {
    return splice(FormulaOp::tuple);
  }
  if (f.op == FormulaOp::neg && f.args.size() == 1) {
    const Formula &inner = arena.at(f.args[0]).formula;
    if (inner.op == FormulaOp::integer || inner.op == FormulaOp::rational) {
      f = Formula{.op = inner.op, .number = -inner.number};
    }
  }
  // xor's group: a ⊕ a = 0, a ⊕ 0 = a and (a ⊕ b) ⊕ b = a, its operands integers (floored)
  if (f.op == FormulaOp::bit_xor && f.args.size() == 2) {
    const auto zero = [&](ExprId e) {
      const Formula &n = arena.at(e).formula;
      return n.op == FormulaOp::integer && n.number.is_zero();
    };
    // the other operand of an xor `e` whose one operand is `with`, if any
    const auto cancelled = [&](ExprId e, ExprId with) -> std::optional<ExprId> {
      const Formula &n = arena.at(e).formula;
      if (n.op != FormulaOp::bit_xor || n.args.size() != 2) {
        return std::nullopt;
      }
      return n.args[0] == with ? std::optional(n.args[1]) : n.args[1] == with ? std::optional(n.args[0]) : std::nullopt;
    };
    const ExprId a = f.args[0];
    const ExprId b = f.args[1];
    if (a == b) {
      f = Formula{.op = FormulaOp::integer, .number = Rational(0)};
    } else if (zero(a) || zero(b)) {
      f = arena.at(zero(a) ? b : a).formula; // interned as the operand itself
    } else if (const std::optional<ExprId> rest = cancelled(a, b) ? cancelled(a, b) : cancelled(b, a)) {
      f = arena.at(*rest).formula;
    }
  }
  return {};
}

// formula() past floored, short of the fault expand-formulas' distribution: the node flattened and checked,
// phase(e mod m, m) read as phase(e, m), a conjugate pushed in, and interned. Under the fault, a product with a sum
// factor is not interned but handed back, to be distributed (expanded).
std::expected<std::variant<ExprId, Formula>, Error> built(Formulas &formulas, Formula node, const Budget &budget) {
  Arena &arena = formulas.arena();
  MARBLE_RETURN_IF_ERROR(flatten(arena, node, budget));
  MARBLE_TRY(sort, detail::check(formulas, node));
  if (node.op == FormulaOp::phase && arena.at(node.args[0]).formula.op == FormulaOp::mod &&
      arena.at(node.args[0]).formula.args[1] == node.args[1]) { // phase(e mod m, m) is phase(e, m), and 1 at m = 0
    node.args[0] = arena.at(node.args[0]).formula.args[0];
  }
  if (node.op == FormulaOp::conj) { // a scalar's conjugate pushed to its leaves, an Index's through its ring operations
    MARBLE_TRY(pushed, arena.at(node.args[0]).sort == Sort::index
                           ? detail::scalar_conjugate(formulas, node.args[0], budget)
                           : detail::conjugated(formulas, node.args[0], budget));
    if (pushed.has_value() && arena.at(*pushed).sort == sort) { // keep the Scalar sort of conj
      return *pushed;
    }
  }
  if (fault_on(Fault::expand_formulas) && node.op == FormulaOp::mul &&
      std::ranges::any_of(node.args, [&](ExprId arg) { return arena.at(arg).formula.op == FormulaOp::add; })) {
    return std::move(node);
  }
  std::uint32_t free = node.op == FormulaOp::variable ? node.bound : 0;
  bool reads_free = node.op == FormulaOp::variable && node.bound == 0;
  std::uint32_t depth = 0;
  const bool binds = node.op == FormulaOp::sum || node.op == FormulaOp::prod;
  const bool signedSum = node.op == FormulaOp::add || node.op == FormulaOp::sub || node.op == FormulaOp::neg;
  bool hasSumFactor = false;
  bool hasProductOfSums = false;
  // An Index up to conj and an integer polynomial (Interval.h): an Index, or a ring operation of such; a whole decimal
  // is an integer polynomial too.
  const bool ring = node.op == FormulaOp::add || node.op == FormulaOp::sub || node.op == FormulaOp::neg ||
                    node.op == FormulaOp::mul || node.op == FormulaOp::conj;
  bool upToConj = sort == Sort::index || ring;
  const bool wholeDecimal = node.op == FormulaOp::rational && node.number.is_integer();
  bool integerPolynomial = upToConj || wholeDecimal;
  const bool conditional = node.op == FormulaOp::conditional;
  const bool bracket = is_bracket(node.op);
  bool integral = sort == Sort::index || bracket || wholeDecimal || ring || conditional;
  for (const auto [position, arg] : llvm::enumerate(node.args)) {
    const Arena::Entry &entry = arena.at(arg);
    depth = std::max(depth, entry.depth);
    free = std::max(free, binds && entry.free_bound > 0 ? entry.free_bound - 1 : entry.free_bound);
    reads_free = reads_free || entry.reads_free;
    if (sort != Sort::index) {
      upToConj = upToConj && entry.index_up_to_conj;
      integerPolynomial = integerPolynomial && entry.integer_polynomial;
      // A bracket needs no integer operands. A conditional needs only its two values to be integers.
      integral = integral && (entry.integral || bracket || (conditional && position == 0));
    }
    if (node.op == FormulaOp::mul && (entry.formula.op == FormulaOp::add || entry.formula.op == FormulaOp::sub)) {
      hasProductOfSums = hasProductOfSums || hasSumFactor;
      hasSumFactor = true;
    } else if (signedSum) {
      hasProductOfSums = hasProductOfSums || entry.has_product_of_sums;
    }
  }
  for (const ExprId extent : node.shape) {
    depth = std::max(depth, arena.at(extent).depth);
  }
  if (depth >= detail::kMaxFormulaDepth) {
    return over_resource("math.formula-depth", "formula-depth", depth + 1, detail::kMaxFormulaDepth,
                         std::format("a formula nests deeper than {} levels", detail::kMaxFormulaDepth));
  }
  const std::uint64_t hash = structural_hash(node);
  if (const std::optional<std::uint32_t> found =
          arena.entries.find(hash, [&](const Arena::Entry &e) { return e.formula == node; })) {
    return ExprId(*found);
  }
  return ExprId(arena.entries.add(hash, Arena::Entry{.formula = std::move(node),
                                                     .hash = hash,
                                                     .sort = sort,
                                                     .integral = integral,
                                                     .free_bound = free,
                                                     .reads_free = reads_free,
                                                     .has_product_of_sums = hasProductOfSums,
                                                     .index_up_to_conj = upToConj,
                                                     .integer_polynomial = integerPolynomial,
                                                     .depth = depth + 1}));
}

// The injected fault expand-formulas: a product of sums distributed, as a normal form would store it. The product with
// its first sum factor replaced by each of that sum's terms is made in turn, then their sum; a product that still has
// a sum factor is distributed so first. Each product being distributed is a level of a stack of its own, so the
// formulas are interned in the order of a distribution that called formula() on each product, and a product of as
// many sums as a node has arguments takes no native stack (before, 1.4 KB a sum factor).
std::expected<ExprId, Error> expanded(Formulas &formulas, Formula node) {
  struct Product {
    Formula node;              // a product with a sum factor
    std::size_t at = 0;        // its first sum factor
    std::vector<ExprId> terms; // that sum's terms
    std::vector<ExprId> made;  // the node with the sum replaced by each term, so far
  };
  const Arena &arena = formulas.arena();
  const auto opened = [&](Formula product) {
    const auto sum =
        std::ranges::find_if(product.args, [&](ExprId arg) { return arena.at(arg).formula.op == FormulaOp::add; });
    Product out{.at = static_cast<std::size_t>(sum - product.args.begin()), .terms = arena.at(*sum).formula.args};
    out.node = std::move(product);
    return out;
  };
  const Budget defaults; // the budget formula(formulas, f) made each product and each sum with
  std::vector<Product> stack;
  stack.push_back(opened(std::move(node)));
  while (true) {
    Product &top = stack.back();
    const bool sum = top.made.size() == top.terms.size(); // every product made: their sum next
    Formula next;
    if (sum) {
      next = Formula{.op = FormulaOp::add, .args = std::move(top.made)};
    } else {
      next = top.node;
      next.args[top.at] = top.terms[top.made.size()];
    }
    MARBLE_TRY(out, built(formulas, std::move(next), defaults));
    if (const Formula *product = std::get_if<Formula>(&out)) { // a sum factor left: distributed first
      stack.push_back(opened(*product));
      continue;
    }
    const ExprId made = std::get<ExprId>(out);
    if (!sum) {
      top.made.push_back(made);
      continue;
    }
    stack.pop_back();
    if (stack.empty()) {
      return made;
    }
    stack.back().made.push_back(made);
  }
}

// formula() past floored, for a node whose integer operations read integers.
std::expected<ExprId, Error> unfloored(Formulas &formulas, Formula node, const Budget &budget) {
  MARBLE_TRY(out, built(formulas, std::move(node), budget));
  if (const ExprId *made = std::get_if<ExprId>(&out)) {
    return *made;
  }
  return expanded(formulas, std::get<Formula>(out));
}

// The operands of an integer operation, floored: a number operand of &, xor, a shift or parity is written as its floor,
// x div 1, which is the operation's meaning. Every integer operation in a formula then reads integers, so a reader of
// one (a construction's bit position, a fibre's shift) needs no floor of its own. The integer 1 and the divs it builds
// are no integer operations, which floored would leave as they are, so they are made past it.
std::expected<void, Error> floored(Formulas &formulas, Formula &f, const Budget &budget) {
  const bool integers = f.op == FormulaOp::bit_and || f.op == FormulaOp::bit_xor || f.op == FormulaOp::shr ||
                        f.op == FormulaOp::shl || f.op == FormulaOp::parity;
  if (!integers || std::ranges::none_of(f.args, [&](ExprId a) { return sort(formulas, a) == Sort::scalar; })) {
    return {};
  }
  MARBLE_TRY(one, unfloored(formulas, Formula{.op = FormulaOp::integer, .number = Rational(1)}, budget));
  for (ExprId &arg : f.args) {
    if (sort(formulas, arg) == Sort::scalar) {
      MARBLE_ASSIGN_OR_RETURN(arg, unfloored(formulas, Formula{.op = FormulaOp::div, .args = {arg, one}}, budget));
    }
  }
  return {};
}

} // namespace

std::optional<int> formula_precedence(std::string_view operation) {
  for (const auto &row : detail::operations()) {
    if (row.name == operation) {
      return row.level;
    }
  }
  return std::nullopt;
}

std::string_view name(FormulaOp op) { return detail::info(op).name; }

bool is_bracket(FormulaOp op) {
  const detail::OpSyntax syntax = detail::info(op).syntax;
  return syntax == detail::OpSyntax::comparison || syntax == detail::OpSyntax::connective;
}

bool is_defined(FormulaOp op) { return detail::info(op).form == detail::Form::defined; }

Formulas::Formulas() : arena_(std::make_unique<Arena>()) {}
Formulas::~Formulas() = default;
Formulas::Formulas(Formulas &&) noexcept = default;
Formulas &Formulas::operator=(Formulas &&) noexcept = default;

std::expected<ExprId, Error> formula(Formulas &formulas, Formula node, const Budget &budget) {
  MARBLE_RETURN_IF_ERROR(floored(formulas, node, budget));
  return unfloored(formulas, std::move(node), budget);
}

const Formula &node(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).formula; }

std::uint32_t free_bound(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).free_bound; }

bool reads_free(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).reads_free; }

bool is_free_variable(const Formulas &formulas, ExprId e, std::string_view name) {
  const Formula &f = node(formulas, e);
  return f.op == FormulaOp::variable && f.bound == 0 && f.path.empty() && f.name == name;
}

bool is_one(const Formulas &formulas, ExprId e) {
  const Formula &f = node(formulas, e);
  return f.op == FormulaOp::integer && f.number == Rational(1);
}

bool is_size(const Formulas &formulas, ExprId e) {
  std::vector<std::pair<ExprId, bool>> work = {{e, false}}; // a node, and whether it is in an exponent m
  ankerl::unordered_dense::set<std::uint64_t> seen;
  while (!work.empty()) {
    const auto [x, exponent] = work.back();
    work.pop_back();
    if (!seen.insert((std::uint64_t{x.value()} << 1U) | std::uint64_t{exponent}).second) {
      continue;
    }
    const Formula &f = node(formulas, x);
    const auto whole = [&](ExprId a) {
      const Formula &literal = node(formulas, a);
      return literal.op == FormulaOp::integer && literal.number.sign() >= 0;
    };
    if (f.op == FormulaOp::add || f.op == FormulaOp::sub || f.op == FormulaOp::mul) {
      for (const ExprId a : f.args) {
        work.emplace_back(a, exponent);
      }
    } else if (f.op == FormulaOp::pow && exponent) { // a power in m: a whole-number literal exponent
      if (!whole(f.args[1])) {
        return false;
      }
      work.emplace_back(f.args[0], true);
    } else if (f.op == FormulaOp::pow) { // c^m, or s^k: a size to a whole-number literal power
      const Formula &base = node(formulas, f.args[0]);
      if (base.op == FormulaOp::param || whole(f.args[0])) {
        work.emplace_back(f.args[1], true);
      } else if (whole(f.args[1])) {
        work.emplace_back(f.args[0], false);
      } else {
        return false;
      }
    } else if (f.op != FormulaOp::param && !whole(x)) {
      return false;
    }
  }
  return true;
}

Sort sort(const Formulas &formulas, ExprId e) { return formulas.arena().at(e).sort; }

} // namespace marble::math
