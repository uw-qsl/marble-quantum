// Exact expressions (ExactExpr.h): the arena, numbers, sums with like terms collected, and products with their roots
// of unity and their square roots of rationals folded. The other operations' normal forms are ExactForms.cpp.

#include "marble/math/ExactExpr.h"
#include "marble/math/Sorting.h"

#include "ExactFourier.h"

#include <algorithm>
#include <array>
#include <map>
#include <ranges>
#include <set>

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "ExactDecider.h"
#include "ExactNumbers.h"
#include "Store.h"

namespace marble::math {
namespace {

std::uint64_t mix(std::uint64_t h, std::uint64_t v) { return (h ^ v) * 0x100000001b3ULL; }

std::uint64_t hash_of(const ExactExprs::Node &n) {
  std::uint64_t h = mix(0xcbf29ce484222325ULL, static_cast<std::uint64_t>(n.op));
  for (const XId a : n.args) {
    h = mix(h, a.value);
  }
  return mix(mix(h, n.number.hash()), n.leaf);
}

} // namespace

ExactExprs::ExactExprs(Context &ctx, Formulas &formulas)
    : ctx_(ctx), formulas_(formulas), algebraic_(std::make_unique<Algebraic>(*this)) {
  // Reserved ID for an unavailable expression. It never denotes an exact number.
  nodes_.append(Node{.op = XOp::found}, false);
  closed_.append(0, false);
  // a built-in defined value, so that its text reads back wherever an angle is parsed
  defined("fourier_success", detail::fourier_success_ball);
}
ExactExprs::~ExactExprs() = default;

ExactExprs::Decider &ExactExprs::decider() {
  if (decider_ == nullptr) {
    decider_ = std::make_unique<Decider>(*this);
  }
  return *decider_;
}

XId ExactExprs::make(Node node) {
  if (std::ranges::contains(node.args, XId{})) {
    return XId{};
  }
  const std::uint64_t h = hash_of(node);
  if (const std::optional<std::uint32_t> found = nodes_.find(h, [&](const Node &made) { return made == node; })) {
    return XId{*found};
  }
  const bool apart = development_check_running();
  bool closed = node.op != XOp::size && node.op != XOp::scalar && node.op != XOp::found;
  for (const XId a : node.args) {
    closed = closed && closed_[a.value] != 0;
  }
  // Writing a number's limbs is work, charged to the meter in force (a check's own allowance in a check); any refusal
  // stays on the meter for the enclosing operation. The node and the limbs the compilation makes are counted among the
  // nodes it holds; a check keeps nothing of the compilation's.
  const std::uint64_t limbs =
      node.op == XOp::number ? detail::limbs(node.number.numerator_bits() + node.number.denominator_bits()) : 0;
  const std::expected<void, Error> charged =
      detail::meter_of(ctx_).spend_ops(SaturatingCount(limbs) * detail::kBuiltLimbOps, "an exact number");
  static_cast<void>(charged); // a refusal stays on the meter: the next charge returns it
  if (!apart) {
    detail::count_held(ctx_, 1 + limbs);
  }
  const std::uint32_t id = nodes_.add(h, std::move(node), apart);
  closed_.append(closed ? 1 : 0, apart);
  return XId{id};
}

void ExactExprs::charge(SaturatingCount ops) const {
  const std::expected<void, Error> charged = detail::meter_of(ctx_).spend_ops(ops, "exact arithmetic");
  static_cast<void>(charged); // a refusal stays on the meter: the next charge returns it
}

bool ExactExprs::charge_taken(SaturatingCount ops) const {
  return detail::meter_of(ctx_).spend_ops(ops, "exact arithmetic").has_value() || !ops.exceeds(kStepOps);
}

ExactExprs::Split ExactExprs::split(const Integer &n) const {
  charge(detail::split_square_ops(n));
  detail::SquareSplit s = detail::split_square(n);
  return {.square = std::move(s.square), .free = std::move(s.free)};
}

bool ExactExprs::closed(XId c) const { return closed_[c.value] != 0; }

std::optional<Rational> ExactExprs::rational(XId c) const {
  const Node &n = nodes_[c.value];
  return n.op == XOp::number ? std::optional(n.number) : std::nullopt;
}

XId ExactExprs::number(const Rational &value) { return make(Node{.op = XOp::number, .number = value}); }

XId ExactExprs::size(PolyId p) {
  // A power the polynomial keeps unexpanded, c·pow(b, k) (Powers.cpp), is this layer's power of b: one form for a
  // power here, so its modulus and its sign are read from its base (|(1 − 2^n)^35| is (2^n − 1)^35). Its base has two
  // terms or more: a single term's power is its factors' powers (3·A to the k is 3^k·A^k), never a kept power again.
  const auto leaf = [&](PolyId q) {
    const std::optional<Rational> constant = ctx_.constant_value(q);
    return constant ? number(*constant) : make(Node{.op = XOp::size, .leaf = q.value()});
  };
  const std::span<const Term> terms = ctx_.terms(p);
  const std::span<const Factor> factors =
      terms.size() == 1 ? ctx_.factors(terms.front().monomial) : std::span<const Factor>();
  if (factors.size() == 1 && factors.front().exponent == 1) {
    const Symbol &symbol = ctx_.data(factors.front().symbol);
    const std::optional<Rational> k =
        symbol.kind == SymbolKind::opaque && symbol.op == OpaqueOp::pow && symbol.args.size() == 2
            ? ctx_.constant_value(symbol.args[1])
            : std::nullopt;
    if (k.has_value() && k->is_integer() && k->sign() > 0) {
      const XId base = leaf(symbol.args[0]); // copies: building makes nodes
      return mul(number(terms.front().coefficient), pow(base, number(*k)));
    }
  }
  return leaf(p);
}

XId ExactExprs::pi() { return make(Node{.op = XOp::pi}); }
XId ExactExprs::found(std::uint32_t id) { return make(Node{.op = XOp::found, .leaf = id}); }

bool ExactExprs::reads_found(XId c) const {
  if (c == XId{}) {
    return false;
  }
  std::vector<XId> pending{c};
  std::set<std::uint32_t> seen;
  while (!pending.empty()) {
    const XId e = pending.back();
    pending.pop_back();
    if (closed(e) || !seen.insert(e.value).second) {
      continue; // a closed value reads no leaf
    }
    const Node &n = node(e);
    if (n.op == XOp::found) {
      return true;
    }
    pending.insert(pending.end(), n.args.begin(), n.args.end());
  }
  return false;
}

// exp(2πi·r), r taken in [0, 1); past a half turn it is −exp(2πi·(r − 1/2)), so that a root is one form in a sum:
// i³ is −root(1/4), the negation of i's form, and i³ + i is 0 by its form.
XId ExactExprs::root(const Rational &r) {
  const UnitRoot unit = unit_root(r);
  if (!unit.root.has_value()) {
    return number(Rational(unit.negated ? -1 : 1));
  }
  return unit.negated ? mul(number(Rational(-1)), *unit.root) : *unit.root;
}

ExactExprs::UnitRoot ExactExprs::unit_root(const Rational &r) {
  const Rational turn = detail::fraction_part(r);
  const Rational half = *Rational::fraction(Integer(1), Integer(2));
  if (turn.is_zero()) {
    return {};
  }
  if (turn == half) {
    return {.negated = true};
  }
  if (half < turn) {
    return {.negated = true, .root = make(Node{.op = XOp::root, .number = turn - half})};
  }
  return {.root = make(Node{.op = XOp::root, .number = turn})};
}

// a + b or a − b as a shared sum, which the sums around it do not flatten, so a transform's butterflies stay shared
// nodes; numbers, equal operands and a zero operand fold.
XId ExactExprs::butterfly(XId a, XId b, bool subtract) {
  if (a == XId{} || b == XId{}) {
    return XId{};
  }
  const Node &na = nodes_[a.value];
  const Node &nb = nodes_[b.value];
  if (na.op == XOp::number && nb.op == XOp::number) {
    return subtract ? sub(a, b) : add(a, b);
  }
  if (a == b) {
    return subtract ? number(Rational(0)) : mul(number(Rational(2)), a);
  }
  if (nb.op == XOp::number && nb.number.is_zero()) {
    return a;
  }
  if (na.op == XOp::number && na.number.is_zero()) {
    return subtract ? make(Node{.op = XOp::mul, .args = {number(Rational(-1)), b}}) : b;
  }
  const XId right = subtract ? make(Node{.op = XOp::mul, .args = {number(Rational(-1)), b}}) : b;
  return make(Node{.op = XOp::add, .args = {a, right}, .leaf = kSharedSum});
}

XId ExactExprs::nary(XOp op, std::span<const XId> items, bool *scaledSum, Numbers numbers) {
  if (std::ranges::contains(items, XId{})) {
    return XId{};
  }
  std::vector<XId> flat;
  for (const XId c : items) {
    if (nodes_[c.value].op == op && !shared_sum(c)) {
      const std::vector<XId> &inner = nodes_[c.value].args;
      flat.insert(flat.end(), inner.begin(), inner.end());
    } else {
      flat.push_back(c);
    }
  }
  if (op == XOp::mul) {
    if (numbers == Numbers::opened) {
      open_number_powers(flat);
    }
    bool quotients = false; // read in the one pass that finds a zero factor
    for (const XId c : flat) {
      const Node &n = nodes_[c.value];
      if (n.op == XOp::number && n.number.is_zero()) {
        return c;
      }
      quotients = quotients || n.op == XOp::quotient;
    }
    // Its powers of one base merged (e·e^(−1) is 1 by its form and its floor is decided; √a·√a is a, without which a
    // value and its own square root's square would be two forms, and a quotient of roots such as √P / √(2·√P·√P), 1/√2,
    // no number by its form), then its roots folded, until no power merges: what a merge makes brings factors of its
    // own to fold and merge again (√(2·√P)·√(2·√P) is 2·√P, its √P met by another).
    // A quotient factor u / v whose denominator's factors, but its number, are all among the product's other factors,
    // each decided nonzero, is u over v's number: s·(1/s) is 1 and s·t·(u/(2·s·t)) is u/2, so that a value times its
    // own reciprocal is 1 by its form (the Z_N transform's α, √(K·2^n)·(1/√(K·2^n))). A denominator only partly met is
    // left as written: no other form of a quotient is made here. The factors are found by value in one index, each
    // quotient read once and again only when a factor it waits for appears, so a product of k factors costs k lookups.
    if (quotients) {
      llvm::DenseMap<std::uint32_t, llvm::SmallVector<std::size_t, 1>> where; // positions in flat, by value
      for (std::size_t i = 0; i < flat.size(); ++i) {
        where[flat[i].value].push_back(i);
      }
      charge(SaturatingCount(flat.size()) * detail::kSumTermOps);
      llvm::BitVector gone(static_cast<unsigned>(flat.size()));
      // the quotients to read, in order, and those whose denominator's part is not among the factors yet, by that part:
      // a factor a cancellation leaves puts the quotients waiting on it back to be read, so that the form does not
      // depend on the order the factors were made in ((u/s)·(s/t)·t is u whichever is read first)
      std::vector<std::size_t> pending;
      llvm::DenseMap<std::uint32_t, llvm::SmallVector<std::size_t, 1>> waiting;
      for (std::size_t i = 0; i < flat.size(); ++i) {
        if (nodes_[flat[i].value].op == XOp::quotient) {
          pending.push_back(i);
        }
      }
      const auto keep = [&](XId factor) { // a factor a cancellation leaves, read in turn
        const std::size_t at = flat.size();
        where[factor.value].push_back(at);
        flat.push_back(factor);
        gone.push_back(false);
        if (nodes_[factor.value].op == XOp::quotient) {
          pending.push_back(at);
        }
        if (const auto woken = waiting.find(factor.value); woken != waiting.end()) {
          pending.insert(pending.end(), woken->second.begin(), woken->second.end());
          waiting.erase(woken);
        }
      };
      std::size_t reading = 0; // an index, not an iterator: keep() appends to pending while it is read
      while (reading < pending.size()) {
        const std::size_t q = pending[reading++];
        if (gone.test(static_cast<unsigned>(q))) {
          continue;
        }
        const XId numerator = nodes_[flat[q].value].args[0]; // copies: building makes nodes
        const XId denominator = nodes_[flat[q].value].args[1];
        const bool product = nodes_[denominator.value].op == XOp::mul;
        const std::size_t parts = product ? nodes_[denominator.value].args.size() : 1;
        charge(SaturatingCount(parts) * detail::kSumTermOps);
        llvm::SmallVector<std::size_t, 4> met;
        bool whole = true;
        for (std::size_t i = 0; i < parts && whole; ++i) {
          const XId part = product ? nodes_[denominator.value].args[i] : denominator;
          if (nodes_[part.value].op == XOp::number) {
            continue;
          }
          const auto found = where.find(part.value);
          std::optional<std::size_t> free;
          for (const std::size_t at : found == where.end() ? llvm::ArrayRef<std::size_t>() : found->second) {
            if (at != q && !gone.test(static_cast<unsigned>(at)) && !std::ranges::contains(met, at)) {
              free = at;
              break;
            }
          }
          whole = free.has_value();
          if (whole) {
            met.push_back(*free);
          } else {
            waiting[part.value].push_back(q); // read again when a cancellation leaves this part
          }
        }
        if (!whole || met.empty() ||
            std::ranges::any_of(met, [&](std::size_t at) { return is_zero_on_domain(flat[at]) != Truth::no; })) {
          continue;
        }
        const XId lead = product ? nodes_[denominator.value].args.front() : denominator; // a product's number is first
        const Rational scale = nodes_[lead.value].op == XOp::number ? nodes_[lead.value].number : Rational(1);
        gone.set(static_cast<unsigned>(q));
        for (const std::size_t at : met) {
          gone.set(static_cast<unsigned>(at));
        }
        if (nodes_[numerator.value].op == XOp::mul) {
          const std::vector<XId> inner = nodes_[numerator.value].args; // a copy: the arena may grow as this builds
          for (const XId factor : inner) {
            keep(factor);
          }
        } else {
          keep(numerator);
        }
        keep(number(*Rational::fraction(scale.denominator(), scale.numerator())));
      }
      if (gone.any()) {
        std::vector<XId> next;
        next.reserve(flat.size());
        for (std::size_t at = 0; at < flat.size(); ++at) {
          if (!gone.test(static_cast<unsigned>(at))) {
            next.push_back(flat[at]);
          }
        }
        flat = std::move(next);
      }
    }
    std::vector<XId> made = merge_powers_of_one_base(flat, Repeats::merged);
    for (;;) {
      for (const XId power : made) {
        if (nodes_[power.value].op == XOp::mul) {                  // flat
          const std::vector<XId> inner = nodes_[power.value].args; // a copy: the arena may grow as the loop builds
          flat.insert(flat.end(), inner.begin(), inner.end());
        } else {
          flat.push_back(power);
        }
      }
      fold_roots(flat);
      made = merge_powers_of_one_base(flat, Repeats::merged);
      if (made.empty()) {
        break;
      }
    }
  }
  std::vector<XId> rest;
  std::optional<Rational> folded;
  for (const XId c : flat) {
    if (c == XId{}) {
      return XId{};
    }
    const Node &n = nodes_[c.value];
    if (n.op != XOp::number) {
      rest.push_back(c);
    } else if (!folded.has_value() || (op != XOp::add && op != XOp::mul && *folded < n.number)) {
      folded = n.number;
    } else if (op == XOp::add) {
      if (!charge_taken(detail::sum_ops(*folded, n.number))) {
        return XId{};
      }
      *folded += n.number;
    } else if (op == XOp::mul) {
      if (!charge_taken(detail::product_ops(*folded, n.number))) {
        return XId{};
      }
      *folded *= n.number;
    }
  }
  if (op == XOp::mul && folded.has_value() && folded->is_zero()) {
    return number(Rational(0));
  }
  // A folded unit is no item (0 + x is x, 1·x is x), so a product of 1 and one sum is that sum as it is, and makes no
  // node 1·(a + b) for the sum to distribute.
  if (folded.has_value() && ((op == XOp::add && folded->is_zero()) || (op == XOp::mul && *folded == Rational(1)))) {
    folded.reset();
  }
  if (op == XOp::mul && folded.has_value() && rest.size() == 1 && nodes_[rest[0].value].op == XOp::add &&
      !shared_sum(rest[0])) {
    if (scaledSum != nullptr) {
      *scaledSum = true;
    }
    return make(Node{.op = XOp::mul, .args = {number(*folded), rest[0]}}); // c·(a + b): mul distributes it
  }
  marble::sort(rest);
  if (op == XOp::max) { // the same item twice is once
    rest.erase(std::ranges::unique(rest).begin(), rest.end());
  }
  if (folded.has_value()) {
    rest.insert(rest.begin(), number(*folded));
  }
  if (rest.empty()) {
    return number(Rational(op == XOp::mul ? 1 : 0));
  }
  if (rest.size() == 1) {
    return rest[0];
  }
  return make(Node{.op = op, .args = std::move(rest)});
}

void ExactExprs::fold_roots(std::vector<XId> &factors) {
  Rational turns(0);
  std::vector<Integer> radicands;
  std::vector<XId> kept;
  for (const XId c : factors) {
    const Node &n = nodes_[c.value];
    if (n.op == XOp::root) {
      turns += n.number;
    } else if (n.op == XOp::sqrt && nodes_[n.args[0].value].op == XOp::number &&
               nodes_[n.args[0].value].number.denominator() == Integer(1)) { // √d, d a free integer by its form
      radicands.push_back(nodes_[n.args[0].value].number.numerator());
    } else {
      kept.push_back(c);
    }
  }
  if (kept.size() == factors.size()) {
    return; // No root or radical contributed a factor.
  }
  // The radicands are multiplied into one and split into a square times a free part (split), so a product's roots of
  // integers become one integer times at most one root.
  marble::sort(radicands);
  Integer radicand(1);
  Integer square(1);
  const auto flush = [&] {
    const Split parts = split(radicand); // radicand = square² · free
    charge(detail::product_ops(detail::limbs(square.bits()), detail::limbs(parts.square.bits())));
    square = square * parts.square;
    if (parts.free != Integer(1)) {
      kept.push_back(make(Node{.op = XOp::sqrt, .args = {number(Rational(parts.free))}}));
    }
    radicand = Integer(1);
  };
  for (const Integer &d : radicands) {
    charge(detail::product_ops(detail::limbs(radicand.bits()), detail::limbs(d.bits())));
    radicand = radicand * d;
  }
  flush();
  kept.push_back(number(Rational(square)));
  const UnitRoot unit = unit_root(turns); // past a half turn, −1 and a root: both factors kept
  if (!unit.root.has_value()) {
    kept.push_back(number(Rational(unit.negated ? -1 : 1)));
  } else {
    if (unit.negated) {
      kept.push_back(number(Rational(-1)));
    }
    kept.push_back(*unit.root);
  }
  factors = std::move(kept);
}

// The product, c·(a + b) of a number and a sum it does not share distributed by add, so that a value and its
// negation cancel by their form ((x + y) − (y + x) is 0).
XId ExactExprs::mul(std::span<const XId> factors) {
  bool scaledSum = false;
  const XId product = nary(XOp::mul, factors, &scaledSum);
  return scaledSum ? add(std::span<const XId>(&product, 1)) : product;
}
XId ExactExprs::mul_open(std::span<const XId> factors) {
  bool scaledSum = false;
  const XId product = nary(XOp::mul, factors, &scaledSum, Numbers::opened);
  return scaledSum ? add(std::span<const XId>(&product, 1)) : product;
}
// The items' maximum: numbers folded (nary), and an item decided below another left out, so that max(1, |z|) is |z| for
// |z| > 1 by a ball and arccos(|z| / max(1, |z|)) is arccos(1), 0 (the loader's angles of a complex value). The items
// below another are dropped by one pass to a candidate and one against it, 2n comparisons rather than n². An item no
// comparison decides below the candidate is kept, so the max's value is the items'.
XId ExactExprs::max(std::span<const XId> items) {
  const XId m = nary(XOp::max, items);
  if (nodes_[m.value].op != XOp::max) {
    return m;
  }
  const std::vector<XId> args = nodes_[m.value].args;
  std::optional<XId> top;
  for (const XId a : args) {
    if (closed(a) && (!top.has_value() || less(*top, a) == Truth::yes)) {
      top = a;
    }
  }
  std::vector<XId> kept;
  for (const XId a : args) {
    if (!(top.has_value() && a != *top && closed(a) && less(a, *top) == Truth::yes)) {
      kept.push_back(a);
    }
  }
  // an item at most another at every point of the domain by their ranges (range_by_form), where one is open: max(3,
  // 2^n + 2) at n ≥ 1 is 2^n + 2, one form with lo's. The same two passes: to the item of the greatest least value (of
  // the greater greatest value among equal ones: max(0, (n − 1)²), both at least 0, is the square), and each item
  // against it.
  if (std::ranges::any_of(kept, [&](XId a) { return !closed(a); })) {
    struct Floor {
      XId item;
      Rational least; // its range's least value, which it has
      Range range;
    };
    std::optional<Floor> floor;
    const auto above = [](const Range &a, const Range &b) { // a's greatest past b's (none is unbounded)
      return !a.hi ? b.hi.has_value() : b.hi && *b.hi < *a.hi;
    };
    for (const XId a : kept) {
      const Range r = range_by_form(a);
      if (!r.lo) {
        continue;
      }
      if (!floor || floor->least < *r.lo || (floor->least == *r.lo && above(r, floor->range))) {
        floor = Floor{.item = a, .least = *r.lo, .range = r};
      }
    }
    if (floor) {
      const XId item = floor->item;
      const Rational least = floor->least;
      std::erase_if(kept, [&](XId a) {
        const std::optional<Rational> hi = range_by_form(a).hi;
        return a != item && hi && *hi <= least;
      });
    }
    // And an item that another is at least at every point by their difference, where their ranges overlap or have no
    // end: max(N, N + 1) is N + 1 (the difference is 1), max(N·log 3, (N + 1)·log 3) the second (log 3, at least 0).
    // One pass to an item no other is proved at least, one of each item against it: two differences an item.
    if (kept.size() > 1) {
      // a ≥ b at every point, both real by their forms: a real difference orders only real items (N + i and
      // N + 1 + i differ by 1, and neither is the greater)
      const auto atLeast = [&](XId a, XId b) { // realness asked only of a pair the difference orders
        const std::optional<Rational> lo = difference_range(a, b).lo;
        return lo && lo->sign() >= 0 && decider().real_by_form(a) == Truth::yes &&
               decider().real_by_form(b) == Truth::yes;
      };
      XId greatest = kept.front();
      for (const XId a : kept) {
        if (a != greatest && atLeast(a, greatest)) {
          greatest = a;
        }
      }
      std::erase_if(kept, [&](XId a) { return a != greatest && atLeast(greatest, a); });
    }
  }
  return kept.size() == args.size() ? m : kept.size() == 1 ? kept[0] : nary(XOp::max, kept);
}

// A sum with like terms collected, c·x + d·x = (c + d)·x, a rational factor of an inner sum distributed over it, so
// that a value and its negation cancel by their form: (x + y) − (y + x) is 0.
XId ExactExprs::add(std::span<const XId> terms) {
  std::map<std::uint32_t, Rational> coefficients; // by the term's non-numeric part, in id order
  Rational constant(0);
  std::vector<std::pair<Rational, XId>> work;
  for (const XId t : terms) {
    work.emplace_back(Rational(1), t);
  }
  while (!work.empty()) {
    auto [c, t] = work.back();
    work.pop_back();
    if (t == XId{}) {
      return XId{};
    }
    const Node &n = nodes_[t.value];
    if (n.op == XOp::number) {
      if (!charge_taken(detail::product_ops(c, n.number))) {
        return XId{};
      }
      constant += c * n.number;
      charge(detail::sum_ops(constant, c));
    } else if (n.op == XOp::add && n.leaf != kSharedSum) {
      for (const XId inner : n.args) {
        work.emplace_back(c, inner);
      }
    } else if (n.op == XOp::mul && nodes_[n.args[0].value].op == XOp::number) { // a product's number comes first
      if (!charge_taken(detail::product_ops(c, nodes_[n.args[0].value].number))) {
        return XId{};
      }
      const Rational factor = c * nodes_[n.args[0].value].number;
      const std::vector<XId> others(n.args.begin() + 1, n.args.end());
      const XId rest = others.size() == 1 ? others[0] : make(Node{.op = XOp::mul, .args = others});
      work.emplace_back(factor, rest);
    } else {
      charge(detail::sum_ops(coefficients[t.value], c));
      coefficients[t.value] += c;
    }
  }
  // A long number beside open powers of numbers that may be no longer: the powers written out (written_power), so
  // that a value kept open less the same value written out is 0.
  if (const std::uint64_t beside = std::max(constant.numerator_bits(), constant.denominator_bits());
      beside > open_power_bits()) {
    for (auto term = coefficients.begin(); term != coefficients.end();) {
      const std::optional<Rational> power =
          term->second.is_zero() ? std::nullopt : written_power(XId{term->first}, beside);
      if (!power.has_value()) {
        ++term;
        continue;
      }
      if (!charge_taken(detail::product_ops(term->second, *power))) {
        return XId{};
      }
      const Rational product = term->second * *power;
      charge(detail::sum_ops(constant, product));
      constant += product;
      term = coefficients.erase(term);
    }
  }
  std::vector<XId> collected;
  if (!constant.is_zero()) {
    collected.push_back(number(constant));
  }
  // each collected term c·t, t no sum add leaves whole (a shared one stays a factor): nary's product, which mul's would
  // only distribute over such a sum
  for (const auto &[rest, c] : coefficients) {
    if (!c.is_zero()) {
      const std::array<XId, 2> term{number(c), XId{rest}};
      collected.push_back(nary(XOp::mul, term));
    }
  }
  return nary(XOp::add, collected);
}

std::optional<std::pair<Rational, int>> ExactExprs::rational_square(XId a) const {
  const Node &n = nodes_[a.value];
  if (n.op == XOp::number) {
    charge(detail::product_ops(n.number, n.number));
    return std::pair{n.number * n.number, n.number.sign()};
  }
  const auto root_of = [&](XId s) -> std::optional<Rational> { // √d, d a number
    const Node &m = nodes_[s.value];
    if (m.op == XOp::sqrt && nodes_[m.args[0].value].op == XOp::number) {
      return nodes_[m.args[0].value].number;
    }
    return std::nullopt;
  };
  if (const std::optional<Rational> d = root_of(a)) {
    return std::pair{*d, 1};
  }
  if (n.op != XOp::mul) {
    return std::nullopt;
  }
  // c·√d₁·…·√dₖ, each d rational: its square is c²·d₁·…·dₖ
  const bool led = nodes_[n.args[0].value].op == XOp::number;
  std::pair<Rational, int> out{led ? nodes_[n.args[0].value].number * nodes_[n.args[0].value].number : Rational(1),
                               led ? nodes_[n.args[0].value].number.sign() : 1};
  for (std::size_t i = led ? 1 : 0; i < n.args.size(); ++i) {
    const std::optional<Rational> d = root_of(n.args[i]);
    if (!d.has_value()) {
      return std::nullopt;
    }
    charge(detail::product_ops(out.first, *d));
    out.first *= *d;
  }
  return out;
}

} // namespace marble::math
