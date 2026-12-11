// Reads the anchor of a position formula (Anchored.h): base + a mixed-radix value of digits, each a family index or
// (index + shift) mod its extent, so that unary iteration over the digits visits the positions in increasing order.
// Every position is decided to lie inside the register before the anchor is accepted.

#include "marble/Support/Check.h"
#include <limits>
#include <ranges>

#include "Construct/Anchored.h"
#include "marble/math/Canonical.h"

namespace marble::construct {

using math::ExprId;
using math::Formula;
using math::FormulaOp;
using math::PolyId;

const IndexSlot *Scope::find(const Formula &node) const {
  if (node.op != FormulaOp::variable || !node.path.empty()) {
    return nullptr;
  }
  if (node.bound != 0) {
    return nullptr;
  }
  for (const IndexSlot &slot : std::views::reverse(slots)) {
    if (slot.name == node.name) {
      return &slot;
    }
  }
  return nullptr;
}

namespace {

// A digit read, with its weight in the position, the number of values it takes, and what it adds to the base (a mod
// that is the identity on the index's values moves its shift there).
struct Raw {
  AnchorDigit digit;
  PolyId weight;
  PolyId range;
  std::optional<PolyId> offset;
};

class Reader {
public:
  Reader(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, const Scope &scope)
      : cx_(cx), comp_(comp), env_(env), scope_(scope), ctx_(cx.queries.context()) {}

  mlir::FailureOr<std::optional<Anchor>> read(ExprId f, PolyId width);

private:
  [[nodiscard]] const math::Formulas &formulas() const { return cx_.queries.formulas(); }
  [[nodiscard]] bool closed(ExprId e) const {
    return !math::reads_free(formulas(), e) && math::free_bound(formulas(), e) == 0;
  }
  // e's summands, through sums and the defined forms of one (a − b is a + (−1)·b, −a is (−1)·a): x + n − 3 and
  // (x − 1) mod L read as x + (n − 3) and (x + (−1)) mod L do.
  mlir::FailureOr<std::vector<ExprId>> summands(ExprId e);
  mlir::FailureOr<std::optional<Raw>> digit(ExprId g, ExprId weight);
  mlir::FailureOr<std::optional<AnchorDigit>> shifted(ExprId inner);
  // The shift c of (v + c) mod M where the mod is the identity on the index's values v < extent: 0 ≤ c and
  // c ≤ M − extent, decided on the domain. nullopt where not decided (or a table's shift).
  mlir::FailureOr<std::optional<PolyId>> identityShift(const Shift &shift, PolyId extent, PolyId m);
  // The shifts of the index table `name` read at an index of extent `by`: one for each of its values, the table's
  // entry or 0 past them. nullopt unless the extent is a constant within Budget::construction_plan_size and the entries
  // are literals (parameter-free shifts) of 64 bits whose negations are too (the lemma and the circuit subtract them).
  [[nodiscard]] std::optional<std::vector<std::int64_t>> tableAmounts(const std::string &name, PolyId by) const;

  MatchContext &cx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  const Scope &scope_;
  math::Context &ctx_;
};

std::optional<std::vector<std::int64_t>> Reader::tableAmounts(const std::string &name, PolyId by) const {
  const auto found = cx_.fixed.tables.find(name);
  const std::optional<math::Rational> extent = ctx_.constant_value(by);
  // The plan holds one shift per index value, including implicit zeros. The meter does not cover this padded
  // allocation and the literal entries' scan.
  const std::optional<std::uint64_t> size =
      extent && extent->denominator() == math::Integer(1)
          ? extent->numerator().as_natural_at_most(ctx_.budget().construction_plan_size)
          : std::nullopt;
  if (found == cx_.fixed.tables.end() || found->second.extents.size() != 1 || !extent ||
      extent->denominator() != math::Integer(1) || extent->sign() <= 0) {
    return std::nullopt;
  }
  if (!size) {
    if (cx_.searchOutcome)
      cx_.searchOutcome->include(select::NotFinished::forPlanSize("anchor table", math::count_of(extent->numerator()),
                                                                  ctx_.budget().construction_plan_size));
    return std::nullopt;
  }
  const std::vector<ExprId> &entries = found->second.entries;
  std::vector<std::int64_t> out(*size, 0);
  for (std::size_t u = 0; u < out.size() && u < entries.size(); ++u) {
    const Formula &n = math::node(formulas(), entries[u]);
    // an amount negated once (a mirror, a subtracted shift, a magnitude), and two lanes read by parity (stars)
    const std::optional<std::int64_t> v =
        n.op == FormulaOp::integer ? n.number.numerator().as_int64_safe_to_negate() : std::nullopt;
    if (n.op != FormulaOp::integer ||
        !cx_.permits(v.has_value(), "anchor table", select::UnfinishedReason::numberLimit)) {
      return std::nullopt;
    }
    out[u] = *v;
  }
  return out;
}

mlir::FailureOr<std::vector<ExprId>> Reader::summands(ExprId e) {
  std::vector<ExprId> out;
  std::vector<ExprId> todo{e};
  while (!todo.empty()) {
    const ExprId t = todo.back();
    todo.pop_back();
    const Formula &n = math::node(formulas(), t);
    if (n.op == FormulaOp::add) {
      todo.insert(todo.end(), n.args.begin(), n.args.end());
    } else if (n.op == FormulaOp::sub || n.op == FormulaOp::neg) {
      std::optional<ExprId> unfolded = cx_.queries.answered(math::unfold(cx_.queries.formulas(), t));
      if (!unfolded) {
        return mlir::failure();
      }
      todo.push_back(*unfolded);
    } else {
      out.push_back(t);
    }
  }
  return out;
}

// v, or v + a closed amount, or v + @t[d] (d another index): the digit before the mod.
mlir::FailureOr<std::optional<AnchorDigit>> Reader::shifted(ExprId inner) {
  MARBLE_CHECK(split, summands(inner));
  const std::vector<ExprId> &terms = *split;
  const IndexSlot *index = nullptr;
  std::vector<ExprId> amounts;
  std::optional<AnchorDigit> out;
  for (const ExprId t : terms) {
    const Formula &tn = math::node(formulas(), t);
    if (const IndexSlot *s = scope_.find(tn)) {
      if (index != nullptr) {
        return std::optional<AnchorDigit>();
      }
      index = s;
    } else if (closed(t)) {
      amounts.push_back(t);
    } else if (tn.op == FormulaOp::lookup && tn.args.size() == 1 && !out) {
      const IndexSlot *by = scope_.find(math::node(formulas(), tn.args.front()));
      std::optional<std::vector<std::int64_t>> shifts =
          by == nullptr ? std::nullopt : tableAmounts(tn.name, by->extent);
      if (!shifts) {
        return std::optional<AnchorDigit>();
      }
      out = AnchorDigit{
          .slot = 0,
          .shift = Shift{
              .kind = ShiftKind::table, .constant = {}, .table = tn.name, .by = by->id, .amounts = *std::move(shifts)}};
    } else {
      return std::optional<AnchorDigit>();
    }
  }
  if (index == nullptr || (out && !amounts.empty())) {
    return std::optional<AnchorDigit>();
  }
  if (!out) {
    out = AnchorDigit{.slot = 0, .shift = {}};
    if (!amounts.empty()) {
      std::optional<ExprId> sum = cx_.build.sum(amounts);
      std::optional<PolyId> amount = sum ? cx_.queries.canonicalIn(comp_, env_, *sum) : std::optional<PolyId>();
      if (!amount) {
        return mlir::failure();
      }
      out->shift = Shift{.kind = ShiftKind::constant, .constant = *amount, .table = {}, .by = 0, .amounts = {}};
    }
  } else if (out->shift.by == index->id) {
    return std::optional<AnchorDigit>(); // a shift by the index itself is no bijection
  }
  out->slot = index->id;
  return out;
}

mlir::FailureOr<std::optional<Raw>> Reader::digit(ExprId g, ExprId weight) {
  const Formula &n = math::node(formulas(), g);
  std::optional<PolyId> w = cx_.queries.canonicalIn(comp_, env_, weight);
  if (!w) {
    return mlir::failure();
  }
  if (const IndexSlot *s = scope_.find(n)) {
    return std::optional(
        Raw{.digit = {.slot = s->id, .shift = {}}, .weight = *w, .range = s->extent, .offset = std::nullopt});
  }
  if (n.op != FormulaOp::mod || n.args.size() != 2 || !closed(n.args[1])) {
    return std::optional<Raw>();
  }
  std::optional<PolyId> m = cx_.queries.canonicalIn(comp_, env_, n.args[1]);
  mlir::FailureOr<std::optional<AnchorDigit>> d = shifted(n.args[0]);
  if (!m || mlir::failed(d)) {
    return mlir::failure();
  }
  if (!d->has_value()) {
    return std::optional<Raw>();
  }
  const auto slot = std::ranges::find(scope_.slots, (**d).slot, &IndexSlot::id);
  if (slot == scope_.slots.end() || slot->extent == *m) {
    return std::optional(Raw{.digit = **d, .weight = *w, .range = *m, .offset = std::nullopt});
  }
  // a modulus other than the index's extent: the register would not be a bijection of Z_M, unless the mod never wraps
  // ((r + 1) mod N with r < N − 1 is r + 1): then the digit is the index, its shift at its weight in the base
  MARBLE_CHECK(c, identityShift((**d).shift, slot->extent, *m));
  if (!c->has_value()) {
    return std::optional<Raw>();
  }
  const std::optional<PolyId> offset = cx_.queries.answered(ctx_.mul(*w, **c));
  if (!offset) {
    return mlir::failure();
  }
  return std::optional(
      Raw{.digit = {.slot = (**d).slot, .shift = {}}, .weight = *w, .range = slot->extent, .offset = offset});
}

mlir::FailureOr<std::optional<PolyId>> Reader::identityShift(const Shift &shift, PolyId extent, PolyId m) {
  if (shift.kind == ShiftKind::table) {
    return std::optional<PolyId>();
  }
  const PolyId c = shift.kind == ShiftKind::constant ? shift.constant : ctx_.constant(math::Rational(0));
  const std::optional<PolyId> room = cx_.queries.answered(ctx_.sub(m, extent));
  const std::optional<PolyId> left = room ? cx_.queries.answered(ctx_.sub(*room, c)) : std::optional<PolyId>();
  if (!left) {
    return mlir::failure();
  }
  for (const PolyId p : {c, *left}) {
    MARBLE_CHECK(held, cx_.queries.decidedNonnegative(comp_, env_, p));
    if (!*held) {
      return std::optional<PolyId>();
    }
  }
  return std::optional(c);
}

mlir::FailureOr<std::optional<Anchor>> Reader::read(ExprId f, PolyId width) {
  MARBLE_CHECK(split, summands(f));
  const std::vector<ExprId> &terms = *split;
  std::vector<ExprId> baseTerms;
  std::vector<Raw> raws;
  for (const ExprId t : terms) {
    if (closed(t)) {
      baseTerms.push_back(t);
      continue;
    }
    const Formula &tn = math::node(formulas(), t);
    const std::vector<ExprId> factors = tn.op == FormulaOp::mul ? tn.args : std::vector<ExprId>{t};
    std::vector<ExprId> weights;
    std::optional<ExprId> g;
    for (const ExprId h : factors) {
      if (closed(h)) {
        weights.push_back(h);
      } else if (g) {
        return std::optional<Anchor>();
      } else {
        g = h;
      }
    }
    std::optional<ExprId> weight = cx_.build.product(weights);
    if (!weight || !g) {
      return mlir::failure();
    }
    MARBLE_CHECK(raw, digit(*g, *weight));
    if (!raw->has_value()) {
      return std::optional<Anchor>();
    }
    raws.push_back(**raw);
  }
  // the shifts moved out of a mod that never wraps join the base
  std::vector<PolyId> offsets;
  for (const Raw &r : raws) {
    if (r.offset) {
      offsets.push_back(*r.offset);
    }
  }
  // the digits as a mixed-radix run of weights, the lowest first: weight s (the stride, a literal: the least constant
  // weight), then s times the range of the digit before
  const PolyId one = ctx_.constant(math::Rational(1));
  std::erase_if(raws, [&](const Raw &r) { return r.range == one; }); // a digit of one value is always 0
  std::int64_t stride = 1;
  bool first = true;
  for (const Raw &r : raws) {
    const std::optional<math::Rational> w = ctx_.constant_value(r.weight);
    // a weight that may be the stride: a count the anchor holds as an int64
    const std::optional<std::uint64_t> v =
        w && w->is_integer() ? w->numerator().as_natural_at_most(std::numeric_limits<std::int64_t>::max())
                             : std::nullopt;
    if (v && *v >= 1 && (first || std::cmp_less(*v, stride))) {
      stride = static_cast<std::int64_t>(*v);
      first = false;
    }
  }
  PolyId expected = ctx_.constant(math::Rational(stride));
  Anchor out;
  out.stride = stride;
  while (!raws.empty()) {
    const auto at = std::ranges::find_if(raws, [&](const Raw &r) { return r.weight == expected; });
    if (at == raws.end()) {
      return std::optional<Anchor>();
    }
    out.digits.insert(out.digits.begin(), at->digit);
    std::optional<PolyId> next = cx_.queries.answered(ctx_.mul(expected, at->range));
    if (!next) {
      return mlir::failure();
    }
    expected = *next;
    raws.erase(at);
  }
  std::optional<ExprId> base = cx_.build.sum(baseTerms);
  std::optional<PolyId> basePoly = base ? cx_.queries.canonicalIn(comp_, env_, *base) : std::optional<PolyId>();
  for (const PolyId o : offsets) {
    if (basePoly) {
      basePoly = cx_.queries.answered(ctx_.add(*basePoly, o));
    }
  }
  if (!basePoly) {
    return mlir::failure();
  }
  out.base = *basePoly;
  // inside the register: base ≥ 0 (x − 1 reads below bit 0 at x = 0) and width − base − positions ≥ 0 on the domain
  std::optional<PolyId> room = cx_.queries.answered(ctx_.sub(width, out.base));
  // the last position base + stride·(P − 1), P = expected/stride, is inside: width − base − expected + stride − 1 ≥ 0
  std::optional<PolyId> past = room ? cx_.queries.answered(ctx_.sub(*room, expected)) : std::optional<PolyId>();
  std::optional<PolyId> left =
      past ? cx_.queries.answered(ctx_.add(*past, ctx_.constant(math::Rational(stride - 1)))) : std::optional<PolyId>();
  if (!left) {
    return mlir::failure();
  }
  for (const PolyId p : {out.base, *left}) {
    MARBLE_CHECK(inside, cx_.queries.decidedNonnegative(comp_, env_, p));
    if (!*inside) {
      return std::optional<Anchor>();
    }
  }
  return std::optional(std::move(out));
}

} // namespace

mlir::FailureOr<std::optional<Anchor>> readAnchor(MatchContext &cx, const normalize::Term &comp,
                                                  const normalize::Env &env, ExprId f, const Scope &scope,
                                                  PolyId width) {
  return Reader(cx, comp, env, scope).read(f, width);
}

} // namespace marble::construct
