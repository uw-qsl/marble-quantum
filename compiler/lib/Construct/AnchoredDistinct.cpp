// Decides that two anchors name different qubits for every index (AnchoredDistinct.h) by four sufficient criteria:
// their runs of positions are disjoint; they share digits and stride with bases decided apart; they are one digit each
// of two indices the weight puts in order; or, at equal bases, a digit differs by a constant shift. Anything else is
// not decided, which the caller treats as not distinct.

#include "Construct/AnchoredDistinct.h"

#include <algorithm>

namespace marble::construct {

namespace {

using math::PolyId;
using math::Rational;

class Apart {
public:
  Apart(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env, const FamilyGroup &g)
      : cx_(cx), ctx_(cx.queries.context()), comp_(comp), env_(env), g_(g) {}

  mlir::FailureOr<bool> distinct(const Anchor &a, const Anchor &b) {
    mlir::FailureOr<bool> runs = runsApart(a, b);
    if (mlir::failed(runs) || *runs) {
      return runs;
    }
    if (ordered(a, b)) {
      return true;
    }
    if (a.stride != b.stride) {
      return false; // s·f(i) + b and s'·g(i) + b' can meet
    }
    if (a.digits == b.digits) {
      mlir::FailureOr<bool> bases = basesApart(a, b);
      if (mlir::failed(bases) || *bases) {
        return bases;
      }
    }
    return shiftsApart(a, b);
  }

private:
  // the answer of the meter (none after its diagnostic)
  std::optional<PolyId> got(const std::expected<PolyId, math::Error> &p) { return cx_.queries.answered(p); }

  // p ≥ 1, decided
  mlir::FailureOr<bool> positive(PolyId p) {
    const std::optional<PolyId> low = got(ctx_.sub(p, ctx_.constant(Rational(1))));
    return low ? cx_.queries.decidedNonnegative(comp_, env_, *low) : mlir::FailureOr<bool>(mlir::failure());
  }

  // the number of values the anchor's digits take together
  std::optional<PolyId> positions(const Anchor &a) {
    PolyId p = ctx_.constant(Rational(1));
    for (const AnchorDigit &d : a.digits) {
      const std::optional<PolyId> next = got(ctx_.mul(p, g_.extents[d.slot]));
      if (!next) {
        return std::nullopt;
      }
      p = *next;
    }
    return p;
  }

  // x's run [base, base + stride·(P − 1)] ends before y's begins, whatever the indices
  mlir::FailureOr<bool> before(const Anchor &x, const Anchor &y) {
    const std::optional<PolyId> p = positions(x);
    const std::optional<PolyId> span = p ? got(ctx_.sub(*p, ctx_.constant(Rational(1)))) : std::nullopt;
    const std::optional<PolyId> scaled = span ? got(ctx_.scale(*span, Rational(x.stride))) : std::nullopt;
    const std::optional<PolyId> end = scaled ? got(ctx_.add(x.base, *scaled)) : std::nullopt;
    const std::optional<PolyId> gap = end ? got(ctx_.sub(y.base, *end)) : std::nullopt;
    return gap ? positive(*gap) : mlir::FailureOr<bool>(mlir::failure());
  }

  mlir::FailureOr<bool> runsApart(const Anchor &a, const Anchor &b) {
    for (const auto &[x, y] : {std::pair(&a, &b), std::pair(&b, &a)}) {
      mlir::FailureOr<bool> apart = before(*x, *y);
      if (mlir::failed(apart) || *apart) {
        return apart;
      }
    }
    return false;
  }

  // one digit each, of two indices the weight puts in order (k < l wherever it is not 0), at one stride s, the bases
  // less than s apart: s·k + b = s·l + b' only for k = l, which the weight excludes (and the bases equal there). The
  // family is read only where the weight is not 0, its amplitude being 0 elsewhere.
  bool ordered(const Anchor &a, const Anchor &b) {
    if (!g_.weight || a.digits.size() != 1 || b.digits.size() != 1 || a.stride != b.stride ||
        a.digits[0].shift.kind != ShiftKind::none || b.digits[0].shift.kind != ShiftKind::none) {
      return false;
    }
    const std::size_t sa = a.digits[0].slot;
    const std::size_t sb = b.digits[0].slot;
    const auto below = [&](std::size_t x, std::size_t y) {
      return std::ranges::find(g_.weight->below, std::pair(x, y)) != g_.weight->below.end();
    };
    const std::expected<PolyId, math::Error> gap = ctx_.sub(a.base, b.base);
    const std::optional<Rational> d = gap ? ctx_.constant_value(*gap) : std::nullopt;
    return (below(sa, sb) || below(sb, sa)) && d && d->is_integer() &&
           math::abs(d->numerator()) < math::Integer(a.stride) && g_.extents[sa] == g_.extents[sb];
  }

  // the same digits and stride, the bases a decided nonzero apart: the positions differ at every index
  mlir::FailureOr<bool> basesApart(const Anchor &a, const Anchor &b) {
    const std::optional<PolyId> delta = got(ctx_.sub(a.base, b.base));
    const std::optional<PolyId> back = delta ? got(ctx_.neg(*delta)) : std::nullopt;
    if (!back) {
      return mlir::failure();
    }
    for (const PolyId d : {*delta, *back}) {
      mlir::FailureOr<bool> apart = positive(d);
      if (mlir::failed(apart) || *apart) {
        return apart;
      }
    }
    return false;
  }

  // equal bases and slots, a digit whose shifts differ by δ with 1 ≤ δ ≤ M − 1 or 1 ≤ −δ ≤ M − 1 (a shift is read mod
  // M)
  mlir::FailureOr<bool> shiftsApart(const Anchor &a, const Anchor &b) {
    const auto slots = [](const Anchor &x) {
      std::vector<std::size_t> out;
      out.reserve(x.digits.size());
      for (const AnchorDigit &d : x.digits) {
        out.push_back(d.slot);
      }
      return out;
    };
    if (slots(a) != slots(b) || a.base != b.base) {
      return false;
    }
    const PolyId zero = ctx_.constant(Rational(0));
    for (std::size_t k = 0; k < a.digits.size(); ++k) {
      const Shift &s = a.digits[k].shift;
      const Shift &t = b.digits[k].shift;
      if (s.kind == ShiftKind::table || t.kind == ShiftKind::table) {
        continue;
      }
      const std::optional<PolyId> delta =
          got(ctx_.sub(s.kind == ShiftKind::none ? zero : s.constant, t.kind == ShiftKind::none ? zero : t.constant));
      if (!delta) {
        return mlir::failure();
      }
      const PolyId m = g_.extents[a.digits[k].slot];
      for (const bool flip : {false, true}) {
        const std::optional<PolyId> d = flip ? got(ctx_.neg(*delta)) : delta;
        const std::optional<PolyId> room = d ? got(ctx_.sub(m, *d)) : std::nullopt;
        if (!room) {
          return mlir::failure();
        }
        mlir::FailureOr<bool> low = positive(*d);
        mlir::FailureOr<bool> top = positive(*room);
        if (mlir::failed(low) || mlir::failed(top)) {
          return mlir::failure();
        }
        if (*low && *top) {
          return true;
        }
      }
    }
    return false;
  }

  MatchContext &cx_;
  math::Context &ctx_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
  const FamilyGroup &g_;
};

} // namespace

mlir::FailureOr<bool> distinctAnchors(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                      const FamilyGroup &g, const Anchor &a, const Anchor &b) {
  return Apart(cx, comp, env, g).distinct(a, b);
}

} // namespace marble::construct
