// A window's frame's prelude gates and the chain (CompressionResidue.h).

#include "Construct/CompressionResidue.h"

#include <algorithm>
#include <bit>
#include <cassert>

#include "marble/math/Vectors.h"

namespace marble::construct {
namespace {

using math::Truth;
using math::XId;
using Controls = std::vector<std::pair<unsigned, bool>>;

bool holds(std::uint64_t row, const Controls &controls) {
  return std::ranges::all_of(controls, [&](const auto &c) { return (((row >> c.first) & 1U) != 0) == c.second; });
}

// An X on `bit` under `controls`, appended and applied to every column.
void flip(FrameRows &rows, unsigned bit, const Controls &controls, std::vector<FrameGate> &gates) {
  gates.push_back(FrameGate{.kind = FrameGate::Kind::x, .bit = bit, .controls = controls, .angle = std::nullopt});
  const std::uint64_t mask = std::uint64_t{1} << bit;
  for (std::uint64_t r = 0; r < rows.size(); ++r) {
    if ((r & mask) == 0 && holds(r, controls)) {
      std::swap(rows[r], rows[r | mask]);
    }
  }
}

// The chain's levels from bit i, (xs, ys) the factors, normalized: D_i, which column 1 holds on the rows where the
// levels above put it, taken to the row of bit i.
// NOLINTNEXTLINE(misc-no-recursion): one level per bit of the rows' 64-bit index (2^bits rows held): at most 64
bool level(math::ExactExprs &x, FrameRows &rows, unsigned i, const std::vector<XId> &xs, const std::vector<XId> &ys,
           const Controls &controls, std::vector<FrameGate> &gates) {
  const auto a = static_cast<unsigned>(xs.size());
  if (i + 1 == a) { // D = y·e, y ≥ 0 by the signs chosen
    return x.less(ys[i], x.number(math::Rational(0))) == Truth::no;
  }
  // D′'s norm over the bits after i: √(1 − Π x_k²)
  XId product = x.number(math::Rational(1));
  for (unsigned k = i + 1; k < a; ++k) {
    product = x.mul(product, xs[k]);
  }
  const XId norm = x.sqrt(x.sub(x.number(math::Rational(1)), x.mul(product, product)));
  const bool branch0 = !decidedZero(x, norm);
  const bool branch1 = !decidedZero(x, ys[i]);
  Controls zeroAt = controls;
  zeroAt.emplace_back(i, false);
  Controls oneAt = controls;
  oneAt.emplace_back(i, true);
  if (branch0 && !level(x, rows, i + 1, xs, ys, zeroAt, gates)) {
    return false;
  }
  for (unsigned k = i + 1; k < a && branch1; ++k) { // Q′'s factors to e_0, where bit i is 1
    if (!rotateOnto(x, rows, k, oneAt, xs[k], ys[k], gates)) {
      return false;
    }
  }
  if (branch0) { // the branch at 0, on the row of bit i + 1, onto bit i = 1
    Controls next = controls;
    next.emplace_back(i + 1, true);
    flip(rows, i, next, gates);
  }
  return rotateOnto(x, rows, i + 1, oneAt, ys[i], x.mul(xs[i], norm), gates)
      .has_value(); // (y_i, x_i·|D′|) to (|D_i|, 0)
}

} // namespace

std::expected<void, select::UnfinishedReason> rotateOnto(math::ExactExprs &x, FrameRows &rows, unsigned bit,
                                                         const Controls &controls, XId lo, XId hi,
                                                         std::vector<FrameGate> &gates) {
  const math::Truth real = math::is_real(x, std::vector<XId>{lo, hi});
  if (real != math::Truth::yes) {
    return std::unexpected(
        real == math::Truth::no
            ? select::UnfinishedReason::scopeRestriction
            : select::UnfinishedReason::unresolvedDecision); // a complex pair's step takes an Rz (Dense.h's reduce),
                                                             // which this Ry and this ρ are not
  }
  const std::expected<std::vector<TwoLevel>, select::UnfinishedReason> step = reduce(x, {{lo}, {hi}}, 1);
  if (!step) {
    return std::unexpected(step.error()); // a sign not decided
  }
  const XId rho = x.sqrt(x.add(x.mul(lo, lo), x.mul(hi, hi)));
  const XId c = x.quotient(lo, rho);
  const XId s = x.quotient(x.neg(hi), rho);
  const bool turn = !step->empty() && !decidedZero(x, hi); // else only a sign (Ry(2π): −I), or nothing
  const bool negate = !step->empty() && !turn;
  for (const TwoLevel &r : *step) {
    gates.push_back(FrameGate{.kind = FrameGate::Kind::ry, .bit = bit, .controls = controls, .angle = r.angle});
  }
  const std::uint64_t mask = std::uint64_t{1} << bit;
  for (std::uint64_t r = 0; r < rows.size(); ++r) {
    if ((r & mask) != 0 || !holds(r, controls)) {
      continue;
    }
    for (std::size_t col = 0; col < rows[r].size(); ++col) {
      XId &l = rows[r][col];
      XId &h = rows[r | mask][col];
      if (turn) {
        const XId was = l;
        l = x.sub(x.mul(c, was), x.mul(s, h));
        h = x.add(x.mul(s, was), x.mul(c, h));
      } else if (negate) {
        l = x.neg(l);
        h = x.neg(h);
      }
    }
  }
  return {};
}

bool reduceResidue(math::ExactExprs &x, FrameRows &rows, std::vector<FrameGate> &gates) {
  assert(std::has_single_bit(rows.size()) && "a window's rows are its active bits' values");
  const auto a = static_cast<unsigned>(std::countr_zero(rows.size()));
  if (a < 2 || rows.front().size() < 2) {
    return false;
  }
  const XId one = x.number(math::Rational(1));
  // column 0 is e_0, and column 1 is 0 there
  if (x.equals(rows[0][0], one) != Truth::yes || !decidedZero(x, rows[0][1])) {
    return false;
  }
  for (std::uint64_t r = 1; r < rows.size(); ++r) {
    if (!decidedZero(x, rows[r][0])) {
      return false;
    }
  }
  // the factors: y_i/x_i the ratio of column 1 at {i, j} and at {j}, for a j ≠ i where it is not 0
  const auto v = [&](std::uint64_t set) { return rows[set][1]; };
  std::vector<XId> xs(a);
  std::vector<XId> ys(a);
  for (unsigned i = 0; i < a; ++i) {
    std::optional<XId> ratio;
    for (unsigned j = 0; j < a && !ratio; ++j) {
      const std::uint64_t at = std::uint64_t{1} << j;
      if (j != i && !decidedZero(x, v(at))) {
        ratio = x.quotient(v(at | (std::uint64_t{1} << i)), v(at));
      }
    }
    if (!ratio) {
      return false;
    }
    xs[i] = x.quotient(one, x.sqrt(x.add(one, x.mul(*ratio, *ratio))));
    ys[i] = x.mul(*ratio, xs[i]);
  }
  // column 1 is c·(Q − Q(0)·e_0): c read at a row where both are not 0, then checked at every row but 0
  const auto q = [&](std::uint64_t set) {
    XId out = one;
    for (unsigned i = 0; i < a; ++i) {
      out = x.mul(out, ((set >> i) & 1U) != 0 ? ys[i] : xs[i]);
    }
    return out;
  };
  std::optional<XId> c;
  for (std::uint64_t r = 1; r < rows.size() && !c; ++r) {
    if (!decidedZero(x, v(r)) && !decidedZero(x, q(r))) {
      c = x.quotient(v(r), q(r));
    }
  }
  if (!c) {
    return false;
  }
  for (std::uint64_t r = 1; r < rows.size(); ++r) {
    if (!decidedZero(x, x.sub(v(r), x.mul(*c, q(r))))) {
      return false;
    }
  }
  // the signs: the last bit's y ≥ 0, so that its level needs no Z (its factor and bit 0's negated together: the same
  // product), then c > 0 by bit 0's (whose merge takes any sign)
  const auto negate = [&](unsigned i) {
    xs[i] = x.neg(xs[i]);
    ys[i] = x.neg(ys[i]);
  };
  const XId zero = x.number(math::Rational(0));
  const Truth last = x.less(ys[a - 1], zero);
  const Truth negative = x.less(*c, zero);
  if (last == Truth::unknown || negative == Truth::unknown) {
    return false;
  }
  if (last == Truth::yes) {
    negate(a - 1);
    negate(0);
  }
  if (negative == Truth::yes) {
    negate(0);
  }
  FrameRows work = rows;
  std::vector<FrameGate> made;
  if (!level(x, work, 0, xs, ys, {}, made)) {
    return false;
  }
  // column 0 at e_0 and column 1 at e_1 (the row of bit 0), decided
  for (std::uint64_t r = 0; r < work.size(); ++r) {
    for (std::size_t col = 0; col < 2; ++col) {
      const bool unit = r == col;
      if (unit ? x.equals(work[r][col], one) != Truth::yes : !decidedZero(x, work[r][col])) {
        return false;
      }
    }
  }
  rows = std::move(work);
  gates.insert(gates.end(), made.begin(), made.end());
  return true;
}

} // namespace marble::construct
