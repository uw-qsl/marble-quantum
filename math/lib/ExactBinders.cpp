// A binder's value at a point in closed form (ExactBinders.h): Denoter::closedBinderStep, which tries the closed
// readings in order, and the pieces of a body of one variable, which BinderForms reads.

#include "ExactBinders.h"

#include <algorithm>
#include <cstddef>
#include <set>
#include <vector>

#include "FormulaArena.h"
#include "Metered.h"
#include "marble/math/Denotation.h"
#include "marble/math/FormulaWalk.h"
#include "marble/math/Sorting.h"

namespace marble::math {

Denoter::Step<std::optional<XId>> Denoter::closedBinderStep(ExprId e, Frame &frame) {
  const Formula &f = node(exprs_.formulas(), e);
  const bool sum = f.op == FormulaOp::sum;
  const ExprId body = f.args.front();
  const std::vector<ExprId> shape = f.shape; // copied: a reading may intern formulas
  std::vector<XId> extents;
  for (const ExprId extent : shape) {
    MARBLE_CO_TRY(value, (co_await indexAsValue(extent, frame))); // a power past the bits budget stays open
    extents.push_back(value);
  }
  for (const XId extent : extents) { // an extent at most 0 has no point; one of an undecided sign is left to each
    if (const std::optional<Rational> r = exprs_.rational(extent)) {
      if (r->sign() <= 0) {
        co_return exprs_.number(Rational(sum ? 0 : 1));
      }
    } else if (exprs_.less(exprs_.number(Rational(0)), extent) != Truth::yes) {
      co_return std::nullopt;
    }
  }
  BinderForms forms(*this, frame, body, shape.size());
  if (!forms.reads(body, 1)) { // a body that reads none of the binder's axes: E·v, v^E
    MARBLE_CO_TRY(value, (co_await forms.fixedValue(body)));
    const XId points = extents.size() == 1       ? extents.front()
                       : powers_ == Powers::open ? exprs_.mul_open(extents)
                                                 : exprs_.mul(extents);
    if (!sum) {
      co_return power(value, points);
    }
    co_return powers_ == Powers::open ? exprs_.mul_open(points, value) : exprs_.mul(points, value);
  }
  if (sum) { // a polynomial body: its canonical form, Faulhaber's sums
    MARBLE_CO_TRY(closed, (co_await visit(&Denoter::closedSumStep, this, e, frame)));
    if (closed.has_value()) {
      co_return closed;
    }
  }
  if (extents.size() != 1) {
    co_return std::nullopt; // a body read over a box of several axes: its points are each's
  }
  // The cheaper of the two exact ways, by their counts, as closedSum weighs its own: a body's reading in pieces costs
  // at least its nodes, so a binder of no more points than its body has nodes is visited (a sum over Range 2) — but
  // where only a closed form is asked for (closedScalar), whose caller visits it otherwise.
  if (const std::optional<Rational> written = exprs_.rational(extents.front()); written && !closedOnly_) {
    constexpr std::uint64_t kMostNodesCounted = 1U << 20U; // more points than any body here has nodes
    if (const std::optional<std::uint64_t> points = written->numerator().as_natural_at_most(kMostNodesCounted)) {
      std::uint64_t nodes = 0;
      const bool asManyNodes = anySubformula(exprs_.formulas(), body, [&](const Formula &) {
        return ++nodes >= *points ? AtSubformula::found : AtSubformula::readArguments;
      });
      if (asManyNodes) {
        co_return std::nullopt;
      }
    }
  }
  // A sum over a body that is itself a sum is its terms' sums: each term read in its own pieces, so that t terms with
  // a cut each are 2t readings of one term, where the whole body in t pieces is t² readings of a term (t brackets
  // [k < c_j] cost the square of t). A term that reads no variable of the binder is E times its value. Where a term
  // has no closed form the body is read whole, as before.
  if (sum) {
    std::vector<std::pair<ExprId, int>> terms; // each with its sign
    std::vector<std::pair<ExprId, int>> waiting{{body, 1}};
    while (!waiting.empty()) {
      const auto [term, sign] = waiting.back();
      waiting.pop_back();
      const Formula &n = node(exprs_.formulas(), term);
      if (n.op == FormulaOp::add) {
        for (const ExprId a : n.args) {
          waiting.emplace_back(a, sign);
        }
      } else if (n.op == FormulaOp::sub && n.args.size() == 2) {
        waiting.emplace_back(n.args[0], sign);
        waiting.emplace_back(n.args[1], -sign);
      } else if (n.op == FormulaOp::neg) {
        waiting.emplace_back(n.args[0], -sign);
      } else {
        terms.emplace_back(term, sign);
      }
    }
    if (terms.size() > 1) {
      std::vector<XId> sums;
      sums.reserve(terms.size());
      for (const auto &[term, sign] : terms) {
        BinderForms one(*this, frame, term, 1);
        std::optional<XId> value;
        if (!one.reads(term, 1)) {
          MARBLE_CO_TRY(fixed, (co_await one.fixedValue(term)));
          value =
              powers_ == Powers::open ? exprs_.mul_open(extents.front(), fixed) : exprs_.mul(extents.front(), fixed);
        } else {
          MARBLE_CO_ASSIGN_OR_RETURN(value, (co_await visit(&BinderForms::overStep, &one, extents.front(), true)));
        }
        if (!value.has_value()) {
          break;
        }
        sums.push_back(sign < 0 ? exprs_.neg(*value) : *value);
      }
      if (sums.size() == terms.size()) {
        co_return exprs_.add(sums);
      }
    }
  }
  co_return (co_await visit(&BinderForms::overStep, &forms, extents.front(), sum));
}

Denoter::Step<std::optional<Integer>> Denoter::productResidueStep(ExprId e, const Integer &m, Frame &frame) {
  const Formula &f = node(exprs_.formulas(), e);
  if (f.shape.size() != 1) {
    co_return std::nullopt;
  }
  const ExprId body = f.args.front();
  const ExprId shape = f.shape.front();
  MARBLE_CO_TRY(extent, (co_await indexAsValue(shape, frame)));
  if (exprs_.less(exprs_.number(Rational(0)), extent) != Truth::yes) {
    co_return std::nullopt; // an empty product, 1: its digits
  }
  BinderForms forms(*this, frame, body, 1);
  co_return (co_await visit(&BinderForms::productResidueStep, &forms, extent, m));
}

BinderForms::Step<std::optional<Integer>> BinderForms::productResidueStep(XId extent, const Integer &m) {
  ExactExprs &x = denoter_.exprs_;
  piece_ = Piece{.lo = number(Rational(0)), .hi = extent};
  point_.reset();
  indexMemo_.clear();
  waveMemo_.clear();
  MARBLE_CO_TRY(form, (co_await indexForm(body_)));
  cuts_.clear();
  if (!form || !form->high.is_zero() || (form->slope != Integer(1) && form->slope != Integer(-1))) {
    co_return std::nullopt;
  }
  if (atMost(number(Rational(m)), extent) == true) { // m consecutive integers: one is a multiple of m
    co_return Integer(0);
  }
  const std::optional<Rational> first = x.rational(at(*form, number(Rational(0))));
  const std::optional<Rational> last = x.rational(at(*form, x.sub(extent, number(Rational(1)))));
  if (!first || !last || !first->is_integer() || !last->is_integer()) {
    co_return std::nullopt;
  }
  const Integer low = std::min(first->numerator(), last->numerator());
  const Integer high = std::max(first->numerator(), last->numerator());
  if (low <= denotation::div(high, m) * m) { // the largest multiple of m up to the highest factor is a factor
    co_return Integer(0);
  }
  co_return std::nullopt;
}

BinderForms::BinderForms(Denoter &denoter, Denoter::Frame &frame, ExprId body, std::size_t axes)
    : denoter_(denoter), frame_(frame), body_(body), axes_(axes) {}

bool BinderForms::reads(ExprId e, std::uint32_t depth) {
  const Formulas &formulas = denoter_.exprs_.formulas();
  // known without a visit: a node whose free variables are all inside `depth`, or one read before
  const auto known = [&](ExprId at, std::uint32_t inside) -> std::optional<bool> {
    if (free_bound(formulas, at) < inside) {
      return false;
    }
    if (const auto found = reads_.find({at.value(), inside}); found != reads_.end()) {
      return found->second;
    }
    return std::nullopt;
  };
  if (const std::optional<bool> answer = known(e, depth)) {
    return *answer;
  }
  using Walk = TraversalFrame<std::pair<ExprId, std::uint32_t>, bool>; // formulas nested at any depth
  return Walk::run({e, depth}, [&](std::pair<ExprId, std::uint32_t> at) -> Walk {
    const auto [visited, inside] = at;
    const Formula &f = node(formulas, visited);
    bool out = false;
    if (f.op == FormulaOp::variable) {
      out = f.bound == inside;
    } else {
      const std::uint32_t below = f.op == FormulaOp::sum || f.op == FormulaOp::prod ? inside + 1 : inside;
      const std::vector<ExprId> args = f.args;
      for (const ExprId a : args) { // the first that reads it decides
        const std::optional<bool> answer = known(a, below);
        if (answer.has_value() ? *answer : co_await std::pair(a, below)) {
          out = true;
          break;
        }
      }
    }
    reads_.emplace(std::pair(visited.value(), inside), out);
    co_return out;
  });
}

std::uint64_t BinderForms::bodyNodes() {
  if (bodyNodes_ == 0) {
    const Formulas &formulas = denoter_.exprs_.formulas();
    std::vector<ExprId> waiting{body_};
    std::set<std::uint32_t> seen;
    while (!waiting.empty()) {
      const ExprId e = waiting.back();
      waiting.pop_back();
      if (seen.insert(e.value()).second) {
        const std::vector<ExprId> args = node(formulas, e).args;
        waiting.insert(waiting.end(), args.begin(), args.end());
      }
    }
    bodyNodes_ = seen.size();
  }
  return bodyNodes_;
}

XId BinderForms::number(const Rational &r) { return denoter_.exprs_.number(r); }

XId BinderForms::at(const IndexForm &f, XId k) {
  ExactExprs &x = denoter_.exprs_;
  std::vector<XId> terms{f.rest};
  if (!f.slope.is_zero()) {
    terms.push_back(x.mul(number(Rational(f.slope)), k));
  }
  if (!f.high.is_zero()) {
    terms.push_back(
        x.mul(number(f.high), denoter_.power(number(Rational(f.base)), x.add(k, number(Rational(f.shift))))));
  }
  return x.add(terms);
}

std::optional<bool> BinderForms::atMost(XId a, XId b) {
  ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> ra = x.rational(a);
  const std::optional<Rational> rb = x.rational(b);
  if (ra && rb) {
    return *ra <= *rb;
  }
  if (x.less(b, a) == Truth::yes) {
    return false;
  }
  if (x.less(a, b) == Truth::yes || x.equals(a, b) == Truth::yes) {
    return true;
  }
  return std::nullopt;
}

std::optional<bool> BinderForms::below(XId a, XId b) {
  ExactExprs &x = denoter_.exprs_;
  const std::optional<Rational> ra = x.rational(a);
  const std::optional<Rational> rb = x.rational(b);
  if (ra && rb) {
    return *ra < *rb;
  }
  const Truth less = x.less(a, b);
  if (less == Truth::unknown) {
    return std::nullopt;
  }
  return less == Truth::yes;
}

std::optional<Integer> BinderForms::bitLength(XId c) {
  if (const std::optional<Rational> r = denoter_.exprs_.rational(c)) {
    if (!r->is_integer() || r->sign() < 0) {
      return std::nullopt;
    }
    return Integer(static_cast<std::int64_t>(r->numerator().bits()));
  }
  const std::optional<std::vector<DigitRun>> &runs = digitRuns(c, Integer(2)); // 2^n − 1 is [0, n)
  if (!runs.has_value()) {
    return std::nullopt;
  }
  return runs->empty() ? Integer(0) : runs->back().high;
}

bool BinderForms::integerByForm(XId c) {
  const ExactExprs &x = denoter_.exprs_;
  struct Asked {
    XId value;
    bool natural; // an exponent: at least 0 too
  };
  std::vector<Asked> waiting{Asked{.value = c, .natural = false}};
  while (!waiting.empty()) {
    const Asked asked = waiting.back();
    waiting.pop_back();
    const ExactExprs::Node &n = x.node(asked.value);
    if (n.op == XOp::number) {
      if (!n.number.is_integer() || (asked.natural && n.number.sign() < 0)) {
        return false;
      }
    } else if (n.op == XOp::pow && n.args.size() == 2) {
      waiting.push_back(Asked{.value = n.args[0], .natural = asked.natural});
      waiting.push_back(Asked{.value = n.args[1], .natural = true});
    } else if ((n.op == XOp::add || n.op == XOp::mul) && !asked.natural) {
      for (const XId a : n.args) {
        waiting.push_back(Asked{.value = a, .natural = false});
      }
    } else {
      return false; // another operation, or a sum or product whose sign its form does not say
    }
  }
  return true;
}

void BinderForms::cut(XId k) {
  ExactExprs &x = denoter_.exprs_;
  if (const std::optional<Rational> r = x.rational(k)) {
    if (r->is_integer()) {
      cuts_.push_back(k);
    } else if (const std::optional<Integer> below = x.floor_of(k)) {
      cuts_.push_back(number(Rational(*below + Integer(1)))); // the first point past it
    }
    return;
  }
  if (integerByForm(k)) {
    cuts_.push_back(k);
  }
}

void BinderForms::cutAtRoot(const IndexForm &g) {
  ExactExprs &x = denoter_.exprs_;
  if (g.slope.is_zero() || !g.high.is_zero()) {
    return;
  }
  // g(k) = s·k + t is 0 at −t/s: its sign is one on each side of the points floor(−t/s) and floor(−t/s) + 1
  std::optional<XId> root;
  if (g.slope == Integer(1)) {
    root = x.neg(g.rest);
  } else if (g.slope == Integer(-1)) {
    root = g.rest;
  } else if (const std::optional<Integer> floor = x.floor_of(x.quotient(x.neg(g.rest), number(Rational(g.slope))))) {
    root = number(Rational(*floor));
  }
  if (root.has_value()) {
    cut(*root);
    cut(x.add(*root, number(Rational(1))));
  }
}

void BinderForms::cutAtTurns(const IndexForm &f, XId m, const Integer &low, const Integer &high) {
  ExactExprs &x = denoter_.exprs_;
  const Integer turns = abs(high - low);
  if (f.slope.is_zero() || !f.high.is_zero() || Integer(kResidueTurns) < turns) {
    return;
  }
  // floor((s·k + t)/m) passes q where s·k + t = q·m: at k = (q·m − t)/s, cut there and one past it
  const Integer first = low < high ? low : high;
  for (Integer q = first + Integer(1); q <= first + turns; q += Integer(1)) {
    const XId crossing = x.sub(x.mul(number(Rational(q)), m), f.rest);
    std::optional<XId> k;
    if (f.slope == Integer(1)) {
      k = crossing;
    } else if (f.slope == Integer(-1)) {
      k = x.neg(crossing);
    } else if (const std::optional<Integer> floor = x.floor_of(x.quotient(crossing, number(Rational(f.slope))))) {
      k = number(Rational(*floor));
    }
    if (k.has_value()) {
      cut(*k);
      cut(x.add(*k, number(Rational(1))));
    }
  }
}

BinderForms::Step<std::optional<XId>> BinderForms::readPieceStep(const Piece &piece, bool sum) {
  if (atMost(piece.hi, denoter_.exprs_.add(piece.lo, number(Rational(1)))) == true) {
    // one point: the body's value there, a sum or a product of it alone
    co_return (co_await visit(&BinderForms::pointValueStep, this, piece.lo));
  }
  piece_ = piece;
  point_.reset();
  indexMemo_.clear();
  waveMemo_.clear();
  MARBLE_CO_TRY(form, (co_await waves(body_)));
  if (!form.has_value()) {
    co_return std::nullopt;
  }
  co_return sum ? sumOver(*form, piece) : productOver(*form, piece);
}

BinderForms::Step<std::optional<XId>> BinderForms::pointValueStep(XId k) {
  piece_ = Piece{.lo = k, .hi = denoter_.exprs_.add(k, number(Rational(1)))};
  point_ = k;
  indexMemo_.clear();
  waveMemo_.clear();
  const std::expected<std::optional<Waves>, Error> form = co_await waves(body_);
  point_.reset();
  MARBLE_CO_TRY(read, form);
  co_return read ? fixedOf(*read) : std::nullopt;
}

XId BinderForms::ofRuns(const std::vector<DigitRun> &runs) {
  ExactExprs &x = denoter_.exprs_;
  const XId two = number(Rational(2));
  std::vector<XId> terms;
  for (const DigitRun &run : runs) { // ones from low to high: 2^high − 2^low
    terms.push_back(denoter_.power(two, number(Rational(run.high))));
    terms.push_back(x.neg(denoter_.power(two, number(Rational(run.low)))));
  }
  return x.add(terms);
}

BinderForms::Step<std::vector<BinderForms::Planned>> BinderForms::planStep(XId extent, bool sum) {
  detail::Meter &meter = detail::meter_of(denoter_.exprs_.context());
  std::vector<Planned> out;
  std::vector<Piece> pending{Piece{.lo = number(Rational(0)), .hi = extent}};
  // Each reading closes its piece, or cuts it at the cuts strictly inside it, or leaves it to be visited. A rule
  // computes its cuts from its node's values alone, so they are finitely many, and a cut, once it is an end, is inside
  // no later piece: the pieces are at most twice the cuts. Each reading is a step on the meter.
  while (!pending.empty()) {
    const Piece piece = pending.back();
    pending.pop_back();
    MARBLE_CO_RETURN_IF_ERROR(meter.spend(1, "a binder's piece"));
    cuts_.clear();
    MARBLE_CO_TRY(value, (co_await visit(&BinderForms::readPieceStep, this, piece, sum)));
    if (value.has_value()) {
      out.push_back(Planned{.piece = piece, .value = value});
      continue;
    }
    std::vector<XId> inside; // in order, each once
    for (const XId c : cuts_) {
      if (below(piece.lo, c) != true || below(c, piece.hi) != true) {
        continue;
      }
      std::size_t place = 0;
      bool known = true;
      bool repeated = false;
      for (; place < inside.size(); ++place) {
        const std::optional<bool> before = below(c, inside[place]);
        if (!before.has_value()) {
          known = false;
          break;
        }
        if (*before) {
          break;
        }
        if (below(inside[place], c) != true) { // neither below the other: the same value
          repeated = true;
          break;
        }
      }
      if (known && !repeated) {
        inside.insert(inside.begin() + static_cast<std::ptrdiff_t>(place), c);
      }
    }
    if (inside.empty()) {
      out.push_back(Planned{.piece = piece, .value = std::nullopt});
      continue;
    }
    XId from = piece.lo;
    for (const XId c : inside) {
      pending.push_back(Piece{.lo = from, .hi = c});
      from = c;
    }
    pending.push_back(Piece{.lo = from, .hi = piece.hi});
  }
  co_return out;
}

BinderForms::Step<std::optional<XId>> BinderForms::overStep(XId extent, bool sum) {
  ExactExprs &x = denoter_.exprs_;
  MARBLE_CO_TRY(planned, (co_await visit(&BinderForms::planStep, this, extent, sum)));
  // The points of the pieces left to visit, counted before any is visited, against the work left, as each counts them;
  // where no piece closes, they are all the binder's points: the Denoter visits them, as before.
  SaturatingCount points(0);
  bool closes = false;
  for (const Planned &p : planned) {
    if (p.value.has_value()) {
      closes = true;
      continue;
    }
    const std::optional<Rational> lo = x.rational(p.piece.lo);
    const std::optional<Rational> hi = x.rational(p.piece.hi);
    if (!lo || !hi) {
      co_return std::nullopt; // a point past any number: none is visited here
    }
    points = points + count_of(hi->numerator() - lo->numerator());
  }
  // Where no piece closes, or the points left are more than a few for each of the body's nodes, none is visited here:
  // the Denoter visits the binder as it did, and the reading's own work stays the pieces', whatever the extent.
  if (!closes || points.exceeds(SaturatingCount(kPointsPerNode) * bodyNodes())) {
    co_return std::nullopt;
  }
  detail::Meter &meter = detail::meter_of(x.context());
  if (points.exceeds(meter.stepsAllowed() - std::min(meter.spent(), meter.stepsAllowed()))) {
    co_return meter.work_refusal("an exact binder's points", points);
  }
  std::vector<std::pair<Rational, XId>> parts; // by the piece's first point where it is a number, for one order
  std::vector<XId> open;
  for (const Planned &p : planned) {
    const std::optional<Rational> lo = x.rational(p.piece.lo);
    if (p.value.has_value()) {
      if (lo.has_value()) {
        parts.emplace_back(*lo, *p.value);
      } else {
        open.push_back(*p.value);
      }
      continue;
    }
    const std::optional<Rational> hi = x.rational(p.piece.hi);
    if (!lo || !hi) {
      co_return std::nullopt; // not reached: the count above returned for a piece without both ends numbers
    }
    const Integer first = lo->numerator();
    const Integer last = hi->numerator();
    std::vector<XId> items;
    bool byRules = true; // a node no rule reads at one point is read by none at the next: the Denoter's from then on
    for (Integer k = first; k < last; k += Integer(1)) {
      MARBLE_CO_RETURN_IF_ERROR(meter.spend(1, "an exact binder's point"));
      if (byRules) { // by the rules first, its long powers open
        MARBLE_CO_TRY(read, (co_await visit(&BinderForms::pointValueStep, this, number(Rational(k)))));
        if (read.has_value()) {
          items.push_back(*read);
          continue;
        }
        byRules = false;
      }
      frame_.bound.push_back(IndexValue{k});
      std::expected<XId, Error> value = co_await denoter_.scalar(body_, frame_);
      frame_.bound.pop_back();
      MARBLE_CO_RETURN_IF_ERROR(value);
      items.push_back(*value);
    }
    parts.emplace_back(*lo, sum ? x.add(items) : x.mul(items));
  }
  marble::sort(parts, [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &part : parts) {
    open.push_back(part.second);
  }
  if (sum) {
    co_return x.add(open);
  }
  co_return denoter_.powers_ == Powers::open ? x.mul_open(open) : x.mul(open);
}

} // namespace marble::math
