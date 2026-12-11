// Comparing two ordinals (OrdinalImpl.h, Run::compare) by reading their terms in lockstep and, where that is slow,
// cancelling what they share first; and printing a value, which reads its terms the same way.

#include <algorithm>
#include <string>
#include <tuple>

#include "llvm/Support/MathExtras.h"

#include "OrdinalImpl.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize {

std::optional<std::strong_ordering> Run::compare(const Ordinal &a, const Ordinal &b) {
  return Traversal<std::optional<std::strong_ordering>>::run(visit(&Run::compareStep, this, a, b));
}

Traversal<std::optional<std::strong_ordering>> Run::compareStep(const Ordinal &a, const Ordinal &b) {
  if (a.identical(b)) {
    co_return std::strong_ordering::equal;
  }
  auto &orders = pool_.cache_.orders; // an order found holds for the pair whichever run found it, so it is cached
  const auto key = std::make_pair(a.node(), b.node());
  if (const auto found = orders.find(key); found != orders.end()) {
    co_return found->second;
  }
  const std::optional<std::strong_ordering> order = co_await visit(&Run::comparedStep, this, a, b);
  if (order.has_value()) {
    if (orders.try_emplace(key, *order).second) {
      hold(1);
    }
  }
  co_return order;
}

// Two values that are both numbers are compared as numbers where building them fits in the phase (below). Otherwise
// the comparison alternates two strategies in phases whose length doubles, trying the numbers again at each phase's
// start: reading the terms of both in lockstep, and cancelling what they share (reducing). The first reading lasts
// about what the first term costs (the values' heights and widths) and, when spent, unwinds, dropping the sources it
// left half made. The reduction then gets as many steps: where they suffice, the reading starts over on what is left;
// where not, the reading runs again, twice as long. Either way the answer costs a few times what the better strategy
// alone would (a difference at the front is found by reading, one far off by reducing), never the exponential of the
// other. A number past the bits budget met while reading ends the reading early, and the reduction, which reads no
// such number, runs then; where the reduction is done already, the run is exhausted.
// asNumbers itself: a and b as numbers, where both are and building them costs at most `budget` steps; building stops
// at that budget, and the numbers it made are kept (each is whole).
std::optional<std::strong_ordering> Run::asNumbers(const Ordinal &a, const Ordinal &b, std::uint64_t budget) {
  const std::uint64_t outer = phaseUntil_;
  const std::uint64_t until = steps_ + budget;
  phaseUntil_ = outer == 0 ? until : std::min(outer, until);
  std::optional<std::strong_ordering> order;
  if (const math::Integer *x = number(a); x != nullptr) {
    if (const math::Integer *y = number(b); y != nullptr && !over_) {
      order = *x <=> *y;
    }
  }
  if (over_ && why_ == Why::phase && steps_ > until && (outer == 0 || steps_ <= outer)) {
    over_ = false; // our own phase ended: the numbers are not worth building
    order.reset();
  }
  phaseUntil_ = outer;
  return order;
}

Traversal<std::optional<std::strong_ordering>> Run::comparedStep(const Ordinal &a, const Ordinal &b) {
  // the first phase's length, for the reading and then for the reduction: roughly what reading the first term costs
  std::uint64_t phase = width(a) + width(b) + (a.isZero() ? 0 : a.node()->height) + (b.isZero() ? 0 : b.node()->height);
  if (const std::optional<std::strong_ordering> numbers = asNumbers(a, b, phase)) {
    co_return numbers;
  }
  Ordinal x = a;
  Ordinal y = b;
  // Reducing can cancel something only where both values are nonzero and one is compound; a zero side already settles
  // the order, so a zero is read, not reduced.
  bool pending = !a.isZero() && !b.isZero() && (compound(a) || compound(b));
  const std::uint64_t outer = phaseUntil_;
  const struct Restore {
    Run &run;
    std::uint64_t outer;
    ~Restore() { run.phaseUntil_ = outer; }
  } restore{.run = *this, .outer = outer};
  std::uint64_t ends = 0; // where this reading ends; an enclosing phase may end sooner
  const auto begin = [&] {
    ends = steps_ + phase;
    phaseUntil_ = outer == 0 ? ends : std::min(outer, ends);
  };
  if (pending) {
    begin();
  }
  for (std::size_t i = 0;;) {
    if (over_) {
      // Stopped by an oversized number, or at the end of this reading: cancel what is shared, which reads no such
      // number, within the phase's steps, and go on. Stopped by an enclosing phase or the limit: give up.
      const bool ours = why_ == Why::phase && steps_ > ends && (outer == 0 || steps_ <= outer);
      if (!pending || !(why_ == Why::size || ours)) {
        co_return std::nullopt;
      }
      over_ = false;
      phaseUntil_ = 0;
      dropCaches(false); // the sources left half made
      if (why_ != Why::size) {
        if (const std::optional<std::strong_ordering> numbers = asNumbers(a, b, phase)) {
          co_return numbers;
        }
        if (over_) {
          co_return std::nullopt;
        }
      }
      const Reduction r = reduced(a, b, why_ == Why::size ? remaining() / 2 : phase);
      if (over_) {
        co_return std::nullopt;
      }
      if (!r.done) {
        if (why_ == Why::size) {
          over_ = true; // neither reading nor reducing can go on
          co_return std::nullopt;
        }
        phase = llvm::SaturatingMultiplyAdd<std::uint64_t>(phase, 2, 0); // read again, twice as long
        begin();
        continue;
      }
      pending = false;
      phaseUntil_ = outer;
      std::tie(x, y) = std::pair(r.x, r.y);
      if (x.isZero() || y.isZero()) {
        co_return x.isZero() ? (y.isZero() ? std::strong_ordering::equal : std::strong_ordering::less)
                             : std::strong_ordering::greater;
      }
      i = 0;
    }
    step();
    const Term *ta = term(x, i);
    const Term *tb = term(y, i);
    if (over_) { // a null term after the run is over does not mean the value ended
      continue;
    }
    if (ta == nullptr || tb == nullptr) {
      co_return (ta != nullptr) <=> (tb != nullptr);
    }
    const std::optional<std::strong_ordering> e = co_await visit(&Run::compareStep, this, ta->exponent, tb->exponent);
    if (!e.has_value()) {
      continue; // the run is over; the top of the loop may recover
    }
    if (*e != std::strong_ordering::equal) {
      co_return e;
    }
    if (const auto c = ta->coefficient <=> tb->coefficient; c != std::strong_ordering::equal) {
      co_return c;
    }
    ++i;
  }
}

namespace {

void print(Run &run, const Ordinal &root, std::uint64_t &left, std::string &out) {
  using Frame = TraversalFrame<const Ordinal *, std::monostate>; // exponents nested at any depth, written in place
  (void)Frame::run(&root, [&](const Ordinal *node) -> Frame {
    const Ordinal &value = *node;
    bool first = true;
    for (std::size_t i = 0; !run.over(); ++i) {
      const Run::Term *t = run.term(value, i);
      if (t == nullptr) {
        break;
      }
      if (left == 0) {
        out += first ? "…" : " + …";
        co_return std::monostate{};
      }
      --left;
      out += first ? "" : " + ";
      first = false;
      if (t->exponent.isZero()) {
        out += t->coefficient.text();
        continue;
      }
      out += "ω^(";
      co_await &t->exponent;
      out += ')';
      if (t->coefficient != math::Integer(1)) {
        out += "·" + t->coefficient.text();
      }
    }
    if (run.over()) { // the run stopped before the value's end: mark the rest unread
      out += first ? "…" : " + …";
    } else if (first) {
      out += '0';
    }
    co_return std::monostate{};
  });
}

} // namespace

std::string Ordinals::text(const Ordinal &a, std::uint64_t nodes) {
  Run run(*this, kDevelopmentCheckTerms, kDevelopmentCheckNumberBits);
  std::string out;
  std::uint64_t left = nodes;
  print(run, a, left, out);
  return out;
}

} // namespace marble::normalize
