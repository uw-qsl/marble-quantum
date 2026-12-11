// The term streams of each node kind (OrdinalSource.h), read lazily in decreasing exponent order. One Source serves
// each node a run reads and is shared by every reader, so the value of X @ X reads the terms of X once. A natural
// product merges the rows of its factors' term products with a heap, so its k-th term costs about k heap steps, not
// the whole expansion.

#include <array>
#include <tuple>

#include "OrdinalSource.h"
#include "marble/math/Sorting.h"

namespace marble::normalize {

const Run::Term *Source::at(Run &run, std::size_t i) {
  while (terms_.size() <= i && !ended_ && !run.over()) {
    Run::Term t;
    run.step();
    if (run.over() || !produce(run, t)) {
      // Out of steps or unwound: a produce cut short may have consumed state (a heap cell, a head), so the source is
      // marked dirty and dropped; one that had nothing more to give has ended.
      dirty_ = run.over();
      ended_ = !run.over();
    } else {
      run.hold(Run::limbs(t.coefficient)); // counted, so what is kept after the run stays bounded by its limit
      terms_.push_back(std::make_unique<Run::Term>(std::move(t)));
    }
  }
  return i < terms_.size() ? terms_[i].get() : nullptr;
}

namespace {

// A natural, a power of ω or 0: the terms are known.
class Fixed : public Source {
public:
  explicit Fixed(const std::vector<Run::Term> &terms) : Source(terms) {}

protected:
  bool produce(Run &, Run::Term &) override { return false; }
};

// The natural sum: the largest exponent among the heads, with the coefficients of every head at that exponent.
class Sum : public Source {
public:
  explicit Sum(const std::vector<Ordinal> &parts) : parts_(parts), at_(parts.size(), 0) {}

protected:
  bool produce(Run &run, Run::Term &out) override {
    const Run::Term *best = nullptr;
    for (std::size_t p = 0; p < parts_.size(); ++p) {
      const Run::Term *head = run.term(parts_[p], at_[p]);
      if (head != nullptr &&
          (best == nullptr || run.compare(head->exponent, best->exponent) == std::strong_ordering::greater)) {
        best = head;
      }
    }
    if (best == nullptr) {
      return false;
    }
    out = Run::Term{.exponent = best->exponent, .coefficient = {}};
    for (std::size_t p = 0; p < parts_.size(); ++p) {
      const Run::Term *head = run.term(parts_[p], at_[p]);
      if (head != nullptr && run.compare(head->exponent, out.exponent) == std::strong_ordering::equal) {
        run.step(Run::stepsOf(Run::limbs(head->coefficient)));
        out.coefficient += head->coefficient;
        ++at_[p];
      }
    }
    return !run.over();
  }

private:
  std::vector<Ordinal> parts_;
  std::vector<std::size_t> at_; // the next term of each part
};

// The natural product of a and b: the terms ω^(e_i ⊕ f_j)·c_i·d_j in decreasing exponent order, equal exponents
// combined. Each term of a heads a row of products with b's terms, decreasing along the row, so a heap merges the rows.
// A row enters the heap only once the row before it has begun, and a's and b's terms are read only as far as the heap
// reaches.
class Product : public Source {
public:
  Product(const Ordinal &a, const Ordinal &b) : a_(a), b_(b), heap_(Later{&run_}) {}

protected:
  bool produce(Run &run, Run::Term &out) override {
    run_ = &run; // the heap compares by the run that asks now: a source outlives the run that made it
    if (!started_) {
      started_ = true;
      push(run, 0, 0);
    }
    for (const Cell &done : popped_) { // the successors of what the last term used, only now that a next term is asked
      push(run, done.i, done.j + 1);   // along the row
      if (done.j == 0) {               // the next row starts
        push(run, done.i + 1, 0);
      }
    }
    popped_.clear();
    if (heap_.empty()) {
      return false;
    }
    out = Run::Term{.exponent = heap_.top().exponent, .coefficient = {}};
    while (!heap_.empty() && !run.over() &&
           run.compare(heap_.top().exponent, out.exponent) == std::strong_ordering::equal) {
      const Cell top = heap_.top();
      heap_.pop();
      const Run::Term *x = run.term(a_, top.i);
      const Run::Term *y = run.term(b_, top.j);
      if (x == nullptr || y == nullptr) { // a source dropped below is rebuilt, and the run may end meanwhile
        return false;
      }
      run.step(Run::stepsOf(Run::limbs(x->coefficient) * Run::limbs(y->coefficient))); // charged before it is made
      if (run.over()) {
        return false;
      }
      const math::Integer c = x->coefficient * y->coefficient;
      if (!run.fits(c)) {
        return false;
      }
      out.coefficient += c;
      run.step();
      popped_.push_back(top);
    }
    return !run.over();
  }

private:
  struct Cell {
    std::size_t i, j;
    Ordinal exponent;
  };
  struct Later {
    Run *const *run;
    bool operator()(const Cell &x, const Cell &y) const {
      const std::optional<std::strong_ordering> order = (*run)->compare(x.exponent, y.exponent);
      if (order != std::strong_ordering::equal) {
        return order == std::strong_ordering::less; // no order once the run is over, and the heap is then discarded
      }
      return std::tie(y.i, y.j) < std::tie(x.i, x.j); // ties: the earliest cell on top, on every library
    }
  };
  void push(Run &run, std::size_t i, std::size_t j) {
    const Run::Term *x = run.term(a_, i);
    const Run::Term *y = run.term(b_, j);
    if (x != nullptr && y != nullptr) {
      const std::array<Ordinal, 2> both = {x->exponent, y->exponent};
      heap_.push(Cell{.i = i, .j = j, .exponent = run.pool().sum(both)});
    }
  }

  Ordinal a_;
  Ordinal b_;
  Run *run_ = nullptr;
  bool started_ = false;
  std::vector<Cell>
      popped_; // used by the last term; their successors are not pushed (nor read) before the next is asked
  marble::PriorityQueue<Cell, Later> heap_;
};

// A node less the natural n, taken from its finite part (the last term).
class Minus : public Source {
public:
  Minus(const Ordinal &base, math::Integer n) : base_(base), n_(std::move(n)) {}

protected:
  bool produce(Run &run, Run::Term &out) override {
    while (const Run::Term *t = run.term(base_, next_++)) {
      out = *t;
      if (!out.exponent.isZero()) {
        return true;
      }
      out.coefficient -= n_;
      if (out.coefficient.sign() > 0) {
        return true;
      }
    }
    return false;
  }

private:
  Ordinal base_;
  math::Integer n_;
  std::size_t next_ = 0;
};

} // namespace

std::unique_ptr<Source> makeSource(const Ordinal::Node &n) {
  switch (n.kind) {
  case OrdinalKind::natural:
    return std::make_unique<Fixed>(std::vector<Run::Term>{Run::Term{.exponent = Ordinal(), .coefficient = n.number}});
  case OrdinalKind::omega:
    return std::make_unique<Fixed>(
        std::vector<Run::Term>{Run::Term{.exponent = n.parts[0], .coefficient = math::Integer(1)}});
  case OrdinalKind::sum:
    return std::make_unique<Sum>(n.parts);
  case OrdinalKind::product:
    return std::make_unique<Product>(n.parts[0], n.parts[1]);
  case OrdinalKind::minus:
    return std::make_unique<Minus>(n.parts[0], n.number);
  }
  return nullptr;
}

} // namespace marble::normalize
