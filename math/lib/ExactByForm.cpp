// What an exact expression's form proves (ExactExpr.h): its sign (the walk ExactSignWalk.h shares with the decider), a
// positive bound below, whether it reads a parameter, and a size polynomial's monotonicity and least value.

#include "marble/math/FunctionRef.h"
#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <unordered_map>
#include <vector>

#include "marble/math/Decide.h"
#include "marble/math/ExactExpr.h"

#include "ExactAlgebraic.h"
#include "ExactDecider.h"
#include "ExactSignWalk.h"
#include "Metered.h"
#include "marble/math/Sorting.h"

namespace marble::math {

bool ExactExprs::fixed_formula(ExprId f) const {
  std::set<std::uint32_t> seen;
  std::vector<ExprId> todo{f};
  while (!todo.empty()) {
    const ExprId e = todo.back();
    todo.pop_back();
    if (!seen.insert(e.value()).second) {
      continue;
    }
    const Formula &n = math::node(formulas_, e);
    if (n.op == FormulaOp::param || n.op == FormulaOp::variable) {
      return false;
    }
    // A lookup is the table's entry, which may read the parameters, so it is fixed only for a table whose every entry
    // is (one declare_table registered as fixed, or an index table of constant entries in the Context); otherwise
    // w[1] = 2.0^n would be read as a fixed number and an α of 2^n called bounded.
    if (n.op == FormulaOp::lookup || n.op == FormulaOp::scalar_lookup) {
      const Table *table = find_table(ctx_, n.name);
      const bool constant = table != nullptr && table->sort == Sort::index && !table->entries.empty() &&
                            std::ranges::all_of(table->entries, [&](PolyId entry) { return ctx_.is_constant(entry); });
      if (!constant && !fixed_tables_.contains(n.name)) {
        return false;
      }
    }
    todo.insert(todo.end(), n.args.begin(), n.args.end());
    todo.insert(todo.end(), n.shape.begin(), n.shape.end());
  }
  return true;
}

void ExactExprs::declare_table(std::string name, std::span<const ExprId> entries) {
  if (std::ranges::all_of(entries, [&](ExprId e) { return fixed_formula(e); })) {
    fixed_tables_.insert(std::move(name));
  }
}

bool ExactExprs::parameter_free(XId c) const {
  std::set<std::uint32_t> seen;
  std::vector<XId> todo{c};
  while (!todo.empty()) { // each node once: a DAG's sharing
    const XId e = todo.back();
    todo.pop_back();
    if (!seen.insert(e.value).second) {
      continue;
    }
    const Node &n = nodes_[e.value];
    if (n.op == XOp::size || n.op == XOp::found || (n.op == XOp::scalar && !fixed_formula(ExprId(n.leaf)))) {
      return false;
    }
    todo.insert(todo.end(), n.args.begin(), n.args.end());
  }
  return true;
}

bool ExactExprs::reads_parameter(XId c) const {
  std::set<std::uint32_t> seen;
  std::vector<XId> todo{c};
  while (!todo.empty()) { // each node once: a DAG's sharing
    const XId e = todo.back();
    todo.pop_back();
    if (closed(e) || !seen.insert(e.value).second) {
      continue; // a closed value reads no leaf
    }
    const Node &n = nodes_[e.value];
    if (n.op == XOp::size || (n.op == XOp::scalar && !fixed_formula(ExprId(n.leaf)))) {
      return true;
    }
    todo.insert(todo.end(), n.args.begin(), n.args.end());
  }
  return false;
}

bool ExactExprs::monotone(PolyId p, int sign, Assignment &at) const {
  struct Item {
    PolyId polynomial;
    int sign;
  };
  using Walk = TraversalFrame<Item, bool>;
  return Walk::run(Item{.polynomial = p, .sign = sign}, [&](Item item) -> Walk {
    for (const Term &term : ctx_.terms(item.polynomial)) {
      const auto factors = ctx_.factors(term.monomial);
      if (factors.empty()) {
        continue; // the constant term, of either sign
      }
      if (term.coefficient.sign() != item.sign) {
        co_return false;
      }
      for (const Factor &f : factors) { // each at least 0 and nondecreasing
        const Symbol &s = ctx_.data(f.symbol);
        if (s.kind == SymbolKind::param) {
          at.set(f.symbol, ctx_.domain().minimum(s.name));
        } else if (!(s.kind == SymbolKind::power && s.name.empty() && s.args.size() == 1 &&
                     (co_await Item{.polynomial = s.args[0], .sign = 1}))) {
          co_return false; // a parameter's power, an operation
        }
      }
    }
    co_return true;
  });
}

namespace {

// pow_open's bound (ExactForms.cpp): past the enclosures' greatest precision an exact number decides nothing its
// enclosure does not, so a prime's power past it is not built.
constexpr std::uint64_t kOpenBits = kEnclosureBits.back();

// p at `at`, monotone's assignment (each parameter at its domain minimum), every monomial taken at a value at most its
// own: its exact value where each prime's power p^E it reads has at most kOpenBits bits, and a greater power at the
// greatest exponent within them, below its value (p ≥ 2, E past that exponent; a negative E's power at 0, below it).
// Each monomial's factors are at least 0 there (monotone's premise), so the product of the parts at most theirs is at
// most the monomial: the least value of a nondecreasing p (positive coefficients), the greatest of a nonincreasing one
// (negative), or a bound beyond them where a power was cut. No number grows with a parameter's value: a domain
// minimum such as N ≥ 2^20 would otherwise build 3^(2^20), a number of more than a million bits.
std::expected<Rational, Error> monotoneEnd(const Context &ctx, PolyId p, const Assignment &at) {
  using Walk = TraversalFrame<PolyId, std::expected<Rational, Error>>;
  return Walk::run(p, [&](PolyId polynomial) -> Walk {
    detail::Meter &meter = detail::meter_of(ctx);
    Rational out(0);
    for (const Term &term : ctx.terms(polynomial)) {
      Rational monomial(1);
      for (const Factor &factor : ctx.factors(term.monomial)) {
        const Symbol &s = ctx.data(factor.symbol);
        if (s.kind == SymbolKind::param) {
          const Integer *value = at.find(factor.symbol);
          if (value == nullptr) {
            co_return fail(ErrorCode::misuse, "no value for " + s.name);
          }
          MARBLE_CO_TRY(power, detail::laurent_power(*value, Integer(std::int64_t{factor.exponent}), meter));
          monomial *= power;
          continue;
        }
        // A prime's power p^e, e nondecreasing: e is at least this.
        MARBLE_CO_TRY(least, co_await s.args[0]);
        const Integer exponent = floor(least) * Integer(std::int64_t{factor.exponent});
        const Integer within(static_cast<std::int64_t>(kOpenBits / s.prime.bits())); // p^within ≤ 2^kOpenBits
        if (exponent < -within) {
          monomial = Rational(0);
          continue;
        }
        MARBLE_CO_TRY(power, detail::laurent_power(s.prime, std::min(exponent, within), meter));
        monomial *= power;
      }
      out += term.coefficient * monomial;
    }
    co_return out;
  });
}

} // namespace

std::optional<Rational> ExactExprs::extreme_size(PolyId p, int sign) const {
  Assignment at;
  if (!monotone(p, sign, at)) {
    return std::nullopt;
  }
  // In a scope of its own: a refusal (a parameter's power past the bits budget) says nothing about the compilation,
  // only that this question's answer is unknown, and a refusal outside any scope would stick to every later
  // operation.
  const MeterScope scope(ctx_, ScopeKind::decision, ctx_.budget().decision_steps);
  const std::expected<Rational, Error> value = monotoneEnd(ctx_, p, at);
  if (scope.refusal()) {
    ++refusedLeast_; // an answer read from it is no fact to keep (formal expansion or range)
    return std::nullopt;
  }
  return value ? std::optional(*value) : std::nullopt;
}

bool ExactExprs::positive_size(PolyId p) const {
  const std::optional<Rational> least = extreme_size(p, 1);
  return !ctx_.terms(p).empty() && least && least->sign() >= 0;
}

bool ExactExprs::bounded_below(XId c) const { return form_predicate(FormPredicate::bounded_below, c); }

bool ExactExprs::bounded_away(XId c) const { return form_predicate(FormPredicate::bounded_away, c); }

bool ExactExprs::form_predicate(FormPredicate which, XId root) const {
  struct Question {
    FormPredicate predicate;
    XId value;
  };
  using Walk = TraversalFrame<Question, bool>;
  return Walk::run({.predicate = which, .value = root}, [this](Question question) -> Walk {
    const auto [predicate, value] = question;
    const auto key = std::pair(predicate, value.value);
    if (const auto found = formMemo_.find(key); found != formMemo_.end()) {
      co_return found->second;
    }
    const auto refusedBefore = refusedLeast_;
    const Node &n = nodes_[value.value];
    bool answer = false;
    switch (predicate) {
    case FormPredicate::below_zero:
      answer = n.op == XOp::number && n.number.sign() < 0;
      if (n.op == XOp::add || n.op == XOp::mul) {
        for (const auto child : n.args) {
          if (co_await Question{.predicate = predicate, .value = child}) {
            answer = true;
            break;
          }
        }
      }
      break;
    case FormPredicate::grows_linearly:
      if (n.op == XOp::size) {
        answer = grows_in_a_parameter(PolyId(n.leaf));
      } else if (n.op == XOp::max || ((n.op == XOp::add || n.op == XOp::mul) && positive_form(value))) {
        // A growing term suffices in a maximum or a nonnegative sum. For a product, every other factor
        // must also grow or be bounded below (n·(1/2)^n goes to zero).
        for (const auto child : n.args) {
          if (co_await Question{.predicate = predicate, .value = child}) {
            answer = true;
            break;
          }
        }
        if (answer && n.op == XOp::mul) {
          for (const auto child : n.args) {
            if (!(co_await Question{.predicate = predicate, .value = child}) &&
                !(co_await Question{.predicate = FormPredicate::bounded_below, .value = child})) {
              answer = false;
              break;
            }
          }
        }
      } else if (n.op == XOp::pow) { // a growing base at least 0, to a number at least 1: n² as n·n
        const Node &exponent = nodes_[n.args[1].value];
        answer = exponent.op == XOp::number && Rational(1) <= exponent.number && positive_form(n.args[0]) &&
                 (co_await Question{.predicate = predicate, .value = n.args[0]});
      }
      break;
    case FormPredicate::bounded_below:
    case FormPredicate::bounded_away: {
      // "Below" is eventually positive. "Away" permits zeros but bounds every nonzero magnitude.
      const bool away = predicate == FormPredicate::bounded_away;
      if (n.op == XOp::number) {
        answer = away || n.number.sign() > 0;
      } else if (n.op == XOp::size) {
        const PolyId size(n.leaf);
        if (away && ctx_.sort(size) == Sort::index) {
          answer = true;
        } else if (const auto least = extreme_size(size, 1)) {
          answer = least->sign() > 0 || (!away && std::ranges::any_of(ctx_.terms(size), [&](const Term &t) {
                     return !ctx_.factors(t.monomial).empty();
                   }));
        }
      } else if (n.op == XOp::mul || n.op == XOp::sqrt || n.op == XOp::add) {
        if (n.op == XOp::add && !std::ranges::all_of(n.args, [&](XId a) { return positive_form(a); })) {
          break;
        }
        if (away && n.op == XOp::add && std::ranges::any_of(n.args, [&](XId a) {
              const auto least = range_by_form(a).lo;
              return least && least->sign() > 0;
            })) {
          answer = true;
          break;
        }
        const bool needAll = away || n.op != XOp::add;
        answer = needAll;
        for (const auto child : n.args) {
          if ((co_await Question{.predicate = predicate, .value = child}) != needAll) {
            answer = !needAll;
            break;
          }
        }
      } else if (n.op == XOp::pow) { // to a positive number, as its base: b² as b·b, and √b the power 1/2
        const Node &exponent = nodes_[n.args[1].value];
        answer = exponent.op == XOp::number && exponent.number.sign() > 0 &&
                 (co_await Question{.predicate = predicate, .value = n.args[0]});
      } else {
        answer = n.op == XOp::pi || (n.op == XOp::algebraic && algebraic().positive(n.leaf));
      }
      break;
    }
    }
    if (refusedBefore == refusedLeast_) {
      formMemo_.emplace(key, answer);
    }
    co_return answer;
  });
}

namespace {

// The range of x·y for x in a and y in b: a number scales the other's ends (swapped by a negative one); else each of
// one sign (an end at 0 or past it), the product's ends the ends' products that bound it; else none.
ExactExprs::Range times(const ExactExprs::Range &a, const ExactExprs::Range &b) {
  using Range = ExactExprs::Range;
  using End = std::optional<Rational>;
  const auto product = [](const End &u, const End &v) { return u && v ? End(*u * *v) : End(); };
  const auto scaled = [&](const Rational &v, const Range &r) {
    if (v.is_zero()) {
      return Range{.lo = Rational(0), .hi = Rational(0)};
    }
    return v.sign() > 0 ? Range{.lo = product(v, r.lo), .hi = product(v, r.hi)}
                        : Range{.lo = product(v, r.hi), .hi = product(v, r.lo)};
  };
  if (a.lo && a.hi && *a.lo == *a.hi) {
    return scaled(*a.lo, b);
  }
  if (b.lo && b.hi && *b.lo == *b.hi) {
    return scaled(*b.lo, a);
  }
  const auto sign = [](const Range &r) { return r.lo && r.lo->sign() >= 0 ? 1 : r.hi && r.hi->sign() <= 0 ? -1 : 0; };
  const int sa = sign(a);
  const int sb = sign(b);
  if (sa == 0 || sb == 0) {
    return {};
  }
  if (sa > 0 && sb > 0) {
    return {.lo = product(a.lo, b.lo), .hi = product(a.hi, b.hi)};
  }
  if (sa < 0 && sb < 0) {
    return {.lo = product(a.hi, b.hi), .hi = product(a.lo, b.lo)};
  }
  const Range &up = sa > 0 ? a : b; // at least 0
  const Range &down = sa > 0 ? b : a;
  return {.lo = product(up.hi, down.lo), .hi = product(up.lo, down.hi)};
}

} // namespace

// A size polynomial's range: its number where it is one; its least or greatest value where monotone, else, where
// `decided`, 0 where the domain's decider signs it.
ExactExprs::Range ExactExprs::size_range(PolyId p, bool decided) const {
  if (const std::optional<Rational> constant = ctx_.constant_value(p)) {
    return Range{.lo = constant, .hi = constant};
  }
  Range out{.lo = extreme_size(p, 1), .hi = extreme_size(p, -1)};
  if (decided && (!out.lo || !out.hi)) {
    const MeterScope scope(ctx_, ScopeKind::decision, ctx_.budget().decision_steps);
    const auto signed_ = [&](bool negated) {
      const std::expected<PolyId, Error> q = negated ? ctx_.neg(p) : std::expected<PolyId, Error>(p);
      const std::expected<Tri, Error> t = q ? nonneg(ctx_, *q) : std::expected<Tri, Error>(Tri::unknown);
      return t && *t == Tri::true_;
    };
    if (!out.lo && signed_(false)) {
      out.lo = Rational(0); // N² − 2N + 1, and(2^n − 1, 1)
    }
    if (!out.hi && signed_(true)) {
      out.hi = Rational(0);
    }
    if (scope.refusal()) {
      ++refusedLeast_;
    }
  }
  return out;
}

bool ExactExprs::sizes_alone(XId x, std::unordered_map<std::uint32_t, bool> &known) const {
  using Read = TraversalFrame<XId, bool>;
  return Read::run(x, [&](XId at) -> Read {
    if (const auto found = known.find(at.value); found != known.end()) {
      co_return found->second;
    }
    const Node &node = nodes_[at.value];
    bool out = node.op == XOp::number || node.op == XOp::size;
    if (node.op == XOp::add || node.op == XOp::mul) {
      out = true;
      for (const XId a : node.args) {
        if (!(co_await a)) {
          out = false;
          break;
        }
      }
    }
    known.emplace(at.value, out);
    co_return out;
  });
}

std::optional<PolyId>
ExactExprs::size_polynomial(XId x, std::unordered_map<std::uint32_t, std::optional<PolyId>> &made) const {
  using Read = TraversalFrame<XId, std::optional<PolyId>>;
  return Read::run(x, [&](XId at) -> Read {
    if (const auto found = made.find(at.value); found != made.end()) {
      co_return found->second;
    }
    const Node &node = nodes_[at.value];
    std::optional<PolyId> out;
    if (node.op == XOp::number) {
      out = ctx_.constant(node.number);
    } else if (node.op == XOp::size) {
      out = PolyId(node.leaf);
    } else if (node.op == XOp::add || node.op == XOp::mul) {
      out = ctx_.constant(Rational(node.op == XOp::add ? 0 : 1));
      for (const XId a : node.args) {
        const std::optional<PolyId> part = (co_await a);
        if (!part || !out) {
          out.reset();
          break;
        }
        const std::expected<PolyId, Error> joined = node.op == XOp::add ? ctx_.add(*out, *part) : ctx_.mul(*out, *part);
        out = joined ? std::optional(*joined) : std::nullopt;
      }
    }
    made.emplace(at.value, out);
    co_return out;
  });
}

ExactExprs::SumTerm ExactExprs::sum_term(XId term, int sign, std::unordered_map<std::uint32_t, bool> &ofSizes) const {
  SumTerm out{.term = term, .sign = sign, .sizes = {}, .others = {}};
  std::vector<XId> factors{term};
  while (!factors.empty()) {
    const XId f = factors.back();
    factors.pop_back();
    if (sizes_alone(f, ofSizes)) {
      out.sizes.push_back(f);
    } else if (nodes_[f.value].op == XOp::mul) {
      factors.insert(factors.end(), nodes_[f.value].args.begin(), nodes_[f.value].args.end());
    } else {
      out.others.push_back(f);
    }
  }
  marble::sort(out.others, {}, &XId::value);
  return out;
}

ExactExprs::Range ExactExprs::sum_range(std::vector<SumTerm> terms, FunctionRef<Range(XId)> rangeOf) const {
  const auto added = [](Range &sum, const Range &r) {
    sum.lo = sum.lo && r.lo ? std::optional(*sum.lo + *r.lo) : std::nullopt;
    sum.hi = sum.hi && r.hi ? std::optional(*sum.hi + *r.hi) : std::nullopt;
  };
  Range out{.lo = Rational(0), .hi = Rational(0)};
  std::vector<Range> ofTerms; // each term's own range, its sign taken
  ofTerms.reserve(terms.size());
  for (const SumTerm &term : terms) {
    Range r = rangeOf(term.term);
    if (term.sign < 0) {
      r = Range{.lo = r.hi ? std::optional(-*r.hi) : std::nullopt, .hi = r.lo ? std::optional(-*r.lo) : std::nullopt};
    }
    added(out, r);
    ofTerms.push_back(std::move(r));
  }
  if (out.lo && out.hi) {
    return out;
  }
  // The runs of terms with the same other factors; one whose terms are open at opposite ends can cancel.
  std::vector<std::size_t> order(terms.size());
  std::ranges::iota(order, std::size_t{0});
  const auto before = [&](std::size_t x, std::size_t y) {
    return std::ranges::lexicographical_compare(terms[x].others, terms[y].others, {}, &XId::value, &XId::value);
  };
  marble::sort(order, before);
  const auto endOfRun = [&](std::size_t first) {
    std::size_t last = first + 1;
    while (last < order.size() && terms[order[first]].others == terms[order[last]].others) {
      ++last;
    }
    return last;
  };
  const auto cancels = [&](std::size_t first, std::size_t last) {
    const auto run = std::span(order).subspan(first, last - first);
    return run.size() > 1 && std::ranges::any_of(run, [&](std::size_t t) { return !ofTerms[t].lo; }) &&
           std::ranges::any_of(run, [&](std::size_t t) { return !ofTerms[t].hi; });
  };
  bool any = false;
  for (std::size_t first = 0; !any && first < order.size(); first = endOfRun(first)) {
    any = cancels(first, endOfRun(first));
  }
  if (!any) {
    return out; // no terms to join: the terms' ranges are all there is
  }
  // only now a polynomial is made: of each such run, the terms' sizes multiplied and added
  std::unordered_map<std::uint32_t, std::optional<PolyId>> made;
  Range joined{.lo = Rational(0), .hi = Rational(0)};
  for (std::size_t first = 0; first < order.size();) {
    const std::size_t last = endOfRun(first);
    Range r{.lo = Rational(0), .hi = Rational(0)};
    if (!cancels(first, last)) {
      for (std::size_t t = first; t < last; ++t) {
        added(r, ofTerms[order[t]]);
      }
    } else {
      // each term's sizes multiplied, then the terms added in pairs, and the pairs' sums in pairs: no sum of a growing
      // prefix is made for each term (k terms cost their size times log k, where a chain costs it times k)
      std::vector<PolyId> sums;
      sums.reserve(last - first);
      for (std::size_t t = first; t < last; ++t) {
        const SumTerm &term = terms[order[t]];
        std::optional<PolyId> product = ctx_.constant(Rational(term.sign));
        for (const XId f : term.sizes) {
          const std::optional<PolyId> factor = size_polynomial(f, made);
          const std::expected<PolyId, Error> next =
              factor && product ? ctx_.mul(*product, *factor) : std::unexpected(Error{});
          product = next ? std::optional(*next) : std::nullopt;
        }
        if (!product) {
          return out; // a polynomial the Context refuses: the terms' ranges
        }
        sums.push_back(*product);
      }
      while (sums.size() > 1) {
        std::vector<PolyId> paired;
        paired.reserve((sums.size() + 1) / 2);
        for (std::size_t t = 0; t + 1 < sums.size(); t += 2) {
          const std::expected<PolyId, Error> pair = ctx_.add(sums[t], sums[t + 1]);
          if (!pair) {
            return out;
          }
          paired.push_back(*pair);
        }
        if (sums.size() % 2 == 1) {
          paired.push_back(sums.back());
        }
        sums = std::move(paired);
      }
      const std::optional<PolyId> sum = sums.empty() ? std::nullopt : std::optional(sums.front());
      if (!sum) {
        return out;
      }
      r = size_range(*sum, false);
      for (const XId f : terms[order[first]].others) {
        r = times(r, rangeOf(f));
      }
    }
    added(joined, r);
    first = last;
  }
  if (joined.lo && (!out.lo || *out.lo < *joined.lo)) {
    out.lo = joined.lo;
  }
  if (joined.hi && (!out.hi || *joined.hi < *out.hi)) {
    out.hi = joined.hi;
  }
  return out;
}

ExactExprs::Range ExactExprs::difference_range(XId a, XId b) const {
  std::vector<SumTerm> terms;
  std::unordered_map<std::uint32_t, bool> ofSizes;
  for (const auto &[value, sign] : {std::pair(a, 1), std::pair(b, -1)}) {
    const Node &node = nodes_[value.value];
    if (node.op == XOp::add) {
      for (const XId term : node.args) {
        terms.push_back(sum_term(term, sign, ofSizes));
      }
    } else {
      terms.push_back(sum_term(value, sign, ofSizes));
    }
  }
  return sum_range(std::move(terms), [this](XId x) { return range_by_form(x); });
}

ExactExprs::Range ExactExprs::range_by_form(XId c) const {
  using Walk = TraversalFrame<XId, Range>;
  return Walk::run(c, [this](XId value) -> Walk {
    if (const auto found = rangeMemo_.find(value.value); found != rangeMemo_.end()) {
      co_return found->second;
    }
    const std::uint64_t refusedBefore = refusedLeast_;
    const Node &n = nodes_[value.value];
    Range out;
    switch (n.op) {
    case XOp::number:
      out = {.lo = n.number, .hi = n.number};
      break;
    case XOp::size:
      out = size_range(PolyId(n.leaf), true);
      break;
    case XOp::add: { // its terms' ranges added, and the joined reading of sum_range
      std::vector<SumTerm> terms;
      std::unordered_map<std::uint32_t, bool> ofSizes;
      std::unordered_map<std::uint32_t, Range> made; // each range sum_range reads, made here on this walk's stack
      for (const XId a : n.args) {
        made.insert_or_assign(a.value, (co_await a));
        terms.push_back(sum_term(a, 1, ofSizes));
        for (const XId f : terms.back().others) {
          made.insert_or_assign(f.value, (co_await f));
        }
      }
      out = sum_range(std::move(terms), [&](XId x) { return made.at(x.value); });
      break;
    }
    case XOp::mul:
      out = {.lo = Rational(1), .hi = Rational(1)};
      for (const XId a : n.args) {
        out = times(out, (co_await a));
      }
      break;
    case XOp::pow: { // to a natural number k, the base's range multiplied k times, each end a number an open power
                     // would build (kOpenBits: b² is at least 1/4 for b at least 1/2, and 10^(2^20) is not written
                     // out); and b^x ≥ 1 for b ≥ 1 and x ≥ 0
      const Range base = (co_await n.args[0]);
      const Node &exponent = nodes_[n.args[1].value];
      const std::optional<std::uint64_t> k =
          exponent.op == XOp::number && exponent.number.is_integer() && exponent.number.sign() > 0
              ? exponent.number.numerator().as_natural_at_most(std::numeric_limits<std::uint64_t>::max())
              : std::nullopt;
      if (k.has_value()) {
        const auto raised = [&](const std::optional<Rational> &end) -> std::optional<Rational> {
          if (!end) {
            return std::nullopt;
          }
          Budget within = ctx_.budget();
          within.number_bits = std::min<std::uint64_t>(within.number_bits, kOpenBits);
          const std::expected<Rational, Error> power = math::pow(*end, *k, within);
          return power ? std::optional(*power) : std::nullopt;
        };
        if (*k % 2 == 1 || (base.lo && base.lo->sign() >= 0)) { // increasing there
          out = {.lo = raised(base.lo), .hi = raised(base.hi)};
        } else if (base.hi && base.hi->sign() <= 0) { // an even power below 0: decreasing
          out = {.lo = raised(base.hi), .hi = raised(base.lo)};
        } else if (base.lo || base.hi) { // an even power of a real base across 0 (a base with an end is real)
          out = {.lo = Rational(0), .hi = base.lo && base.hi ? raised(std::max(-*base.lo, *base.hi)) : std::nullopt};
        } // a base with no end may be complex ((2^n + i)² is 15 + 8i at n = 2): no range
      }
      if (!out.lo && base.lo && Rational(1) <= *base.lo && positive_form(n.args[1])) {
        out.lo = Rational(1);
      }
      break;
    }
    case XOp::abs: { // |x| ≥ x's distance from 0 where x has one sign; at most the farther end
      const Range r = (co_await n.args[0]);
      out.lo = r.lo && r.lo->sign() >= 0 ? *r.lo : r.hi && r.hi->sign() <= 0 ? -*r.hi : Rational(0);
      if (r.lo && r.hi) {
        out.hi = std::max(-*r.lo, *r.hi);
      }
      break;
    }
    case XOp::max: { // at least each item's least value; at most the greatest of their greatest
      bool bounded = true;
      for (const XId a : n.args) {
        const Range r = (co_await a);
        if (r.lo && (!out.lo || *out.lo < *r.lo)) {
          out.lo = r.lo;
        }
        bounded = bounded && r.hi.has_value();
        if (r.hi && (!out.hi || *out.hi < *r.hi)) {
          out.hi = r.hi;
        }
      }
      if (!bounded) {
        out.hi.reset();
      }
      break;
    }
    case XOp::tcount: // 1 or 0
    case XOp::rcount:
    case XOp::positive:
      out = {.lo = Rational(0), .hi = Rational(1)};
      break;
    case XOp::width: // counts and a modulus: at least 0
    case XOp::tz:
    case XOp::popcount:
    case XOp::found:
      out.lo = Rational(0);
      break;
    case XOp::pi: // between 3 and 4
      out = {.lo = Rational(3), .hi = Rational(4)};
      break;
    case XOp::log: { // increasing, 0 at 1: at least 0 from 1 on, at most 0 on (0, 1]
      const Range of = (co_await n.args[0]);
      if (of.lo && Rational(1) <= *of.lo) {
        out.lo = Rational(0);
      }
      if (of.lo && of.lo->sign() > 0 && of.hi && *of.hi <= Rational(1)) {
        out.hi = Rational(0);
      }
      break;
    }
    case XOp::sqrt: { // of a value at least 0: at least 0, at least 1 from 1 on, at most 1 up to 1
      const Range of = (co_await n.args[0]);
      if (of.lo && of.lo->sign() >= 0) {
        out.lo = Rational(Rational(1) <= *of.lo ? 1 : 0);
        if (of.hi && *of.hi <= Rational(1)) {
          out.hi = Rational(1);
        }
      }
      break;
    }
    case XOp::exp: { // of a real value: above 0, at least 1 from 0 on, at most 1 up to 0
      const Range of = (co_await n.args[0]);
      if (of.lo) {
        out.lo = Rational(of.lo->sign() >= 0 ? 1 : 0);
      }
      if (of.hi) {
        out.lo = out.lo ? out.lo : std::optional(Rational(0));
        if (of.hi->sign() <= 0) {
          out.hi = Rational(1);
        }
      }
      break;
    }
    case XOp::scalar: // another operation: no range by its form
    case XOp::root:
    case XOp::quotient:
    case XOp::acos:
    case XOp::atan:
    case XOp::cos:
    case XOp::sin:
    case XOp::conj:
    case XOp::arg:
    case XOp::mod:
    case XOp::call:
    case XOp::algebraic:
      break;
    }
    if (refusedLeast_ == refusedBefore) {
      rangeMemo_.emplace(value.value, out);
    }
    co_return out;
  });
}

bool ExactExprs::at_least_one(XId m) const {
  // at every point, so a remainder lies in [0, m): bounded_below is only eventually (n − 5; mod(1, n − 5) is −1 at
  // n = 3)
  const std::optional<Rational> least = range_by_form(m).lo;
  return least && *least >= Rational(1);
}

XId ExactExprs::positive_on_domain(XId e) {
  if (at_least_one(e)) {
    return number(Rational(1));
  }
  if (const std::optional<Rational> greatest = range_by_form(e).hi; greatest && *greatest < Rational(1)) {
    return number(Rational(0));
  }
  return positive(e);
}

bool ExactExprs::positive_form(XId c) const {
  // by the form only (no decider: a refusal would stick outside any scope): a size nondecreasing and at
  // least 0 at the domain's minima, an exponent real as a number or a size, a modulus bounded below
  struct ByForm {
    const ExactExprs &x;
    [[nodiscard]] bool size(PolyId p) const { return x.positive_size(p); }
    [[nodiscard]] bool real(XId e) const {
      const XOp op = x.node(e).op;
      return op == XOp::number || op == XOp::size;
    }
    [[nodiscard]] bool modulus(XId m) const { return x.at_least_one(m); }
    [[nodiscard]] static detail::NoBudgetCuts cuts() { return {}; }
  } oracles{*this};
  std::map<std::uint32_t, bool> memo;
  return detail::nonnegative_walk(*this, c, memo, oracles);
}

} // namespace marble::math
