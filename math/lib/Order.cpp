// The canonical order: structural, never by id, so it does not depend on the order in which values were made. "Less"
// means "comes first".

#include <algorithm>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "Monomials.h"
#include "Store.h"
#include "marble/math/Faults.h"
#include "marble/math/TraversalFrame.h"

namespace marble::math {
namespace {

std::strong_ordering from_memo(std::int8_t value) {
  return value < 0 ? std::strong_ordering::less
                   : (value > 0 ? std::strong_ordering::greater : std::strong_ordering::equal);
}

std::int8_t to_memo(std::strong_ordering order) {
  return order < 0 ? std::int8_t{-1} : (order > 0 ? std::int8_t{1} : std::int8_t{0});
}

// Variables by name, bound ones (de Bruijn indices "1", "2", ...) by their number, before free ones. Compared as
// numbers rather than strings ("9" before "10"), the indices keep their order under re-indexing, so re-indexing keeps
// every order it touches.
std::strong_ordering compare_var_names(std::string_view a, std::string_view b) {
  const auto bound = [](std::string_view name) { return !name.empty() && name.front() >= '0' && name.front() <= '9'; };
  if (bound(a) && bound(b) && a.size() != b.size()) {
    return a.size() <=> b.size(); // decimals without leading zeros: the shorter is the smaller
  }
  return a <=> b; // digits come before letters
}

// Two symbols of one kind, by what is not an argument: equal where their arguments decide (a power's exponent, an
// operation's operands), which `arguments` says.
std::strong_ordering compare_same_kind_heads(const Symbol &a, const Symbol &b, bool &arguments) {
  arguments = false;
  switch (a.kind) {
  case SymbolKind::param:
    return a.name <=> b.name;
  case SymbolKind::var:
    if (const std::strong_ordering order = compare_var_names(a.name, b.name); order != 0) {
      return order;
    }
    return a.path <=> b.path;
  case SymbolKind::power: {
    const bool a_prime = a.name.empty();
    const bool b_prime = b.name.empty();
    if (a_prime != b_prime) {
      return a_prime ? std::strong_ordering::less : std::strong_ordering::greater; // prime bases first
    }
    if (const std::strong_ordering order = a_prime ? a.prime <=> b.prime : a.name <=> b.name; order != 0) {
      return order;
    }
    arguments = true; // then the exponent
    return std::strong_ordering::equal;
  }
  case SymbolKind::opaque:
    if (const std::strong_ordering order = name(a.op) <=> name(b.op); order != 0) {
      return order;
    }
    if (const std::strong_ordering order = a.name <=> b.name; order != 0) { // the table, for lookups
      return order;
    }
    arguments = true;
    return std::strong_ordering::equal;
  }
  return std::strong_ordering::equal; // a value outside the enumerators
}

// The canonical order of polynomials, monomials and symbols on one explicit stack (TraversalFrame.h): a symbol's
// arguments are polynomials, which hold symbols, as deeply as values nest (Store.h: kMaxDepth), so no comparison
// recurses natively. A pair of one id, a pair the memos hold, monomials of different degrees and symbols decided
// before their arguments are known without a frame (ChildRequest).
class Order {
public:
  using Step = Traversal<std::strong_ordering>;

  explicit Order(const Context &ctx) : ctx_(ctx) {}

  auto polys(PolyId a, PolyId b) {
    std::optional<std::strong_ordering> known;
    if (a == b) {
      known = std::strong_ordering::equal;
    } else if (const auto found = ctx_.store().poly_order_memo.find(detail::pair_key(a.value(), b.value()));
               found != ctx_.store().poly_order_memo.end()) {
      known = from_memo(found->second);
    }
    return ChildRequest{.known = known, .make = [this, a, b] { return polysStep(a, b); }, .take = std::identity{}};
  }

  auto monomials(MonomialId a, MonomialId b) {
    std::optional<std::strong_ordering> known;
    const Context::Store::MonomialEntry &x = ctx_.store().monomials[a.value()];
    const Context::Store::MonomialEntry &y = ctx_.store().monomials[b.value()];
    if (a == b) {
      known = std::strong_ordering::equal;
    } else if (x.degree != y.degree && !fault_on(Fault::order_lex)) {
      known = x.degree > y.degree ? std::strong_ordering::less : std::strong_ordering::greater;
    }
    return ChildRequest{.known = known, .make = [this, a, b] { return monomialsStep(a, b); }, .take = std::identity{}};
  }

  // A symbol pair decided before its arguments is memoized here, as its comparison was.
  auto symbols(SymbolId a, SymbolId b) {
    std::optional<std::strong_ordering> known;
    const std::uint64_t key = detail::pair_key(a.value(), b.value());
    if (a == b) {
      known = std::strong_ordering::equal;
    } else if (const auto found = ctx_.store().symbol_order_memo.find(key);
               found != ctx_.store().symbol_order_memo.end()) {
      known = from_memo(found->second);
    } else {
      const Symbol &x = ctx_.data(a);
      const Symbol &y = ctx_.data(b);
      std::strong_ordering order = x.kind <=> y.kind;
      bool arguments = false;
      if (order == 0) {
        order = compare_same_kind_heads(x, y, arguments);
      }
      if (!arguments) {
        ctx_.store().symbol_order_memo.memoize(key, to_memo(order));
        known = order;
      }
    }
    return ChildRequest{.known = known, .make = [this, a, b] { return argumentsStep(a, b); }, .take = std::identity{}};
  }

private:
  // Term by term: first the monomials, then the coefficients (ascending); a proper prefix comes first.
  Step polysStep(PolyId a, PolyId b) {
    const std::span<const Term> x = ctx_.terms(a);
    const std::span<const Term> y = ctx_.terms(b);
    std::strong_ordering order = std::strong_ordering::equal;
    const std::size_t n = std::min(x.size(), y.size());
    for (std::size_t i = 0; i < n && order == 0; ++i) {
      order = co_await monomials(x[i].monomial, y[i].monomial);
      if (order == 0) {
        order = x[i].coefficient <=> y[i].coefficient;
      }
    }
    if (order == 0) {
      order = x.size() <=> y.size();
    }
    ctx_.store().poly_order_memo.memoize(detail::pair_key(a.value(), b.value()), to_memo(order));
    co_return order;
  }

  // Graded lexicographic: higher total degree first; at equal degree, scan the symbols in ascending order, and at the
  // first one whose exponents differ, the larger exponent comes first. The empty monomial comes last.
  Step monomialsStep(MonomialId a, MonomialId b) {
    const Context::Store::MonomialEntry &x = ctx_.store().monomials[a.value()];
    const Context::Store::MonomialEntry &y = ctx_.store().monomials[b.value()];
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < x.factors.size() && j < y.factors.size()) {
      const std::strong_ordering order = co_await symbols(x.factors[i].symbol, y.factors[j].symbol);
      if (order < 0) {
        co_return std::strong_ordering::less; // a has the smaller symbol, which b lacks: a's exponent is larger
      }
      if (order > 0) {
        co_return std::strong_ordering::greater;
      }
      if (x.factors[i].exponent != y.factors[j].exponent) {
        co_return x.factors[i].exponent > y.factors[j].exponent ? std::strong_ordering::less
                                                                : std::strong_ordering::greater;
      }
      ++i;
      ++j;
    }
    if (i < x.factors.size()) {
      co_return std::strong_ordering::less;
    }
    if (j < y.factors.size()) {
      co_return std::strong_ordering::greater;
    }
    co_return std::strong_ordering::equal;
  }

  // Two symbols whose heads are equal (symbols()): by their arguments, a proper prefix first.
  Step argumentsStep(SymbolId a, SymbolId b) {
    const auto &x = ctx_.data(a).args; // a comparison makes no symbol: they stay where they are
    const auto &y = ctx_.data(b).args;
    std::strong_ordering order = std::strong_ordering::equal;
    const std::size_t n = std::min(x.size(), y.size());
    for (std::size_t i = 0; i < n && order == 0; ++i) {
      order = co_await polys(x[i], y[i]);
    }
    if (order == 0) {
      order = x.size() <=> y.size();
    }
    ctx_.store().symbol_order_memo.memoize(detail::pair_key(a.value(), b.value()), to_memo(order));
    co_return order;
  }

  const Context &ctx_;
};

} // namespace

std::strong_ordering Context::compare(SymbolId a, SymbolId b) const {
  Order order(*this);
  return answerOf(order.symbols(a, b));
}

namespace detail {

std::strong_ordering compare_monomials(const Context &ctx, MonomialId a, MonomialId b) {
  Order order(ctx);
  return answerOf(order.monomials(a, b));
}

} // namespace detail

std::strong_ordering Context::compare(PolyId a, PolyId b) const {
  Order order(*this);
  return answerOf(order.polys(a, b));
}

} // namespace marble::math
