// The Walsh terms of a weight's monomials, like terms added. A monomial a·F₁·F₂ with F = c0 + u·W (W the window's sum
// Σ_b r^b z) is a·c0·c0′ + a·c0′·u·W₁ + a·c0·u′·W₂ + a·u·u′·W₁W₂: a constant, a single term of each window, and their
// pair. The constants of all monomials merge into one, and the singles and pairs of one window (or pair of windows)
// form one family whose coefficients add. The terms of a cycle (one bit at k + o modulo the extent, over every k) are
// the same Z's whatever the offset o, and a pair of them depends only on its distance, so in Σ_k x_k(1 − x_(k+1)) the
// singles cancel.

#include "marble/Support/Check.h"
#include <algorithm>
#include <cstdlib>

#include <ankerl/unordered_dense.h>

#include "Construct/WalshSumGroups.h"

namespace marble::construct {
namespace {

using math::PolyId;
using math::XId;

// The offset of a window that is one bit at k + o modulo the extent over every k, 0 ≤ o < extent decided; nullopt
// where it is not one.
mlir::FailureOr<std::optional<PolyId>> cycleOffset(WalshChecker &checker, const ReadForm &f, PolyId extent) {
  using Out = std::optional<PolyId>;
  if (!checker.is(f.n, 1) || !checker.is(f.step, 1)) {
    return Out();
  }
  if (!f.modulus) {
    return checker.is(f.start, 0) ? Out(f.start) : Out();
  }
  if (*f.modulus != extent) {
    return Out();
  }
  math::Context &ctx = checker.context().queries.context();
  std::optional<PolyId> room = checker.context().queries.answered(ctx.sub(extent, f.start));
  mlir::FailureOr<bool> low = checker.atLeast(f.start, 0);
  if (!room || mlir::failed(low)) {
    return mlir::failure();
  }
  MARBLE_CHECK(high, checker.atLeast(*room, 1));
  return *low && *high ? Out(f.start) : Out();
}

ReadForm window(MatchContext &cx, const ReadForm &f) {
  math::ExactExprs &x = cx.exact;
  return ReadForm{.c0 = x.number(math::Rational(0)),
                  .u = x.number(math::Rational(1)),
                  .doubling = f.doubling,
                  .n = f.n,
                  .start = f.start,
                  .step = f.step,
                  .modulus = f.modulus};
}

// A term's key: its pure windows, and whether they are a cycle's (every window one bit at k + o modulo the extent
// over every k), whose offsets are taken out: one cycle at 0; two at 0 and their distance.
struct Key {
  std::vector<ReadForm> windows;
  bool cycle = false;
};

mlir::FailureOr<Key> canonical(WalshChecker &checker, std::vector<ReadForm> windows, PolyId extent, bool family) {
  if (!family || windows.empty() || windows.size() > 2) {
    return Key{.windows = std::move(windows), .cycle = false};
  }
  MatchContext &cx = checker.context();
  math::Context &ctx = cx.queries.context();
  std::vector<PolyId> offsets;
  for (const ReadForm &f : windows) {
    MARBLE_CHECK(o, cycleOffset(checker, f, extent));
    if (!o->has_value()) {
      return Key{.windows = std::move(windows), .cycle = false};
    }
    offsets.push_back(**o);
  }
  for (ReadForm &f : windows) {
    f.start = checker.number(0);
    f.modulus.reset();
  }
  if (windows.size() == 2 && offsets[0] != offsets[1]) { // the distance, from the first to the second
    std::optional<PolyId> d = cx.queries.answered(ctx.sub(offsets[1], offsets[0]));
    mlir::FailureOr<bool> up = d ? checker.atLeast(*d, 0) : mlir::FailureOr<bool>(mlir::failure());
    if (!d || mlir::failed(up)) {
      return mlir::failure();
    }
    std::optional<PolyId> around = *up ? d : cx.queries.answered(ctx.add(*d, extent));
    if (!around) {
      return mlir::failure();
    }
    windows[1].start = *around;
    windows[1].modulus = extent;
  }
  return Key{.windows = std::move(windows), .cycle = true};
}

// Whether two terms' keys are the same Walsh terms: the same windows, a pair in either order, or two cycles' pairs at
// distances d and extent − d, which are one family over the ring (Σ_k z_k z_(k+d) = Σ_k z_k z_(k−d)). The mirror holds
// for cycles only: two pairs that are not cycles' are different terms, with a modulus or without, and merging them
// would wrongly add their coefficients.
bool sameWindows(const WalshChecker &checker, const Key &a, const Key &b, std::optional<PolyId> extent) {
  const std::vector<ReadForm> &x = a.windows;
  const std::vector<ReadForm> &y = b.windows;
  if (x == y || (x.size() == 2 && y.size() == 2 && x[0] == y[1] && x[1] == y[0])) {
    return true;
  }
  if (!a.cycle || !b.cycle || !extent || x.size() != 2 || y.size() != 2 || !(x[0] == y[0]) || x[1].modulus != extent ||
      y[1].modulus != extent || x[1].n != y[1].n || x[1].step != y[1].step || x[1].doubling != y[1].doubling) {
    return false;
  }
  math::Context &ctx = checker.context().queries.context();
  std::optional<PolyId> mirror = checker.context().queries.answered(ctx.sub(*extent, y[1].start));
  return mirror && *mirror == x[1].start;
}

} // namespace

std::size_t formsHash(const std::vector<ReadForm> &forms, const std::optional<PolyId> &extent) {
  const std::hash<std::uint64_t> hash;
  std::size_t h = extent ? hash(std::uint64_t{extent->value()} + 1) : 0;
  for (const ReadForm &f : forms) { // summed: the forms in either order
    h += hash((std::uint64_t{f.n.value()} << 32U) ^ f.step.value()) ^
         hash((std::uint64_t{f.c0.value} << 32U) ^ f.u.value) ^ static_cast<std::size_t>(f.doubling);
  }
  return h;
}

std::vector<Mono> likeTerms(math::ExactExprs &x, const std::vector<Mono> &monos) {
  std::vector<Mono> out;
  ankerl::unordered_dense::map<std::size_t, std::vector<std::size_t>> at; // by formsHash: the places in `out`
  for (const Mono &m : monos) {
    std::vector<std::size_t> &places = at[formsHash(m.forms, m.extent)];
    const auto like = std::ranges::find_if(places, [&](std::size_t place) {
      const Mono &o = out[place];
      return o.extent == m.extent && (o.forms == m.forms || (o.forms.size() == 2 && m.forms.size() == 2 &&
                                                             o.forms[0] == m.forms[1] && o.forms[1] == m.forms[0]));
    });
    if (like == places.end()) {
      places.push_back(out.size());
      out.push_back(m);
    } else {
      out[*like].coef = x.add(out[*like].coef, m.coef);
    }
  }
  return out;
}

mlir::FailureOr<std::vector<Mono>> expandWalsh(WalshChecker &checker, const std::vector<Mono> &monos) {
  MatchContext &cx = checker.context();
  math::ExactExprs &x = cx.exact;
  const XId one = x.number(math::Rational(1));
  Mono constant{.coef = x.number(math::Rational(0)), .forms = {}, .extent = std::nullopt};
  std::vector<Mono> families;
  std::vector<Key> keys;                                                  // each family's
  ankerl::unordered_dense::map<std::size_t, std::vector<std::size_t>> at; // by formsHash: the places in `families`
  const auto add = [&](std::optional<PolyId> extent, std::vector<ReadForm> windows, XId coef) -> mlir::LogicalResult {
    mlir::FailureOr<Key> key =
        canonical(checker, std::move(windows), extent.value_or(checker.number(1)), extent.has_value());
    MARBLE_CHECK_OK(key);
    std::vector<std::size_t> &places = at[formsHash(key->windows, extent)];
    const auto like = std::ranges::find_if(places, [&](std::size_t place) {
      return families[place].extent == extent && sameWindows(checker, keys[place], *key, extent);
    });
    if (like == places.end()) {
      places.push_back(families.size());
      families.push_back(Mono{.coef = coef, .forms = key->windows, .extent = extent});
      keys.push_back(*std::move(key));
    } else {
      families[*like].coef = x.add(families[*like].coef, coef);
    }
    return mlir::success();
  };
  for (const Mono &m : monos) {
    const XId copies = m.extent ? x.size(*m.extent) : one;
    XId c0 = one; // the product of the forms' constants
    for (const ReadForm &f : m.forms) {
      c0 = x.mul(c0, f.c0);
    }
    constant.coef = x.add(constant.coef, x.mul(std::vector<XId>{m.coef, copies, c0}));
    if (m.forms.size() == 1) {
      MARBLE_CHECK_OK(add(m.extent, {window(cx, m.forms[0])}, x.mul(m.coef, m.forms[0].u)));
    } else if (m.forms.size() == 2) {
      const ReadForm &a = m.forms[0];
      const ReadForm &b = m.forms[1];
      if (mlir::failed(add(m.extent, {window(cx, a)}, x.mul(std::vector<XId>{m.coef, b.c0, a.u}))) ||
          mlir::failed(add(m.extent, {window(cx, b)}, x.mul(std::vector<XId>{m.coef, a.c0, b.u}))) ||
          mlir::failed(add(m.extent, {window(cx, a), window(cx, b)}, x.mul(std::vector<XId>{m.coef, a.u, b.u})))) {
        return mlir::failure();
      }
    }
  }
  std::vector<Mono> out{constant};
  out.insert(out.end(), families.begin(), families.end());
  return out;
}

} // namespace marble::construct
