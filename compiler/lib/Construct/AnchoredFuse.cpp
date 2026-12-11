// Fuses earlier-qubit signs (Anchored.h; physicists: Jordan–Wigner strings): adjacent factors of a monomial whose
// anchors are a constant apart become one local operator, so their signs cancel down to Z's on a bounded window
// (S_(<a)·S_(<b) = Z^[a, b)), and moves a sign out of a factor whose gates are all at or above it.

#include <array>
#include <bit>
#include <limits>
#include <set>

#include "Construct/Anchored.h"
#include "Construct/AnchoredWindow.h"

namespace marble::construct {

using math::XId;

namespace {

using Matrix = std::vector<std::vector<XId>>;

// Offsets farther than this from the first anchor are no window: the fused window has fewer qubits than a word's bits
// (windowFits), and its qubits include every one between its lowest and its highest.
constexpr std::int64_t kFarthest = std::numeric_limits<std::uint64_t>::digits;

// Where the anchors of two factors are, as offsets from the first anchor: the gates' of each, and the earlier-qubit
// sign's of each (the qubit below which its Z's act).
struct Placement {
  const Anchor *first = nullptr;
  std::array<std::vector<std::int64_t>, 2> gates;
  std::array<std::optional<std::int64_t>, 2> earlierQubitSign;
  std::int64_t low = 0;
  std::int64_t high = 0;
};

class Fuser {
public:
  explicit Fuser(MatchContext &cx) : cx_(cx), x_(cx.exact) {}

  // The fusion of a and b (a first), none where they do not fuse.
  std::optional<Local> fuse(const Local &a, const Local &b) {
    const std::optional<Placement> at = place(a, b);
    if (!at) {
      return std::nullopt;
    }
    // the window's qubits: the gates' anchors and the ranges [lowest, sign's anchor)
    std::set<std::int64_t> qubits;
    for (std::size_t f = 0; f < 2; ++f) {
      qubits.insert(at->gates[f].begin(), at->gates[f].end());
      for (std::int64_t o = at->low; at->earlierQubitSign[f] && o < *at->earlierQubitSign[f]; ++o) {
        qubits.insert(o);
      }
    }
    if (qubits.empty() || !windowFits(qubits.size(), cx_)) {
      return std::nullopt;
    }
    math::Context &ctx = cx_.queries.context();
    const std::optional<math::PolyId> origin =
        cx_.queries.answered(ctx.add(at->first->base, ctx.constant(math::Rational(at->low))));
    if (!origin) {
      return std::nullopt;
    }
    std::vector<Anchor> into;
    for (const std::int64_t o : qubits) {
      const std::optional<math::PolyId> base =
          cx_.queries.answered(ctx.add(*origin, ctx.constant(math::Rational(o - at->low))));
      if (!base) {
        return std::nullopt;
      }
      into.push_back(Anchor{.base = *base, .digits = at->first->digits, .stride = at->first->stride});
    }
    const XId zero = x_.number(math::Rational(0));
    // each earlier-qubit sign as a range of Z in front of its factor's gates: S_(<a) = S_(<q)·Z^[q, a), the S_(<q) of
    // an even number of signs cancelling. The range is below every gate of the factor (place), so it commutes with
    // them, and it stands on whichever side the sign does.
    const auto zRangeOfSign = [&](std::size_t f) {
      std::uint64_t mask = 0;
      for (std::int64_t o = at->low; at->earlierQubitSign[f] && o < *at->earlierQubitSign[f]; ++o) {
        mask |= std::uint64_t{1} << static_cast<unsigned>(std::distance(qubits.begin(), qubits.find(o)));
      }
      const std::uint64_t size = std::uint64_t{1} << into.size();
      Matrix m(size, std::vector<XId>(size, zero));
      for (std::uint64_t r = 0; r < size; ++r) {
        m[r][r] = x_.number(math::Rational(std::popcount(r & mask) % 2 == 0 ? 1 : -1));
      }
      return m;
    };
    const Matrix first = embedWindow(a.core, a.anchors, into, zero);
    const Matrix second = embedWindow(b.core, b.anchors, into, zero);
    if (first.empty() || second.empty()) {
      return std::nullopt;
    }
    const Matrix product =
        windowProduct(x_, windowProduct(x_, zRangeOfSign(0), first), windowProduct(x_, zRangeOfSign(1), second));
    Local out{.anchors = into, .core = product, .earlierQubitSign = std::nullopt};
    if (a.earlierQubitSign.has_value() != b.earlierQubitSign.has_value()) { // one sign left: S_(<q), at the lowest base
      out.earlierQubitSign = Anchor{.base = *origin, .digits = at->first->digits, .stride = at->first->stride};
    }
    return out;
  }

private:
  // The offsets of the anchors of a and b from the first: none unless all have equal digits and stride, bases a
  // constant apart that is within kFarthest, and no gate of a factor below its own earlier-qubit sign. The Z's of a
  // sign are moved past the factor's gates only if none of them stands in the range (a gate at or above the sign's
  // anchor, as a Jordan–Wigner operator's own: its sign stops below it).
  std::optional<Placement> place(const Local &a, const Local &b) {
    Placement out;
    out.first = a.anchors.empty() ? (a.earlierQubitSign ? &*a.earlierQubitSign : nullptr) : &a.anchors.front();
    if (out.first == nullptr) {
      return std::nullopt;
    }
    const auto offsetOf = [&](const Anchor &x) -> std::optional<std::int64_t> {
      if (x.digits != out.first->digits || x.stride != out.first->stride) {
        return std::nullopt;
      }
      math::Context &ctx = cx_.queries.context();
      const std::expected<math::PolyId, math::Error> gap = ctx.sub(x.base, out.first->base);
      const std::optional<math::Rational> v = gap ? ctx.constant_value(*gap) : std::nullopt;
      const std::optional<std::int64_t> d = v && v->is_integer() ? v->numerator().as_int64_safe_to_add() : std::nullopt;
      return d && *d > -kFarthest && *d < kFarthest ? d : std::nullopt;
    };
    const std::array<const Local *, 2> factors = {&a, &b};
    for (std::size_t f = 0; f < 2; ++f) {
      for (const Anchor &x : factors[f]->anchors) {
        const std::optional<std::int64_t> o = offsetOf(x);
        if (!o) {
          return std::nullopt;
        }
        out.gates[f].push_back(*o);
      }
      if (factors[f]->earlierQubitSign) {
        out.earlierQubitSign[f] = offsetOf(*factors[f]->earlierQubitSign);
        if (!out.earlierQubitSign[f] ||
            std::ranges::any_of(out.gates[f], [&](std::int64_t o) { return o < *out.earlierQubitSign[f]; })) {
          return std::nullopt;
        }
      }
    }
    out.low = std::numeric_limits<std::int64_t>::max();
    out.high = std::numeric_limits<std::int64_t>::min();
    for (std::size_t f = 0; f < 2; ++f) {
      for (const std::int64_t o : out.gates[f]) {
        out.low = std::min(out.low, o);
        out.high = std::max(out.high, o);
      }
      if (out.earlierQubitSign[f]) {
        out.low = std::min(out.low, *out.earlierQubitSign[f]);
        out.high = std::max(out.high, *out.earlierQubitSign[f]);
      }
    }
    return out.high - out.low < kFarthest ? std::optional(std::move(out)) : std::nullopt;
  }

  MatchContext &cx_;
  math::ExactExprs &x_;
};

} // namespace

void fuseEarlierQubitSigns(MatchContext &cx, Monomial &m) {
  Fuser fuser(cx);
  std::vector<Factor> out;
  for (Factor &f : m.factors) {
    if (!out.empty() && std::holds_alternative<Local>(out.back()) && std::holds_alternative<Local>(f)) {
      const Local &previous = std::get<Local>(out.back());
      const Local &next = std::get<Local>(f);
      // only where an earlier-qubit sign is to cancel or move: plain gates stay as they are
      if (previous.earlierQubitSign || next.earlierQubitSign) {
        if (std::optional<Local> fused = fuser.fuse(previous, next)) {
          out.back() = *std::move(fused);
          continue;
        }
      }
    }
    out.push_back(std::move(f));
  }
  m.factors = std::move(out);
}

void separateEarlierQubitSigns(MatchContext &cx, Monomial &m) {
  math::Context &ctx = cx.queries.context();
  // a gate at or above the sign's anchor at every index: the same anchor, or the same digits and stride and a base a
  // constant at least 0 above
  const auto atOrAbove = [&](const Anchor &gate, const Anchor &sign) {
    if (gate == sign) {
      return true;
    }
    if (gate.digits != sign.digits || gate.stride != sign.stride) {
      return false;
    }
    const std::expected<math::PolyId, math::Error> gap = ctx.sub(gate.base, sign.base);
    const std::optional<math::Rational> v = gap ? ctx.constant_value(*gap) : std::nullopt;
    return v.has_value() && v->sign() >= 0;
  };
  std::vector<Factor> out;
  out.reserve(m.factors.size());
  for (Factor &f : m.factors) {
    auto *local = std::get_if<Local>(&f);
    if (local != nullptr && local->earlierQubitSign &&
        std::ranges::all_of(local->anchors, [&](const Anchor &g) { return atOrAbove(g, *local->earlierQubitSign); })) {
      out.emplace_back(Tail{.anchor = *local->earlierQubitSign, .coef = cx.exact.number(math::Rational(1))});
      local->earlierQubitSign.reset();
    }
    out.push_back(std::move(f));
  }
  m.factors = std::move(out);
}

} // namespace marble::construct
