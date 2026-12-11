// The stars' Pauli algebra: strings multiplied qubit by qubit, and a Majorana product computed on a short string of
// its gates' positions and the Z runs between them, so its counts come out as forms in L.

#include <algorithm>
#include <tuple>

#include "Construct/StarsPauli.h"
#include "marble/math/Sorting.h"

namespace marble::construct {

Pauli majorana(std::uint64_t modes, std::uint64_t m, bool isY) {
  Pauli p{.ops = std::vector<std::uint8_t>(modes, 0), .phase = 0};
  std::fill_n(p.ops.begin(), m, std::uint8_t{3});
  p.ops[m] = isY ? 2 : 1;
  return p;
}

// per qubit XY = iZ, YZ = iX, ZX = iY, the reverses −i
Pauli times(const Pauli &a, const Pauli &b) {
  Pauli out{.ops = a.ops, .phase = a.phase + b.phase};
  for (std::size_t k = 0; k < a.ops.size(); ++k) {
    const std::uint8_t p = a.ops[k];
    const std::uint8_t q = b.ops[k];
    if (q == 0) {
      continue;
    }
    if (p == 0 || p == q) {
      out.ops[k] = p == 0 ? q : 0;
      continue;
    }
    out.ops[k] = static_cast<std::uint8_t>(6 - p - q); // the third
    out.phase += (q - p + 3) % 3 == 1 ? 1 : 3;         // cyclic (X → Y → Z): +i, else −i
  }
  out.phase = ((out.phase % 4) + 4) % 4;
  return out;
}

math::XId Form::at(math::ExactExprs &x, math::XId L) const {
  const auto n = [&](std::int64_t v) { return x.number(math::Rational(v)); };
  return x.add(std::vector<math::XId>{x.mul(n(a), x.mul(L, L)), x.mul(n(b), L), n(c)});
}

Product product(const std::vector<GateWithEarlierQubitSignInWindow> &gates) {
  using Position = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>;
  std::vector<Position> at;
  at.reserve(gates.size());
  for (const GateWithEarlierQubitSignInWindow &gate : gates) {
    at.emplace_back(gate.lane, gate.x, gate.y);
  }
  marble::sort(at);
  const auto [last, end] = std::ranges::unique(at);
  at.erase(last, end);
  // slot 2i the run below position i (above position i − 1), slot 2i + 1 position i
  Pauli p{.ops = std::vector<std::uint8_t>(2 * at.size(), 0), .phase = 0};
  for (const GateWithEarlierQubitSignInWindow &gate : gates) {
    const auto i =
        static_cast<std::uint64_t>(std::ranges::lower_bound(at, Position{gate.lane, gate.x, gate.y}) - at.begin());
    p = times(p, majorana(p.ops.size(), (2 * i) + 1, gate.isY));
  }
  Product out{.xs = 0, .ys = 0, .zs = {}, .phase = p.phase};
  const auto form = [](const Position &q) {
    return Form{.a = static_cast<std::int64_t>(std::get<0>(q)),
                .b = static_cast<std::int64_t>(std::get<1>(q)),
                .c = static_cast<std::int64_t>(std::get<2>(q))};
  };
  for (std::size_t i = 0; i < at.size(); ++i) {
    if (p.ops[2 * i] == 3) { // the run's modes: below position 0, or between positions i − 1 and i
      const Form hi = form(at[i]);
      const Form lo = i == 0 ? Form{.a = 0, .b = 0, .c = -1} : form(at[i - 1]);
      out.zs.a += hi.a - lo.a;
      out.zs.b += hi.b - lo.b;
      out.zs.c += hi.c - lo.c - 1;
    }
    const std::uint8_t op = p.ops[(2 * i) + 1];
    out.xs += op == 1 ? 1 : 0;
    out.ys += op == 2 ? 1 : 0;
    out.zs.c += op == 3 ? 1 : 0;
  }
  return out;
}

} // namespace marble::construct
