// The words route's one-qubit gates as exact matrices (AnchoredGates.h).

#include "Construct/AnchoredGates.h"

namespace marble::construct {

using circuit::Mono;
using math::XId;

Gate2 MonomialGates::matrix(Mono g) const {
  const XId i = x_.imag();
  switch (g) {
  case Mono::X:
    return {{{n(0), n(1)}, {n(1), n(0)}}};
  case Mono::Y:
    return {{{n(0), x_.neg(i)}, {i, n(0)}}};
  case Mono::Z:
    return {{{n(1), n(0)}, {n(0), n(-1)}}};
  case Mono::S:
    return {{{n(1), n(0)}, {n(0), i}}};
  case Mono::Sd:
    return {{{n(1), n(0)}, {n(0), x_.neg(i)}}};
  case Mono::I:
    break;
  }
  return {{{n(1), n(0)}, {n(0), n(1)}}};
}

Gate2 MonomialGates::product(const Gate2 &a, const Gate2 &b) const {
  Gate2 out{};
  for (std::size_t r = 0; r < 2; ++r) {
    for (std::size_t c = 0; c < 2; ++c) {
      out[r][c] = x_.add(x_.mul(a[r][0], b[0][c]), x_.mul(a[r][1], b[1][c]));
    }
  }
  return out;
}

// s the ratio of the entries of M and G at G's first entry that is not 0, every entry of M equal to s times G's
std::optional<std::pair<XId, Mono>> MonomialGates::classify(const Gate2 &m) const {
  for (const Mono g : {Mono::I, Mono::X, Mono::Y, Mono::Z, Mono::S, Mono::Sd}) {
    const Gate2 want = matrix(g);
    const std::size_t at =
        x_.is_zero(want[0][0]) == math::Truth::no ? 0 : (x_.is_zero(want[0][1]) == math::Truth::no ? 1 : 2);
    const std::size_t r = at == 2 ? 1 : 0;
    const std::size_t c = at == 2 ? 0 : at;
    const XId scalar = x_.quotient(m[r][c], want[r][c]);
    if (x_.is_zero(scalar) != math::Truth::no) {
      continue;
    }
    bool all = true;
    for (std::size_t i = 0; i < 2 && all; ++i) {
      for (std::size_t j = 0; j < 2 && all; ++j) {
        all = x_.equals(m[i][j], x_.mul(scalar, want[i][j])) == math::Truth::yes;
      }
    }
    if (all) {
      return std::pair{scalar, g};
    }
  }
  return std::nullopt;
}

void MonomialGates::normalize(const Gate2 &m, std::vector<Mono> &gates, XId &coef) const {
  if (gates.size() < 2) {
    return;
  }
  // The product as one gate, or X and a diagonal in either order (an anti-diagonal m is both X·diag(m10, m01) and
  // diag(m01, m10)·X): the first of these with no phase (a phase costs the word a gate), else the one gate, else the
  // diagonal then X. None adds a controlled S or a gate to the one gate where there is one.
  std::vector<std::pair<XId, std::vector<Mono>>> forms;
  if (const std::optional<std::pair<XId, Mono>> single = classify(m)) {
    forms.emplace_back(single->first, std::vector<Mono>{single->second});
  }
  if (x_.is_zero(m[0][0]) == math::Truth::yes) {
    for (const bool xFirst : {true, false}) {
      const Gate2 d = xFirst ? Gate2{{{m[0][1], n(0)}, {n(0), m[1][0]}}} : Gate2{{{m[1][0], n(0)}, {n(0), m[0][1]}}};
      if (const std::optional<std::pair<XId, Mono>> diag = classify(d); diag && diag->second != Mono::I) {
        forms.emplace_back(diag->first, xFirst ? std::vector<Mono>{Mono::X, diag->second}
                                               : std::vector<Mono>{diag->second, Mono::X});
      }
    }
  }
  if (forms.empty()) {
    return; // not reached: every product of the gates is phase·X^a·diag(1, i^b); the gates kept as they are
  }
  const XId one = n(1);
  const auto phaseless =
      std::ranges::find_if(forms, [&](const auto &f) { return x_.equals(f.first, one) == math::Truth::yes; });
  const auto &chosen =
      phaseless != forms.end() ? *phaseless : (forms.front().second.size() == 1 ? forms.front() : forms.back());
  coef = x_.mul(coef, chosen.first);
  gates = chosen.second;
}

} // namespace marble::construct
