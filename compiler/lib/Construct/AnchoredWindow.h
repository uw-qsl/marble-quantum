#pragma once

// An operator on the qubits at a few anchors, taken to a window of more (Anchored.h): the dense route's entries are
// exact expressions, the reindexing's estimate in doubles.

#include <algorithm>
#include <limits>
#include <vector>

#include "Construct/Anchored.h"
#include "marble/math/ExactExpr.h"

namespace marble::construct {

// Whether a window of c qubits fits: its 2^c × 2^c matrix within `budget`'s nodes, c below half a 64-bit word first so
// that 2^c and its square are 64-bit (at c = 32 the square wraps to 0).
inline bool windowFits(std::size_t c, const MatchContext &cx) {
  return cx.permitsWidth(c, (std::numeric_limits<std::uint64_t>::digits - 1) / 2, "anchored window") &&
         cx.permitsNodes(math::SaturatingCount(std::uint64_t{1} << (2 * c)), "anchored window");
}

// `core`, a 2^c × 2^c matrix on `anchors` (bit m of an index the m-th), as a 2^C × 2^C matrix on `into` (the anchors
// must be among them): the identity on the other qubits; an empty matrix where one is not.
template <class T>
std::vector<std::vector<T>> embedWindow(const std::vector<std::vector<T>> &core, const std::vector<Anchor> &anchors,
                                        const std::vector<Anchor> &into, const T &zero) {
  const std::uint64_t size = std::uint64_t{1} << into.size();
  std::vector<std::size_t> at;
  std::uint64_t mask = 0;
  for (const Anchor &a : anchors) {
    const auto found = std::ranges::find(into, a);
    if (found == into.end()) {
      return {}; // an anchor of the factor that is not among the window's: no embedding (a caller declines)
    }
    at.push_back(static_cast<std::size_t>(found - into.begin()));
    mask |= std::uint64_t{1} << at.back();
  }
  const auto local = [&](std::uint64_t v) {
    std::uint64_t out = 0;
    for (std::size_t k = 0; k < at.size(); ++k) {
      out |= ((v >> at[k]) & 1U) << k;
    }
    return out;
  };
  std::vector<std::vector<T>> out(size, std::vector<T>(size, zero));
  for (std::uint64_t r = 0; r < size; ++r) {
    for (std::uint64_t s = 0; s < size; ++s) {
      if (((r ^ s) & ~mask) == 0) {
        out[r][s] = core[local(r)][local(s)];
      }
    }
  }
  return out;
}

// The product a·b of two square matrices of exact expressions, the zeros of b skipped (the windows of the dense route
// and of the fusion are sparse).
inline std::vector<std::vector<math::XId>> windowProduct(math::ExactExprs &x,
                                                         const std::vector<std::vector<math::XId>> &a,
                                                         const std::vector<std::vector<math::XId>> &b) {
  const math::XId zero = x.number(math::Rational(0));
  std::vector<std::vector<std::size_t>> filled(b.size()); // the nonzero entries of b by row, once
  for (std::size_t k = 0; k < b.size(); ++k) {
    for (std::size_t c = 0; c < b.size(); ++c) {
      if (b[k][c] != zero) {
        filled[k].push_back(c);
      }
    }
  }
  std::vector<std::vector<math::XId>> out(a.size(), std::vector<math::XId>(a.size(), zero));
  for (std::size_t r = 0; r < a.size(); ++r) {
    std::vector<std::vector<math::XId>> parts(a.size());
    for (std::size_t k = 0; k < a.size(); ++k) {
      if (a[r][k] == zero) {
        continue;
      }
      for (const std::size_t c : filled[k]) {
        parts[c].push_back(x.mul(a[r][k], b[k][c]));
      }
    }
    for (std::size_t c = 0; c < a.size(); ++c) {
      out[r][c] = parts[c].empty() ? zero : x.add(parts[c]);
    }
  }
  return out;
}

} // namespace marble::construct
