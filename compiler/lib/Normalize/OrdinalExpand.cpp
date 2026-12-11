// Expanding a monomial over its leaves by multiplying out the sums and differences in it (OrdinalReducer.h). Every
// multiplication is charged to the run before it is made, so an expansion stops at the run's limit instead of blowing
// up.

#include <algorithm>

#include "OrdinalReducer.h"

namespace marble::normalize {

namespace {

using Integer = math::Integer;
using Key = Reducer::Key;
using Poly = Reducer::Poly;

} // namespace

std::optional<Poly> Reducer::expanded(const Key &key) {
  Poly out;
  add(out, {}, Integer(1));
  for (const auto &[leaf, count] : key) {
    if (leaf->kind != OrdinalKind::sum &&
        leaf->kind != OrdinalKind::minus) { // an atom: its multiplicity is added, never looped over
      Poly shifted;
      for (const auto &[k, c] : out) {
        if (!spend(std::max<std::size_t>(1, k.size()))) {
          return std::nullopt;
        }
        add(shifted, Reducer::merged(k, Key{{leaf, count}}), c);
      }
      out = std::move(shifted);
      continue;
    }
    const std::optional<std::uint64_t> times = count.as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
    if (!times.has_value()) {
      return std::nullopt;
    }
    if (*times > until_ - std::min(until_, run_.steps())) { // each multiplication is a step at least
      spent_ = true;
      return std::nullopt;
    }
    const Poly *factor = poly(Ordinal(leaf));
    if (factor == nullptr) {
      return std::nullopt;
    }
    for (std::uint64_t k = 0; k < *times; ++k) {
      std::optional<Poly> next = multiplied(out, *factor);
      if (!next.has_value()) {
        return std::nullopt;
      }
      out = std::move(*next);
    }
  }
  return out;
}

std::optional<Poly> Reducer::expandedAll(const Poly &d) {
  Poly out;
  for (const auto &[key, c] : d) {
    const std::optional<Poly> e = expanded(key);
    if (!e.has_value()) {
      return std::nullopt;
    }
    for (const auto &[k, ec] : *e) {
      if (!spend(std::max<std::size_t>(1, k.size()))) {
        return std::nullopt;
      }
      const Integer product = ec * c;
      if (!run_.fitsQuietly(product)) {
        return std::nullopt;
      }
      add(out, k, product);
    }
  }
  return out;
}

bool Reducer::expandable(const Key &key) {
  return std::ranges::any_of(key, [](const auto &leaf) {
    return leaf.first->kind == OrdinalKind::sum || leaf.first->kind == OrdinalKind::minus;
  });
}

// leaf^m by repeated squaring: the product of the squares leaf^(2^j) that the bits of m select.
Ordinal Reducer::power(const Ordinal &leaf, const Integer &m) {
  if (m == Integer(1)) {
    return leaf;
  }
  std::vector<Integer> twos{Integer(1)};
  std::vector<Ordinal> squares{leaf};
  while (twos.back() + twos.back() <= m) {
    twos.push_back(twos.back() + twos.back());
    squares.push_back(run_.pool().times(squares.back(), squares.back()));
  }
  Ordinal out;
  Integer left = m;
  for (std::size_t j = twos.size(); j-- > 0;) {
    if (left >= twos[j]) {
      left -= twos[j];
      out = out.isZero() ? squares[j] : run_.pool().times(out, squares[j]);
    }
  }
  run_.step(twos.size());
  return out;
}

std::optional<Poly> Reducer::multiplied(const Poly &x, const Poly &y) {
  Poly out;
  for (const auto &[kx, cx] : x) {
    for (const auto &[ky, cy] : y) {
      if (!spend(std::max<std::size_t>(1, kx.size() + ky.size()))) { // charged before the pair is made
        return std::nullopt;
      }
      const Integer c = cx * cy;
      if (!run_.fitsQuietly(c)) {
        return std::nullopt;
      }
      add(out, Reducer::merged(kx, ky), c);
    }
  }
  return out;
}

} // namespace marble::normalize
