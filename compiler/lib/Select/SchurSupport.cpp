#include "SchurSupport.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace marble::select {

using math::Rational;
using Component = SchurComponent;
using Vector = RVec;
using Matrix = RMat;

std::vector<SchurComponent> schurComponents(unsigned levels, std::span<const unsigned> rows,
                                            std::span<const unsigned> cols) {
  std::vector<unsigned> parent(2 * static_cast<std::size_t>(levels));
  std::ranges::iota(parent, 0U);
  const auto find = [&](unsigned v) { // v's root, every class on the way then pointing at it
    unsigned root = v;
    while (parent[root] != root) {
      root = parent[root];
    }
    while (parent[v] != root) {
      v = std::exchange(parent[v], root);
    }
    return root;
  };
  for (std::size_t k = 0; k < rows.size(); ++k) {
    parent[find(rows[k])] = find(levels + cols[k]);
  }
  std::vector<Component> out;
  std::vector<int> at(parent.size(), -1);
  const auto of = [&](unsigned v) -> Component & {
    int &slot = at[find(v)];
    if (slot < 0) {
      slot = static_cast<int>(out.size());
      out.emplace_back();
    }
    return out[static_cast<std::size_t>(slot)];
  };
  for (std::size_t k = 0; k < rows.size(); ++k) {
    Component &c = of(rows[k]);
    c.pairs.push_back(k);
    if (!std::ranges::contains(c.rows, rows[k])) {
      c.rows.push_back(rows[k]);
    }
    if (!std::ranges::contains(c.cols, cols[k])) {
      c.cols.push_back(cols[k]);
    }
  }
  return out;
}

// v rounded down to a multiple of 2^−bits, and at least that: positive stays positive.
Rational roundedDown(const Rational &v, std::uint64_t bits) {
  const math::Integer floor = math::floor(v * Rational(math::power2(bits)));
  return *Rational::fraction(floor.sign() > 0 ? floor : math::Integer(1), math::power2(bits));
}

// v scaled to a largest entry of 1, entries rounded.
Vector normalizedTo(const Vector &v, std::uint64_t bits) {
  Rational top(0);
  for (const Rational &e : v) {
    top = std::max(top, e);
  }
  Vector out;
  for (const Rational &e : v) {
    out.push_back(roundedDown(*math::divide(e, top), bits));
  }
  return out;
}

// The null vector of m − σ²·I, scaled to be positive; nullopt where its null space is not one line, or the line is not
// positive.
std::optional<Vector> perronVector(Matrix m, const Rational &square) {
  const std::size_t n = m.size();
  for (std::size_t i = 0; i < n; ++i) {
    m[i][i] -= square;
  }
  std::vector<std::size_t> pivotAt; // the column of each reduced row
  std::size_t row = 0;
  for (std::size_t col = 0; col < n && row < n; ++col) {
    std::size_t pick = row;
    while (pick < n && m[pick][col].is_zero()) {
      ++pick;
    }
    if (pick == n) {
      continue;
    }
    std::swap(m[row], m[pick]);
    const Rational lead = m[row][col];
    for (Rational &e : m[row]) {
      e = *math::divide(e, lead);
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (i != row && !m[i][col].is_zero()) {
        const Rational f = m[i][col];
        for (std::size_t j = 0; j < n; ++j) {
          m[i][j] -= f * m[row][j];
        }
      }
    }
    pivotAt.push_back(col);
    ++row;
  }
  if (pivotAt.size() + 1 != n) {
    return std::nullopt;
  }
  std::size_t free = 0;
  while (std::ranges::contains(pivotAt, free)) {
    ++free;
  }
  Vector v(n, Rational(0));
  v[free] = Rational(1);
  for (std::size_t r = 0; r < pivotAt.size(); ++r) {
    v[pivotAt[r]] = -m[r][free];
  }
  const int sign = v[free].sign();
  if (std::ranges::any_of(v, [&](const Rational &e) { return e.sign() * sign <= 0; })) {
    return std::nullopt;
  }
  for (Rational &e : v) {
    e = sign > 0 ? e : -e;
  }
  return v;
}

} // namespace marble::select
