#include "Construct/Symmetry.h"

#include <algorithm>
#include <bit>
#include <functional>
#include <optional>

namespace marble::construct {

using math::Rational;

Register::Register(std::vector<std::uint64_t> e) : extents(std::move(e)), stride(extents.size(), 1) {
  for (std::size_t c = extents.size(); c-- > 1;) {
    stride[c - 1] = stride[c] * extents[c];
  }
  for (const std::uint64_t n : extents) {
    count *= n;
  }
}

namespace {

// The value each digit of the component goes to under `g`.
std::vector<std::uint64_t> partners(const Register &reg, const Involution &g) {
  std::vector<std::uint64_t> out(reg.extents[g.component]);
  for (std::uint64_t d = 0; d < out.size(); ++d) {
    out[d] = d;
  }
  for (const auto &[a, b] : g.cycles) {
    out[a] = b;
    out[b] = a;
  }
  return out;
}

// The index each index goes to under `g`.
std::vector<std::uint64_t> permutationOf(const Register &reg, const Involution &g) {
  const std::vector<std::uint64_t> partner = partners(reg, g);
  std::vector<std::uint64_t> out(reg.count);
  for (std::uint64_t x = 0; x < reg.count; ++x) {
    const std::uint64_t d = reg.digit(x, g.component);
    out[x] = x - d * reg.stride[g.component] + partner[d] * reg.stride[g.component];
  }
  return out;
}

bool invariant(const RMatrix &a, const std::vector<std::uint64_t> &pi) {
  for (std::size_t x = 0; x < a.size(); ++x) {
    for (std::size_t y = 0; y < a.size(); ++y) {
      if (!(a[pi[x]][pi[y]] == a[x][y])) {
        return false;
      }
    }
  }
  return true;
}

// The involutions of {0..n−1} other than the identity, fixed values first (lexicographic in the cycles); `visit` gets
// each.
void involutions(std::uint64_t n,
                 const std::function<void(const std::vector<std::pair<std::uint64_t, std::uint64_t>> &)> &visit) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> cycles;
  std::vector<bool> used(n, false);
  // One level per point. symmetries() walks only an n whose involution count I(n) the budget admits, at most 2^48 at
  // its largest setting: n <= 25.
  // NOLINTNEXTLINE(misc-no-recursion): at most 25 levels, I(n) <= 2^48 (symmetries' check)
  const auto walk = [&](this const auto &self, std::uint64_t i) -> void {
    while (i < n && used[i]) {
      ++i;
    }
    if (i == n) {
      if (!cycles.empty()) {
        visit(cycles);
      }
      return;
    }
    used[i] = true;
    self(i + 1); // i fixed
    for (std::uint64_t j = i + 1; j < n; ++j) {
      if (!used[j]) {
        used[j] = true;
        cycles.emplace_back(i, j);
        self(i + 1);
        cycles.pop_back();
        used[j] = false;
      }
    }
    used[i] = false;
  };
  walk(0);
}

// The number of involutions of n points, I(n) = I(n−1) + (n−1)·I(n−2), a count (math::SaturatingCount) worked out
// until it passes `cap` (where cap + 1 wrapped to 0 at the largest budget).
math::SaturatingCount involutionCount(std::uint64_t n, std::uint64_t cap) {
  math::SaturatingCount previous(1);
  math::SaturatingCount current(1);
  for (std::uint64_t k = 2; k <= n && !current.exceeds(cap); ++k) {
    const math::SaturatingCount next = current + (previous * (k - 1));
    previous = current;
    current = next;
  }
  return current;
}

} // namespace

Group::Group(Register reg, std::vector<Involution> generators)
    : reg_(std::move(reg)), generators_(std::move(generators)), perm_(std::size_t{1} << generators_.size()) {
  std::vector<std::vector<std::uint64_t>> each;
  each.reserve(generators_.size());
  for (const Involution &g : generators_) {
    each.push_back(permutationOf(reg_, g));
  }
  for (std::uint32_t mask = 0; mask < perm_.size(); ++mask) {
    std::vector<std::uint64_t> p(reg_.count);
    for (std::uint64_t x = 0; x < reg_.count; ++x) {
      std::uint64_t y = x; // the generators act on distinct components, so they commute
      for (std::size_t i = 0; i < each.size(); ++i) {
        if (((mask >> i) & 1U) != 0) {
          y = each[i][y];
        }
      }
      p[x] = y;
    }
    perm_[mask] = std::move(p);
  }
}

RVector Group::act(std::uint32_t mask, const RVector &v) const {
  RVector out(v.size());
  for (std::size_t x = 0; x < v.size(); ++x) {
    out[x] = v[perm_[mask][x]];
  }
  return out;
}

RVector Group::project(std::uint32_t sector, const RVector &v) const {
  RVector out(v.size(), Rational(0));
  for (std::uint32_t mask = 0; mask < perm_.size(); ++mask) {
    const bool negative = (std::popcount(mask & sector) % 2) != 0;
    for (std::size_t x = 0; x < v.size(); ++x) {
      const Rational &term = v[perm_[mask][x]];
      if (negative) {
        out[x] -= term;
      } else {
        out[x] += term;
      }
    }
  }
  const Rational scale = *Rational::fraction(math::Integer(1), math::Integer(static_cast<std::int64_t>(perm_.size())));
  for (Rational &r : out) {
    r *= scale;
  }
  return out;
}

std::optional<std::vector<RVector>> Group::projections(const RVector &v,
                                                       const std::function<bool(std::uint64_t)> &charge) const {
  if (charge && !charge(std::uint64_t{2} * sectors() * v.size())) {
    return std::nullopt;
  }
  const Rational half = *Rational::fraction(math::Integer(1), math::Integer(2));
  std::vector<RVector> out{v};
  for (std::size_t i = 0; i < rank(); ++i) {
    const std::vector<std::uint64_t> &g = perm_[std::uint32_t{1} << i];
    std::vector<RVector> next(2 * out.size());
    for (std::size_t s = 0; s < out.size(); ++s) { // sector s, bit i 0: (w + g·w)/2; bit i 1: (w − g·w)/2
      const RVector &w = out[s];
      RVector plus(w.size(), Rational(0));
      RVector minus(w.size(), Rational(0));
      for (std::size_t x = 0; x < w.size(); ++x) {
        const Rational &gw = w[g[x]];
        if (!w[x].is_zero() || !gw.is_zero()) {
          plus[x] = (w[x] + gw) * half;
          minus[x] = (w[x] - gw) * half;
        }
      }
      next[s] = std::move(plus);
      next[s | (std::size_t{1} << i)] = std::move(minus);
    }
    out = std::move(next);
  }
  return out;
}

std::size_t Group::dimension(std::uint32_t sector) const {
  std::int64_t trace = 0;
  for (std::uint32_t mask = 0; mask < perm_.size(); ++mask) {
    std::int64_t fixed = 0;
    for (std::size_t x = 0; x < perm_[mask].size(); ++x) {
      fixed += perm_[mask][x] == x ? 1 : 0;
    }
    trace += (std::popcount(mask & sector) % 2) != 0 ? -fixed : fixed;
  }
  return static_cast<std::size_t>(trace / static_cast<std::int64_t>(perm_.size()));
}

RVector Group::hadamard(const RVector &v) const {
  RVector out = v;
  for (const Involution &g : generators_) {
    const RVector before = out;
    const std::uint64_t step = reg_.stride[g.component];
    for (const auto &[a, b] : g.cycles) {
      for (std::uint64_t x = 0; x < reg_.count; ++x) {
        if (reg_.digit(x, g.component) == a) {
          const std::uint64_t y = x + (b - a) * step;
          out[x] = before[x] + before[y];
          out[y] = before[y] - before[x];
        }
      }
    }
  }
  return out;
}

unsigned Group::weight(std::uint64_t index) const {
  unsigned out = 0;
  for (const Involution &g : generators_) {
    const std::uint64_t d = reg_.digit(index, g.component);
    out += static_cast<unsigned>(
        std::ranges::any_of(g.cycles, [&](const auto &c) { return c.first == d || c.second == d; }));
  }
  return out;
}

std::vector<Involution> symmetries(const Register &reg, const RMatrix &a, std::uint64_t budget,
                                   select::SearchOutcome *outcome) {
  std::vector<Involution> out;
  const std::uint64_t cost = reg.count * reg.count; // one candidate's comparisons
  for (std::size_t c = 0; c < reg.extents.size(); ++c) {
    const std::uint64_t n = reg.extents[c];
    if (n < 2) {
      continue;
    }
    // Stop counting as soon as even the largest accepted setting cannot cover this component.
    const auto comparisons = involutionCount(n, std::numeric_limits<std::uint64_t>::max()) * cost;
    if (!select::SearchOutcome::permitsNodes(outcome, "compression symmetry", comparisons, budget)) {
      continue;
    }
    std::optional<Involution> best;
    involutions(n, [&](const auto &cycles) {
      if (best.has_value() && best->cycles.size() >= cycles.size()) {
        return;
      }
      Involution candidate{.component = c, .cycles = cycles};
      if (invariant(a, permutationOf(reg, candidate))) {
        best = std::move(candidate);
      }
    });
    if (best.has_value()) {
      out.push_back(*std::move(best));
    }
  }
  return out;
}

} // namespace marble::construct
