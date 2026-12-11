#pragma once

// The group behind the symmetry split: commuting involutions, each permuting the values of one component of a
// parameter-free register, that leave a matrix invariant, and the sectors (characters) they cut the space into. An
// invariant matrix maps each sector into itself, which is what the split exploits.

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "Construct/Rationals.h"
#include "Select/SearchOutcome.h"

namespace marble::construct {

// The stored values of a parameter-free register, row-major (the last component fastest): the index of a value tuple.
struct Register {
  std::vector<std::uint64_t> extents; // per component
  std::vector<std::uint64_t> stride;  // the index's step along each component
  std::uint64_t count = 1;            // the number of stored values

  explicit Register(std::vector<std::uint64_t> extents);
  [[nodiscard]] std::uint64_t digit(std::uint64_t index, std::size_t component) const {
    return index / stride[component] % extents[component];
  }
};

// An involution of one component's values: its 2-cycles (a, b), a < b; every other value is fixed.
struct Involution {
  std::size_t component = 0;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> cycles;
};

// ⟨g₁…g_r⟩ ≅ (ℤ₂)^r, the g_i on distinct components of `reg`, extended by the identity on every other component. An
// element is a mask, bit i set for g_i.
class Group {
public:
  Group(Register reg, std::vector<Involution> generators);

  [[nodiscard]] const Register &reg() const { return reg_; }
  [[nodiscard]] const std::vector<Involution> &generators() const { return generators_; }
  [[nodiscard]] std::size_t rank() const { return generators_.size(); }
  [[nodiscard]] std::uint32_t sectors() const { return std::uint32_t{1} << rank(); }
  // h·v for the element `mask`: (h·v)[x] = v[h x].
  [[nodiscard]] RVector act(std::uint32_t mask, const RVector &v) const;
  // Π_s·v, Π_s = Π_i (1 + s_i·g_i)/2, the character s_i = −1 where bit i of `sector` is set.
  [[nodiscard]] RVector project(std::uint32_t sector, const RVector &v) const;
  // Π_s·v for every sector s, by sector: the generators one at a time, each vector w split into (w ± g_i·w)/2, so
  // 2^(r+1)·N additions in all where each projection alone sums over the group's 2^r elements (4^r·N a
  // vector); `charge`, where given, is called first with the additions, and a false ends it (nullopt).
  [[nodiscard]] std::optional<std::vector<RVector>>
  projections(const RVector &v, const std::function<bool(std::uint64_t)> &charge = {}) const;
  // The dimension of sector s's space, trace(Π_s) = 2^−r·Σ_h χ_s(h)·#fixed(h).
  [[nodiscard]] std::size_t dimension(std::uint32_t sector) const;
  // K'·v, K' the unnormalized change of basis: on each 2-cycle (a, b) the row at a is e_a + e_b and the row at b is
  // e_b − e_a (a rotation by π/4 up to scale, determinant +1, which two-level rotations can write; a Hadamard cannot);
  // K' = D^(1/2)·K for the orthogonal K and D = diag(2^weight(x)). K·g·Kᵀ is diagonal, −1 at the b's.
  [[nodiscard]] RVector hadamard(const RVector &v) const;
  // The number of generators whose cycles hold x's digit: D_x = 2^that.
  [[nodiscard]] unsigned weight(std::uint64_t index) const;

private:
  Register reg_;
  std::vector<Involution> generators_;
  std::vector<std::vector<std::uint64_t>> perm_; // per mask: the index each index goes to
};

// For each component, the involution of its values with the most 2-cycles (the first of them) under which `a` is
// invariant, if there is one: a[g x][g y] = a[x][y] for all x, y. The candidates of a component are all its involutions
// but the identity, kept to the work `budget` (candidates·N² comparisons); a component past it has none. The tables'
// own symmetries are among them.
std::vector<Involution> symmetries(const Register &reg, const RMatrix &a, std::uint64_t budget,
                                   select::SearchOutcome *outcome = nullptr);

} // namespace marble::construct
