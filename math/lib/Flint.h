#pragma once

// Owned FLINT values for the code that calls FLINT directly: each frees what it holds on every path out of its scope.

#include <cstddef>
#include <span>
#include <vector>

#include <flint/fmpz_mat.h>
#include <flint/fmpz_poly.h>

#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

// An Integer's hash, computed from the fmpz itself by mixing its limbs one by one (Integer.cpp).
std::uint64_t hash_fmpz(const fmpz &value);

// numerator / denominator, which the caller knows to be reduced with a positive denominator, so no gcd is run.
inline Rational reduced_fraction(Integer numerator, Integer denominator) {
  Rational out;
  fmpz_swap(fmpq_numref(out.raw()), numerator.raw());
  fmpz_swap(fmpq_denref(out.raw()), denominator.raw());
  return out;
}

// A FLINT value of type T, made by Init and freed by Clear on every path out of its scope: one generic owner for the
// init/clear pairs, instead of a hand-written struct for each.
template <class T, void (*Init)(T *), void (*Clear)(T *)> class Owned {
public:
  Owned() { Init(&value_); }
  Owned(const Owned &) = delete;
  Owned &operator=(const Owned &) = delete;
  Owned(Owned &&) = delete;
  Owned &operator=(Owned &&) = delete;
  ~Owned() { Clear(&value_); }
  T *get() { return &value_; }
  [[nodiscard]] const T *get() const { return &value_; }

private:
  T value_{};
};

// An owned fmpz_poly that, unlike Owned, can be copied and moved.
class IntPoly {
public:
  IntPoly() { fmpz_poly_init(&value_); }
  IntPoly(const IntPoly &other) : IntPoly() { fmpz_poly_set(&value_, &other.value_); }
  IntPoly(IntPoly &&other) noexcept : IntPoly() { fmpz_poly_swap(&value_, &other.value_); }
  IntPoly &operator=(const IntPoly &other) {
    fmpz_poly_set(&value_, &other.value_);
    return *this;
  }
  IntPoly &operator=(IntPoly &&other) noexcept {
    fmpz_poly_swap(&value_, &other.value_);
    return *this;
  }
  ~IntPoly() { fmpz_poly_clear(&value_); }

  fmpz_poly_struct *get() { return &value_; }
  [[nodiscard]] const fmpz_poly_struct *get() const { return &value_; }
  [[nodiscard]] slong degree() const { return fmpz_poly_degree(&value_); }

private:
  fmpz_poly_struct value_{};
};

// An owned fmpz_mat.
class FlintMatrix {
public:
  FlintMatrix(std::size_t rows, std::size_t cols) {
    fmpz_mat_init(&value_, static_cast<slong>(rows), static_cast<slong>(cols));
  }
  // The matrix with these rows, each of `cols` entries.
  FlintMatrix(std::span<const std::vector<Integer>> rows, std::size_t cols) : FlintMatrix(rows.size(), cols) {
    for (std::size_t r = 0; r < rows.size(); ++r) {
      for (std::size_t c = 0; c < cols; ++c) {
        fmpz_set(at(r, c), rows[r][c].raw());
      }
    }
  }
  FlintMatrix(const FlintMatrix &) = delete;
  FlintMatrix &operator=(const FlintMatrix &) = delete;
  ~FlintMatrix() { fmpz_mat_clear(&value_); }

  fmpz_mat_struct *get() { return &value_; }
  [[nodiscard]] const fmpz_mat_struct *get() const { return &value_; }
  fmpz *at(std::size_t r, std::size_t c) {
    return fmpz_mat_entry(&value_, static_cast<slong>(r), static_cast<slong>(c));
  }
  [[nodiscard]] Integer entry(std::size_t r, std::size_t c) const {
    Integer out;
    fmpz_set(out.raw(), fmpz_mat_entry(&value_, static_cast<slong>(r), static_cast<slong>(c)));
    return out;
  }

private:
  fmpz_mat_struct value_{};
};

} // namespace marble::math::detail
