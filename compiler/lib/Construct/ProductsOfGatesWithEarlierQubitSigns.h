#pragma once

// A term of the anchored family (Anchored.h) read as a sum of products of gates, each gate an X or a Y multiplied by
// the sign (−1)^(parity of the qubits below it): the description the stars (Stars.h) and the diagonalization
// (Diagonalization.h) consume (physicists: Majorana words; γ0(p) = Z below p · X on p and γ1(p) the same with Y,
// Jordan–Wigner's operators, and Z(p) = −i·γ0(p)·γ1(p)). A scalar's comprehension is a factor of the coefficient. A
// gate's position steps one qubit per index value and no other sign rides on a gate (neither consumer handles those
// complications, so the products have no field for them); a product's coefficient is the same at every index, except
// that the weighted description below keeps each product's weight for the diagonalization, which asks at each size
// whether it is one value. Example: Σ_k (−i/2)·γ0(k)·γ1(k + 1) is one product, of coefficient −i/2 and two gates: X at
// k with the sign of the qubits below k, then Y at k + 1 with the sign of the qubits below k + 1.

#include "Construct/Anchored.h"

namespace marble::construct {

// A qubit's position that steps one qubit per index value: base + the mixed-radix value of the digits (the first
// highest), an Anchor of stride 1. Example: 3 + k, the qubits 3, 4, 5, … for k = 0, 1, 2, ….
struct ConsecutiveQubitPosition {
  math::PolyId base;
  std::vector<AnchorDigit> digits;
  friend bool operator==(const ConsecutiveQubitPosition &, const ConsecutiveQubitPosition &) = default;
};

// The two gates a GateWithEarlierQubitSign may be (physicists: X for γ0, Y for γ1).
enum class XOrY : std::uint8_t { x, y };

// An X or a Y at a position, times the sign of the qubits below that position. Example: X at k with
// (−1)^(parity of the qubits 0 … k − 1) (physicists: γ0(k); with Y, γ1(k)).
struct GateWithEarlierQubitSign {
  ConsecutiveQubitPosition at;
  XOrY gate = XOrY::x;
};

// coef·Π gates (in operator order), summed over the indices `slots`.
struct GateProduct {
  math::XId coef;
  std::vector<GateWithEarlierQubitSign> gates;
  std::vector<IndexSlot> slots;
};

// A term's products, one per monomial; made only by describeIfHandled, after the term was found to have no
// complication.
class ProductsOfGatesWithEarlierQubitSigns {
public:
  static constexpr HandledComplications handles{}; // none

  [[nodiscard]] const std::vector<GateProduct> &products() const { return products_; }

private:
  template <class Contract>
  friend std::optional<Contract> describeIfHandled(math::ExactExprs &x, const std::vector<Monomial> &monomials);
  // Every monomial's product, or none where a factor is no such gate (an X or a Y with no sign below it, a window of
  // several qubits, another operator).
  static std::optional<ProductsOfGatesWithEarlierQubitSigns> of(math::ExactExprs &x,
                                                                const std::vector<Monomial> &monomials);
  explicit ProductsOfGatesWithEarlierQubitSigns(std::vector<GateProduct> products) : products_(std::move(products)) {}

  std::vector<GateProduct> products_;
};

// A product with the weight its monomial has; none where its coefficient is the same at every index.
struct WeightedGateProduct {
  GateProduct product;
  std::optional<Weight> weight;
};

// The same products, each with its weight, for a consumer that handles a weight where it is one value at the size
// compiled and nowhere else (the diagonalization: it asks at each size, Diagonalization.h's planIfApplicableAt).
// Example: Σ_k (1 − [k = 2])·Z(k) is one product, −i·γ0(k)·γ1(k), of weight 1 − [k = 2], which is the constant 1 at a
// size where k stays below 2.
class WeightedProductsOfGatesWithEarlierQubitSigns {
public:
  static constexpr HandledComplications handles{Complication::weightReadsIndex};

  [[nodiscard]] const std::vector<WeightedGateProduct> &products() const { return products_; }

private:
  template <class Contract>
  friend std::optional<Contract> describeIfHandled(math::ExactExprs &x, const std::vector<Monomial> &monomials);
  // Every monomial's product with its weight, or none where a factor is no such gate.
  static std::optional<WeightedProductsOfGatesWithEarlierQubitSigns> of(math::ExactExprs &x,
                                                                        const std::vector<Monomial> &monomials);
  explicit WeightedProductsOfGatesWithEarlierQubitSigns(std::vector<WeightedGateProduct> products)
      : products_(std::move(products)) {}

  std::vector<WeightedGateProduct> products_;
};

} // namespace marble::construct
