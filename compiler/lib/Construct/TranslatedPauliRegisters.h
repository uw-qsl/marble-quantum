#pragma once

#include "Construct/AnchoredStars.h"

namespace marble::construct {

// A star's frame at writing (Stars): the modes, numbered lane * L^2 + x * L + y, and the local action's gates in the
// window's frame (the anchor at the site (1, 1)), as the step list's kinds write them (StepFormsManyBody.cpp).
class TranslatedPauliFrame {
public:
  TranslatedPauliFrame(circuit::CircuitBuilder &builder, math::ExactExprs &exact, const TranslatedPauliOperands &star,
                       llvm::ArrayRef<circuit::Qubit> system, std::uint64_t side)
      : b_(builder), x_(exact), data_(star), system_(system), strides_{side * side, side, 1} {}

  // e^((sign θ / 2) P_b P_a) for the cascade's rotation `index` (θ its angle at the target).
  void pair_rotation(std::size_t index, std::int64_t sign, math::XId theta);
  // The carrier member, and −i·γ0 at the head, under the controls `own`.
  void carrier(llvm::ArrayRef<circuit::Control> own);
  void head(llvm::ArrayRef<circuit::Control> own);
  [[nodiscard]] std::uint64_t mode(std::uint64_t lane, std::uint64_t x, std::uint64_t y) const;

private:
  void rotation(const Pauli &pauli, math::XId angle);
  void pauli(const Pauli &pauli, llvm::ArrayRef<circuit::Control> controls);
  [[nodiscard]] Pauli member(std::size_t j) const;

  circuit::CircuitBuilder &b_;
  math::ExactExprs &x_;
  const TranslatedPauliOperands &data_;
  llvm::ArrayRef<circuit::Qubit> system_;
  std::array<std::uint64_t, 3> strides_;
};

} // namespace marble::construct
