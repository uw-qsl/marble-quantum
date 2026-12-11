#pragma once

// A cost model: what the second headline ranks, and what the report shows for it. Every model reads the same
// resources of a candidate, those its circuit determines by Count.h's conventions: T, R, and C, the Clifford gates of
// its Clifford+T expansion. A model is a linear form over them with exact non-negative integer weights, cost =
// w_T·T + w_R·R + w_C·C. The second headline is the least α·cost (ties by α), ties of the least α are broken by the
// cost, and dominance reads every resource the model weighs or reports (T and R always), so a candidate is dropped
// only for one at least as good in each resource, hence in the cost. Synthesizing each rotation at ε is part of the
// model only (lowering keeps the rotations): m = ⌈3·log₂(1/ε)⌉ T per rotation, the leading term of optimal
// ancilla-free synthesis of z-rotations (3·log₂(1/ε) + O(log log(1/ε)) T, also the lower bound for most angles), and
// m + 1 Cliffords (its normal form's bound, Count.h's rotationCliffords).
//
//   t+r            the default    T + R
//   t@ε            T_eff          T + m·R
//   clifford+t@ε   every gate     T_eff + C + (m + 1)·R = T + C + (2m + 1)·R

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "marble/math/ExactExpr.h"

namespace marble::select {

class CostModel {
public:
  enum class Kind : std::uint8_t { tPlusR, tAtEpsilon, cliffordTAtEpsilon };

  // t+r.
  CostModel() = default;
  // The model a name gives: "t+r", "t@ε" or "clifford+t@ε", ε an exact decimal (1e-10, 0.001, 2.5E-7) or a fraction n/d
  // in (0, 1), its numbers within budget.number_bits; else a message that names what is wrong.
  static std::expected<CostModel, std::string> parse(std::string_view name, const math::Budget &budget = {});

  [[nodiscard]] Kind kind() const { return kind_; }
  [[nodiscard]] bool isDefault() const { return kind_ == Kind::tPlusR; }
  [[nodiscard]] const std::string &name() const { return name_; }
  [[nodiscard]] const std::optional<math::Rational> &epsilon() const { return epsilon_; }
  // m, the T count of one rotation synthesized at ε (none for t+r, which synthesizes nothing).
  [[nodiscard]] const std::optional<math::Integer> &rotationT() const { return rotationT_; }
  // m + 1, that rotation's Cliffords, where the model counts Cliffords.
  [[nodiscard]] std::optional<math::Integer> rotationCliffords() const;
  [[nodiscard]] bool countsCliffords() const { return !weightC_.is_zero(); }
  // The cost of a candidate's T, R and C; and of their expressions, C read only where the model counts it (the error
  // of a caller that gives none where it counts it).
  [[nodiscard]] math::Integer cost(const math::Integer &t, const math::Integer &r, const math::Integer &c) const;
  [[nodiscard]] std::expected<math::XId, math::Error> cost(math::ExactExprs &x, math::XId t, math::XId r,
                                                           std::optional<math::XId> c) const;
  // The cost as the report writes it ("T + R", "T + 100·R", "T + C + 201·R"), and the second headline's name.
  [[nodiscard]] std::string measure() const;
  [[nodiscard]] std::string headline() const { return "least α·(" + measure() + ")"; }

private:
  Kind kind_ = Kind::tPlusR;
  std::string name_ = "t+r";
  std::optional<math::Rational> epsilon_;
  std::optional<math::Integer> rotationT_;
  math::Integer weightT_{1};
  math::Integer weightR_{1};
  math::Integer weightC_{0};
};

// ⌈3·log₂(1/ε)⌉ for ε in (0, 1), exactly: the least m with (1/ε)³ ≤ 2^m, decided on integers.
math::Integer synthesisT(const math::Rational &epsilon);

} // namespace marble::select
