#pragma once

// An independent check of the reduction by minors (DenseMinors.cpp) in ball arithmetic. It keeps V in balls on the
// register's rows, rotates them as the reduction's turns go, and certifies each column to be e_c within
// 2^−kCertifiedBits; then it replays the placed program, the circuit as written, on V afresh and certifies it the
// same. Numerical and apart from the exact reasoning, it catches an error in either the reduction or the placement.

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Construct/Dense.h"
#include "marble/math/RealBall.h"

namespace marble::construct {

class MinorsReplay {
public:
  // The bound each reduced column's entries are certified to: far below the written angles' 2^−53,
  // so that no error of the exact construction that could reach the circuit as written passes.
  static constexpr long kCertifiedBits = 128;

  MinorsReplay(math::ExactExprs &x, const FieldColumns &v, std::uint64_t m);

  // The balls' precision, derived from kCertifiedBits (DenseReplay.cpp's replayBits).
  [[nodiscard]] long bits() const { return bits_; }
  [[nodiscard]] math::RealBall ball(const math::Quadratic &q) const;
  // V in balls; an error where a scale's ball is negative.
  std::expected<void, std::string> start();
  // Row r's entry of column c within 2^−kCertifiedBits of `want`.
  [[nodiscard]] bool agrees(std::uint64_t r, std::uint64_t c, const math::RealBall &want) const;
  // A turn: rows (lo, hi) to (c·lo − s·hi, s·lo + c·hi) on every column (DenseTree.h's rotation), its cosine and sine
  // kept for the placed program's replay.
  void turn(std::uint64_t lo, std::uint64_t hi, const math::RealBall &c, const math::RealBall &s);
  // Every column on its own row: an error naming `what` where one is not.
  [[nodiscard]] std::expected<void, std::string> certifiedAll(std::string_view what) const;
  // Column c on its own row.
  [[nodiscard]] bool onItsRow(std::uint64_t c) const;
  // Whether the turn's angle θ may be the rotation's: cos θ/2 and sin θ/2, enclosed from θ's own ball at the replay's
  // precision, overlap the turn's cosine and sine. This checks the spelling atan2 chose (arcsin or arccos, and its
  // branch): disjoint balls prove θ is not the rotation's. nullopt where θ has no finite ball at that precision.
  [[nodiscard]] std::optional<bool> sameAngle(math::XId theta, const math::RealBall &c, const math::RealBall &s) const;
  // Replays the placed program on V from the start, checking the circuit as written apart from the placement's own
  // reasoning: each CNOT permutes the register's rows, each rotation applies its turn's cosine and sine on its two
  // rows (the sine negated where the turn's first row is the upper) once its written angle is proved its turn's (the
  // turn's own angle, or its exact negation where the pair is the other way round) and checked against them
  // (sameAngle), and every column must end certified on its row. False where an angle has no finite ball (a
  // decline); an error where the program is not the turns' (a CNOT or rotation off the register, or an angle not
  // the turn's, included) or a column fails.
  std::expected<bool, std::string> placed(const Placed &program, const std::vector<Turn> &turns);

private:
  void rotate(std::uint64_t lo, std::uint64_t hi, const math::RealBall &c, const math::RealBall &s);

  math::ExactExprs &x_;
  const FieldColumns &v_;
  std::uint64_t m_;
  std::uint64_t n_;
  long bits_;
  std::vector<std::vector<math::RealBall>> rows_;                // V's rows, as rotated so far
  std::vector<std::pair<math::RealBall, math::RealBall>> units_; // each turn's cosine and sine
};

} // namespace marble::construct
