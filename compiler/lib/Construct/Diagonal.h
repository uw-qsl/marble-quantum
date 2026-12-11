#pragma once

#include <map>
#include <tuple>

// A diagonal acts in place on the common row and column register. Its
// construction excludes padding with projections or with its amplitudes.

#include <optional>
#include <vector>

#include "Construct/Construction.h"

namespace marble::construct {

// A diagonal as the classes read it: its weight's factors (each reading at most the one variable), and whether it
// reads the families' indices (one that reads none is built on its own; one under a family that reads its index is
// left to the fallback).
struct DiagonalWeight {
  std::vector<math::ExprId> factors;
  bool readsFamilies = false;
  // The factors split once, shared by every class: those that read no axis (closed: a constant c, its phase a global
  // one) and the others in their order, with the axes each reads.
  std::vector<math::ExprId> constants;
  std::vector<math::ExprId> reading;
  std::vector<std::vector<math::Axis>> axes;
};
// comp's weight, or nullopt where comp is no diagonal.
// The diagonals read in a compilation (diagonalOf), each comprehension's once: every header that matches a
// comprehension asks for its weight's factors, and each ask read every factor again (its axes, whether its
// comparisons decide it).
struct DiagonalReads {
  using Key = std::tuple<std::uint32_t, const void *, std::string, std::string, std::size_t>;
  std::map<Key, std::optional<DiagonalWeight>> byEntry;
  // A formula's magnitude bound in a comprehension (Magnitude.cpp's magnitudeBound), by the comprehension and the
  // formula: a header's subnormalization and its circuit's angles each ask for the same bound.
  std::map<std::pair<Key, std::uint32_t>, std::optional<math::XId>> bounds;
  // Whether a formula may be complex there (mayBeComplex): asked where its angles are written, once a use.
  std::map<std::pair<Key, std::uint32_t>, bool> complex;
};

mlir::FailureOr<std::optional<DiagonalWeight>> diagonalOf(MatchContext &cx, const normalize::Term &comp,
                                                          const normalize::Env &env);

} // namespace marble::construct
