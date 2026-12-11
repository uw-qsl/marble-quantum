#pragma once

// Sums of polynomials over the integer points of a polytope, in time polynomial in the size of the polytope's
// description for a fixed dimension, never in the number of its points. The closed
// forms of isum whose bodies take mod, div or shifts of their variables by constants are such sums (Lowering.cpp lowers
// them: each floor of an affine form by a constant is a variable with two linear constraints).
//
// The method is Barvinok's. Brion's theorem writes the polytope's exponential sum as the sum of its vertex cones'. An
// outward lexicographic perturbation b_i + eps^i of the right-hand sides makes the polytope simple, so each vertex cone
// is simplicial, and keeps its integer points, since A x is integral (Vertices.cpp). Each cone is decomposed with
// signs into cones of small index by Barvinok's short vectors (LLL), all made half-open by one generic vector, so the
// decomposition is exact, not modulo lower-dimensional cones (half-open cones); a cone of small index has its few
// lattice points enumerated (Cones.cpp). The weight enters each cone in its own coordinates, and the sum over a cone,
// on a generic line t * l, is a Laurent series in t whose sum over all cones is analytic; its constant term is the
// answer (Series.cpp).

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include "OpenPoly.h"
#include "Store.h"

namespace marble::math::detail {

// {x in Z^dims : rows[i] . x <= bounds[i] for every i}, bounded.
struct Polytope {
  std::size_t dims = 0;
  std::vector<std::vector<Integer>> rows;
  std::vector<Integer> bounds;
};

// The sum of `weight` (a polynomial in the slots 0 .. dims - 1) over the integer points of `polytope`. Refused over
// the meter's budget.
std::expected<Rational, Error> weighted_sum(const Polytope &polytope, const OpenPoly &weight, Meter &meter);

// ---- Internal to the method (Vertices.cpp, Cones.cpp, Series.cpp).

using IntMatrix = std::vector<std::vector<Integer>>; // rows

// A number plus infinitesimals: value + sum_j eps[j] * e^(j + 1), with e^1 >> e^2 >> ... > 0.
struct Perturbed {
  Rational value;
  std::vector<Rational> eps;
};
// floor of a perturbed number (an integer).
Integer floor_of(const Perturbed &x);

// A vertex of the perturbed polytope: its coordinates, and the d constraints tight at it.
struct Vertex {
  std::vector<Perturbed> point;
  std::vector<std::size_t> tight;
};
std::expected<std::vector<Vertex>, Error> vertices(const Polytope &polytope, Meter &meter);

// A half-open simplicial cone with apex at a vertex, and the lattice points of its fundamental parallelepiped: its
// lattice points are p + G n for p in `points` and n in N^d.
struct ConeTerm {
  int sign = 1;
  IntMatrix generators; // columns g_1 .. g_d, as rows here: generators[j] is g_j
  std::vector<std::vector<Integer>> points;
};
// The signed half-open decomposition of the tangent cone at `vertex`, with the points of each cone.
std::expected<std::vector<ConeTerm>, Error> decompose(const Polytope &polytope, const Vertex &vertex, Meter &meter);

// The constant term at t = 0 of sum over the cone of weight(x) e^(t <direction, x>), given the cone's points and the
// Bernoulli numbers B_0 .. B_(2 top + 2), top = dims + the weight's degree.
std::expected<Rational, Error> cone_contribution(const ConeTerm &cone, const OpenPoly &weight,
                                                 const std::vector<Integer> &direction,
                                                 std::span<const Rational> numbers, Meter &meter);

} // namespace marble::math::detail
