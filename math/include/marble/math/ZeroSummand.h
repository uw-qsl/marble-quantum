#pragma once

// The zero summand. An element block k (n × n, parameter-free) is assembled on a grid. A matrix Z whose entries sum to
// zero at every place they meet (the groups) leaves the assembled matrix unchanged, so each phase's block E·k may be
// replaced by E·k + Z, and the assembly's factor α is bounded by A ≥ max_E ‖E·k + Z‖. Z is meant to remove what no
// global field excites in every element at once. Each candidate below is exact and certified exactly, and the least
// bound is kept: no solver, no floating point.
// - Z = 0.
// - The equal split: each group's sum of E*·k spread evenly over its entries, E* one of the moduli (Z's least
//   Frobenius norm; a window's Toeplitz taper).
// - The sector pinch, where the cell's corners are the vertices of a box (two values on each component the grid moves
//   along) with every type of index at each. In the cell's parity basis (the characters of its corners: the frame's
//   fields at the box's frequencies, which no Z changes the diagonal blocks of) the blocks of E*·k between two sectors
//   are dropped where the groups allow, and what they force is moved to the pairs of sectors with the most room. Its
//   bound is then max_E max_s ‖E·k_ss‖ where it succeeds: the least any Z reaches (each k_ss is a compression).

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Rational.h"

namespace marble::math {

// A row (and column) of the block: its cell's corner (its offsets on the components the grid moves along) and its type
// (its offsets on the others: the degree of freedom's component).
struct CellIndex {
  std::vector<Integer> corner;
  std::vector<Integer> type;
  friend bool operator==(const CellIndex &, const CellIndex &) = default;
};

struct ZeroSummandProblem {
  // The element block k, n × n (all rows of one length n ≥ 1); symmetric for a finite element, not necessarily for an
  // advection–diffusion window.
  std::vector<std::vector<Rational>> block;
  // The values E the phases' coefficient takes (finitely many; zero allowed). A repeated value counts once.
  std::vector<Rational> moduli;
  // "Z assembles to zero": each group is a set of entries (row, col) of Z whose sum must be 0 (an entry repeated in a
  // group counts as often as it is repeated).
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> groups;
  // The cell's rows, one each, for the sector pinch; empty (or not a box) for none.
  std::vector<CellIndex> cell;
};

struct ZeroSummand {
  // Z, n × n, exact; every group's entries sum to exactly 0. Symmetric where the block is.
  std::vector<std::vector<Rational>> z;
  // A ≥ max_E ‖E·k + Z‖ (the spectral norm), certified exactly (the largest root of (E·k + Z)ᵀ(E·k + Z)'s
  // characteristic polynomial, Spectral.h), with A < max_E ‖E·k + Z‖·(1 + 2^−τ), τ the budget's (Budget::tau). Never
  // above the bound for Z = 0.
  Rational bound;
};

// The per-class form (free boundaries): an element's Z depends on its class (the sides of the grid it touches), one
// n × n matrix Z_c for each of `classes`, and "assembles to zero" is a group of entries across the classes,
// (class, row, col), whose sum must be 0 (the elements that meet at one place of the assembled matrix). An entry in no
// group is free (a degree of freedom the supports remove). The factor is
// A ≥ max_c ‖diag(√w_c)·(k + Z_c)·diag(√w_c)‖, w_c the class's weights: per row, the number of elements that share its
// node (a tight frame, whose gather reaches each node with amplitude 1/√w), or 1 everywhere for a frame that is not
// tight (the padded gather's overlap is in the outer factors' α).
struct ClassZeroSummandProblem {
  struct Cell {
    std::size_t cls = 0;
    std::size_t row = 0;
    std::size_t col = 0;
  };
  std::vector<std::vector<Rational>> block;
  std::size_t classes = 1;
  std::vector<std::vector<Cell>> groups;
  // The cell's rows (as ZeroSummandProblem's), for the interior's Z: the grid's own groups, each place's offset and
  // types.
  std::vector<CellIndex> cell;
  // Per class, a positive weight per row.
  std::vector<std::vector<Rational>> weights;
};

struct ClassZeroSummand {
  // Z_c for each class, n × n, symmetric where the block is; every group sums to exactly 0.
  std::vector<std::vector<std::vector<Rational>>> z;
  // A ≥ max_c ‖diag(√w_c)·(k + Z_c)·diag(√w_c)‖, certified as zero_summand's is, never above the bound with every
  // Z_c = 0.
  Rational bound;
};

// The cell's own groups: the pairs of rows (i, j) at one offset (corner_j − corner_i) and one pair of types, a periodic
// grid's places where every element is alike. error.misuse for corners of different lengths.
std::expected<std::vector<std::vector<std::pair<std::size_t, std::size_t>>>, Error>
cell_groups(const std::vector<CellIndex> &cell);

// The zero summand of `problem` and its certificate: the least of its candidates' bounds (Z = 0 first, so that it is
// kept where nothing is better). A symmetric block takes a symmetric Z, any other a general one. error.misuse for an
// empty or ragged block, no moduli, a group entry outside the block, or a cell of another length than the block's.
// Refusals: error.budget_exceeded where the work budget does not suffice (math.work), the kernel of the constraints
// charged its entries before it is made; undecided where no ball separates the roots of a certificate
// (math.unseparated-roots): the caller then assembles without a zero summand (Z = 0). Its work is charged to ctx's
// meter.
std::expected<ZeroSummand, Error> zero_summand(const Context &ctx, const ZeroSummandProblem &problem);

// The classes' Zs: the interior's Z (zero_summand of the cell's own groups) in every class, each group's remainder
// split evenly over its entries, and a row whose entries are all free dropped (its row and column of k + Z_c zero);
// where an entry would take two values (two groups through it remain unevenly), every Z_c = 0. error.misuse for an
// empty or ragged block, no classes, a group entry outside its class and the block, or weights that are not one
// positive value per row of each class; the refusals of zero_summand.
std::expected<ClassZeroSummand, Error> class_zero_summand(const Context &ctx, const ClassZeroSummandProblem &problem);

// A ≥ max_E ‖E·k‖, certified as zero_summand's bound is: the bound with no zero summand (Z = 0), which an assembly that
// needs no Z takes where zero_summand refuses or is undecided (two-phase assembly's select). Refusals as
// zero_summand's certificate: error.budget_exceeded (math.work), undecided (math.unseparated-roots); error.misuse as
// zero_summand's for the block and the moduli.
std::expected<Rational, Error> plain_bound(const Context &ctx, const std::vector<std::vector<Rational>> &block,
                                           const std::vector<Rational> &moduli);

} // namespace marble::math
