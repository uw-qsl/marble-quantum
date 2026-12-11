#pragma once

// The family reader of a Walsh sum: a diagonal whose weight is a sum of products of up to two affine forms in the signs
// of a register's bits, read as groups of windows.

#include "Construct/DiagonalEntry.h"
#include "Construct/MatrixFacts.h"

namespace marble::declaration {

// One window of a group: where it starts for the family index k (start + step · k, modulo `modulus` where given),
// its length n, whether its bits weigh 2^b, whether it has a head qubit (c0 is not 0), the head's Ry angle, and
// the phase turn of its window branch (none where 0). All closed, in the parameters.
struct WalshWindow {
  Formula start;
  Formula step;
  std::optional<Formula> modulus;
  Formula n;
  bool doubling;
  bool headed;
  Formula theta;
  std::optional<Formula> turn;
};
struct WalshGroup {
  Formula extent;
  Formula amplitude;            // the square root of its weight's magnitude: its amplitude in the groups' state
  std::optional<Formula> phase; // its phase under its selection, none where 0
  std::vector<WalshWindow> windows;
};
// The weight as written, then expanded with like terms added: each a list of groups.
struct WalshReading {
  Formula weight; // the readings' total weight: the subnormalization of its circuit, less the coefficient
  std::vector<WalshGroup> groups;
};

// A closed coefficient times the weight read as each way of grouping it: its scale and its readings.
struct WalshSumTerms {
  Formula scale;
  std::vector<WalshReading> readings;
  // What the first reading shows of the matrix: its entry where every sign is +1 (x = 0) and, on a register that is
  // full, where every sign is -1 (the last x), each at most sigma_1; and whether one of them is the subnormalization.
  MatrixFacts facts;
};
// None where the diagonal's weight is not such a sum, or reads family indices.
[[nodiscard]] std::optional<WalshSumTerms> walsh_sum_terms(const EntryRegisters &registers);

} // namespace marble::declaration
