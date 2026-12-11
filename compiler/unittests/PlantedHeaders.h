#pragma once

// Headers the class test plants beside the registered ones, to check that a header can only add candidates or decline
// (HeaderAttemptTest.cpp). Each applies an operation that takes only a number (parity, a bitwise and) to a
// coordinate, in its pattern or in its condition. On a matrix whose rows have two axes the coordinate is a tuple, and
// that formula cannot be written: so on the diagonal the entry loader writes (EntryLoadTerms.cpp: the rows' and the
// columns' registers joined into one coordinate of two axes, ($p.1, $p.2), even for a 4 x 4 matrix) and on a
// Kronecker product's coordinates. There the header must decline, and no other construction's or rule's result may
// change. None ever offers a circuit or a right side
// that differs from its subject (their conditions hold nowhere, their right sides are their subjects), so beside them
// every other result is the same as without them.

#include <vector>

#include "Construct/ConstructionAdapter.h"
#include "Construct/Declaration.h"
#include "Construct/EntryReaders.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// (-1)^parity(column) on the diagonal: the sign read from phase(e, 2) is compared with parity(column).
struct PlantedParityInThePattern : Construction<{.family = "planted parity in the pattern", .name = "parity"}> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row == column) * power(-1, parity(column))); }
  [[nodiscard]] Condition when() const { return row.range().size() < 1; }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const { return z(column.qubits()); }
};

// (-1)^parity(row & column) on the diagonal: a bitwise and of the two coordinates.
struct PlantedAndInThePattern : Construction<{.family = "planted and in the pattern", .name = "and"}> {
  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(bracket(row == column) * power(-1, parity(row & column)));
  }
  [[nodiscard]] Condition when() const { return row.range().size() < 1; }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const { return z(column.qubits()); }
};

// Any diagonal, and parity(row) asked by the condition.
struct PlantedParityInTheCondition : Construction<{.family = "planted parity in the condition", .name = "parity"}> {
  Matched<Formula> weight;
  [[nodiscard]] Pattern lhs() const { return as_written(diagonal_with_entry(weight, row.range())); }
  [[nodiscard]] Condition when() const { return parity(row) == 2; }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const { return z(column.qubits()); }
};

// Any entry, and parity(row) asked by the condition; its right side is its subject.
struct PlantedRuleParityInTheCondition : Rule<"planted: parity of the row in the condition"> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return parity(row) == 2; }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry); }
};

// (-1)^parity(row) as a factor of the entry; its right side is its subject.
struct PlantedRuleParityInThePattern : Rule<"planted: parity of the row in the pattern"> {
  Matched<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rest * power(-1, parity(row))); }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * power(-1, parity(row))); }
};

} // namespace marble::declaration

namespace marble::compile::testing {

// The planted constructions, each as the catalogue holds a header.
inline std::vector<const construct::Construction *> plantedConstructions() {
  return {&construct::declaration::constructionFor<declaration::PlantedParityInThePattern>(),
          &construct::declaration::constructionFor<declaration::PlantedAndInThePattern>(),
          &construct::declaration::constructionFor<declaration::PlantedParityInTheCondition>()};
}

} // namespace marble::compile::testing
