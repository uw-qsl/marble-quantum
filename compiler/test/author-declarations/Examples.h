#pragma once
#include "Construct/Declaration.h"
#include "Normalize/Declarations/Rule.h"

namespace marble::header_examples {
using namespace marble::declaration;
// The rules the examples wait for, here rules that never apply.
struct NeverApplies {
  [[nodiscard]] Pattern lhs() const { return Formula(0); }
  [[nodiscard]] Formula rhs() const { return 0; }
  [[nodiscard]] Condition when() const { return false; }
};
struct PinnedSumCollapse : Rule<"fixture pinned sum collapse">, NeverApplies {};
struct InnerSumProduct : Rule<"fixture inner sum product">, NeverApplies {};
struct SumLifting : Rule<"fixture sum lifting">, NeverApplies {};
struct EntrySum : Rule<"fixture entry sum">, NeverApplies {};
struct Distribution : Rule<"fixture distribution">, NeverApplies {};
struct ScaleExtraction : Rule<"fixture scale extraction">, NeverApplies {};
struct ExponentialSplit;
struct DropFullTurns : Rule<"drop full turns"> {
  Matched<Formula> rest;
  Matched<Index> modulus{does_not_read(any_index)};
  Matched<Index> turns;

  [[nodiscard]] Pattern lhs() const { return phase(rest + modulus * turns, modulus); }
  [[nodiscard]] Formula rhs() const { return phase(rest, modulus); }
  [[nodiscard]] Condition when() const { return modulus != 0; }
};
struct ConstantExtraction
    : Rule<"constant extraction",
           WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting, EntrySum, Distribution, ExponentialSplit>> {
  Each<Formula> constant{does_not_read(any_index)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(constant * rest); }
  [[nodiscard]] Matrix rhs() const { return constant * entry_comprehension(rest); }
  [[nodiscard]] Condition when() const { return constant.size() >= 1; }
};

struct ShiftInterval : Rule<"shift interval"> {
  Matched<Index> value{reads(any_index)};
  Matched<Index> shift{does_not_read(any_index)};
  Matched<Index> quotient{does_not_read(any_index)};

  const Formula selected = bracket((value >> shift) == quotient);
  Matched<Formula> entry{contains_exactly_one(selected)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Formula scale = power(2, shift);
    return entry_comprehension(
        substitute(entry, selected, bracket(quotient * scale <= value) * bracket(value < (quotient + 1) * scale)));
  }
  [[nodiscard]] Condition when() const { return shift >= 0; }
};

struct BracketComplement : Rule<"bracket complement"> {
  Matched<Condition> condition;
  Any<Formula> factor{matches(bracket(condition))};
  Each<Formula> rest{!matches(bracket(Formula{})) || matches(bracket(Formula{} == Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(factor * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] Condition when() const {
    return !matches(factor, bracket(Formula{} == Formula{})) && factors_of(factor).size() == 1;
  }
};
[[nodiscard]] inline Each<Formula> groups_of_terms_sharing_an_axis(Formula exponent) {
  return summands_of(exponent, groups_of_axes_sharing_a_term(summands_of(exponent)));
}

struct ExponentialSplitOfExp : Case {
  Matched<Formula> exponent;

  [[nodiscard]] Pattern lhs() const { return exp(exponent); }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return product_over(part, exp(part));
  }
  [[nodiscard]] Condition when() const { return groups_of_terms_sharing_an_axis(exponent).size() >= 2; }
};

struct ExponentialSplitOfPhase : Case {
  Matched<Formula> exponent;
  Matched<Formula> modulus;

  [[nodiscard]] Pattern lhs() const { return phase(exponent, modulus); }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return product_over(part, phase(part, modulus));
  }
  [[nodiscard]] Condition when() const { return groups_of_terms_sharing_an_axis(exponent).size() >= 2; }
};

struct ExponentialSplit : Rule<"exponential split", Cases<ExponentialSplitOfExp, ExponentialSplitOfPhase>,
                               WaitsFor<EntrySum, Distribution>> {};
struct SumSinking : Rule<"sum sinking", WaitsFor<PinnedSumCollapse, ScaleExtraction>> {
  Matched<Index> x;
  Each<Formula> summed{reads(x)};
  Each<Formula> rowScale{reads(row), does_not_read(column), does_not_read(x)};
  Each<Formula> columnScale{reads(column), does_not_read(row), does_not_read(x)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return sum_over(x, entry_comprehension(summed * rowScale * columnScale * rest)); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(sum_over(x, summed) * as_written(rowScale * columnScale * rest));
  }
  [[nodiscard]] Condition when() const {
    const Matrix summand = entry_comprehension(summed * rowScale * columnScale * rest);
    return summed.size() >= 1 && !(reads(summed, row) && reads(summed, column)) &&
           (rowScale.size() + columnScale.size() == 0 || !applies<ScaleExtraction>(summand));
  }
};
struct WalshHadamard : Construction<{.family = "Walsh–Hadamard", .name = "H"}> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(power(-1, parity(row & column))); }
  [[nodiscard]] Condition when() const { return is_power_of_two(row.range().size()) && row.range() == column.range(); }
  [[nodiscard]] Formula subnormalization() const { return power(row.range().size(), Formula(1) / 2); }
  [[nodiscard]] Circuit circuit() const { return h(column.qubits()); }
};

struct DiagonalOfParityPhase : Construction<{.family = "diagonal", .name = "parity phase"}> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row == column) * phase(parity(row), 4)); }
  [[nodiscard]] Condition when() const { return is_power_of_two(row.range().size()) && row.range() == column.range(); }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const {
    return compute_use_uncompute({
        .temporary_qubits = 1,
        .compute = [&](Qubits temporary) { return parity_into(temporary[0], column.qubits()); },
        .use = [&](Qubits temporary) { return controlled_by(temporary[0], multiply_amplitude_by(phase(1, 4))); },
    });
  }
};

struct IntervalDiagonal : Construction<{.family = "diagonal", .name = "predicate"}> {
  Matched<Index> pastLastRow{does_not_read(any_index)};

  [[nodiscard]] Pattern lhs() const { return diagonal_with_entry(bracket(row < pastLastRow), row.range()); }
  [[nodiscard]] Condition when() const {
    return row.axes().size() == 1 && pastLastRow >= 0 && pastLastRow <= row.range().size();
  }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const { return postselect(row.in(Range(pastLastRow))); }
};

struct Increment : Construction<{.family = "shift", .name = "increment"}> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row == mod(column + 1, row.range().size()))); }
  [[nodiscard]] Condition when() const {
    return row.axes().size() == 1 && row.range() == column.range() && is_power_of_two(row.range().size());
  }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const {
    const Qubits data = column.qubits();
    return repeat(Range(data.width()), [&](Index j) {
      const Index k = data.width() - 1 - j;
      return controlled_by(data.lowest(k), x(data[k]));
    });
  }
};

struct MaskedZOrX : Construction<{.family = "pauli", .name = "masked z or x"}> {
  Matched<Index> mask{does_not_read(any_index)};

  [[nodiscard]] Pattern lhs() const {
    const Index size = row.range().size();
    return entry_comprehension(bracket(row == (column ^ (size - 1 - mask))) * power(-1, parity(column & mask)));
  }
  [[nodiscard]] Condition when() const {
    return row.axes().size() == 1 && row.range() == column.range() && is_power_of_two(row.range().size()) &&
           mask >= 0 && mask < row.range().size();
  }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const {
    const Qubits data = column.qubits();
    return repeat(Range(data.width()), [&](Index k) { return if_(((mask >> k) & 1) == 1, z(data[k]), x(data[k])); });
  }
};

struct MaskPhase : Construction<{.family = "diagonal", .name = "mask phase"}> {
  Matched<Index> mask{does_not_read(any_index)};

  [[nodiscard]] Pattern lhs() const {
    return diagonal_with_entry(phase(bracket((row & mask) == mask), 4), row.range());
  }
  [[nodiscard]] Condition when() const {
    return row.axes().size() == 1 && is_power_of_two(row.range().size()) && mask > 0 && mask < row.range().size();
  }
  [[nodiscard]] Formula subnormalization() const { return 1; }
  [[nodiscard]] Circuit circuit() const {
    const Qubits selected = row.qubits().where([&](Index k) { return ((mask >> k) & 1) == 1; });
    return compute_use_uncompute({
        .temporary_qubits = 1,
        .compute = [&](Qubits temporary) { return controlled_by(selected, x(temporary[0])); },
        .use = [&](Qubits temporary) { return controlled_by(temporary[0], multiply_amplitude_by(phase(1, 4))); },
    });
  }
};
} // namespace marble::header_examples
