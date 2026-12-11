// What the header host must never do: publish a matrix other than the one it rewrites, take a header it cannot read,
// skip a wait, or read a sum's terms more than once. Each test is a class: repeated placeholders, scale coefficients,
// numbers, the sides' sorts, term assignment, the work of an Any, waits in every scheduler and query, list reads.
#include "../test/author-declarations/Examples.h"
#include "HeaderRuleFixture.h"
#include "RuleValues.h"
#include "Saturate/Seed.h"
#include "marble/compiler/Report.h"
#include "marble/math/CompactViews.h"
#include "marble/math/ExactEval.h"
#include "marble/math/Formula.h"
#include "marble/math/Integer.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace marble::header_host_test {
using namespace marble::declaration;

// Repeated placeholders: every use of a single-value placeholder is the same value.
template <class Sort> struct SubtractSelf : Rule<"subtract self"> {
  Matched<Sort> same;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(same - same); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(Formula(0)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct SamePhaseArguments : Rule<"same phase arguments"> {
  Matched<Formula> argument;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(phase(argument, argument)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(1); }
  [[nodiscard]] Condition when() const { return true; }
};

struct RepeatedMatrix : Rule<"repeated matrix"> {
  Matched<Matrix> matrix;
  [[nodiscard]] Pattern lhs() const { return Matrix(matrix) + Matrix(matrix); }
  [[nodiscard]] Matrix rhs() const { return Formula(2) * Matrix(matrix); }
  [[nodiscard]] Condition when() const { return true; }
};

// A requirement that binds a placeholder binds the same value the other uses do.
struct RejectedCapture : Rule<"rejected capture"> {
  Matched<Formula> exponent;
  Any<Formula> picked{matches(phase(exponent, 4)), reads(row)};
  Each<Formula> other{matches(phase(exponent, 8))};
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * other); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(phase(exponent, 4) * phase(exponent, 8)); }
  [[nodiscard]] Condition when() const { return true; }
};

// Scale coefficients: a coefficient meets its requirements like any other value.
struct StripUnitScale : Rule<"strip unit scale"> {
  Matched<Formula> coefficient{matches(Formula(1))};
  Matched<Matrix> matrix;
  [[nodiscard]] Pattern lhs() const { return Formula(coefficient) * Matrix(matrix); }
  [[nodiscard]] Matrix rhs() const { return matrix; }
  [[nodiscard]] Condition when() const { return true; }
};

// Numbers: index division rounds down, and a literal keeps its sign and magnitude.
template <int Numerator, int Denominator, int Floor> struct IndexDivision : Rule<"index division"> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(Formula(Floor) * column); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension((Index(Numerator) / Index(Denominator)) * column); }
  [[nodiscard]] Condition when() const { return true; }
};

template <int Numerator, int Denominator, int Floor> struct IndexQuotient : Rule<"index quotient"> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(Formula(Floor)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(Index(Numerator) / Index(Denominator)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct WideLiteral : Rule<"wide literal"> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(Formula(std::numeric_limits<std::uint64_t>::max())); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(power(Formula(2), Index(64)) - 1); }
  [[nodiscard]] Condition when() const { return true; }
};

// The sides' sorts: a matrix left side with a formula right side, or the reverse, is not read.
struct MatrixLeftFormulaRight : Rule<"matrix left formula right"> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(Formula(7)); }
  [[nodiscard]] Formula rhs() const { return 0; }
  [[nodiscard]] Condition when() const { return true; }
};

struct FormulaLeftMatrixRight : Rule<"formula left matrix right"> {
  [[nodiscard]] Pattern lhs() const { return Formula(7); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(Formula(0)); }
  [[nodiscard]] Condition when() const { return true; }
};

// A term made outside the header belongs to no case of it.
inline const Formula sharedTwo = 2;
struct ForeignTerm : Rule<"foreign term"> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(exp(sharedTwo)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(exp(Formula(2))); }
  [[nodiscard]] Condition when() const { return true; }
};

// Term assignment in nested groupings, and the overlap check at the grouping the terms are matched in.
struct NestedProduct : Rule<"nested product"> {
  Each<Formula> rowTerms{reads(row)};
  Each<Formula> columnTerms{reads(column)};
  [[nodiscard]] Pattern lhs() const { return exp(rowTerms * columnTerms); }
  [[nodiscard]] Formula rhs() const { return exp(columnTerms * rowTerms); }
  [[nodiscard]] Condition when() const { return true; }
};

struct NestedSum : Rule<"nested sum"> {
  Each<Formula> horizontal{reads(row)};
  Each<Formula> vertical{reads(column)};
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(exp(horizontal + vertical)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(exp(vertical + horizontal)); }
  [[nodiscard]] Condition when() const { return true; }
};

// The work of an Any.
struct NeedColumnFactor : Rule<"need column factor"> {
  Any<Formula> picked{reads(column)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * picked); }
  [[nodiscard]] Condition when() const { return true; }
};

// Waits: a header that waits for a rule is held back in every scheduler and every query.
struct AwaitSplit : Rule<"await split", WaitsFor<normalize::ExponentialSplit>> {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry) + entry_comprehension(0); }
  [[nodiscard]] Condition when() const { return true; }
};

struct OnlyWhereExtractionReady : Rule<"extraction readiness"> {
  Matched<Matrix> value;
  [[nodiscard]] Pattern lhs() const { return Matrix(value); }
  [[nodiscard]] Matrix rhs() const { return value; }
  [[nodiscard]] Condition when() const { return applies<normalize::ConstantExtraction>(Matrix(value)); }
};

struct AsConstantExtractionWrites : Rule<"as constant extraction writes"> {
  Matched<Matrix> value;
  [[nodiscard]] Pattern lhs() const { return Matrix(value); }
  [[nodiscard]] Matrix rhs() const { return rewritten_by<normalize::ConstantExtraction>(Matrix(value)); }
  [[nodiscard]] Condition when() const { return true; }
};

// List reads: an Each matched in a product can be read as a list, and every use of an Any is placed.
struct ProductOfCapturedTerms : Rule<"product of captured terms"> {
  Each<Formula> factors;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(Formula(2) * factors); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(Formula(2) * product_over(factors, factors)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct RowTermsAsAList : Rule<"row terms as a list"> {
  Each<Formula> rowTerms{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rowTerms * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(product_over(rowTerms, rowTerms) * rest); }
  [[nodiscard]] Condition when() const { return true; }
};

struct AnyReusedInside : Rule<"any reused inside"> {
  Any<Formula> selected{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(selected * exp(selected) * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * selected * exp(selected)); }
  [[nodiscard]] Condition when() const { return true; }
};

// Every case that matches applies, each with a sound result.
struct BracketCase : Case {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry) + entry_comprehension(0); }
  [[nodiscard]] Condition when() const { return true; }
};
struct AdditionalBracketCase : Case {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(0) + entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
};
struct FalseBracketCase : Case {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(0); }
  [[nodiscard]] Condition when() const { return false; }
};
struct AllCases : Rule<"all cases", Cases<BracketCase, FalseBracketCase, AdditionalBracketCase>> {};

// Exploration publishes a header's result in both orientations, by value.
struct RowBracketOnly : Rule<"row bracket only"> {
  Matched<Condition> condition;
  Any<Formula> selected{matches(bracket(condition)), reads(row), does_not_read(column)};
  Each<Formula> rest{!matches(bracket(Formula{}))};
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(selected * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] Condition when() const { return true; }
};

// A Matched<Index> that no sum binds takes an integer of the value: here a factor that reads no index.
struct IntegerFactorLast : Rule<"integer factor last"> {
  Matched<Index> count{does_not_read(any_index)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(count * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * count); }
  [[nodiscard]] Condition when() const { return true; }
};

// range() of a Matched<Index> that no sum or product runs over: it matches an integer, which has no range (a fault,
// named).
struct RangeOfAnInteger : Rule<"range of an integer"> {
  Matched<Index> count{does_not_read(any_index)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(count * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * count); }
  [[nodiscard]] Condition when() const { return row.in(count.range()); }
};

// product_over(list, bracket(c)) == 1 asks c of each term of the list; its negation, of some term.
struct EveryFactorReadsTheRow : Rule<"every factor reads the row"> {
  Matched<Formula> scale{does_not_read(any_index)};
  Each<Formula> factor;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(scale * factor); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(factor * scale); }
  [[nodiscard]] Condition when() const { return product_over(factor, bracket(reads(factor, row))) == 1; }
};

struct SomeFactorMissesTheRow : Rule<"some factor misses the row"> {
  Matched<Formula> scale{does_not_read(any_index)};
  Each<Formula> factor;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(scale * factor); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(factor * scale); }
  [[nodiscard]] Condition when() const { return !(product_over(factor, bracket(reads(factor, row))) == 1); }
};

// A formula case that rewrites every factor in one step beside a matrix case: a fault of the header, named.
struct EveryPhaseTurns : Case {
  Matched<Formula> exponent;
  Matched<Formula> modulus;
  [[nodiscard]] Pattern lhs() const { return phase(exponent, modulus); }
  [[nodiscard]] Formula rhs() const { return phase(exponent + modulus, modulus); }
  [[nodiscard]] Condition when() const { return true; }
};

struct TheEntryAsItIs : Case {
  Matched<Formula> entry;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Condition when() const { return true; }
};

struct FactorAndMatrixCases : Rule<"factor and matrix cases", Cases<EveryPhaseTurns, TheEntryAsItIs>> {};

// A formula case on a sum over an index beside a matrix case: both read, each at its own subject.
struct OneTermOfASum : Case {
  Matched<Index> k;
  Matched<Formula> value{does_not_read(k)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return sum_over(k, bracket(k == value) * rest); }
  [[nodiscard]] Formula rhs() const { return bracket(value.in(k.range())) * substitute(rest, k, value); }
  [[nodiscard]] Condition when() const { return true; }
};

struct SumAndMatrixCases : Rule<"sum and matrix cases", Cases<OneTermOfASum, TheEntryAsItIs>> {};

// A requirement that reads what the placeholder's matches(...) binds would be asked before it is bound: a fault.
struct ReadsWhatItsShapeBinds : Rule<"reads what its shape binds"> {
  Matched<Condition> condition;
  Any<Formula> picked{matches(bracket(condition)), !matches(bracket(!condition))};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * picked); }
  [[nodiscard]] Condition when() const { return true; }
};

// The same placeholder with the second test in when(): read, and it applies where the bracket's condition is not
// the negation of another factor's.
struct ShapeThenCondition : Rule<"shape then condition"> {
  Matched<Condition> condition;
  Any<Formula> picked{matches(bracket(condition)), reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(picked * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * picked); }
  [[nodiscard]] Condition when() const { return !matches(picked, bracket(!condition)); }
};

// each_term(p): every term of the entry that p matches, with when() holding, rewritten in one application; here the
// factors that read the row move behind the others.
struct EveryRowTermTurns : Rule<"every row term turns"> {
  Each<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(factor * rest)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(each_term(rest * factor)); }
  [[nodiscard]] Condition when() const { return factor.size() >= 1 && rest.size() >= 1; }
};

// each_term written anywhere but directly inside entry_comprehension in both sides, an Any inside it, multiplied_out
// of a list that no placeholder took, and a case with each_term beside one without: each a named fault.
struct EachTermOnTheLeftOnly : Rule<"each term on the left only"> {
  Each<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(factor * rest)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * factor); }
  [[nodiscard]] Condition when() const { return true; }
};

struct EachTermInsideAProduct : Rule<"each term inside a product"> {
  Each<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(factor) * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(each_term(factor) * rest); }
  [[nodiscard]] Condition when() const { return true; }
};

struct EachTermInEachTerm : Rule<"each term in each term"> {
  Each<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(each_term(factor * rest))); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(each_term(each_term(rest * factor))); }
  [[nodiscard]] Condition when() const { return true; }
};

struct AnAnyInEachTerm : Rule<"an any in each term"> {
  Any<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(factor * rest)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(each_term(rest * factor)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct MultipliedOutOfSummands : Rule<"multiplied out of summands"> {
  Each<Formula> mixed{matches(Formula{} + Formula{}), reads(row), reads(column)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(mixed * rest)); }
  [[nodiscard]] Matrix rhs() const {
    const Each<Formula> choice = multiplied_out(summands_of(mixed));
    return entry_comprehension(each_term(sum_over(choice, choice * rest)));
  }
  [[nodiscard]] Condition when() const { return mixed.size() >= 1; }
};

struct EveryTermTurns : Case {
  Each<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(each_term(factor * rest)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(each_term(rest * factor)); }
  [[nodiscard]] Condition when() const { return factor.size() >= 1; }
};

struct EachTermBesideAnotherCase : Rule<"each term beside another case", Cases<EveryTermTurns, TheEntryAsItIs>> {};

// first_in_fixed_order(...) anywhere but around a sum over an index or an Any<Formula> that is a factor of the entry in
// lhs(): in rhs(), around a Matched<Formula>, and inside another factor. Each a named fault. A condition that asks
// how a value is written: !matches(value, 0) instead of value != 0.
struct NotMatchingALiteral : Rule<"not matching a literal"> {
  Matched<Formula> base;
  Matched<Formula> exponent{reads(row), reads(column)};
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(power(base, exponent)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(power(base, exponent)); }
  [[nodiscard]] Condition when() const { return !matches(base, 0) && !matches(base, Formula(1) / 2); }
};

// The same with each condition written by value, and a shape test (a sum), which is no literal.
struct NotEqualToALiteral : Rule<"not equal to a literal"> {
  Matched<Formula> base;
  Matched<Formula> exponent{reads(row), reads(column)};
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(power(base, exponent)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(power(base, exponent)); }
  [[nodiscard]] Condition when() const { return base != 0 && !matches(base, Formula{} + Formula{}); }
};

struct FirstInFixedOrderOnTheRight : Rule<"first in fixed order on the right"> {
  Matched<Index> x;
  Matched<Formula> summed{reads(row), reads(column)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rest * sum_over(x, summed)); }
  [[nodiscard]] Matrix rhs() const { return sum_over(x, entry_comprehension(first_in_fixed_order(rest * summed))); }
  [[nodiscard]] Condition when() const { return true; }
};

struct FirstInFixedOrderOfNoSum : Rule<"first in fixed order of no sum"> {
  Matched<Formula> factor{reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rest * first_in_fixed_order(factor)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(factor * rest); }
  [[nodiscard]] Condition when() const { return true; }
};

// first_in_fixed_order around an Any<Formula> that is a factor of the entry: of the sums that read the row, the one
// first in the fixed order of values moves to the end, whatever order the factors are written in.
struct FirstRowSumGoesLast : Rule<"first row sum goes last"> {
  Any<Formula> sum{matches(Formula{} + Formula{}), reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(first_in_fixed_order(sum) * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * sum); }
  [[nodiscard]] Condition when() const { return rest.size() >= 1; }
};

// The same Any standing inside another factor: no factor of the entry.
struct FirstInFixedOrderOfAnAnyInsideAFactor : Rule<"first in fixed order of an any inside a factor"> {
  Any<Formula> sum{matches(Formula{} + Formula{}), reads(row)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rest * power(first_in_fixed_order(sum), 2)); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * sum * sum); }
  [[nodiscard]] Condition when() const { return true; }
};

struct FirstInFixedOrderInsideAFactor : Rule<"first in fixed order inside a factor"> {
  Matched<Index> x;
  Matched<Formula> summed{reads(row), reads(column)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const {
    return entry_comprehension(rest * (first_in_fixed_order(sum_over(x, summed)) + 1));
  }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest * (sum_over(x, summed) + 1)); }
  [[nodiscard]] Condition when() const { return true; }
};

} // namespace marble::header_host_test

namespace marble::normalize {
namespace {

namespace headers = marble::header_rules_test;
namespace host = marble::header_host_test;
using namespace header_test;

// The right sides a rule writes at `term` where its schedule allows them.
template <class Header> std::optional<std::vector<TermId>> rights(Program &source, TermId term) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  auto &build = *source.build;
  const auto &rule = ruleFor<Header>;
  const auto found = rule.match(build.queries(), term, {}, Operands::readAsTheyStand);
  if (mlir::failed(found)) {
    return std::nullopt;
  }
  std::vector<TermId> result;
  for (const auto &redex : found->redexes) {
    if (redex.patternRefusal) {
      continue;
    }
    const auto allowed = rule.condition(build.queries(), redex, {});
    if (mlir::failed(allowed)) {
      return std::nullopt;
    }
    if (!*allowed) {
      continue;
    }
    const auto built = rule.build(build, redex, {});
    if (mlir::failed(built) || !built->term) {
      return std::nullopt;
    }
    result.push_back(*built->term);
  }
  return result;
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Every right side the rule writes at `entry` has the entry's value, and there are `expected` of them.
template <class Header> void expectSoundRights(Program &source, TermId subject, std::size_t expected) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  const auto rewritten = rights<Header>(source, subject);
  ASSERT_TRUE(rewritten.has_value());
  EXPECT_EQ(rewritten->size(), expected) << text(source.build->terms(), subject);
  math::ExactExprs exact(source.build->queries().context(), source.build->queries().formulas());
  for (const TermId result : *rewritten) {
    EXPECT_TRUE(testing::sameRuleValue(source.build->terms(), subject, result, exact, {}))
        << text(source.build->terms(), subject) << " -> " << text(source.build->terms(), result);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

template <class Header> void expectSoundRights(Program &source, std::string_view entry, std::size_t expected) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  SCOPED_TRACE(entry);
  const auto subject = comprehension(*source.build, source.type, entry);
  ASSERT_TRUE(subject.has_value());
  expectSoundRights<Header>(source, *subject, expected);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, RepeatedPlaceholdersAreOneValue) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  for (const auto size : {"1", "2", "3"}) {
    auto source = header_test::program(size);
    ASSERT_TRUE(source);
    for (const auto &[entry, expected] :
         {std::pair{"$row - $row", 1U}, {"$row - $column", 0U}, {"$column - $row", 0U}, {"$column - $column", 1U}}) {
      expectSoundRights<host::SubtractSelf<marble::declaration::Index>>(*source, entry, expected);
      expectSoundRights<host::SubtractSelf<marble::declaration::Formula>>(*source, entry, expected);
    }
    expectSoundRights<host::SamePhaseArguments>(*source, "phase($row + 1, $row + 1)", 1);
    expectSoundRights<host::SamePhaseArguments>(*source, "phase($row + 1, $column + 2)", 0);
    expectSoundRights<host::SamePhaseArguments>(*source, "phase($column + 2, $row + 1)", 0);
  }
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  auto &build = *source->build;
  const auto rowMatrix = comprehension(build, source->type, "$row + 1");
  const auto columnMatrix = comprehension(build, source->type, "$column + 2");
  ASSERT_TRUE(rowMatrix && columnMatrix);
  for (const auto operands : {std::array{*rowMatrix, *rowMatrix}, std::array{*rowMatrix, *columnMatrix},
                              std::array{*columnMatrix, *rowMatrix}}) {
    const auto subject = build.join(Kind::add, source->type, operands);
    ASSERT_TRUE(mlir::succeeded(subject));
    expectSoundRights<host::RepeatedMatrix>(*source, *subject, operands[0] == operands[1] ? 1 : 0);
  }
  for (const auto *entry : {"phase($row,4)*phase($row,8)", "phase($row,8)*phase($row,4)"}) {
    expectSoundRights<host::RejectedCapture>(*source, entry, 1);
  }
  for (const auto *entry : {"phase($column,4)*phase($row,8)", "phase($row,8)*phase($column,4)",
                            "phase($row,4)*phase($column,8)", "phase($column,8)*phase($row,4)"}) {
    expectSoundRights<host::RejectedCapture>(*source, entry, 0);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, AScaleCoefficientMeetsItsRequirements) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  auto &build = *source->build;
  const auto body = comprehension(build, source->type, "$row + 1");
  ASSERT_TRUE(body);
  for (const int coefficient : {1, 2, -3, 0}) {
    SCOPED_TRACE(coefficient);
    const auto scalar = build.integer(math::Integer(coefficient));
    ASSERT_TRUE(mlir::succeeded(scalar));
    const auto subject = build.scale(*scalar, *body);
    ASSERT_TRUE(mlir::succeeded(subject));
    if (build.terms().at(*subject).kind != Kind::scale) {
      expectSoundRights<host::StripUnitScale>(*source, *subject, 0);
      continue;
    }
    expectSoundRights<host::StripUnitScale>(*source, *subject, coefficient == 1 ? 1 : 0);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, IndexDivisionRoundsDown) {
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  expectSoundRights<host::IndexDivision<7, 2, 3>>(*source, "3 * $column", 1);
  expectSoundRights<host::IndexDivision<-7, 2, -4>>(*source, "-4 * $column", 1);
  expectSoundRights<host::IndexDivision<6, 2, 3>>(*source, "3 * $column", 1);
  expectSoundRights<host::IndexQuotient<4, 2, 2>>(*source, "2", 1);
  expectSoundRights<host::IndexQuotient<3, 2, 1>>(*source, "1", 1);
  expectSoundRights<host::IndexQuotient<-3, 2, -2>>(*source, "-2", 1);
  expectSoundRights<host::IndexQuotient<0, 3, 0>>(*source, "0", 1);
}

TEST(HeaderHost, ALiteralKeepsItsSignAndMagnitude) {
  auto source = header_test::program("2");
  ASSERT_TRUE(source);
  expectSoundRights<host::WideLiteral>(*source, "18446744073709551615", 1);
  expectSoundRights<host::WideLiteral>(*source, "-1", 0);
}

// The case is not read, and matching it fails with the message that says so.
template <class Header> void expectNotRead(std::string_view phrase) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  const auto &unread = declaration::unreadConstruct<Header>();
  ASSERT_TRUE(unread.has_value()) << Header::name;
  EXPECT_NE(unread->find(phrase), std::string::npos) << *unread;
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  const auto subject = comprehension(*source->build, source->type, "3 * $column");
  ASSERT_TRUE(subject);
  std::vector<std::string> diagnostics;
  const mlir::ScopedDiagnosticHandler handler(&source->context, [&](mlir::Diagnostic &diagnostic) {
    diagnostics.push_back(diagnostic.str());
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(ruleFor<Header>.match(source->build->queries(), *subject, {}, Operands::readAsTheyStand)));
  EXPECT_EQ(diagnostics, std::vector{*unread});
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, TheSidesHaveOneSort) {
  expectNotRead<host::MatrixLeftFormulaRight>("the left side is a matrix and the right side is a formula");
  expectNotRead<host::FormulaLeftMatrixRight>("the left side is a formula and the right side is a matrix");
}

TEST(HeaderHost, ATermFromOutsideTheHeaderIsReportedAtTheHeader) {
  expectNotRead<host::ForeignTerm>("term belongs to a different declaration");
}

// The entries of `left` and `right`, two comprehensions, are the same exact values at every (row, column) of `at`.
void expectSameEntries(Program &source, TermId left, TermId right, llvm::ArrayRef<math::Integer> at,
                       llvm::ArrayRef<std::string_view> names) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a Program from program() always holds its build
  const Term &one = source.build->terms().at(left);
  const Term &other = source.build->terms().at(right);
  ASSERT_EQ(one.kind, Kind::comp);
  ASSERT_EQ(other.kind, Kind::comp);
  math::ExactExprs exact(source.build->queries().context(), source.build->queries().formulas());
  // NOLINTEND(bugprone-unchecked-optional-access)
  const math::Names tables;
  math::Denoter denoter(exact, tables);
  for (std::size_t i = 0; i < at.size(); ++i) {
    for (std::size_t j = 0; j < at.size(); ++j) {
      SCOPED_TRACE(std::format("row {}, column {}", names[i], names[j]));
      const auto value = denoter.scalar(one.formula, {{one.row, {at[i]}}, {one.col, {at[j]}}});
      const auto rewritten = denoter.scalar(other.formula, {{other.row, {at[i]}}, {other.col, {at[j]}}});
      ASSERT_TRUE(value.has_value() && rewritten.has_value());
      EXPECT_EQ(exact.equals(*value, *rewritten), math::Truth::yes);
    }
  }
}

TEST(HeaderHost, AnAnyTakesTheOnlySummand) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  const std::array entries{std::pair{"$row", 1U},
                           std::pair{"$row + 0", 1U},
                           std::pair{"$row + $column", 1U},
                           std::pair{"($row + 0) + $column", 1U},
                           std::pair{"$column + ($row + 0)", 1U},
                           std::pair{"$column", 0U}};
  for (const auto *size : {"1", "3"}) {
    auto source = header_test::program(size);
    ASSERT_TRUE(source);
    SCOPED_TRACE(size);
    for (const auto &[entry, expected] : entries) {
      expectSoundRights<headers::OneRowSummand>(*source, entry, expected);
    }
  }
  // At 2^100 rows the whole matrix is past the matrix checker's qubits, so its entries are read exactly at the corners
  // and the middle of each axis.
  auto source = header_test::program("1267650600228229401496703205376");
  ASSERT_TRUE(source);
  const math::Integer half = math::power2(99);
  const std::array at{math::Integer(0), math::Integer(1), half - 1, half, half + half - 1};
  const std::array<std::string_view, 5> names{"0", "1", "2^99 - 1", "2^99", "2^100 - 1"};
  for (const auto &[entry, expected] : entries) {
    SCOPED_TRACE(entry);
    const auto subject = comprehension(*source->build, source->type, entry);
    ASSERT_TRUE(subject.has_value());
    const auto rewritten = rights<headers::OneRowSummand>(*source, *subject);
    ASSERT_TRUE(rewritten.has_value());
    EXPECT_EQ(rewritten->size(), expected);
    for (const TermId result : *rewritten) {
      expectSameEntries(*source, *subject, result, at, names);
    }
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, ANestedPatternBindsItsSingleValuesFirst) {
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  using DropFullTurns = marble::header_examples::DropFullTurns;
  EXPECT_EQ(declaration::unreadConstruct<DropFullTurns>(), std::nullopt);
  for (const auto *entry : {"phase($row + 4 * $column, 4)", "phase(4 * $column + $row, 4)", "phase($row + 4 * 2, 4)",
                            "phase(4 * 2 + $row, 4)"}) {
    expectSoundRights<DropFullTurns>(*source, entry, 1);
  }
  for (const auto *entry : {"phase($row + 3 * $column, 4)", "phase(3 * $column + $row, 4)"}) {
    expectSoundRights<DropFullTurns>(*source, entry, 0);
  }
  using ShiftInterval = marble::header_examples::ShiftInterval;
  EXPECT_EQ(declaration::unreadConstruct<ShiftInterval>(), std::nullopt);
  for (const auto *entry : {"[($row >> 1) == 1]", "[1 == ($row >> 1)]", "[($column >> 1) == 1]",
                            "[$row == $column] * (3 + [($column >> 1) == 1])", "[($row >> 0) == 1]"}) {
    expectSoundRights<ShiftInterval>(*source, entry, 1);
  }
  for (const auto *entry : {"[($row >> 1) == (1/2)]", "[($row >> $column) == 1]"}) {
    expectSoundRights<ShiftInterval>(*source, entry, 0);
  }
}

TEST(HeaderHost, TheOverlapCheckReadsTheMatchedGrouping) {
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  const auto overlap = [&]<class Header>(std::type_identity<Header>, std::string_view entry) {
    const auto subject = comprehension(*source->build, source->type, entry);
    EXPECT_TRUE(subject.has_value()) << entry;
    return subject ? declaration::requirementOverlapAt<Header>(source->build->queries(), *subject).has_value() : false;
  };
  EXPECT_FALSE(overlap(std::type_identity<host::NestedProduct>{}, "exp(($row + 1) * ($column + 1))"));
  EXPECT_FALSE(overlap(std::type_identity<host::NestedProduct>{}, "exp(($column + 1) * ($row + 1))"));
  EXPECT_TRUE(overlap(std::type_identity<host::NestedProduct>{}, "exp(($row + 1) * ($row + $column))"));
  EXPECT_FALSE(overlap(std::type_identity<host::NestedSum>{}, "exp($row + $column)"));
  EXPECT_FALSE(overlap(std::type_identity<host::NestedSum>{}, "exp($column + $row)"));
  EXPECT_TRUE(overlap(std::type_identity<host::NestedSum>{}, "exp($row * $column + $column)"));
  EXPECT_TRUE(overlap(std::type_identity<host::NestedSum>{}, "exp($column + $row * $column)"));
}

// The operands an Any reads, over a ladder of products and sums of k terms: its upper half grows at most linearly.
template <class Header>
std::vector<std::size_t> operandsRead(std::string_view size, std::string_view term, std::string_view joiner,
                                      bool reverse, std::size_t expected) {
  auto source = header_test::program(size);
  EXPECT_TRUE(source);
  std::vector<std::size_t> work;
  for (const std::size_t length : {8U, 16U, 32U, 64U, 128U}) {
    std::string entry;
    for (std::size_t part = 0; part < length; ++part) {
      if (part != 0) {
        entry += joiner;
      }
      const std::size_t coefficient = reverse ? length - part : part + 1;
      entry += std::vformat(term, std::make_format_args(coefficient));
    }
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a Program from program() always holds its build
    const auto subject = comprehension(*source->build, source->type, entry);
    EXPECT_TRUE(subject.has_value());
    if (!subject.has_value()) {
      return work;
    }
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a Program from program() always holds its build
    declaration::Scope scope{.queries = source->build->queries(), .term = *subject, .inspect = true};
    const auto found = declaration::HeaderRule<Header>::find(scope);
    EXPECT_TRUE(mlir::succeeded(found));
    if (mlir::succeeded(found)) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): succeeded(found) is checked just above
      EXPECT_EQ(found->size(), expected == 0 ? 0 : length);
    }
    work.push_back(scope.operandsRead);
  }
  return work;
}

void expectLinearUpperHalf(const std::vector<std::size_t> &work) {
  ASSERT_EQ(work.size(), 5U);
  ASSERT_GT(work[2], 0U);
  // Four times the terms over the upper half: a linear count grows four times, a quadratic one sixteen.
  EXPECT_LE(work[4], 6U * work[2]) << ::testing::PrintToString(work);
}

TEST(HeaderHost, AnAnyReadsEachTermOnce) {
  for (const auto *size : {"3", "1267650600228229401496703205376"}) {
    for (const bool reverse : {false, true}) {
      expectLinearUpperHalf(operandsRead<headers::OneRowSummand>(size, "exp({} * $row)", " + ", reverse, 1));
      expectLinearUpperHalf(operandsRead<headers::OneRowFactor>(size, "exp({} * $row)", " * ", reverse, 1));
      expectLinearUpperHalf(operandsRead<host::NeedColumnFactor>(size, "phase($column, {})", " * ", reverse, 1));
      expectLinearUpperHalf(operandsRead<host::NeedColumnFactor>(size, "phase($row, {})", " * ", reverse, 0));
    }
  }
}

TEST(HeaderHost, ExplorationHoldsBackAWaitingHeader) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  auto &build = *source->build;
  for (const auto *entry : {"exp($row + $column)", "exp($column + $row)", "$row + $column"}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, source->type, entry);
    ASSERT_TRUE(term);
    const bool waits = std::string_view(entry).starts_with("exp");
    EXPECT_EQ(heldBack(ruleFor<host::AwaitSplit>, build, *term), waits ? 1U : 0U);
    const auto scheduled = saturate::exploration::scheduleDeclaration<host::AwaitSplit>();
    declaration::Scope scope{.queries = build.queries(), .term = *term};
    const auto found = scheduled.findMatches(scope);
    ASSERT_TRUE(mlir::succeeded(found));
    EXPECT_EQ(found->size(), waits ? 0U : 1U);
  }
  const auto scheduled = saturate::exploration::scheduleDeclaration<ConstantExtraction>();
  for (const auto *entry : {"2 * exp($row + $column)", "exp($row + $column) * 2", "3 * $row", "$row * 3"}) {
    SCOPED_TRACE(entry);
    const auto term = comprehension(build, source->type, entry);
    ASSERT_TRUE(term);
    const auto reduction = applications(ruleFor<ConstantExtraction>, build, *term);
    ASSERT_TRUE(reduction);
    declaration::Scope scope{.queries = build.queries(), .term = *term};
    const auto exploration = scheduled.findMatches(scope);
    ASSERT_TRUE(mlir::succeeded(exploration));
    EXPECT_EQ(exploration->size(), reduction->size());
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, RewrittenByKeepsAWaitingTargetsInput) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  auto &build = *source->build;
  for (const auto *entry : {"3 * exp($row + $column)", "exp($column + $row) * 3", "3 * ($row + 1)", "$row + $column"}) {
    SCOPED_TRACE(entry);
    const auto subject = comprehension(build, source->type, entry);
    ASSERT_TRUE(subject);
    const auto scheduled = applications(ruleFor<ConstantExtraction>, build, *subject);
    ASSERT_TRUE(scheduled);
    const auto ready = rights<host::OnlyWhereExtractionReady>(*source, *subject);
    ASSERT_TRUE(ready);
    EXPECT_EQ(ready->size(), scheduled->empty() ? 0U : 1U);
    const auto rewritten = rights<host::AsConstantExtractionWrites>(*source, *subject);
    ASSERT_TRUE(rewritten);
    ASSERT_EQ(rewritten->size(), 1U);
    EXPECT_EQ(text(build.terms(), rewritten->front()),
              scheduled->empty() ? text(build.terms(), *subject) : scheduled->front());
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(HeaderHost, AnEachMatchedInAProductIsAList) {
  EXPECT_EQ(declaration::unreadConstruct<host::ProductOfCapturedTerms>(), std::nullopt);
  EXPECT_EQ(declaration::unreadConstruct<host::RowTermsAsAList>(), std::nullopt);
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  expectSoundRights<host::ProductOfCapturedTerms>(*source, "2 * ($row + 1) * ($column + 2)", 1);
  expectSoundRights<host::RowTermsAsAList>(*source, "($row + 1) * ($row + 2) * $column", 1);
}

TEST(HeaderHost, EveryUseOfAnAnyIsPlaced) {
  expectNotRead<host::AnyReusedInside>("an Any<Formula> outside the entry's own sum or product");
  // and it says what to write
  expectNotRead<host::AnyReusedInside>("write the entry as entry_comprehension(factor * rest)");
}

TEST(HeaderHost, EveryMatchingCaseHasASoundResult) {
  auto source = header_test::program("3");
  ASSERT_TRUE(source);
  for (const auto *entry : {"[$row == $column]", "(-1) * ($row + $column)", "$column + $row", "0"}) {
    expectSoundRights<host::AllCases>(*source, entry, 2);
  }
}

TEST(HeaderHost, ExplorationPublishesBothOrientationsByValue) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  for (const auto *entry : {"[$row < 1] * ($column + 1)", "[$column < 1] * ($row + 1)"}) {
    SCOPED_TRACE(entry);
    mlir::MLIRContext context;
    context.getOrLoadDialect<MarbleDialect>();
    auto module = mlir::parseSourceString<mlir::ModuleOp>(std::format(R"mlir(marble.program "" {{
          %0 = marble.comp "row", "column" (#marble.scalar<"{}">) : !marble.matrix<["3"], ["2"]>
          marble.return %0 : !marble.matrix<["3"], ["2"]>
        }})mlir",
                                                                      entry),
                                                          &context);
    ASSERT_TRUE(module);
    auto seeded = saturate::seed(*module->getOps<ProgramOp>().begin(), {});
    ASSERT_TRUE(mlir::succeeded(seeded));
    auto &seed = **seeded;
    seed.graph = std::make_unique<saturate::EGraph>(*seed.terms);
    seed.root = seed.graph->add(seed.written, {});
    compiler::Report report;
    const auto schedule = saturate::exploration::scheduleDeclaration<host::RowBracketOnly>();
    ASSERT_TRUE(mlir::succeeded(saturate::exploration::exploreDeclarationForTesting(seed, report, schedule)));
    EXPECT_FALSE(report.explorationStopped);
    const auto &build = *seed.build;
    math::ExactExprs exact(build.queries().context(), build.queries().formulas());
    std::size_t alternatives = 0;
    for (const auto id : seed.graph->nodes(seed.root)) {
      const auto &node = seed.graph->node(id);
      if (node.kind == Kind::add) {
        ++alternatives;
        EXPECT_TRUE(testing::sameRuleValue(*seed.terms, seed.written, node.term, exact, {}));
      }
    }
    EXPECT_GT(alternatives, 0U);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A Matched<Index> no sum binds takes an integer, nothing else: 3 but not 1/2.
TEST(HeaderHost, AMatchedIndexTakesAnInteger) {
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  expectSoundRights<host::IntegerFactorLast>(*source, "3 * $row", 1);
  expectSoundRights<host::IntegerFactorLast>(*source, "3 * $row * $column", 1);
  expectSoundRights<host::IntegerFactorLast>(*source, "$row * $column / 2", 0);
  expectSoundRights<host::IntegerFactorLast>(*source, "$row * $column", 0);
}

// range() of a Matched<Index> that no sum or product runs over is a fault, named at the header; of an index a sum
// runs over, it reads.
TEST(HeaderHost, TheRangeOfAnIntegerIsNamed) {
  const auto &unread = declaration::unreadConstruct<host::RangeOfAnInteger>();
  ASSERT_TRUE(unread.has_value());
  EXPECT_TRUE(unread->starts_with("rule \"range of an integer\", case " +
                                  llvm::getTypeName<host::RangeOfAnInteger>().str() +
                                  ": this placeholder matches an integer, not an index that a sum_over or product_over "
                                  "runs over, so it has no range()"))
      << *unread;
  EXPECT_NE(unread->find("(HeaderHostTest.cpp:"), std::string::npos) << *unread;
  EXPECT_EQ(declaration::unreadConstruct<host::SumAndMatrixCases>(), std::nullopt);
}

// each_term(p) rewrites every term p matches in one application and keeps the others.
TEST(HeaderHost, EachTermRewritesEveryMatchingTermAtOnce) {
  EXPECT_EQ(declaration::unreadConstruct<host::EveryRowTermTurns>(), std::nullopt);
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  expectSoundRights<host::EveryRowTermTurns>(*source, "2 * $row + 3 * $column + 5 * $row * $column", 1);
  expectSoundRights<host::EveryRowTermTurns>(*source, "2 * $row", 1);
  expectSoundRights<host::EveryRowTermTurns>(*source, "3 * $column + 5", 0);
}

// Each misuse of each_term or multiplied_out is a named fault, read before the rule is ever matched.
TEST(HeaderHost, AnEachTermMisuseIsNamed) {
  const auto expectFault = [](const std::optional<std::string> &unread, std::string_view sentence) {
    ASSERT_TRUE(unread.has_value());
    EXPECT_NE(unread->find(sentence), std::string::npos) << *unread;
  };
  const std::string_view place = "each_term(...) stands directly inside entry_comprehension, in both lhs() and rhs()";
  expectFault(declaration::unreadConstruct<host::EachTermOnTheLeftOnly>(), place);
  expectFault(declaration::unreadConstruct<host::EachTermInsideAProduct>(), place);
  expectFault(declaration::unreadConstruct<host::EachTermInEachTerm>(), place);
  expectFault(declaration::unreadConstruct<host::AnAnyInEachTerm>(),
              "an Any<Formula> cannot stand inside each_term(...)");
  expectFault(declaration::unreadConstruct<host::MultipliedOutOfSummands>(),
              "multiplied_out(...) takes a list of sums: declare their placeholder an Each<Formula>");
  expectFault(declaration::unreadConstruct<host::EachTermBesideAnotherCase>(),
              "a case written with each_term goes with cases written with each_term only");
}

// !matches(value, number) in when() is a named fault saying to write value != number; a shape test is no fault.
TEST(HeaderHost, AConditionOnHowANumberIsWrittenIsNamed) {
  const auto &unread = declaration::unreadConstruct<host::NotMatchingALiteral>();
  ASSERT_TRUE(unread.has_value());
  EXPECT_NE(unread->find("write value != number, a condition proved by value"), std::string::npos) << *unread;
  EXPECT_EQ(declaration::unreadConstruct<host::NotEqualToALiteral>(), std::nullopt);
}

// first_in_fixed_order(...) written anywhere but its one place is a named fault, read before the rule is ever matched.
TEST(HeaderHost, AFirstInFixedOrderMisplacedIsNamed) {
  const std::string_view place = "first_in_fixed_order(...) stands in lhs() as a factor of the entry, around a "
                                 "sum_over(index, ...) or an Any<Formula>";
  for (const std::optional<std::string> &unread :
       {declaration::unreadConstruct<host::FirstInFixedOrderOnTheRight>(),
        declaration::unreadConstruct<host::FirstInFixedOrderOfNoSum>(),
        declaration::unreadConstruct<host::FirstInFixedOrderInsideAFactor>()}) {
    ASSERT_TRUE(unread.has_value());
    EXPECT_NE(unread->find(place), std::string::npos) << *unread;
  }
  // An Any inside another factor is named as the Any's own misplacement, with or without first_in_fixed_order.
  const std::optional<std::string> &inside =
      declaration::unreadConstruct<host::FirstInFixedOrderOfAnAnyInsideAFactor>();
  ASSERT_TRUE(inside.has_value());
  EXPECT_NE(inside->find("an Any<Formula> outside the entry's own sum or product"), std::string::npos) << *inside;
}

// first_in_fixed_order around an Any<Formula> factor: where the Any could take several factors, the rule applies once,
// to the factor first in the fixed order of values, so every written order of the factors gives the same right side
// up to the order of its factors (here the sum that moved to the end is the same one).
TEST(HeaderHost, FirstInFixedOrderOfAnAnyTakesOneFactorByValue) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): a read follows an ASSERT_TRUE or is a Program's always-set build
  EXPECT_EQ(declaration::unreadConstruct<host::FirstRowSumGoesLast>(), std::nullopt);
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  auto &build = *source->build;
  // The text of the last factor of the one right side the rule writes at `entry`.
  const auto moved = [&](std::string_view entry) -> std::string {
    const auto subject = comprehension(build, source->type, entry);
    if (!subject) {
      return "no entry";
    }
    const auto rewritten = rights<host::FirstRowSumGoesLast>(*source, *subject);
    if (!rewritten || rewritten->size() != 1) {
      return std::format("{} right sides", rewritten ? rewritten->size() : 0);
    }
    const auto factors = build.queries().answered(math::compact_factors(
        build.queries().context(), build.queries().formulas(), build.terms().at(rewritten->front()).formula));
    return mlir::succeeded(factors) && !factors->empty() ? math::text(build.queries().formulas(), factors->back())
                                                         : "no factors";
  };
  const std::string first = moved("($row + 1) * ($row + $column) * $column");
  EXPECT_TRUE(first == "$row + 1" || first == "$row + $column") << first;
  for (const auto *entry : {"($row + $column) * ($row + 1) * $column", "$column * ($row + $column) * ($row + 1)",
                            "($row + $column) * $column * ($row + 1)", "($row + 1) * $column * ($row + $column)"}) {
    EXPECT_EQ(moved(entry), first) << entry;
  }
  expectSoundRights<host::FirstRowSumGoesLast>(*source, "($row + 1) * ($row + $column) * $column", 1);
  expectSoundRights<host::FirstRowSumGoesLast>(*source, "($row + 1) * $column", 1);
  expectSoundRights<host::FirstRowSumGoesLast>(*source, "($column + 1) * $row", 0);
  expectSoundRights<host::FirstRowSumGoesLast>(*source, "$row + 1", 0);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// The condition of each term of a list: every factor reads the row, or some factor does not.
TEST(HeaderHost, AConditionOnEveryTermIsAskedOfEach) {
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  for (const auto &[entry, every] : {std::pair{"3 * $row * ($row + 1)", true},
                                     {"3 * $row", true},
                                     {"3 * $row * $column", false},
                                     {"3 * ($row + $column) * $column", false}}) {
    SCOPED_TRACE(entry);
    expectSoundRights<host::EveryFactorReadsTheRow>(*source, entry, every ? 1 : 0);
    expectSoundRights<host::SomeFactorMissesTheRow>(*source, entry, every ? 0 : 1);
  }
}

// Which cases a rule's cases may sit beside: a case on every factor only beside cases of its kind (a fault, named,
// otherwise); a case on a sum over an index beside a matrix case, each at its own subject.
TEST(HeaderHost, CasesOnFactorsSitWithTheirOwnKind) {
  const auto &unread = declaration::unreadConstruct<host::FactorAndMatrixCases>();
  ASSERT_TRUE(unread.has_value());
  EXPECT_TRUE(unread->starts_with(
      "rule \"factor and matrix cases\", case " + llvm::getTypeName<host::EveryPhaseTurns>().str() +
      ": this formula case cannot share a rule with a matrix case or a case on a sum over an index"))
      << *unread;
  EXPECT_EQ(declaration::unreadConstruct<host::SumAndMatrixCases>(), std::nullopt);
  EXPECT_FALSE(declaration::HeaderRule<host::SumAndMatrixCases>::rewritesFactors());
  EXPECT_TRUE(declaration::HeaderRule<ExponentialSplit>::rewritesFactors());
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  // The sum case at the entry's sum factor, the matrix case at the entry.
  expectSoundRights<host::SumAndMatrixCases>(*source, "(sum $k : Range 4. [$k == $row] * $k * $column) * 2", 2);
  expectSoundRights<host::SumAndMatrixCases>(*source, "$row * $column", 1);
}

// A requirement may not read what its placeholder's shape binds (a fault, named); in when() it may.
TEST(HeaderHost, ARequirementReadingWhatTheShapeBindsIsNamed) {
  const auto &unread = declaration::unreadConstruct<host::ReadsWhatItsShapeBinds>();
  ASSERT_TRUE(unread.has_value());
  EXPECT_TRUE(unread->starts_with("rule \"reads what its shape binds\", case " +
                                  llvm::getTypeName<host::ReadsWhatItsShapeBinds>().str() +
                                  ": a requirement reads what its placeholder's matches(...) binds"))
      << *unread;
  EXPECT_EQ(declaration::unreadConstruct<host::ShapeThenCondition>(), std::nullopt);
  auto source = header_test::program("4");
  ASSERT_TRUE(source);
  expectSoundRights<host::ShapeThenCondition>(*source, "[$row < 2] * $column", 1);
  expectSoundRights<host::ShapeThenCondition>(*source, "[$row < 2] * [$row < 3] * $column", 2);
  expectSoundRights<host::ShapeThenCondition>(*source, "[$column < 2] * $row", 0);
}

} // namespace
} // namespace marble::normalize
