// The Pattern path (StepSymbolic.h): a Pattern header whose circuit has a word CircuitPlacement does not read is read
// into the step list, priced once and written per size; a circuit in CircuitPlacement's words stays there. The
// symbolic reader reads a binder of an enclosing step as the binder's exact parameter, places row on the input where
// the coordinates share it, and never lets DeclarationReading read a binder no step bound.

#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <set>
#include <utility>

#include "ConstructionCircuitTest.h"

#include "Construct/CircuitWords.h"
#include "Construct/PredicateDiagonal.h"
#include "Construct/PredicateTerms.h"
#include "Construct/StepSymbolic.h"
#include "marble/math/Formula.h"

namespace marble::compile::testing {
namespace {

using construct::steps::Slot;

// The identity on the stored coordinates times 1/2, through a fresh qubit turned to amplitude 1/2 (with_fresh_qubits,
// rotate_y and postselect_zero are not CircuitPlacement's words) after the row's padding is kept out.
struct HalfOnSignal : author::Construction<{.family = "test", .name = "half on a signal qubit"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 2; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence({postselect(row.in(row.range())), with_fresh_qubits(1, [](Qubits signal) {
                       return sequence({rotate_y(signal.bit(0), 2 * acos(Formula(1) / 2)), postselect_zero(signal)});
                     })});
  }
};

// A circuit with a controlled step at its root (priced in stretches): the signal qubit turned by θ, and by θ again
// where column's lowest qubit is 1, θ = 2 arccos(1/2): amplitude 1/2 on even rows, cos θ = -1/2 on odd ones. (A test
// of the machinery: the circuit does not encode the identity the pattern matches.)
struct TurnedTwiceWhereOdd : author::Construction<{.family = "test", .name = "turned twice where odd"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 2; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence({postselect(row.in(row.range())), with_fresh_qubits(1, [](Qubits signal) {
                       const Formula angle = 2 * acos(Formula(1) / 2);
                       return sequence({rotate_y(signal.bit(0), angle),
                                        controlled_by(column.qubits()[0] == 1, rotate_y(signal.bit(0), angle)),
                                        postselect_zero(signal)});
                     })});
  }
};

// TurnedTwiceWhereOdd written uncontrolled (its padding too), its controlled turn and a repeat (a Z on the signal
// before it is postselected, which leaves the kept amplitude alone) included: a block step inside uncontrolled(...)
// writes its whole block without the outer controls (its own tests excepted), and every kind inside it is priced so (a
// gate's groups, a state's, a part's cancel the outer controls). Two faults of the many-body constructions were of this
// class (a block's scope opened under the outer controls: an AND of them and its tests into a temporary; a state inside
// it counted under them).
struct UncontrolledBlocks : author::Construction<{.family = "test", .name = "uncontrolled blocks"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 2; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence({uncontrolled(postselect(row.in(row.range()))), with_fresh_qubits(1, [](Qubits signal) {
                       const Formula angle = 2 * acos(Formula(1) / 2);
                       return sequence(
                           {uncontrolled(rotate_y(signal.bit(0), angle)),
                            uncontrolled(controlled_by(column.qubits()[0] == 1, rotate_y(signal.bit(0), angle))),
                            uncontrolled(repeat(Range(1), [&](Index) { return z(signal); })), postselect_zero(signal)});
                     })});
  }
};

// TurnedTwiceWhereOdd on a register of 3 fresh qubits postselected below 5 first: a flag the postselect keeps, named
// in its gates pass (the qubits a kind keeps beside the data that two groups' lists lost from a stretch: a one-qubit
// LCU's ancilla, a flag below a bound). The flag is kept in the price as it is in the circuit.
struct BelowABoundBesideAControlledStep
    : author::Construction<{.family = "test", .name = "below a bound beside a controlled step"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 2; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence({postselect(row.in(row.range())), with_fresh_qubits(3, [](Qubits signal) {
                       const Formula angle = 2 * acos(Formula(1) / 2);
                       return sequence({postselect(signal.in(Range(5))), rotate_y(signal.bit(0), angle),
                                        controlled_by(column.qubits()[0] == 1, rotate_y(signal.bit(0), angle)),
                                        postselect_zero(signal)});
                     })});
  }
};

// Rows below 3, by two tests computed into the bits of a fresh register over the items of a range (unrolled where the
// list is built: each item's test has its own bound) and the register postselected: rows at least 3 + 2f are flagged.
struct TestsIntoFlags : author::Construction<{.family = "test", .name = "tests into flags"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence(
        {postselect(row.in(row.range())), with_fresh_qubits(2, [](Qubits rejected) {
           return sequence(
               {repeat(Range(2), [&](Index f) { return compute(!(Index(row) < 3 + 2 * f), rejected.bit(f)); }),
                postselect_zero(rejected)});
         })});
  }
};

// PredicateDiagonal's circuit for the weight [row < 1 or row >= 6], in the verbs: the padding, one test computed into
// a flag (two comparisons and one conjunction on the scratch), the flag postselected.
struct OneTestIntoAFlag : author::Construction<{.family = "test", .name = "one test into a flag"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const { return circuitFor(); }
  static author::Circuit circuitFor() {
    using namespace author;
    return sequence({postselect(row.in(row.range())), with_fresh_qubits(1, [](Qubits rejected) {
                       return sequence(
                           {compute(!(Index(row) < 1 || Index(row) >= 6), rejected.bit(0)), postselect_zero(rejected)});
                     })});
  }
};

// The same circuit for the diagonal whose weight the test is (as PredicateDiagonal matches it).
struct OneTestOnItsWeight : author::Construction<{.family = "test", .name = "one test on its weight"}> {
  author::Matched<author::Formula> weight;
  author::Pattern lhs() const { return as_written(diagonal_with_entry(weight, author::row.range())); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const { return OneTestIntoAFlag::circuitFor(); }
};

// PredicateDiagonal written with CircuitPlacement's predicate projection, not in the verbs:
// the header's circuit is held to it gate for gate.
struct PredicatesPlaced : author::Construction<{.family = "test", .name = "predicates placed"}> {
  author::Matched<author::Formula> weight;
  struct Prepared {
    author::Predicates predicates;
    author::Formula coefficient;
  };
  author::Pattern lhs() const { return as_written(diagonal_with_entry(weight, author::row.range())); }
  author::Accepted<Prepared> when() const {
    const auto factors = closed_and_varying_factors(weight);
    const auto predicates = predicates_of(factors);
    return accept_if(predicates.has_value(),
                     Prepared{.predicates = predicates, .coefficient = factors.closed_product()});
  }
  author::Formula subnormalization(const Prepared &prepared) const { return abs(prepared.coefficient); }
  author::Circuit circuit(const Prepared &prepared) const {
    return sequence(postselect_predicates(author::row, prepared.predicates), phase(arg(prepared.coefficient)));
  }
};

// Tests over the items of a range, the first of which the comparisons decide on every row (row >= 3·0 holds
// everywhere): computed negated it leaves its flag alone (no comparator), so only the second test (row >= 3) rejects;
// computed as it is, its flag is one X, so every row is rejected.
struct DecidedTests : author::Construction<{.family = "test", .name = "decided tests"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence({postselect(row.in(row.range())), with_fresh_qubits(2, [](Qubits rejected) {
                       return sequence(
                           {repeat(Range(2), [&](Index f) { return compute(!(Index(row) >= 3 * f), rejected.bit(f)); }),
                            postselect_zero(rejected)});
                     })});
  }
};
struct AlwaysRejected : author::Construction<{.family = "test", .name = "always rejected"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const {
    using namespace author;
    return sequence({postselect(row.in(row.range())), with_fresh_qubits(1, [](Qubits rejected) {
                       return sequence(
                           {repeat(Range(1), [&](Index f) { return compute(Index(row) >= f, rejected.bit(f)); }),
                            postselect_zero(rejected)});
                     })});
  }
};

// The same identity in CircuitPlacement's words.
struct PaddingOnly : author::Construction<{.family = "test", .name = "padding only"}> {
  author::Pattern lhs() const { return author::identity(); }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const { return author::postselect(author::row.in(author::row.range())); }
};

// The identity at sizes N >= 8 (a test's comparison is read where its bound lies inside the coordinate's values at
// every size).
constexpr std::string_view kIdentityFromEight = R"mlir(module {
  marble.program "N >= 8" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %id : !marble.matrix<["N"], ["N"]>
  }
})mlir";

// Alone (its block simulated), and under one or two of a square sum's branch controls: the price (gates, T, R, peak) is
// what is written either way, each stage of the list where it is written.
// The written counts (gates, T, R, the qubits but the branch's) at each number of branch controls.
using WrittenAt = std::vector<std::array<std::uint64_t, 4>>;
template <class Header>
void lowerAndCompare(CircuitClassTest &test, std::int64_t extent, llvm::function_ref<double(std::uint64_t)> amplitude,
                     std::size_t stretches, std::string_view program = kIdentityProgram,
                     WrittenAt *writtenAt = nullptr) {
  for (const unsigned controls : {0U, 1U, 2U}) {
    test.withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &insertion, auto location) {
          SCOPED_TRACE(extent);
          SCOPED_TRACE(controls);
          normalize::Build build(scope.queries);
          const math::Names fixed;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          const auto &construction = declared::constructionFor<Header>();
          auto candidates = construction.match(context, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          ASSERT_EQ(candidates->size(), 1U);
          const auto &leaf = candidates->front();
          // Read into the step list: a register circuit plan of the adapter; its stretches, one per root step with
          // gates.
          ASSERT_NE(construction.registerCircuit(leaf), nullptr);
          std::size_t stages = 0;
          for (auto phase = leaf.inventory.phases.begin(); phase != leaf.inventory.phases.end();
               std::advance(phase, 1 + phase->phases))
            ++stages;
          EXPECT_EQ(stages, stretches);

          const math::Names names{.params = {{"N", math::Integer(extent)}}};
          select::CountMemo memo;
          const auto tally = select::tallyAt(exact, leaf.inventory, controls, controls, names, memo, true);
          ASSERT_TRUE(tally.has_value()) << tally.error().message;
          const auto bits = static_cast<unsigned>(math::register_width(math::Integer(extent)));
          circuit::CircuitBuilder builder(insertion, location, "pattern_steps");
          // The branch's control qubits first, then the data.
          const auto input = builder.input(bits + controls);
          const auto qubits = circuit::CircuitBuilder::qubits(input);
          llvm::SmallVector<circuit::Control, 2> branch;
          for (unsigned k = 0; k < controls; ++k)
            branch.push_back({.qubit = qubits[k], .value = true});
          const auto data = llvm::ArrayRef(qubits).drop_front(controls);
          construct::LowerContext lower{
              .builder = builder, .exact = builder.exact(), .queries = scope.queries, .names = names};
          {
            std::optional<circuit::CircuitBuilder::Controlled> underBranch;
            if (!branch.empty())
              underBranch.emplace(builder, llvm::ArrayRef<circuit::Control>(branch));
            ASSERT_TRUE(mlir::succeeded(construction.lower(lower, leaf, data, data)));
          }
          builder.output(input);
          ASSERT_FALSE(builder.failure());
          ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
          const auto written = circuit::count(builder.circuit());
          if (writtenAt)
            writtenAt->push_back({written.gates, written.t, written.r, written.qubits - controls});
          ASSERT_NE(tally->gates.written(), nullptr);
          EXPECT_EQ(*tally->gates.written(), math::Integer::from_natural(written.gates));
          // The peak the price reads (each stretch's temporaries its own) is the written circuit's.
          const auto registers = select::registersAt(exact, leaf.inventory, names, memo);
          ASSERT_TRUE(registers.has_value()) << registers.error().message;
          math::OpenIntegers counts(exact);
          const auto price = select::countsOf(counts, select::withPeak(counts, *tally, *registers), *registers);
          ASSERT_NE(price.qubits.written(), nullptr);
          EXPECT_EQ(*price.qubits.written() + math::Integer(static_cast<std::int64_t>(controls)),
                    math::Integer::from_natural(written.qubits));
          ASSERT_NE(price.t.written(), nullptr);
          ASSERT_NE(price.r.written(), nullptr);
          EXPECT_EQ(*price.t.written(), math::Integer::from_natural(written.t));
          EXPECT_EQ(*price.r.written(), math::Integer::from_natural(written.r));
          if (controls > 0)
            return;
          const auto block = circuit::simulate(builder.circuit());
          ASSERT_TRUE(block.has_value()) << block.error();
          const std::uint64_t states = std::uint64_t{1} << bits;
          for (std::uint64_t row = 0; row < states; ++row)
            for (std::uint64_t column = 0; column < states; ++column) {
              const double entry = row == column && std::cmp_less(row, extent) ? amplitude(row) : 0.0;
              EXPECT_NEAR(std::abs(block->at(row, column) - entry), 0, 1e-9) << row << ' ' << column;
            }
        },
        program);
  }
}

TEST_F(CircuitClassTest, APatternCircuitInStepWordsIsReadIntoTheStepListAndWritten) {
  for (const std::int64_t extent : {1, 2, 3, 5, 8})
    lowerAndCompare<HalfOnSignal>(*this, extent, [](std::uint64_t) { return 0.5; }, 2);
}

// A list whose root has a step with blocks is priced in stretches, one per root step with gates (the padding, the
// rotation, the controlled rotation), and its price is what is written.
TEST_F(CircuitClassTest, AListWithAControlledRootStepIsPricedInStretches) {
  for (const std::int64_t extent : {2, 3, 4, 5, 8})
    lowerAndCompare<TurnedTwiceWhereOdd>(*this, extent, [](std::uint64_t row) { return row % 2 == 0 ? 0.5 : -0.5; }, 3);
}

// A block written uncontrolled (a controlled step, a repeat) under one or two outer controls: written and priced
// without them (its own tests excepted), the same rule for the writer and the pricer (Controls).
TEST_F(CircuitClassTest, ABlockWrittenUncontrolledTakesNoOuterControls) {
  for (const std::int64_t extent : {2, 3, 5, 8}) {
    WrittenAt counts;
    lowerAndCompare<UncontrolledBlocks>(
        *this, extent, [](std::uint64_t row) { return row % 2 == 0 ? 0.5 : -0.5; }, 4, kIdentityProgram, &counts);
    // Written entirely uncontrolled: the same circuit under one and two branch controls as alone.
    ASSERT_EQ(counts.size(), 3U);
    EXPECT_EQ(counts[1], counts[0]);
    EXPECT_EQ(counts[2], counts[0]);
  }
}

// Every qubit a step keeps beside the data is kept in the price, wherever the step names it (here the flag of a
// postselect below a bound, in its gates pass, in a list priced as written).
TEST_F(CircuitClassTest, AFlagAStepKeepsIsKeptInThePrice) {
  for (const std::int64_t extent : {2, 3, 5, 8})
    lowerAndCompare<BelowABoundBesideAControlledStep>(
        *this, extent, [](std::uint64_t row) { return row % 2 == 0 ? 0.5 : -0.5; }, 4);
}

// Tests of the coordinate computed into flags on a scratch the scope's steps share: the block is the rows the tests
// keep, and the price (gates, T, R, peak) is what is written; a repeat of them is one step with a block whose tests
// are priced one after another, each in two stages (its comparisons, then the CNOT into its flag).
TEST_F(CircuitClassTest, CoordinateTestsAreComputedIntoFlagsOnASharedScratch) {
  for (const std::int64_t extent : {8, 11, 16})
    lowerAndCompare<TestsIntoFlags>(
        *this, extent, [](std::uint64_t row) { return row < 3 ? 1.0 : 0.0; }, 5, kIdentityFromEight);
  // A list with no step with blocks: the padding's ladder (padded sizes) and the test's are not live beside the CNOT
  // into the flag, whose controls a branch adds to (priced flat, the peak read them all at once: one qubit too many).
  for (const std::int64_t extent : {8, 9, 11, 13, 16})
    lowerAndCompare<OneTestIntoAFlag>(
        *this, extent, [](std::uint64_t row) { return row < 1 || row >= 6 ? 1.0 : 0.0; }, 3, kIdentityFromEight);
}

// A test the comparisons decide on every value of the coordinate (a weight's factor its range settles) is computed
// all the same: nothing where it fails, one X on its flag where it holds; the price is what is written.
TEST_F(CircuitClassTest, ATestDecidedOnEveryRowIsComputedWithoutComparators) {
  for (const std::int64_t extent : {8, 11, 16}) {
    lowerAndCompare<DecidedTests>(
        *this, extent, [](std::uint64_t row) { return row >= 3 ? 1.0 : 0.0; }, 3, kIdentityFromEight);
    lowerAndCompare<AlwaysRejected>(*this, extent, [](std::uint64_t) { return 0.0; }, 2, kIdentityFromEight);
  }
}

// The test into a flag writes the predicate projection's circuit gate for gate (the scratch allocated before the flags
// and postselected before them, the comparators, the AND, the CNOT, the unAND, the comparators again), with its price;
// so does PredicateDiagonal's header, a repeat of such tests over its weight's varying factors.
TEST_F(CircuitClassTest, ATestIntoAFlagWritesThePredicateProjectionsCircuit) {
  constexpr std::string_view program = R"mlir(module {
  marble.program "N >= 8" {
    %d = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * [$j < 1 or $j >= 6]">) : !marble.matrix<["N"], ["N"]>
    marble.return %d : !marble.matrix<["N"], ["N"]>
  }
})mlir";
  for (const std::int64_t extent : {8, 11, 16}) {
    SCOPED_TRACE(extent);
    const auto written = [&](const declared::ConstructionHost &construction, bool steps) {
      std::string text;
      std::uint64_t gates = 0;
      withCircuit(
          [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &insertion, auto location) {
            normalize::Build build(scope.queries);
            const math::Names fixed;
            construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
            auto candidates = construction.match(context, scope.entry(), {});
            ASSERT_TRUE(mlir::succeeded(candidates));
            ASSERT_EQ(candidates->size(), 1U);
            const auto &leaf = candidates->front();
            EXPECT_EQ(construction.registerCircuit(leaf) != nullptr, steps);
            const math::Names names{.params = {{"N", math::Integer(extent)}}};
            select::CountMemo memo;
            const auto tally = select::tallyAt(exact, leaf.inventory, 0, 0, names, memo, true);
            ASSERT_TRUE(tally.has_value() && tally->gates.written());
            gates = static_cast<std::uint64_t>(*tally->gates.written()->as_natural_at_most(UINT64_MAX));
            const auto bits = static_cast<unsigned>(math::register_width(math::Integer(extent)));
            circuit::CircuitBuilder builder(insertion, location, "predicate");
            const auto input = builder.input(bits);
            const auto data = circuit::CircuitBuilder::qubits(input);
            construct::LowerContext lower{
                .builder = builder, .exact = builder.exact(), .queries = scope.queries, .names = names};
            ASSERT_TRUE(mlir::succeeded(construction.lower(lower, leaf, data, data)));
            builder.output(input);
            ASSERT_FALSE(builder.failure());
            llvm::raw_string_ostream os(text);
            builder.circuit()->print(os);
          },
          program);
      return std::pair(text, gates);
    };
    const auto placed = written(declared::constructionFor<PredicatesPlaced>(), false);
    const auto steps = written(declared::constructionFor<OneTestOnItsWeight>(), true);
    const auto header = written(declared::constructionFor<marble::declaration::PredicateDiagonal>(), true);
    EXPECT_FALSE(placed.first.empty());
    EXPECT_EQ(placed.first, steps.first);
    EXPECT_EQ(placed.second, steps.second);
    EXPECT_EQ(placed.first, header.first);
    EXPECT_EQ(placed.second, header.second);
  }
}

// A diagonal on a coordinate of two components, the second of extent 1.
constexpr std::string_view kComponentOfExtentOne = R"mlir(module {
  marble.program "N >= 8" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i.1 == $j.1] * [$i.2 == $j.2]">) : !marble.matrix<["N", "1"], ["N", "1"]>
    marble.return %id : !marble.matrix<["N", "1"], ["N", "1"]>
  }
})mlir";
// A factor of the weight that the comparisons decide on every value of the coordinate varies with nothing (the factor
// reader every diagonal header shares, Diagonal.cpp): one true there is 1 (no varying factor, so no flag), one false
// there makes the product zero (a closed 0). Normalization folds such factors in a program, and the reading of the
// factors folds most of the rest (a closed 1 or 0), but a test of a component of extent 1 against its one value reaches
// the reader (the entry loader's diagonal of the pair of coordinates: [p.1 == 0 div 2]). On a generated family of
// diagonals written as built (unsimplified), with such tests among varying factors, PredicateDiagonal's header writes
// the qubits, T and R of PredicatesPlaced (whose plan dropped a test decided true): those of the varying factors alone
// where the test holds, those of the product the reading folds to zero where it fails;
// priced as written.
TEST_F(CircuitClassTest, AFactorDecidedOnEveryValueIsNoVaryingFactor) {
  struct Counts {
    std::uint64_t qubits = 0;
    std::uint64_t t = 0;
    std::uint64_t r = 0;
    bool operator==(const Counts &) const = default;
  };
  // The header's circuit on the diagonal of this weight at N = extent, written alone: its counts (the priced ones
  // checked equal), or none where the header declines.
  // Whether the last leaf written has the subnormalization 0.
  bool atZero = false;
  const auto written = [&](const declared::ConstructionHost &construction, const std::string &weight,
                           std::int64_t extent) {
    std::optional<Counts> out;
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &insertion, auto location) {
          normalize::Build build(scope.queries);
          const auto body = scope.queries.answered(math::parse_formula(scope.queries.formulas(), weight));
          ASSERT_TRUE(mlir::succeeded(body));
          const auto diagonal = build.comp(scope.entry().type, "row", "column", *body);
          ASSERT_TRUE(mlir::succeeded(diagonal));
          const math::Names fixed;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          auto candidates = construction.match(context, build.terms().at(*diagonal), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          ASSERT_LE(candidates->size(), 1U);
          if (candidates->empty())
            return;
          const auto &leaf = candidates->front();
          atZero = exact.is_zero(leaf.alpha) == math::Truth::yes;
          const math::Names names{.params = {{"N", math::Integer(extent)}}};
          select::CountMemo memo;
          const auto tally = select::tallyAt(exact, leaf.inventory, 0, 0, names, memo, true);
          ASSERT_TRUE(tally.has_value()) << tally.error().message;
          const auto registers = select::registersAt(exact, leaf.inventory, names, memo);
          ASSERT_TRUE(registers.has_value()) << registers.error().message;
          math::OpenIntegers counts(exact);
          const auto price = select::countsOf(counts, select::withPeak(counts, *tally, *registers), *registers);
          const auto bits = static_cast<unsigned>(math::register_width(math::Integer(extent)));
          circuit::CircuitBuilder builder(insertion, location, "decided_factors");
          const auto input = builder.input(bits);
          const auto data = circuit::CircuitBuilder::qubits(input);
          construct::LowerContext lower{
              .builder = builder, .exact = builder.exact(), .queries = scope.queries, .names = names};
          ASSERT_TRUE(mlir::succeeded(construction.lower(lower, leaf, data, data)));
          builder.output(input);
          ASSERT_FALSE(builder.failure());
          const auto circuit = circuit::count(builder.circuit());
          ASSERT_NE(price.qubits.written(), nullptr);
          ASSERT_NE(price.t.written(), nullptr);
          ASSERT_NE(price.r.written(), nullptr);
          EXPECT_EQ(*price.qubits.written(), math::Integer::from_natural(circuit.qubits));
          EXPECT_EQ(*price.t.written(), math::Integer::from_natural(circuit.t));
          EXPECT_EQ(*price.r.written(), math::Integer::from_natural(circuit.r));
          out = Counts{.qubits = circuit.qubits, .t = circuit.t, .r = circuit.r};
        },
        kComponentOfExtentOne);
    return out;
  };
  const std::vector<std::string> varying{"[$column.1 < 1 or $column.1 >= 6]", "[$column.1 < 3 or $column.1 >= 5]"};
  const std::vector<std::string> holds{"[$column.2 == 0]", "[$column.2 == 0 or $column.1 == 3]",
                                       "[$column.1 == 3 or $column.2 == 0]"};
  const std::vector<std::string> fails{"[$column.2 != 0]", "[$column.2 != 0 and $column.1 == 3]"};
  // Every count of varying factors, one decided factor (or two holding, or a holding and a failing one) at every place
  // among them.
  std::vector<std::vector<std::string>> decided;
  decided.reserve(holds.size() + fails.size());
  for (const auto &test : holds)
    decided.push_back({test});
  for (const auto &test : fails)
    decided.push_back({test});
  decided.push_back({holds.front(), holds.back()});
  decided.push_back({holds[1], fails[1]});
  std::size_t decidedCount = 0;
  std::size_t zeroCount = 0;
  for (std::size_t many = 1; many <= varying.size(); ++many)
    for (const auto &extra : decided)
      for (std::size_t at = 0; at <= many; ++at) {
        std::vector<std::string> factors(varying.begin(), varying.begin() + static_cast<std::ptrdiff_t>(many));
        std::string alone = "[$row.1 == $column.1] * [$row.2 == $column.2]";
        for (const auto &factor : factors)
          alone += " * " + factor;
        factors.insert(factors.begin() + static_cast<std::ptrdiff_t>(at), extra.begin(), extra.end());
        std::string weight = "[$row.1 == $column.1] * [$row.2 == $column.2]";
        for (const auto &factor : factors)
          weight += " * " + factor;
        const bool zero = llvm::any_of(extra, [&](const std::string &test) { return llvm::is_contained(fails, test); });
        for (const std::int64_t extent : {8, 11}) {
          SCOPED_TRACE(weight);
          SCOPED_TRACE(extent);
          const auto &header = declared::constructionFor<marble::declaration::PredicateDiagonal>();
          const auto placed = written(declared::constructionFor<PredicatesPlaced>(), weight, extent);
          const auto built = written(header, weight, extent);
          // A diagonal whose product the reading makes zero is built where it is
          // asked for, at coefficient 0: its subnormalization 0, the zero matrix's (a program folds it away first).
          if (built)
            EXPECT_EQ(atZero, zero) << "subnormalization 0 exactly where the product is zero";
          EXPECT_EQ(placed.has_value(), built.has_value());
          if (placed && built)
            EXPECT_EQ(*placed, *built) << "qubits " << placed->qubits << " placed, " << built->qubits << " header";
          // Decided true: the circuit of the varying factors alone; decided false: the product zero, as where the
          // reading of the factors folds the test to 0 itself ($column.2 == 1 in its place).
          std::string folded = weight;
          for (std::size_t from = 0; (from = folded.find("$column.2 != 0", from)) != std::string::npos;)
            folded.replace(from, 14, "$column.2 == 1");
          const auto reference = written(header, zero ? folded : alone, extent);
          ASSERT_TRUE(reference.has_value());
          ASSERT_TRUE(built.has_value());
          EXPECT_EQ(*built, *reference) << "qubits " << built->qubits << " against " << reference->qubits;
          ++(zero ? zeroCount : decidedCount);
        }
      }
  EXPECT_GT(decidedCount, 0U);
  EXPECT_GT(zeroCount, 0U);
}

TEST_F(CircuitClassTest, APatternCircuitInPlacementWordsStaysWithCircuitPlacement) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names fixed;
    construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
    const auto &construction = declared::constructionFor<PaddingOnly>();
    auto candidates = construction.match(context, scope.entry(), {});
    ASSERT_TRUE(mlir::succeeded(candidates));
    ASSERT_EQ(candidates->size(), 1U);
    EXPECT_EQ(construction.registerCircuit(candidates->front()), nullptr);
  });
}

// The route, for every circuit made of CircuitPlacement's words with or without one word it does not read: a circuit
// is CircuitPlacement's exactly when it has no such word.
TEST_F(CircuitClassTest, ACircuitIsCircuitPlacementsExactlyWhenItHasNoWordOutsideIt) {
  using namespace author;
  using Make = std::function<Circuit()>;
  const std::vector<Make> placementWords{
      [] { return postselect(row.in(row.range())); },
      [] { return h(column.qubits()); },
      [] { return phase(arg(Formula(-1))); },
      [] { return controlled_by(column.qubits()[0] == 1, z(column.qubits()[1])); },
      [] {
        return reversibleComputation(1, [](Qubits flag) { return x(flag[0]); }, [](Qubits flag) { return z(flag[0]); });
      },
  };
  const std::vector<Make> stepWords{
      [] { return with_fresh_qubits(1, [](Qubits q) { return postselect_zero(q); }); },
      [] { return uncontrolled(postselect(row.in(row.range()))); },
      [] { return rotate_y(column.qubits()[0], pi()); },
      [] { return controlled_by(column.qubits() >= 2, z(column.qubits()[0])); },
      [] { return postselect(column.qubits().in(row.range())); },
      [] { return compute_use_uncompute(x(column.qubits()[0]), z(column.qubits()[1])); },
      [] { return prepare_state(uniform(row.range()), column.qubits()); },
  };
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names fixed;
    construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
    const auto routed = [&](const Make &first, const Make *second) {
      author::detail::Arena arena;
      const author::detail::DeclarationBuild frame(arena);
      const normalize::declaration::DeclarationReading reading(scope, arena, context, exact);
      const Circuit term = second ? sequence({first(), (*second)()}) : first();
      return declared::Circuit::reads(reading, author::detail::Access::id(term));
    };
    for (const auto &[index, word] : llvm::enumerate(placementWords)) {
      SCOPED_TRACE(index);
      EXPECT_TRUE(routed(word, nullptr));
      for (const auto &other : placementWords)
        EXPECT_TRUE(routed(word, &other));
      for (const auto &[stepIndex, other] : llvm::enumerate(stepWords)) {
        SCOPED_TRACE(stepIndex);
        EXPECT_FALSE(routed(other, nullptr));
        EXPECT_FALSE(routed(word, &other));
        EXPECT_FALSE(routed(other, &word));
      }
    }
  });
}

// A binder an enclosing step bound reads as its exact parameter, in any formula of it; a binder no step bound has no
// value (and the reading is not asked about it); the coordinates share the input register on a square entry.
TEST_F(CircuitClassTest, TheSymbolicReaderReadsBindersAsTheirParametersAndRowOnTheSharedInput) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names fixed;
    construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
    author::detail::Arena arena;
    const author::detail::DeclarationBuild frame(arena);
    normalize::declaration::DeclarationReading reading(scope, arena, context, exact);
    std::optional<author::Index> bound;
    std::optional<author::Index> unbound;
    const author::Circuit first = author::repeat(author::Range(3), [&](author::Index k) {
      bound.emplace(k);
      return author::sequence();
    });
    const author::Circuit second = author::repeat(author::Range(2), [&](author::Index k) {
      unbound.emplace(k);
      return author::sequence();
    });
    (void)first;
    (void)second;
    const author::Formula linear = 2 * author::Formula(*bound) + 1;
    const author::Formula other = author::Formula(*unbound) + 1;
    construct::steps::SymbolicReader reader(reading, scope, context, width, width, true);
    construct::steps::StepBuilder steps(reader, arena, exact, "test", width, width);
    reader.attach(steps);
    const auto binder = steps.bind(author::detail::Access::id(*bound));
    const auto alone = reader.value(author::detail::Access::id(*bound));
    ASSERT_TRUE(alone.has_value());
    EXPECT_EQ(*alone, binder.variable);
    const auto value = reader.value(author::detail::Access::id(linear));
    ASSERT_TRUE(value.has_value());
    const auto expected =
        exact.add(exact.mul(exact.number(math::Rational(2)), binder.variable), exact.number(math::Rational(1)));
    EXPECT_EQ(exact.equals(*value, expected), math::Truth::yes);
    EXPECT_FALSE(reader.value(author::detail::Access::id(other)).has_value());
    EXPECT_FALSE(scope.failed);
    // row.qubits() and column.qubits() are both the whole input.
    const auto rows = reader.wires(author::detail::Access::id(author::row.qubits()));
    const auto columns = reader.wires(author::detail::Access::id(author::column.qubits()));
    ASSERT_TRUE(rows.has_value() && columns.has_value());
    EXPECT_EQ(rows->spans.front().slot, Slot::input());
    EXPECT_EQ(*rows, *columns);
  });
}

// A weight read at a code (a Value term bound to its formula with a binder's parameter for its axis, as the
// loaded-values reader substitutes the entry's weight) is read through the symbolic reader, the one door every form
// reads a value through, as ONE opaque leaf: its value at a point is the formula's, and reading it costs no work that
// grows with its factors (the polynomial shortcut multiplied k sums out: 1,825 steps at k = 16, 72,326 at k = 64 where
// the loader's grew linearly). Generator: OneSidedFactorsWorkTest's weights (j + 17)…(j + 16 + k), k = 4..64, j a
// repeat's binder; the work's upper-half slope at most 1.25.
TEST_F(CircuitClassTest, AWeightReadAtACodeIsOneLeafReadInWorkLinearInItsFactors) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names fixed;
    construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
    author::detail::Arena arena;
    const author::detail::DeclarationBuild frame(arena);
    normalize::declaration::DeclarationReading reading(scope, arena, context, exact);
    std::optional<author::Index> bound;
    const author::Circuit loop = author::repeat(author::Range(3), [&](author::Index k) {
      bound.emplace(k);
      return author::sequence();
    });
    (void)loop;
    constexpr std::array<unsigned, 5> kFactors = {4, 8, 16, 32, 64};
    std::vector<author::Formula> weights; // the Value terms the weights are bound to
    weights.reserve(kFactors.size());
    for (const unsigned k : kFactors)
      weights.emplace_back(static_cast<int>(k));
    construct::steps::SymbolicReader reader(reading, scope, context, width, width, true);
    construct::steps::StepBuilder steps(reader, arena, exact, "test", width, width);
    reader.attach(steps);
    const auto binder = steps.bind(author::detail::Access::id(*bound));
    const std::string j(steps.binderName(binder));
    std::vector<std::uint64_t> work;
    for (std::size_t at = 0; at < kFactors.size(); ++at) {
      const unsigned k = kFactors[at];
      std::string text;
      for (unsigned m = 0; m < k; ++m)
        text += std::format("{}({} + {})", m == 0 ? "" : " * ", j, m + 17);
      const auto formula = math::parse_formula(scope.queries.formulas(), text);
      ASSERT_TRUE(formula.has_value()) << text;
      const auto term = author::detail::Access::id(weights[at]);
      reading.bind(term, normalize::declaration::readFormula(scope, *formula));
      const auto &meter = scope.queries.context();
      meter.settle_work();
      const std::uint64_t before = meter.work_spent();
      const auto value = reader.value(term);
      meter.settle_work();
      work.push_back(meter.work_spent() - before);
      ASSERT_TRUE(value.has_value()) << k;
      EXPECT_EQ(exact.node(*value).op, math::XOp::scalar) << k;
      if (k <= 8) {
        math::Names names;
        names.params.emplace(j, math::Integer(2));
        math::Integer expected(1);
        for (unsigned m = 0; m < k; ++m)
          expected = expected * math::Integer(static_cast<std::int64_t>(2 + 17 + m));
        const auto valued = exact.at(*value, names);
        ASSERT_TRUE(valued.has_value()) << k;
        EXPECT_EQ(exact.equals(*valued, exact.number(math::Rational(expected))), math::Truth::yes) << k;
      }
    }
    std::string table;
    for (std::size_t at = 0; at < kFactors.size(); ++at)
      table += std::format("{} factors: {} steps; ", kFactors[at], work[at]);
    const double exponent = std::log(static_cast<double>(work.back() + 1) / static_cast<double>(work[2] + 1)) /
                            std::log(static_cast<double>(kFactors.back()) / static_cast<double>(kFactors[2]));
    EXPECT_LE(exponent, 1.25) << table;
    EXPECT_FALSE(scope.failed);
  });
}

// A binder is an exact parameter the program declares none of, whatever the program names its parameters: a valid
// formula (the name is an identifier), distinct for each binder, never a program parameter.
TEST_F(CircuitClassTest, ABinderIsAParameterTheProgramDoesNotName) {
  for (const std::string_view domain :
       {"N >= 1", "N >= 1, binder0 >= 1", "N >= 1, binder0 >= 1, binder0_ >= 2, binder1 >= 1"}) {
    SCOPED_TRACE(domain);
    const auto source = std::format(R"mlir(module {{
      marble.program "{}" {{
        %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
        marble.return %id : !marble.matrix<["N"], ["N"]>
      }}
    }})mlir",
                                    domain);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names fixed;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          author::detail::Arena arena;
          const author::detail::DeclarationBuild frame(arena);
          normalize::declaration::DeclarationReading reading(scope, arena, context, exact);
          std::vector<author::Index> indices;
          for (int k = 0; k < 3; ++k)
            (void)author::repeat(author::Range(2), [&](author::Index index) {
              indices.push_back(index);
              return author::sequence();
            });
          construct::steps::SymbolicReader reader(reading, scope, context, width, width, true);
          construct::steps::StepBuilder steps(reader, arena, exact, "test", width, width);
          std::set<std::string> names;
          for (const auto index : indices) {
            const auto binder = steps.bind(author::detail::Access::id(index));
            const std::string name(steps.binderName(binder));
            EXPECT_EQ(exact.text(binder.variable), name);
            EXPECT_TRUE(names.insert(name).second) << name;
            for (const auto &declared : exact.context().domain().minima())
              EXPECT_NE(declared.param, name);
          }
          EXPECT_FALSE(arena.issue().has_value());
        },
        source);
  }
}

// ---- lifetimes: a qubit counts from the step that opens it to the step the writer releases
// it at, the peak is the maximum over what the writer holds at each step, and where a register lives (fresh qubits,
// or the output's own) is decided once for the writer and the pricer.

// A matrix of `rows` rows and `columns` columns ([i == j]: the columns embedded in the rows where rows > columns).
std::string rectangle(int rows, int columns) {
  return std::format(R"mlir(module {{
  marble.program "N >= 1" {{
    %m = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["{0}"], ["{1}"]>
    marble.return %m : !marble.matrix<["{0}"], ["{1}"]>
  }}
}})mlir",
                     rows, columns);
}

// The lists of the class, one per way a qubit is opened and released (a test of the machinery: the circuits are priced
// and written, not simulated). F is a width or a count where the list has one, G an offset (the output qubit a move
// lands at).
enum class Lifetime : std::uint8_t {
  movedOntoAWiderOutput,   // a fresh register joined above the input and moved onto a wider output (Gather's e_d)
  extendedByTheMove,       // a source narrower than the output, extended by the move's own fresh register
  uniformFibre,            // FibresModulo: a uniform state of F values (not a power of 2) on a fresh register, the
                           // joined register checked below the rows and moved onto them
  movedOntoTheOutputsTop,  // a fresh register moved onto the output's top qubits only (a destination not at 0)
  throughAFreshRegister,   // the input moved onto a fresh register (not the output: every qubit swapped), then back
  inputOnTheOutputsTop,    // the input's top qubits moved onto the output's own (a destination not at 0: none moves)
  paddedThenCarries,       // the padding's flags, then an adder whose carries reuse the padding's freed ladder
  belowABoundThenCarries,  // a flag below a bound on a fresh register, then an adder on it
  uniformOnAFreshRegister, // a uniform state of F values prepared and unprepared on a fresh register
  freshInARepeat,          // a fresh register opened by each item of a repeat
  freshInAControlledStep,  // a fresh register opened inside a controlled step
};

// The width of F values.
template <int F> constexpr int widthOf() { return static_cast<int>(std::bit_width(static_cast<unsigned>(F - 1))); }

template <Lifetime Kind, int F, int G = 0>
struct Lifetimes : author::Construction<{.family = "test", .name = "lifetimes"}> {
  author::Pattern lhs() const {
    using namespace author;
    return entry_comprehension(bracket(row == column));
  }
  author::Condition when() const { return true; }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const {
    using namespace author;
    const Qubits input = column.qubits();
    switch (Kind) {
    case Lifetime::movedOntoAWiderOutput:
      return with_fresh_qubits(
          Index(F), [&](Qubits fresh) { return sequence({h(fresh), move(joined({input, fresh}), row.qubits())}); });
    case Lifetime::extendedByTheMove:
      return sequence({h(input), move(input, row.qubits())});
    case Lifetime::uniformFibre:
      return with_fresh_qubits(
          std::vector<Index>{Index(0), Index(widthOf<F>())}, [&](const std::vector<Qubits> &fresh) {
            const Qubits wide = joined({input, fresh[0], fresh[1]});
            return sequence({postselect(input.in(column.range())), prepare_state(uniform(Index(F)), fresh[1]),
                             postselect(wide.in(row.range())), move(wide, row.qubits())});
          });
    case Lifetime::movedOntoTheOutputsTop:
      return with_fresh_qubits(
          Index(F), [&](Qubits fresh) { return sequence({h(fresh), move(fresh, row.qubits().from(Index(G)))}); });
    case Lifetime::throughAFreshRegister:
      return with_fresh_qubits(
          Index(F), [&](Qubits fresh) { return sequence({move(input, fresh), h(fresh), move(fresh, row.qubits())}); });
    case Lifetime::inputOnTheOutputsTop:
      return sequence({h(input), move(input.from(Index(G)), row.qubits().from(Index(G)))});
    case Lifetime::paddedThenCarries:
      return sequence({postselect(row.in(row.range())), add(row.qubits(), Index(F))});
    case Lifetime::belowABoundThenCarries:
      return with_fresh_qubits(Index(3), [&](Qubits fresh) {
        return sequence({postselect(fresh.in(Range(Index(F)))), add(fresh, Index(1)), postselect_zero(fresh)});
      });
    case Lifetime::uniformOnAFreshRegister:
      return with_fresh_qubits(Index(widthOf<F>()), [&](Qubits fresh) {
        return sequence({prepare_state(uniform(Index(F)), fresh), add(input, Index(1)),
                         inverse(prepare_state(uniform(Index(F)), fresh)), postselect_zero(fresh)});
      });
    case Lifetime::freshInARepeat:
      return repeat(Range(Index(F)), [&](Index) {
        return with_fresh_qubits(Index(1), [&](Qubits fresh) {
          return sequence({h(fresh), add(input, Index(1)), h(fresh), postselect_zero(fresh)});
        });
      });
    case Lifetime::freshInAControlledStep:
      return controlled_by(input[0] == 1, with_fresh_qubits(Index(F), [&](Qubits fresh) {
                             const auto prepared = prepare_state(uniform(Index(3)), fresh);
                             return sequence({prepared, z(fresh), inverse(prepared), postselect_zero(fresh)});
                           }));
    }
    return sequence();
  }
};

// The list priced and written on a matrix of `rows` x `columns`, under 0, 1 and 2 of a square sum's branch controls:
// gates, T, R and the peak priced are the written circuit's. Returns the written counts (gates, T, R, qubits but the
// branch's) at each number of branch controls.
template <class Header>
WrittenAt writtenIsPriced(CircuitClassTest &test, int rows, int columns, std::string_view name = "") {
  WrittenAt counts;
  for (const unsigned controls : {0U, 1U, 2U}) {
    test.withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &insertion, auto location) {
          SCOPED_TRACE(std::format("{}: {} x {} under {} controls", name, rows, columns, controls));
          const mlir::ScopedDiagnosticHandler diagnostics(insertion.getContext(), [](mlir::Diagnostic &diagnostic) {
            ADD_FAILURE() << diagnostic.str();
            return mlir::success();
          });
          normalize::Build build(scope.queries);
          const math::Names fixed;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          const auto &construction = declared::constructionFor<Header>();
          auto candidates = construction.match(context, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          ASSERT_EQ(candidates->size(), 1U);
          const auto &leaf = candidates->front();
          ASSERT_NE(construction.registerCircuit(leaf), nullptr);
          const math::Names names;
          select::CountMemo memo;
          const auto tally = select::tallyAt(exact, leaf.inventory, controls, controls, names, memo, true);
          ASSERT_TRUE(tally.has_value()) << tally.error().message;
          const auto width = [](int extent) {
            return static_cast<unsigned>(math::register_width(math::Integer(static_cast<std::int64_t>(extent))));
          };
          circuit::CircuitBuilder builder(insertion, location, "lifetimes");
          const auto qubits = circuit::CircuitBuilder::qubits(builder.input(width(columns) + controls));
          llvm::SmallVector<circuit::Control, 2> branch;
          for (unsigned k = 0; k < controls; ++k)
            branch.push_back({.qubit = qubits[k], .value = true});
          const auto input = llvm::ArrayRef(qubits).drop_front(controls);
          const auto output = construct::outOf(builder, input, width(rows));
          construct::LowerContext lower{
              .builder = builder, .exact = builder.exact(), .queries = scope.queries, .names = names};
          {
            std::optional<circuit::CircuitBuilder::Controlled> underBranch;
            if (!branch.empty())
              underBranch.emplace(builder, llvm::ArrayRef<circuit::Control>(branch));
            ASSERT_TRUE(mlir::succeeded(construction.lower(lower, leaf, input, output)));
          }
          std::vector<circuit::Qubit> kept(qubits.begin(), qubits.begin() + controls);
          llvm::append_range(kept, output);
          builder.output(kept);
          ASSERT_FALSE(builder.failure());
          ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
          const auto written = circuit::count(builder.circuit());
          counts.push_back({written.gates, written.t, written.r, written.qubits - controls});
          const auto registers = select::registersAt(exact, leaf.inventory, names, memo);
          ASSERT_TRUE(registers.has_value()) << registers.error().message;
          math::OpenIntegers open(exact);
          const auto price = select::countsOf(open, select::withPeak(open, *tally, *registers), *registers);
          ASSERT_TRUE(price.t.written() && price.r.written() && price.gates.written() && price.qubits.written());
          const auto text = [](std::uint64_t value) { return math::Integer::from_natural(value).text(); };
          EXPECT_EQ(price.gates.written()->text(), text(written.gates)) << "gates";
          EXPECT_EQ(price.t.written()->text(), text(written.t)) << "T";
          EXPECT_EQ(price.r.written()->text(), text(written.r)) << "R";
          EXPECT_EQ((*price.qubits.written() + math::Integer(static_cast<std::int64_t>(controls))).text(),
                    text(written.qubits))
              << "qubits";
        },
        rectangle(rows, columns));
  }
  return counts;
}

// Each way a qubit is opened and released, on square and wide matrices, padded and not: priced as written.
TEST_F(CircuitClassTest, AQubitIsCountedFromWhereItIsOpenedToWhereTheWriterReleasesIt) {
  using enum Lifetime;
  // A fresh register's qubits moved onto output qubits past the input are those output qubits: no swap, no ancilla
  // (a fresh register moved onto the output IS the output).
  for (const auto &[rows, columns] : {std::pair{8, 2}, {6, 2}, {16, 4}, {8, 8}}) {
    writtenIsPriced<Lifetimes<movedOntoAWiderOutput, 2>>(*this, rows, columns, "movedOntoAWiderOutput 2");
    writtenIsPriced<Lifetimes<extendedByTheMove, 0>>(*this, rows, columns, "extendedByTheMove 0");
  }
  // Onto the output qubit 2 of 3: past a 1-qubit input (no swap), inside a 3-qubit one (a swap); qubit 3 of 4.
  writtenIsPriced<Lifetimes<movedOntoTheOutputsTop, 1, 2>>(*this, 8, 2, "movedOntoTheOutputsTop 1 2");
  writtenIsPriced<Lifetimes<movedOntoTheOutputsTop, 1, 2>>(*this, 6, 2, "movedOntoTheOutputsTop 1 2");
  writtenIsPriced<Lifetimes<movedOntoTheOutputsTop, 1, 2>>(*this, 8, 8, "movedOntoTheOutputsTop 1 2");
  writtenIsPriced<Lifetimes<movedOntoTheOutputsTop, 1, 3>>(*this, 16, 4, "movedOntoTheOutputsTop 1 3");
  writtenIsPriced<Lifetimes<movedOntoTheOutputsTop, 2, 1>>(*this, 8, 2, "movedOntoTheOutputsTop 2 1");
  writtenIsPriced<Lifetimes<movedOntoTheOutputsTop, 2, 1>>(*this, 8, 4, "movedOntoTheOutputsTop 2 1");
  // What is already where it lands moves nowhere; the rest is swapped (onto a fresh register, every qubit).
  writtenIsPriced<Lifetimes<throughAFreshRegister, 3>>(*this, 8, 8, "throughAFreshRegister 3");
  writtenIsPriced<Lifetimes<throughAFreshRegister, 3>>(*this, 5, 5, "throughAFreshRegister 3");
  writtenIsPriced<Lifetimes<throughAFreshRegister, 4>>(*this, 16, 16, "throughAFreshRegister 4");
  writtenIsPriced<Lifetimes<inputOnTheOutputsTop, 0, 1>>(*this, 8, 8, "inputOnTheOutputsTop 0 1");
  writtenIsPriced<Lifetimes<inputOnTheOutputsTop, 0, 2>>(*this, 16, 16, "inputOnTheOutputsTop 0 2");
  // FibresModulo's [column == row mod 2] (registry /15: gates 4 priced, 5 written; T 14, 18): Z = rows / 2.
  writtenIsPriced<Lifetimes<uniformFibre, 3>>(*this, 6, 2, "uniformFibre 3");
  writtenIsPriced<Lifetimes<uniformFibre, 5>>(*this, 10, 2, "uniformFibre 5");
  writtenIsPriced<Lifetimes<uniformFibre, 4>>(*this, 8, 2, "uniformFibre 4");
  for (const int n : {5, 8, 9, 11, 13, 16}) {
    writtenIsPriced<Lifetimes<paddedThenCarries, 3>>(*this, n, n, "paddedThenCarries 3");
    writtenIsPriced<Lifetimes<belowABoundThenCarries, 5>>(*this, n, n, "belowABoundThenCarries 5");
    writtenIsPriced<Lifetimes<uniformOnAFreshRegister, 3>>(*this, n, n, "uniformOnAFreshRegister 3");
    writtenIsPriced<Lifetimes<uniformOnAFreshRegister, 6>>(*this, n, n, "uniformOnAFreshRegister 6");
    writtenIsPriced<Lifetimes<freshInARepeat, 3>>(*this, n, n, "freshInARepeat 3");
    writtenIsPriced<Lifetimes<freshInAControlledStep, 2>>(*this, n, n, "freshInAControlledStep 2");
  }
}

} // namespace
} // namespace marble::compile::testing
