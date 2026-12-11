// A construction read at a class (Construct/ClassMatch.h, ClassConstruction.h): its placeholders bound in the order
// they stand in its pattern, each summand's values, and the readers of its parts (PartsWords.h), against a stand-in for
// what selection supplies.

#include <gtest/gtest.h>

#include "Construct/ClassConstruction.h"
#include "Entry/Compilation.h"
#include "Normalize/Transfer.h"
#include "Select/Realization.h"

namespace marble::construct::declaration {
namespace {

namespace typed = marble::declaration;
using typed::detail::Access;

math::Rational q(std::int64_t numerator, std::int64_t denominator) {
  return *math::Rational::fraction(math::Integer(numerator), math::Integer(denominator));
}

constexpr std::string_view kProgram = R"mlir(module {
  marble.program "N >= 1" {
    %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["N"], ["N"]>
    marble.return %id : !marble.matrix<["N"], ["N"]>
  }
})mlir";

// Parts with stated α, units and costs: a composition's α is its factors' multiplied.
class StatedParts final : public ClassParts {
public:
  explicit StatedParts(math::ExactExprs &x) : x_(x) {}
  struct Part {
    math::Rational alpha;
    UnitCounts units;
  };
  llvm::DenseMap<const select::Realization *, Part> parts;
  std::optional<select::Schur> schur;
  std::vector<unsigned> testedRows, testedColumns;
  std::vector<math::XId> testedWeights;

  // NOLINTNEXTLINE(misc-no-recursion): a part's factors are a finite tree of the test's own parts
  mlir::FailureOr<math::XId> subnormalization(const ChildCircuit &child) override {
    const SelectedChild *selected = child.selected();
    if (selected->member)
      return x_.number(parts.lookup(selected->member.get()).alpha);
    std::vector<math::XId> factors;
    for (const ChildCircuit &factor : selected->factors) {
      const auto alpha = subnormalization(factor);
      if (mlir::failed(alpha))
        return mlir::failure();
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(alpha) returns just above
      factors.push_back(*alpha);
    }
    return x_.mul(factors);
  }
  std::optional<UnitCounts> units(const ChildCircuit &child) override {
    const SelectedChild *selected = child.selected();
    if (selected == nullptr || !selected->member || !parts.contains(selected->member.get()))
      return std::nullopt;
    return parts.lookup(selected->member.get()).units;
  }
  mlir::FailureOr<math::XId> unitWidth() override { return x_.number(math::Rational(1)); }
  mlir::FailureOr<math::XId> registerWidth(typed::Side) override { return x_.number(math::Rational(5)); }
  std::optional<unsigned> blockValues() override { return 2; }
  mlir::FailureOr<std::optional<select::Schur>> schurTest(unsigned, const std::vector<unsigned> &rows,
                                                          const std::vector<unsigned> &columns,
                                                          const std::vector<math::XId> &weights) override {
    testedRows = rows;
    testedColumns = columns;
    testedWeights = weights;
    return schur;
  }

private:
  math::ExactExprs &x_;
};

class ClassMatchTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto read = compilation_.read(kProgram);
    ASSERT_TRUE(read.has_value()) << read.error();
    ProgramOp program = *read;
    const mlir::Value matrix = mlir::cast<ReturnOp>(program.getBody().front().getTerminator()).getValue();
    terms_.emplace(program.getLoc());
    const std::optional<normalize::TermId> piece = normalize::importTerm(*terms_, matrix);
    ASSERT_TRUE(piece.has_value());
    type_ = terms_->at(*piece).type;
    queries_ = normalize::Queries::of(program, *terms_, true);
    ASSERT_TRUE(queries_.has_value());
    x_.emplace(queries_->context(), queries_->formulas());
    build_.emplace(*queries_);
    match_.emplace(MatchContext{.queries = *queries_, .build = *build_, .exact = *x_, .fixed = fixed_});
    stated_.emplace(*x_);
  }

  // A selected circuit with this α, these units and this cost.
  ChildCircuit part(math::Rational alpha, UnitCounts units, std::int64_t cost) {
    const auto member = std::make_shared<const select::Realization>(select::CountClaim(select::ExactCount{}));
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a member SetUp filled
    stated_->parts.try_emplace(member.get(), StatedParts::Part{.alpha = std::move(alpha), .units = units});
    return ChildCircuit(SelectedChild{.member = member, .cost = math::Integer(cost), .factors = {}, .scales = {}});
  }
  [[nodiscard]] std::optional<math::Rational> rational(std::optional<math::XId> value) const {
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a member SetUp filled
    return value ? x_->rational(*value) : std::nullopt;
  }

  compiler::detail::Compilation compilation_{math::Budget{}};
  std::optional<normalize::Terms> terms_;
  MatrixType type_;
  std::optional<normalize::Queries> queries_;
  std::optional<math::ExactExprs> x_;
  std::optional<normalize::Build> build_;
  const math::Names fixed_;
  std::optional<MatchContext> match_;
  std::optional<StatedParts> stated_;
};

// The match of one test: an arena, the exact reader, and the class match active over it.
struct Reading {
  explicit Reading(ClassMatchTest &, MatchContext &context, MatrixType type, ClassParts &parts)
      : sum{.kind = normalize::Kind::add, .type = type}, exact(context, sum, environment, terms), match(exact, parts) {}
  typed::detail::Arena terms;
  typed::detail::DeclarationBuild building{terms};
  normalize::Term sum;
  normalize::Env environment;
  RegisterMatch exact;
  ClassMatch match;
  llvm::SaveAndRestore<ClassMatch *> active{ClassMatch::active, &match};
};

ClassValue one() { return ClassValue{.kind = ClassValue::Kind::formula, .index = 0, .factors = {}, .matrices = {}}; }
ClassValue index(std::int64_t value) {
  return ClassValue{.kind = ClassValue::Kind::index, .index = value, .factors = {}, .matrices = {}};
}
ClassValue run(std::vector<ChildCircuit> children) {
  return ClassValue{.kind = ClassValue::Kind::matrices, .index = 0, .factors = {}, .matrices = std::move(children)};
}

TEST_F(ClassMatchTest, PlaceholdersBindInTheirOrderAndEachSummandHasItsOwnValues) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  using namespace typed;
  const ChildCircuit a = part(math::Rational(3), {.rows = 1, .columns = 1}, 5);
  const ChildCircuit b = part(q(1, 2), {.rows = 2, .columns = 2}, 3);
  Reading reading(*this, *match_, type_, *stated_);
  const Matched<Formula> scale{does_not_read(any_index)};
  const Matched<Index> blockRow{does_not_read(any_index)};
  const Matched<Index> blockColumn{does_not_read(any_index)};
  const Each<Matrix> factor;
  const Matrix pattern = scale * kronecker(unit_entry(blockRow, blockColumn), kronecker_over(factor, factor));
  ASSERT_FALSE(reading.match.bind(pattern, {{one(), index(1), run({a, b})}})) << "one value short";
  ASSERT_FALSE(reading.match.bind(pattern, {{index(1), one(), index(0), run({a, b})}})) << "sorts out of order";
  ASSERT_TRUE(
      reading.match.bind(pattern, {{one(), index(1), index(0), run({a, b})}, {one(), index(0), index(1), run({b})}}));
  const std::vector<MatchedSummand> summands = matched_summands();
  ASSERT_EQ(summands.size(), 2U);
  EXPECT_EQ(rational(reading.match.number(Formula(summands[0].value_of(blockRow)))), math::Rational(1));
  EXPECT_EQ(rational(reading.match.number(Formula(summands[1].value_of(blockRow)))), math::Rational(0));
  EXPECT_EQ(rational(reading.match.number(Formula(summands[0].value_of(blockColumn)))), math::Rational(0));
  EXPECT_TRUE(is_one(summands[0].value_of(scale)));
  const std::vector<Matrix> first = summands[0].values_of(factor);
  const std::vector<Matrix> second = summands[1].values_of(factor);
  ASSERT_EQ(first.size(), 2U);
  ASSERT_EQ(second.size(), 1U);
  EXPECT_TRUE(same(first[1], second[0])) << "one class's circuit bound twice is one matrix";
  EXPECT_FALSE(same(first[0], first[1]));
  EXPECT_TRUE(same(kronecker_of(first), kronecker_of(first))) << "equal products of equal matrices";
  EXPECT_FALSE(same(kronecker_of(first), kronecker_of({first[1], first[0]})));
  EXPECT_FALSE(is_one(reading.match.formula(x_->number(math::Rational(2)))));
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(ClassMatchTest, PartsAreOrderedByCostAndReadForTheirSubnormalization) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  using namespace typed;
  const ChildCircuit a = part(math::Rational(3), {.rows = 1, .columns = 1}, 5);
  const ChildCircuit b = part(q(1, 2), {.rows = 1, .columns = 1}, 3);
  const ChildCircuit c = part(math::Rational(2), {.rows = 1, .columns = 1}, 3);
  const ChildCircuit free = part(math::Rational(1), {.rows = 1, .columns = 1}, 0);
  Reading reading(*this, *match_, type_, *stated_);
  const Matrix ma = reading.match.matrix(a);
  const Matrix mb = reading.match.matrix(b);
  const Matrix mc = reading.match.matrix(c);
  const std::vector<Matrix> ordered = in_order_of_cost_to_build({ma, mb, mc});
  ASSERT_EQ(ordered.size(), 3U);
  EXPECT_TRUE(same(ordered[0], mb) && same(ordered[1], mc) && same(ordered[2], ma)) << "cheapest first, ties in order";
  EXPECT_TRUE(costs_nothing_to_build(reading.match.matrix(free)));
  EXPECT_FALSE(costs_nothing_to_build(ma));
  EXPECT_EQ(rational(reading.match.number(subnormalization_of(ma))), math::Rational(3));
  EXPECT_EQ(rational(reading.match.number(subnormalization_of(kronecker_of({ma, mb})))), q(3, 2));
  EXPECT_EQ(rational(reading.match.number(subnormalization_of(Formula(1) * mc))), math::Rational(2))
      << "a scale of 1 leaves the matrix itself";
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(ClassMatchTest, TheSchurTestGivesEachEntryItsRowAndColumnFactors) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  using namespace typed;
  stated_->schur = select::Schur{
      .alpha = math::Rational(2), .p = {math::Rational(1), q(1, 2)}, .q = {q(1, 3), math::Rational(1)}, .exact = false};
  const Reading reading(*this, *match_, type_, *stated_);
  const auto test = schur_test(Index(2), {Index(0), Index(1)}, {Index(1), Index(0)}, {Formula(1), Formula(3)});
  ASSERT_TRUE(test.has_value());
  EXPECT_EQ(rational(reading.match.number(test->bound)), math::Rational(2));
  ASSERT_EQ(test->rowFactors.size(), 2U);
  EXPECT_EQ(rational(reading.match.number(test->rowFactors[1])), q(1, 2));
  EXPECT_EQ(rational(reading.match.number(test->columnFactors[0])), math::Rational(1));
  EXPECT_EQ(rational(reading.match.number(test->columnFactors[1])), q(1, 3));
  EXPECT_EQ(stated_->testedRows, (std::vector<unsigned>{0, 1}));
  EXPECT_EQ(stated_->testedColumns, (std::vector<unsigned>{1, 0}));
  ASSERT_EQ(stated_->testedWeights.size(), 2U);
  EXPECT_EQ(x_->rational(stated_->testedWeights[1]), math::Rational(3));
  EXPECT_FALSE(schur_test(Index(3), {Index(0)}, {Index(1)}, {Formula(1)}).has_value()) << "another number of levels";
  stated_->schur.reset();
  EXPECT_FALSE(schur_test(Index(2), {Index(0)}, {Index(1)}, {Formula(1)}).has_value()) << "the test does not hold";
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST_F(ClassMatchTest, KroneckerFactorsArePlacedOnTheClassRegister) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  using namespace typed;
  const ChildCircuit a = part(math::Rational(1), {.rows = 1, .columns = 1}, 1);
  const ChildCircuit b = part(math::Rational(1), {.rows = 2, .columns = 2}, 1);
  const ChildCircuit narrowing = part(math::Rational(1), {.rows = 0, .columns = 1}, 1);
  const ChildCircuit widening = part(math::Rational(1), {.rows = 2, .columns = 1}, 1);
  Reading reading(*this, *match_, type_, *stated_);
  const Matrix ma = reading.match.matrix(a);
  const Matrix mb = reading.match.matrix(b);
  // spans as (start, width) pairs
  const auto spansOf = [&](Qubits q) {
    std::vector<std::pair<math::Rational, math::Rational>> out;
    for (const RegisterSpan &span : *reading.match.spans(Access::id(q)))
      out.emplace_back(*x_->rational(span.start), *x_->rational(span.width));
    return out;
  };
  using Spans = std::vector<std::pair<math::Rational, math::Rational>>;
  const Matrix block = unit_entry(Index(0), Index(1));
  const std::vector<Qubits> places = places_in_kronecker_product(column.qubits(), {block, ma, mb}, {}, Side::columns);
  ASSERT_EQ(places.size(), 3U);
  EXPECT_EQ(spansOf(places[0]), (Spans{{math::Rational(3), math::Rational(2)}})) << "the block above the factors";
  EXPECT_EQ(spansOf(places[1]), (Spans{{math::Rational(2), math::Rational(1)}}));
  EXPECT_EQ(spansOf(places[2]), (Spans{{math::Rational(0), math::Rational(2)}})) << "the last factor lowest";
  const std::vector<Qubits> lowest = places_in_kronecker_product(column.qubits(), {block, ma, mb}, {ma}, Side::columns);
  ASSERT_EQ(lowest.size(), 3U);
  EXPECT_EQ(spansOf(lowest[1]), (Spans{{math::Rational(0), math::Rational(1)}})) << "the chosen factor lowest";
  EXPECT_EQ(spansOf(lowest[2]), (Spans{{math::Rational(1), math::Rational(2)}})) << "the others above, in order";
  EXPECT_EQ(spansOf(lowest[0]), (Spans{{math::Rational(3), math::Rational(2)}}));
  // a piece reading one unit and writing none, beside a factor reading two and writing three: the rows past the
  // others' columns wrap into the unit the piece leaves
  const Matrix mn = reading.match.matrix(narrowing);
  const Matrix mw = reading.match.matrix(part(math::Rational(1), {.rows = 3, .columns = 2}, 1));
  const std::vector<Qubits> rows = places_in_kronecker_product(row.qubits(), {block, mw, mn}, {mn}, Side::rows);
  ASSERT_EQ(rows.size(), 3U);
  EXPECT_EQ(spansOf(rows[2]), (Spans{{math::Rational(0), math::Rational(0)}})) << "a factor writing no rows";
  EXPECT_EQ(spansOf(rows[1]), (Spans{{math::Rational(1), math::Rational(2)}, {math::Rational(0), math::Rational(1)}}));
  EXPECT_EQ(spansOf(rows[0]), (Spans{{math::Rational(3), math::Rational(2)}}));
  EXPECT_TRUE(places_in_kronecker_product(column.qubits(), {block, mb, mn}, {mn}, Side::columns).empty())
      << "rows and columns that do not total one number of units";
  const Matrix widened = reading.match.matrix(widening);
  EXPECT_TRUE(places_in_kronecker_product(
                  column.qubits(),
                  {block, reading.match.matrix(part(math::Rational(1), {.rows = 1, .columns = 2}, 1)), widened},
                  {widened}, Side::columns)
                  .empty())
      << "a lowest factor writing more rows than it reads columns";
  EXPECT_TRUE(places_in_kronecker_product(column.qubits(), {ma, block}, {}, Side::columns).empty())
      << "a factor without a circuit only first";
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// A construction read at a class: the costliest factor of each summand, its subnormalization and its circuit.
struct CostliestFactor : typed::Construction<{.family = "test", .name = "costliest factor"}> {
  typed::Matched<typed::Formula> scale{typed::does_not_read(typed::any_index)};
  typed::Matched<typed::Index> blockRow{typed::does_not_read(typed::any_index)};
  typed::Matched<typed::Index> blockColumn{typed::does_not_read(typed::any_index)};
  typed::Each<typed::Matrix> factor;
  struct Prepared {
    typed::Matrix costliest;
  };
  [[nodiscard]] typed::Pattern lhs() const {
    return typed::sum_whose_every_summand_is(
        scale * typed::kronecker(typed::unit_entry(blockRow, blockColumn), typed::kronecker_over(factor, factor)));
  }
  [[nodiscard]] typed::Accepted<Prepared> when() const {
    const std::vector<typed::MatchedSummand> summands = typed::matched_summands();
    if (summands.size() < 2)
      return {};
    return Prepared{.costliest = typed::in_order_of_cost_to_build(summands.front().values_of(factor)).back()};
  }
  [[nodiscard]] typed::Formula subnormalization(const Prepared &found) const {
    return typed::subnormalization_of(found.costliest);
  }
  [[nodiscard]] typed::Circuit circuit(const Prepared &found) const {
    return typed::circuit_of(found.costliest, typed::column.qubits());
  }
};

struct NotASum : CostliestFactor {
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): a header is a template argument naming its own lhs
  [[nodiscard]] typed::Pattern lhs() const {
    return scale * typed::kronecker(typed::unit_entry(blockRow, blockColumn), typed::kronecker_over(factor, factor));
  }
};

TEST_F(ClassMatchTest, TheAdapterRunsAHeaderAtAClass) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE or is a member SetUp filled
  const ChildCircuit a = part(math::Rational(3), {.rows = 1, .columns = 1}, 5);
  const ChildCircuit b = part(q(1, 2), {.rows = 2, .columns = 2}, 3);
  const std::vector<std::vector<ClassValue>> summands{{one(), index(0), index(1), run({a, b})},
                                                      {one(), index(1), index(0), run({b})}};
  std::vector<math::Rational> alphas;
  std::vector<bool> placesA;
  const auto read = readAtClass<CostliestFactor>(
      *match_, type_, *stated_, summands, [&](ClassMatch &match, const ClassAnswer &answer) {
        const auto alpha = x_->rational(answer.subnormalization);
        if (!alpha)
          return mlir::failure();
        alphas.push_back(*alpha);
        const auto *node = match.exact().terms.find(Access::id(answer.circuit));
        const auto operands = match.exact().terms.operands(*node);
        placesA.push_back(match.child(operands.front()) == a);
        return mlir::success();
      });
  ASSERT_TRUE(mlir::succeeded(read));
  EXPECT_EQ(alphas, (std::vector<math::Rational>{math::Rational(3)}));
  EXPECT_EQ(placesA, (std::vector<bool>{true}));
  alphas.clear();
  ASSERT_TRUE(mlir::succeeded(readAtClass<CostliestFactor>(*match_, type_, *stated_, {summands.front()},
                                                           [&](ClassMatch &, const ClassAnswer &answer) {
                                                             const auto alpha = x_->rational(answer.subnormalization);
                                                             if (!alpha)
                                                               return mlir::failure();
                                                             alphas.push_back(*alpha);
                                                             return mlir::success();
                                                           })));
  EXPECT_TRUE(alphas.empty()) << "a decline of when() hands nothing over";
  EXPECT_TRUE(mlir::failed(readAtClass<NotASum>(*match_, type_, *stated_, summands,
                                                [](ClassMatch &, const ClassAnswer &) { return mlir::success(); })))
      << "a class construction's lhs() is a sum whose every summand is the pattern";
  EXPECT_TRUE(
      mlir::failed(readAtClass<CostliestFactor>(*match_, type_, *stated_, {{one(), run({a})}},
                                                [](ClassMatch &, const ClassAnswer &) { return mlir::success(); })))
      << "values that do not bind the pattern";
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::construct::declaration
