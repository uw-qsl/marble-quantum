#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <numbers>

#include "Construct/ConstructionAdapter.h"
#include "Construct/DiagonalWeightTerms.h"
#include "Construct/Loader.h"
#include "Construct/Registers.h"
#include "Construct/StepList.h"
#include "Entry/Compilation.h"
#include "RuleSubjects.h"
#include "Saturate/Seed.h"
#include "Select/Selection.h"
#include "marble/Circuit/Count.h"
#include "marble/Circuit/Simulate.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"

namespace marble::compile::testing {
namespace {

namespace author = marble::declaration;
namespace declared = construct::declaration;

constexpr std::string_view kSeed = R"mlir(module {
  marble.program "bits >= 1" {
    %seed = marble.comp "row", "column" (#marble.scalar<"[$row == $column]">) : !marble.matrix<["4"], ["4"]>
    marble.return %seed : !marble.matrix<["4"], ["4"]>
  }
})mlir";

struct ExampleShape {
  llvm::SmallVector<unsigned, 2> rows;
  llvm::SmallVector<unsigned, 2> columns;
  bool symbolic = false;
};

std::optional<ShapeType> exampleShape(normalize::Build &build, mlir::MLIRContext &context,
                                      llvm::ArrayRef<unsigned> extents, bool symbolic) {
  if (symbolic) {
    const std::optional<math::ExprId> size =
        build.queries().answered(math::parse_formula(build.queries().formulas(), "2 ^ bits"));
    if (!size)
      return std::nullopt;
    return ShapeType::get(&context, {*size});
  }
  llvm::SmallVector<math::ExprId, 2> dimensions;
  for (const unsigned extent : extents) {
    const std::optional<math::ExprId> number = build.integer(extent);
    if (!number)
      return std::nullopt;
    dimensions.push_back(*number);
  }
  return ShapeType::get(&context, dimensions);
}

using Entries = std::vector<std::complex<double>>;

std::optional<Entries> denotation(construct::LowerContext &lower, const normalize::Term &term,
                                  llvm::ArrayRef<math::Integer> rows, llvm::ArrayRef<math::Integer> columns,
                                  unsigned rowWidth, unsigned colWidth) {
  const std::array slots{construct::Slot{.name = term.row, .extents = std::vector(rows.begin(), rows.end())},
                         construct::Slot{.name = term.col, .extents = std::vector(columns.begin(), columns.end())}};
  const auto rowCount = std::size_t{1} << rowWidth;
  const auto colCount = std::size_t{1} << colWidth;
  Entries result(rowCount * colCount);
  math::Denoter evaluate(lower.exact, lower.names);
  for (std::size_t row = 0; row < rowCount; ++row) {
    for (std::size_t column = 0; column < colCount; ++column) {
      const auto variables = construct::decode((row << colWidth) | column, slots);
      if (!variables)
        continue;
      const auto value = evaluate.scalar(term.formula, *variables);
      if (!value) {
        ADD_FAILURE() << value.error().message;
        return std::nullopt;
      }
      result[row * colCount + column] = lower.exact.approx(*value);
    }
  }
  return result;
}

// The leaf's circuit simulated against its matrix, alone and under one outer control, as a branch of a sum places it.
// Under the control, α times the block is the matrix where the control holds, the identity inside the matrix's extents
// where it does not (a square matrix's: a rectangular one's off branch is not compared; a padding state may be dropped
// there, as a padding flag computed without the outer control does), and nothing between the two: a step a header
// writes outside the controls in force (uncontrolled(...)) must cancel where its branch is off. Faults of the class:
// such a step that does not cancel, so the circuit acts on the data where its branch is off; a step that drops the
// outer control. Whether each (row, column) of the data registers lies inside the matrix's extents, not in their
// padding.
std::vector<bool> insideExtents(const normalize::Term &term, llvm::ArrayRef<math::Integer> rows,
                                llvm::ArrayRef<math::Integer> columns, unsigned rowWidth, unsigned colWidth) {
  const std::array slots{construct::Slot{.name = term.row, .extents = std::vector(rows.begin(), rows.end())},
                         construct::Slot{.name = term.col, .extents = std::vector(columns.begin(), columns.end())}};
  const auto colCount = std::size_t{1} << colWidth;
  std::vector<bool> inside((std::size_t{1} << rowWidth) * colCount);
  for (std::size_t row = 0; row < (std::size_t{1} << rowWidth); ++row)
    for (std::size_t column = 0; column < colCount; ++column)
      inside[(row * colCount) + column] = construct::decode((row << colWidth) | column, slots).has_value();
  return inside;
}

// A lower estimate of σ₁ of a dense matrix, by the power method on MᴴM from a vector of irrational phases (which no
// structured null space holds); it stops once it reaches `enough`.
double largestSingularValue(const Entries &m, std::size_t rows, std::size_t cols, double enough) {
  std::vector<std::complex<double>> v(cols);
  for (std::size_t column = 0; column < cols; ++column)
    v[column] =
        std::polar(1 / std::sqrt(static_cast<double>(cols)), 1.0 + std::numbers::sqrt2 * static_cast<double>(column));
  double sigma = 0;
  for (int round = 0; round < 5000 && sigma < enough; ++round) {
    std::vector<std::complex<double>> image(rows);
    std::vector<std::complex<double>> next(cols);
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t column = 0; column < cols; ++column)
        image[row] += m[(row * cols) + column] * v[column];
    double length = 0;
    for (const auto &value : image)
      length += std::norm(value);
    sigma = std::max(sigma, std::sqrt(length)); // ‖Mv‖ at a unit v
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t column = 0; column < cols; ++column)
        next[column] += std::conj(m[(row * cols) + column]) * image[row];
    double nextLength = 0;
    for (const auto &value : next)
      nextLength += std::norm(value);
    if (nextLength == 0)
      break;
    for (std::size_t column = 0; column < cols; ++column)
      v[column] = next[column] / std::sqrt(nextLength);
  }
  return sigma;
}

// What a leaf states about its matrix holds on the dense matrix: σ₁ is α where it says so, its columns (rows) inside
// the extents are orthonormal where it says isometry (co-isometry). The leaf's piece is the matrix without the scale
// written outside it (`outside`, its magnitude: 1 where the leaf has none), so an isometry's columns have that
// length. The certificate takes these as proved, so a header or the adapter that states one the matrix does not
// have gives a false lower bound with no other test failing. Faults of the class: a circuit taken for the whole
// unitary while a step projects inside its own gates.
void checkStatedFacts(const construct::Leaf &leaf, const Entries &matrix, const std::vector<bool> &inside,
                      std::size_t rows, std::size_t cols, double normalization, double outside) {
  if (leaf.sigma1) {
    const double sigma = largestSingularValue(matrix, rows, cols, normalization * (1 - 1e-7));
    EXPECT_GE(sigma, normalization * (1 - 1e-7))
        << leaf.construction->name() << " states that α is σ₁, and σ₁ of its matrix is below α = " << normalization;
  }
  std::vector<bool> rowIn(rows);
  std::vector<bool> columnIn(cols);
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < cols; ++column)
      if (inside[(row * cols) + column])
        rowIn[row] = columnIn[column] = true;
  const auto orthonormal = [&](bool columns) {
    const std::size_t count = columns ? cols : rows;
    const std::size_t along = columns ? rows : cols;
    const auto at = [&](std::size_t line, std::size_t k) {
      return columns ? matrix[(k * cols) + line] : matrix[(line * cols) + k];
    };
    for (std::size_t a = 0; a < count; ++a) {
      for (std::size_t b = a; b < count; ++b) {
        if (!(columns ? columnIn[a] && columnIn[b] : rowIn[a] && rowIn[b]))
          continue;
        std::complex<double> product;
        for (std::size_t k = 0; k < along; ++k)
          product += std::conj(at(a, k)) * at(b, k);
        if (std::abs(product - (a == b ? outside * outside : 0.0)) > 1e-9 * std::max(1.0, outside * outside))
          return false;
      }
    }
    return true;
  };
  if (leaf.isometry)
    EXPECT_TRUE(orthonormal(true)) << leaf.construction->name()
                                   << " states an isometry, and its matrix's columns are not orthonormal";
  if (leaf.coisometry)
    EXPECT_TRUE(orthonormal(false)) << leaf.construction->name()
                                    << " states a co-isometry, and its matrix's rows are not orthonormal";
}

void checkCandidate(const construct::Leaf &leaf, const normalize::Term &term, construct::MatchContext &match,
                    const math::Names &target, mlir::OpBuilder &insertion, mlir::Location location,
                    compiler::detail::Compilation &compilation) {
  SCOPED_TRACE(leaf.detail);
  ASSERT_NE(leaf.construction, nullptr);
  for (const unsigned controls : {0U, 1U}) {
    SCOPED_TRACE(controls == 0 ? "alone" : "under one outer control");
    circuit::CircuitBuilder builder(insertion, location, "generated_construction");
    const llvm::scope_exit erase([&] { builder.circuit()->erase(); });
    math::Names names = target;
    construct::LowerContext lower{.builder = builder, .exact = match.exact, .queries = match.queries, .names = names};
    const std::optional<std::vector<math::Integer>> rows = construct::extentsAt(lower, term.type.getRows());
    const std::optional<std::vector<math::Integer>> cols = construct::extentsAt(lower, term.type.getCols());
    ASSERT_TRUE(rows.has_value());
    ASSERT_TRUE(cols.has_value());
    const std::optional<unsigned> rowWidth = construct::widthOf(builder, *rows);
    const std::optional<unsigned> colWidth = construct::widthOf(builder, *cols);
    ASSERT_TRUE(rowWidth.has_value());
    ASSERT_TRUE(colWidth.has_value());
    // The control qubit first (the lowest bit of a row's and a column's number), then the columns' register.
    const auto qubits = circuit::CircuitBuilder::qubits(builder.input(*colWidth + controls));
    const auto input = llvm::ArrayRef(qubits).drop_front(controls);
    const auto output = construct::outOf(builder, input, *rowWidth);
    ASSERT_TRUE(mlir::succeeded(leaf.construction->foundBound(lower, leaf, names))) << compilation.collected();
    {
      std::optional<circuit::CircuitBuilder::Controlled> underControl;
      if (controls > 0)
        underControl.emplace(builder, llvm::ArrayRef<circuit::Control>{{.qubit = qubits.front(), .value = true}});
      ASSERT_TRUE(mlir::succeeded(leaf.construction->lower(lower, leaf, input, output))) << compilation.collected();
    }
    std::vector<circuit::Qubit> kept(qubits.begin(), qubits.begin() + controls);
    llvm::append_range(kept, output);
    builder.output(kept);
    ASSERT_FALSE(builder.failure()) << compilation.collected();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit()))) << compilation.collected();
    const auto actual = circuit::simulate(builder.circuit());
    ASSERT_TRUE(actual.has_value()) << actual.error();
    const auto expected = denotation(lower, term, *rows, *cols, *rowWidth, *colWidth);
    ASSERT_TRUE(expected.has_value());
    const std::vector<bool> inside = insideExtents(term, *rows, *cols, *rowWidth, *colWidth);
    const std::uint64_t dataRows = std::uint64_t{1} << *rowWidth;
    const std::uint64_t dataCols = std::uint64_t{1} << *colWidth;
    ASSERT_EQ(actual->rows, dataRows << controls);
    ASSERT_EQ(actual->cols, dataCols << controls);

    auto scale = leaf.alpha;
    double outside = 1;
    if (leaf.outsideScale) {
      const auto magnitude = match.exact.abs(match.exact.scalar(*leaf.outsideScale));
      scale = match.exact.mul(scale, magnitude);
      const auto value = match.exact.at(magnitude, names);
      ASSERT_TRUE(value.has_value()) << value.error().message;
      outside = match.exact.approx(*value).real();
    }
    const auto alpha = match.exact.at(scale, names);
    ASSERT_TRUE(alpha.has_value()) << alpha.error().message;
    const double normalization = match.exact.approx(*alpha).real();
    ASSERT_TRUE(std::isfinite(normalization));
    if (controls == 0)
      checkStatedFacts(leaf, *expected, inside, dataRows, dataCols, normalization, outside);
    for (std::uint64_t row = 0; row < actual->rows; ++row) {
      for (std::uint64_t column = 0; column < actual->cols; ++column) {
        const bool rowOn = controls == 0 || (row & 1U) != 0;
        const bool columnOn = controls == 0 || (column & 1U) != 0;
        const std::uint64_t dataRow = row >> controls;
        const std::uint64_t dataColumn = column >> controls;
        std::complex<double> wanted;
        if (rowOn != columnOn) {
          wanted = 0.0;
        } else if (rowOn) {
          wanted = (*expected)[(dataRow * dataCols) + dataColumn];
        } else if (*rowWidth == *colWidth && inside[(dataRow * dataCols) + dataColumn]) {
          wanted = dataRow == dataColumn ? normalization : 0.0;
        } else {
          continue;
        }
        const std::complex<double> amplitude = actual->at(row, column);
        if (std::abs((normalization * amplitude) - wanted) > 1e-9 * std::max(1.0, std::abs(wanted))) {
          ADD_FAILURE() << leaf.construction->name() << " builds a different matrix at (" << row << ", " << column
                        << ")"
                        << (controls == 0 ? ""
                            : rowOn       ? " where its control holds"
                                          : " where its control does not hold")
                        << ": " << normalization * amplitude << " for " << wanted;
          return;
        }
      }
    }
  }
}

// A leaf read into the step list is priced as its circuit is written (StepList.h: each step where it is written): at
// the target its T, R, gates and qubits are the written circuit's, alone and under a square sum's branch control (whose
// tolerant gates take no control). Faults of the class: a test's comparator ladder counted beside the CNOT into its
// flag under a branch; qubits a step keeps named in its gates pass dropped from its stretch.
void checkPriceIsWritten(const construct::Leaf &leaf, const normalize::Term &term, construct::MatchContext &match,
                         const math::Names &target, mlir::OpBuilder &insertion, mlir::Location location,
                         compiler::detail::Compilation &compilation) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto *host = leaf.construction->declaredHeader();
  const auto *plan = host ? host->registerCircuit(leaf) : nullptr;
  if (!plan || !plan->getIf<construct::steps::StepPlan>())
    return;
  for (const unsigned controls : {0U, 1U}) {
    SCOPED_TRACE(controls);
    circuit::CircuitBuilder builder(insertion, location, "priced_construction");
    builder
        .retainInversePairsForCount(); // the price is of the stream as written, as the pipeline counts it (Lower.cpp)
    const llvm::scope_exit erase([&] { builder.circuit()->erase(); });
    math::Names names = target;
    construct::LowerContext lower{.builder = builder, .exact = match.exact, .queries = match.queries, .names = names};
    const auto rows = construct::extentsAt(lower, term.type.getRows());
    const auto cols = construct::extentsAt(lower, term.type.getCols());
    ASSERT_TRUE(mlir::succeeded(rows) && mlir::succeeded(cols));
    const auto rowWidth = construct::widthOf(builder, *rows);
    const auto colWidth = construct::widthOf(builder, *cols);
    ASSERT_TRUE(mlir::succeeded(rowWidth) && mlir::succeeded(colWidth));
    // The branch's control qubit first, then the columns' register.
    const auto qubits = circuit::CircuitBuilder::qubits(builder.input(*colWidth + controls));
    const std::optional<circuit::Qubit> branch =
        controls > 0 ? std::optional(qubits.front()) : std::optional<circuit::Qubit>();
    const auto input = llvm::ArrayRef(qubits).drop_front(controls);
    const auto output = construct::outOf(builder, input, *rowWidth);
    ASSERT_TRUE(mlir::succeeded(leaf.construction->foundBound(lower, leaf, names))) << compilation.collected();
    const auto claim = leaf.countClaim.at(match.exact, names);
    ASSERT_TRUE(claim.has_value()) << claim.error().message;
    if (!select::isExact(*claim))
      return;
    {
      std::optional<circuit::CircuitBuilder::Controlled> underBranch;
      if (branch)
        underBranch.emplace(builder, llvm::ArrayRef<circuit::Control>{{.qubit = *branch, .value = true}});
      ASSERT_TRUE(mlir::succeeded(leaf.construction->lower(lower, leaf, input, output))) << compilation.collected();
    }
    std::vector<circuit::Qubit> kept(qubits.begin(), qubits.begin() + controls);
    llvm::append_range(kept, output);
    builder.output(kept);
    ASSERT_FALSE(builder.failure()) << compilation.collected();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit()))) << compilation.collected();
    const auto written = circuit::count(builder.circuit());
    select::CountMemo memo;
    const auto tally = select::tallyAt(match.exact, leaf.inventory, controls, controls, names, memo, true);
    ASSERT_TRUE(tally.has_value()) << tally.error().message;
    const auto registers = select::registersAt(match.exact, leaf.inventory, names, memo);
    ASSERT_TRUE(registers.has_value()) << registers.error().message;
    math::OpenIntegers counts(match.exact);
    const auto price = select::countsOf(counts, select::withPeak(counts, *tally, *registers), *registers);
    const auto natural = [](std::uint64_t value) { return math::Integer::from_natural(value); };
    ASSERT_TRUE(price.t.written() && price.r.written() && price.gates.written() && price.qubits.written());
    EXPECT_EQ(*price.t.written(), natural(written.t)) << leaf.construction->name() << ": T priced as written";
    EXPECT_EQ(*price.r.written(), natural(written.r)) << leaf.construction->name() << ": R priced as written";
    EXPECT_EQ(*price.gates.written(), natural(written.gates))
        << leaf.construction->name() << ": gates priced as written";
    EXPECT_EQ(*price.qubits.written() + math::Integer(static_cast<std::int64_t>(controls)), natural(written.qubits))
        << leaf.construction->name() << ": qubits priced as written";
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

std::vector<const construct::Construction *> registeredConstructions() {
  auto registered = construct::catalogue();
  llvm::append_range(registered, construct::fallbacks());
  llvm::append_range(registered, construct::dependentFallbacks());
  return registered;
}

void checkConstruction(const construct::Construction &construction, llvm::ArrayRef<ExampleShape> shapes) {
  SCOPED_TRACE(construction.name());
  std::size_t checked = 0;
  for (const auto &shape : shapes) {
    compiler::detail::Compilation compilation(math::Budget{});
    auto program = compilation.read(kSeed);
    ASSERT_TRUE(program.has_value()) << program.error();
    const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
    ASSERT_TRUE(seeded.has_value());
    auto &queries = *(*seeded)->queries;
    auto &context = *program->getContext();
    normalize::Build build(queries);
    math::ExactExprs exact(queries.context(), queries.formulas());
    auto &dialect = MarbleDialect::of(&context);
    auto *previous = dialect.setExact(&exact);
    const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
    context.getOrLoadDialect<circuit::CircuitDialect>();
    auto insertion = mlir::OpBuilder::atBlockEnd((*program)->getParentOfType<mlir::ModuleOp>().getBody());
    const auto rows = exampleShape(build, context, shape.rows, shape.symbolic);
    const auto columns = exampleShape(build, context, shape.columns, shape.symbolic);
    ASSERT_TRUE(rows.has_value());
    ASSERT_TRUE(columns.has_value());
    const auto type = MatrixType::get(&context, *rows, *columns);
    const math::Names fixed;
    const math::Names target{.params = {{"bits", math::Integer(2)}}};
    construct::MatchContext match{
        .queries = queries, .build = build, .exact = exact, .fixed = fixed, .checkConstructionRepeatability = true};

    const std::set<std::string, std::less<>> logParameters;
    select::Combine combine{.exact = exact, .queries = queries, .logParams = logParameters};
    const select::Selector selection(**seeded, combine, match, TargetSet({target}, fixed));

    const auto generated = normalize::testing::adversarialEntryTerms(build, type, shape.symbolic);
    ASSERT_TRUE(generated.has_value());
    ASSERT_FALSE(generated->empty());
    llvm::SmallVector<normalize::TermId> examples(generated->begin(), generated->end());
    if (const auto *header = construction.declaredHeader();
        header && shape.rows.size() == 1 && shape.columns.size() == 1) {
      const auto generate = [&](const normalize::declaration::Matrix &pattern) {
        const auto more = normalize::testing::generatedTerms(build, type, pattern);
        ASSERT_TRUE(more.has_value());
        llvm::append_range(examples, *more);
      };
      ASSERT_TRUE(mlir::succeeded(header->readPattern(match, generated->front(), generate)));
    }

    llvm::SmallDenseSet<std::uint32_t, 32> tested;
    for (const auto example : examples) {
      if (!tested.insert(example.value).second)
        continue;
      const auto term = build.terms().at(example);
      if (term.kind != normalize::Kind::comp)
        continue;
      SCOPED_TRACE(math::text(queries.formulas(), term.formula));
      const std::optional<std::vector<construct::Leaf>> offers = construction.match(match, term, {});
      ASSERT_TRUE(offers.has_value()) << compilation.collected();
      for (const auto &leaf : *offers) {
        checkCandidate(leaf, term, match, target, insertion, program->getLoc(), compilation);
        checkPriceIsWritten(leaf, term, match, target, insertion, program->getLoc(), compilation);
        ++checked;
      }
    }
  }
  EXPECT_GT(checked, 0U) << "None of the sample entries is one that " << construction.name()
                         << " accepts, so its circuit was never simulated against its matrix: add an entry it "
                            "accepts to the list in adversarialEntryTerms (compiler/unittests/RuleSubjects.cpp)";
  ::testing::Test::RecordProperty("family", std::string(construction.name()));
  ::testing::Test::RecordProperty("accepted_circuits", std::to_string(checked));
}

class ConstructionRegistryTest : public ::testing::TestWithParam<const construct::Construction *> {};

TEST_P(ConstructionRegistryTest, EveryAcceptedCircuitDenotesItsMatrix) {
  const std::array shapes{
      ExampleShape{.rows = {1}, .columns = {1}},
      ExampleShape{.rows = {2}, .columns = {2}},
      ExampleShape{.rows = {3}, .columns = {3}},
      ExampleShape{.rows = {4}, .columns = {4}},
      ExampleShape{.rows = {5}, .columns = {5}},
      ExampleShape{.rows = {2}, .columns = {3}},
      ExampleShape{.rows = {3}, .columns = {2}},
      ExampleShape{.rows = {2, 2}, .columns = {3}},
      ExampleShape{.rows = {3}, .columns = {2, 2}},
      ExampleShape{.rows = {2, 3}, .columns = {2, 3}},
      ExampleShape{.rows = {2, 2}, .columns = {2, 2}},
      ExampleShape{.rows = {4}, .columns = {4}, .symbolic = true},
      // a tuple projection keeps a component whose extent is the other side's
      ExampleShape{.rows = {3}, .columns = {2, 3}},
      ExampleShape{.rows = {2, 3}, .columns = {3}},
  };
  checkConstruction(*GetParam(), shapes);
}

INSTANTIATE_TEST_SUITE_P(Registered, ConstructionRegistryTest, ::testing::ValuesIn(registeredConstructions()));

template <bool DropSecondControl>
struct RepeatControlFixture : author::Construction<{.family = "planted missing repeat control", .name = "phase"}> {
  [[nodiscard]] author::Pattern lhs() const {
    using namespace author;
    return entry_comprehension(bracket(row == column) * (1 - 2 * bracket((row & 3) == 1)));
  }
  [[nodiscard]] author::Condition when() const { return author::row.range().size() >= 4; }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::RealizationDescription realization() const {
    return {.before = "phase ", .value = 1, .after = ""};
  }
  [[nodiscard]] author::Circuit circuit() const {
    using namespace author;
    const auto data = column.qubits();
    return repeat(Range(1), [&](Index bit) {
      const auto phase = multiply_amplitude_by(-1);
      if constexpr (DropSecondControl)
        return controlled_by(data[bit] == 1, phase);
      return controlled_by(data[bit] == 1, controlled_by(data[bit + 1] == 0, phase));
    });
  }
};

void checkPlantedFamily() {
  const std::array shapes{ExampleShape{.rows = {4}, .columns = {4}}};
  checkConstruction(declared::constructionFor<RepeatControlFixture<true>>(), shapes);
}

TEST(ConstructionRegistryGuard, NamesAPlantedHeaderWithAnIncorrectCircuit) {
  EXPECT_NONFATAL_FAILURE(checkPlantedFamily(), "planted missing repeat control builds a different matrix");
}

TEST(ConstructionRegistryGuard, AcceptsTheCircuitWithBothDistinctControls) {
  const std::array shapes{ExampleShape{.rows = {4}, .columns = {4}}};
  checkConstruction(declared::constructionFor<RepeatControlFixture<false>>(), shapes);
}

// A planted header whose circuit is the identity alone but writes one of its two X gates outside the controls in
// force, so that under an outer control it flips the data where its branch is off.
struct UncontrolledHalfFixture : author::Construction<{.family = "planted uncontrolled half", .name = "identity"}> {
  [[nodiscard]] author::Pattern lhs() const {
    using namespace author;
    return entry_comprehension(bracket(row == column));
  }
  [[nodiscard]] author::Condition when() const { return author::row.range().size() >= 2; }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::RealizationDescription realization() const {
    return {.before = "identity ", .value = 1, .after = ""};
  }
  [[nodiscard]] author::Circuit circuit() const {
    using namespace author;
    const auto data = column.qubits();
    return sequence({uncontrolled(x(data[Index(0)])), x(data[Index(0)])});
  }
};

void checkUncontrolledHalf() {
  const std::array shapes{ExampleShape{.rows = {4}, .columns = {4}}};
  checkConstruction(declared::constructionFor<UncontrolledHalfFixture>(), shapes);
}

TEST(ConstructionRegistryGuard, NamesAPlantedHeaderThatActsWhereItsControlDoesNotHold) {
  // Each sample entry the planted header accepts fails: at least one failure, and one names the branch.
  ::testing::TestPartResultArray results;
  {
    const ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    checkUncontrolledHalf();
  }
  bool named = false;
  for (int k = 0; k < results.size(); ++k)
    named =
        named || std::string_view(results.GetTestPartResult(k).message()).contains("where its control does not hold");
  EXPECT_TRUE(named) << results.size() << " failures, none naming the branch where its control does not hold";
}

// At two rows no sample entry meets the planted header's condition (at least four rows), as for a new construction
// that none of the samples fits: the check says what to add and where.
void checkFamilyWithoutAnAcceptedSample() {
  const std::array shapes{ExampleShape{.rows = {2}, .columns = {2}}};
  checkConstruction(declared::constructionFor<RepeatControlFixture<false>>(), shapes);
}

TEST(ConstructionRegistryGuard, SaysWhereASampleGoesWhenNoneIsAccepted) {
  EXPECT_NONFATAL_FAILURE(checkFamilyWithoutAnAcceptedSample(),
                          "adversarialEntryTerms (compiler/unittests/RuleSubjects.cpp)");
}

struct UnmatchedDiagonalWeight : author::Construction<{.family = "planted unmatched diagonal weight", .name = "cut"}> {
  author::Matched<author::Formula> entry;

  struct Prepared {};

  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Accepted<Prepared> when() const {
    return author::accept_if(author::range_kept_by_comparisons(author::closed_and_varying_factors(entry)).has_value(),
                             Prepared{});
  }
  [[nodiscard]] author::Formula subnormalization(const Prepared &) const { return 1; }
  [[nodiscard]] author::Circuit circuit(const Prepared &) const { return author::postselect(true); }
};

void checkUnmatchedWeight() {
  const std::array shapes{ExampleShape{.rows = {2}, .columns = {2}}};
  checkConstruction(declared::constructionFor<UnmatchedDiagonalWeight>(), shapes);
}

TEST(ConstructionRegistryGuard, DiagnosesAWeightWithoutADiagonalPattern) {
  EXPECT_FATAL_FAILURE(checkUnmatchedWeight(), "Read the weight matched by diagonal_with_entry in lhs()");
}

} // namespace
} // namespace marble::compile::testing
