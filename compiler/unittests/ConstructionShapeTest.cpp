#include "ConstructionCircuitTest.h"

#include <bit>
#include <format>
#include <numbers>

#include "Select/Frontier.h"

namespace marble::compile::testing {
namespace {

template <int Extent> struct ExplicitRangeGuard : author::Construction<{.family = "test", .name = "range guard"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Condition when() const { return is_power_of_two(author::Range(Extent).size()); }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const { return postselect(author::row.in(author::row.range())); }
};

TEST_F(CircuitClassTest, GuardUsesTheRangeItWasGiven) {
  for (const int side : {3, 4}) {
    const auto source = std::string("module { marble.program \"\" { %a = marble.comp \"i\", \"j\" "
                                    "(#marble.scalar<\"[$i == $j]\">) : !marble.matrix<[\"") +
                        std::to_string(side) + "\"], [\"" + std::to_string(side) +
                        "\"]> marble.return %a : !marble.matrix<[\"" + std::to_string(side) + "\"], [\"" +
                        std::to_string(side) + "\"]> } }";
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          const auto checkOffer = [&]<int extent>() {
            const auto &adapter = declared::constructionFor<ExplicitRangeGuard<extent>>();
            const auto offers = adapter.match(match, scope.entry(), {});
            ASSERT_TRUE(mlir::succeeded(offers));
            EXPECT_EQ(offers->size(), std::has_single_bit(static_cast<unsigned>(extent)) ? 1U : 0U)
                << "matrix side " << side << ", guard extent " << extent;
          };
          checkOffer.template operator()<3>();
          checkOffer.template operator()<4>();
          EXPECT_EQ(declared::powerOfTwo(declared::row.range().size()), side == 4);
          for (const int n : {1, 2, 3, 4, 5, 8}) {
            SCOPED_TRACE(::testing::Message() << "row=" << side << " queried=" << n);
            EXPECT_EQ(declared::powerOfTwo(declared::Range(declared::Formula(n)).size()),
                      std::has_single_bit(static_cast<unsigned>(n)));
          }
        },
        source);
  }
}

template <class Operand>
concept HasPowerOfTwoQuestion = requires(Operand operand) { author::is_power_of_two(operand); };

template <class Condition>
concept HasStructuralCondition = requires(Condition condition) { entry_comprehension(bracket(condition)); };

TEST(ConstructionPatterns, QuestionsTakeAnIndexAndCanBeWrittenInAPattern) {
  EXPECT_TRUE(HasPowerOfTwoQuestion<author::Index>);
  EXPECT_FALSE(HasPowerOfTwoQuestion<author::Range>);
  EXPECT_TRUE(HasStructuralCondition<author::Condition>);
}

enum class GuardedRange : std::uint8_t { row, column, captured };

template <GuardedRange Subject>
struct RangeGuard : author::Construction<{.family = "test", .name = "matched range guard"}> {
  author::Matched<author::Index> index;

  [[nodiscard]] author::Pattern lhs() const {
    using namespace marble::declaration;
    const Matrix comprehension = entry_comprehension(row + 1);
    if constexpr (Subject == GuardedRange::captured)
      return sum_over(Index(index), comprehension);
    return comprehension;
  }

  [[nodiscard]] author::Condition when() const {
    using namespace marble::declaration;
    if constexpr (Subject == GuardedRange::captured)
      return is_power_of_two(Index(index).range().size());
    if constexpr (Subject == GuardedRange::column)
      return is_power_of_two(column.range().size());
    return is_power_of_two(row.range().size());
  }

  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const { return author::sequence(); }
};

TEST_F(CircuitClassTest, RowColumnAndCapturedRangesHaveIndependentExtents) {
  for (const auto &[rows, columns] : {std::pair(3, 4), {4, 3}, {3, 5}, {4, 8}}) {
    const auto source = std::format(R"mlir(module {{
      marble.program "" {{
        %entry = marble.comp "i", "j" (#marble.scalar<"$i + 1">) : !marble.matrix<["{0}"], ["{1}"]>
        marble.return %entry : !marble.matrix<["{0}"], ["{1}"]>
      }}
    }})mlir",
                                    rows, columns);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          const auto check = [&]<GuardedRange Subject>(const normalize::Term &term, unsigned extent) {
            const auto &adapter = declared::constructionFor<RangeGuard<Subject>>();
            const auto offered = adapter.match(match, term, {});
            ASSERT_TRUE(mlir::succeeded(offered));
            EXPECT_EQ(!offered->empty(), std::has_single_bit(extent));
          };
          // Term interning may extend the arena while the adapter tries alternatives.
          const auto entry = scope.entry();
          check.template operator()<GuardedRange::row>(entry, static_cast<unsigned>(rows));
          check.template operator()<GuardedRange::column>(entry, static_cast<unsigned>(columns));
          for (const unsigned extent : {3U, 4U, 5U, 8U}) {
            const auto count = build.integer(extent);
            ASSERT_TRUE(mlir::succeeded(count));
            const auto family = build.family(normalize::Kind::sum, "family", build.shape({*count}), scope.term);
            ASSERT_TRUE(mlir::succeeded(family));
            const auto term = build.terms().at(*family);
            check.template operator()<GuardedRange::captured>(term, extent);
          }
        },
        source);
  }
}

enum class GuardForm : std::uint8_t { positive, negated, conjunction, disprovedConjunction };

template <GuardForm Form> struct SymbolicGuard : author::Construction<{.family = "test", .name = "symbolic guard"}> {
  author::Matched<author::Formula> entry;
  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Condition when() const {
    const auto size = author::is_power_of_two(author::row.range().size());
    if constexpr (Form == GuardForm::positive)
      return size;
    if constexpr (Form == GuardForm::negated)
      return !size;
    if constexpr (Form == GuardForm::conjunction)
      return !size && author::is_power_of_two(author::Index(8));
    return size && author::is_power_of_two(author::Index(3));
  }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const { return author::sequence(); }
};

TEST_F(CircuitClassTest, SymbolicGuardDeclinesOnlyItsAttemptAndReportsWhy) {
  withCircuit([](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names names;
    const auto check = [&]<GuardForm Form>() {
      SCOPED_TRACE(static_cast<int>(Form));
      select::SearchOutcome outcome;
      construct::MatchContext match{
          .queries = scope.queries, .build = build, .exact = exact, .fixed = names, .searchOutcome = &outcome};
      const auto &adapter = declared::constructionFor<SymbolicGuard<Form>>();
      const auto offered = adapter.match(match, scope.entry(), {});
      ASSERT_TRUE(mlir::succeeded(offered));
      EXPECT_TRUE(offered->empty());
      if constexpr (Form == GuardForm::disprovedConjunction) {
        EXPECT_TRUE(outcome.unfinished().empty());
      } else {
        ASSERT_EQ(outcome.unfinished().size(), 1U);
        const auto &decline = *outcome.unfinished().begin();
        EXPECT_NE(decline.reason.find("undecided"), std::string::npos);
        EXPECT_NE(decline.reason.find("power of two"), std::string::npos);
      }
    };
    check.template operator()<GuardForm::positive>();
    check.template operator()<GuardForm::negated>();
    check.template operator()<GuardForm::conjunction>();
    check.template operator()<GuardForm::disprovedConjunction>();
  });
}

template <class Value>
concept HasWritableCapture = requires(Value value) { value.slot_ = {}; };

TEST(ConstructionPatterns, AGuardCannotReplaceTheMatchedOccurrence) {
  EXPECT_FALSE(HasWritableCapture<author::Matched<author::Formula>>);
  EXPECT_FALSE(std::is_copy_assignable_v<author::Matched<author::Formula>>);
}

thread_local unsigned uniformRectangleDeclarations = 0;

template <bool Expanding>
struct UniformRectangle : author::Construction<{.family = "test", .name = "uniform rectangle"}> {
  author::Matched<author::Formula> entry;
  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Condition when() const { return matches(entry, author::Formula(1)); }
  [[nodiscard]] author::Formula subnormalization() const { return power(author::Formula(2), author::Formula(1) / 2); }
  [[nodiscard]] author::Circuit circuit() const {
    ++uniformRectangleDeclarations;
    if constexpr (Expanding)
      return h(author::row.qubits()[0]);
    return h(author::column.qubits()[0]);
  }
};

TEST_F(CircuitClassTest, RowAndColumnDeclarationsPriceTheirOneHadamard) {
  const auto check = [&]<bool Expanding>() {
    constexpr unsigned inputWidth = Expanding ? 0 : 1;
    constexpr unsigned outputWidth = Expanding ? 1 : 0;
    const auto source = std::format(R"mlir(module {{
      marble.program "" {{
        %u = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["{0}"], ["{1}"]>
        marble.return %u : !marble.matrix<["{0}"], ["{1}"]>
      }}
    }})mlir",
                                    1U << outputWidth, 1U << inputWidth);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &insertion, auto location) {
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          uniformRectangleDeclarations = 0;
          const auto &adapter = declared::constructionFor<UniformRectangle<Expanding>>();
          const auto candidates = adapter.match(match, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          ASSERT_EQ(candidates->size(), 1U);
          const auto &inventory = candidates->front().inventory;
          const auto price = select::costOf(exact, inventory, 0);
          for (const auto quantity : {price.gates, price.qubits}) {
            const auto value = exact.count(quantity, names);
            ASSERT_TRUE(value.has_value());
            EXPECT_EQ(*value, math::Integer(1));
          }

          circuit::CircuitBuilder builder(insertion, location, "uniform_rectangle");
          const auto input = circuit::CircuitBuilder::qubits(builder.input(inputWidth));
          const auto output = construct::outOf(builder, input, outputWidth);
          construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
          ASSERT_TRUE(mlir::succeeded(adapter.lower(lower, candidates->front(), input, output)));
          EXPECT_EQ(uniformRectangleDeclarations, 1U);
          builder.output(output);
          ASSERT_FALSE(builder.failure());
          ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
          const auto counts = circuit::count(builder.circuit());
          EXPECT_EQ(counts.qubits, 1U);
          EXPECT_EQ(counts.gates, 1U);
          const auto block = circuit::simulate(builder.circuit());
          ASSERT_TRUE(block.has_value());
          ASSERT_EQ(block->rows, 1U << outputWidth);
          ASSERT_EQ(block->cols, 1U << inputWidth);
          for (std::uint64_t row = 0; row < block->rows; ++row) {
            for (std::uint64_t col = 0; col < block->cols; ++col) {
              EXPECT_NEAR(std::abs(block->at(row, col) - 1.0 / std::numbers::sqrt2), 0, 1e-12);
            }
          }
        },
        source);
  };
  check.template operator()<false>();
  check.template operator()<true>();
}

struct RectangularDelta : author::Construction<{.family = "test", .name = "rectangular delta"}> {
  author::Matched<author::Formula> entry;
  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Condition when() const { return matches(entry, bracket(author::row == author::column)); }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const { return postselect(author::row.in(author::row.range())); }
};

TEST_F(CircuitClassTest, ARangeProjectionUsesTheRowsAtEachRectangularWidth) {
  for (const auto &[rows, columns] : {std::pair(1, 2), {2, 1}, {3, 2}, {2, 4}, {3, 4}}) {
    const auto source = std::format(R"mlir(module {{
      marble.program "" {{
        %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["{0}"], ["{1}"]>
        marble.return %id : !marble.matrix<["{0}"], ["{1}"]>
      }}
    }})mlir",
                                    rows, columns);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &insertion, auto location) {
          SCOPED_TRACE(::testing::Message() << rows << " by " << columns);
          normalize::Build build(scope.queries);
          const math::Names names;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
          const auto &adapter = declared::constructionFor<RectangularDelta>();
          const auto candidates = adapter.match(match, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          ASSERT_EQ(candidates->size(), 1U);
          const auto width = [](int extent) {
            return static_cast<unsigned>(math::register_width(math::Integer(extent)));
          };
          circuit::CircuitBuilder builder(insertion, location, "rectangular_data");
          const auto input = builder.input(width(columns));
          const auto from = circuit::CircuitBuilder::qubits(input);
          const auto into = construct::outOf(builder, from, width(rows));
          construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
          const auto &candidate = candidates->front();
          ASSERT_TRUE(mlir::succeeded(adapter.lower(lower, candidate, from, into)));
          builder.output(into);
          ASSERT_FALSE(builder.failure());
          const auto priced = exact.count(select::costOf(exact, candidate.inventory, 0).qubits, names);
          ASSERT_TRUE(priced.has_value());
          EXPECT_EQ(*priced, math::Integer::from_natural(circuit::count(builder.circuit()).qubits));
          const auto matrix = circuit::simulate(builder.circuit());
          ASSERT_TRUE(matrix.has_value());
          for (std::uint64_t row = 0; row < matrix->rows; ++row) {
            for (std::uint64_t col = 0; col < matrix->cols; ++col) {
              const auto keep = row == col && row < static_cast<unsigned>(rows);
              EXPECT_NEAR(std::abs(matrix->at(row, col) - static_cast<double>(keep)), 0, 1e-9);
            }
          }
        },
        source);
  }
}

template <bool Complex> struct PreparedColumn : author::Construction<{.family = "test", .name = "prepared column"}> {
  [[nodiscard]] author::Pattern lhs() const {
    using namespace marble::declaration;
    if constexpr (Complex)
      return entry_comprehension(phase(row, 4));
    return entry_comprehension(Formula(1));
  }

  [[nodiscard]] author::Condition when() const {
    return author::row.range().size() == (Complex ? 2 : 3) && author::column.range().size() == 1;
  }

  [[nodiscard]] author::Formula subnormalization() const {
    if constexpr (Complex)
      return power(author::Formula(2), author::Formula(1) / 2);
    return 2;
  }

  [[nodiscard]] author::Circuit circuit() const {
    using namespace marble::declaration;
    const Qubits values = row.qubits();
    if constexpr (Complex)
      return sequence(h(values), controlled_by(values[0], multiply_amplitude_by(phase(1, 4))));
    return sequence(h(values), postselect(row.in(row.range())));
  }
};

TEST_F(CircuitClassTest, TransposeExchangesRectangularRegistersAndKeepsComplexPhase) {
  const auto check = [&]<bool Complex>() {
    constexpr unsigned side = Complex ? 2 : 3;
    for (const bool transpose : {false, true}) {
      const unsigned rows = transpose ? 1 : side;
      const unsigned cols = transpose ? side : 1;
      const auto entry = Complex ? (transpose ? "phase($j, 4)" : "phase($i, 4)") : "1";
      const auto source = std::format(R"mlir(module {{
        marble.program "" {{
          %entry = marble.comp "i", "j" (#marble.scalar<"{0}">) : !marble.matrix<["{1}"], ["{2}"]>
          marble.return %entry : !marble.matrix<["{1}"], ["{2}"]>
        }}
      }})mlir",
                                      entry, rows, cols);
      SCOPED_TRACE(source);
      withCircuit(
          [&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &insertion, auto location) {
            normalize::Build build(scope.queries);
            const math::Names names;
            construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
            const auto &construction = declared::constructionFor<PreparedColumn<Complex>>();
            const auto candidates = construction.match(match, scope.entry(), {});
            ASSERT_TRUE(mlir::succeeded(candidates));
            ASSERT_EQ(candidates->size(), 1U);
            const auto &candidate = candidates->front();
            circuit::CircuitBuilder builder(insertion, location, "transpose_of_prepared_column");
            const auto input = builder.input(std::bit_width(cols - 1));
            const auto from = circuit::CircuitBuilder::qubits(input);
            const auto into = construct::outOf(builder, from, std::bit_width(rows - 1));
            construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
            ASSERT_TRUE(mlir::succeeded(construction.lower(lower, candidate, from, into)));
            builder.output(into);
            ASSERT_FALSE(builder.failure());
            ASSERT_TRUE(mlir::succeeded(mlir::verify(builder.circuit())));
            const auto matrix = circuit::simulate(builder.circuit());
            ASSERT_TRUE(matrix) << matrix.error();
            for (std::uint64_t r = 0; r < matrix->rows; ++r) {
              for (std::uint64_t c = 0; c < matrix->cols; ++c) {
                const auto index = transpose ? c : r;
                const std::complex<double> expected =
                    Complex ? (index == 0 ? std::complex<double>{std::numbers::sqrt2 / 2, 0}
                                          : std::complex<double>{0, std::numbers::sqrt2 / 2})
                            : std::complex<double>{index < side ? 0.5 : 0.0, 0};
                EXPECT_NEAR(std::abs(matrix->at(r, c) - expected), 0, 1e-9);
              }
            }
            const auto counted = circuit::count(builder.circuit());
            const auto cost = select::costOf(exact, candidate.inventory, 0);
            const auto gates = exact.count(cost.gates, names);
            ASSERT_TRUE(gates) << gates.error().message;
            EXPECT_EQ(*gates, math::Integer::from_natural(counted.gates));
          },
          source);
    }
  };
  check.template operator()<false>();
  check.template operator()<true>();
}

template <author::FixedString Name>
struct RegisteredIdentity
    : author::Construction<author::ConstructionNames<Name.text.size(), 10>{.family = Name, .name = "unit test"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Condition when() const { return true; }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const { return postselect(author::row.in(author::row.range())); }
};

TEST_F(CircuitClassTest, AllRegisteredDeclarationsAreOfferedInOrder) {
  const auto registered =
      declared::constructionsFor(author::ConstructionList<RegisteredIdentity<"first">, RegisteredIdentity<"second">,
                                                          RegisteredIdentity<"third">, RegisteredIdentity<"fourth">>{});
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names names;
    construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
    const std::array<std::string_view, 4> expected{"first", "second", "third", "fourth"};
    ASSERT_EQ(registered.size(), expected.size());
    for (const auto [construction, name] : llvm::zip_equal(registered, expected)) {
      EXPECT_EQ(construction->name(), name);
      const auto candidates = construction->match(match, scope.entry(), {});
      ASSERT_TRUE(mlir::succeeded(candidates));
      EXPECT_EQ(candidates->size(), 1U);
    }
  });
}

template <class Value>
concept BorrowsTemporaryIterator = requires(Value &&value) {
  std::move(value).begin();
  std::move(value).end();
};
template <class Value>
concept BorrowsTemporaryMembers = requires(Value &&value) { std::move(value).members(); };
template <class Value>
concept BorrowsTemporaryBoundFormulas = requires(Value &&value) { std::move(value).boundFormulas(); };
template <class Value>
concept BorrowsTemporaryBoundMatrices = requires(Value &&value) { std::move(value).boundMatrices(); };

TEST(ConstructionBorrowing, BorrowingRequiresAHolderAndReleaseTransfersOwnership) {
  EXPECT_FALSE(BorrowsTemporaryIterator<select::Frontier>);
  EXPECT_FALSE(BorrowsTemporaryMembers<select::Frontier>);
  EXPECT_FALSE(BorrowsTemporaryIterator<declared::Each<declared::Formula>>);
  EXPECT_FALSE(BorrowsTemporaryIterator<declared::Each<declared::Matrix>>);
  EXPECT_FALSE(BorrowsTemporaryBoundFormulas<declared::Expression>);
  EXPECT_FALSE(BorrowsTemporaryBoundMatrices<declared::Expression>);
  EXPECT_TRUE(select::Frontier().release().empty());
}

} // namespace
} // namespace marble::compile::testing
