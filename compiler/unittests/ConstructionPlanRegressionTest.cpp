#include <bit>
#include <cstdint>
#include <format>

#include "ConstructionCircuitTest.h"

namespace marble::compile::testing {
namespace {

using namespace marble::declaration;

struct ReadsProof : author::Construction<{.family = "test", .name = "proof read"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Condition when() const { return is_power_of_two(author::row.range().size()); }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const { return author::sequence(); }
};

enum class ProofReading : std::uint8_t { pattern, filter, normalization, circuit };

template <ProofReading Where>
struct ReadsCircuitProof : author::Construction<{.family = "test", .name = "proof in a declaration"}> {
  [[nodiscard]] static Condition proof() { return is_power_of_two(row.range().size()); }
  [[nodiscard]] Pattern lhs() const {
    if constexpr (Where == ProofReading::pattern)
      return entry_comprehension(bracket(proof()));
    return author::identity();
  }
  [[nodiscard]] Condition when() const { return true; }
  [[nodiscard]] Formula subnormalization() const {
    if constexpr (Where == ProofReading::normalization)
      return 1 + bracket(proof());
    return 1;
  }
  [[nodiscard]] Circuit circuit() const {
    const auto data = column.qubits();
    if constexpr (Where == ProofReading::filter)
      return z(data.where([](Index) { return proof(); }));
    if constexpr (Where == ProofReading::circuit)
      return if_(proof(), z(data[0]));
    return sequence();
  }
};

TEST_F(CircuitClassTest, AProofIsReadInThePatternFilterNormalizationAndCircuit) {
  const auto check = [this]<ProofReading Where>(std::string_view source, bool known, bool expectedMatch) {
    withCircuit(
        [&](auto &scope, auto &exact, auto, auto &, auto) {
          normalize::Build build(scope.queries);
          select::SearchOutcome outcome;
          const math::Names names{.params = {{"N", 4}}};
          construct::MatchContext match{
              .queries = scope.queries, .build = build, .exact = exact, .fixed = names, .searchOutcome = &outcome};
          const auto &adapter = declared::constructionFor<ReadsCircuitProof<Where>>();
          const auto candidates = adapter.match(match, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          EXPECT_EQ(!candidates->empty(), expectedMatch);
          EXPECT_EQ(outcome.unfinished().empty(), known);
        },
        source);
  };
  for (const auto extent : {"N", "3", "4"}) {
    const bool known = std::string_view(extent) != "N";
    std::string source(kIdentityProgram);
    if (known) {
      constexpr std::string_view symbolic = R"(["N"], ["N"])";
      const auto shape = std::format(R"(["{}"], ["{}"])", extent, extent);
      source.replace(source.find(symbolic), symbolic.size(), shape);
      source.replace(source.rfind(symbolic), symbolic.size(), shape);
    }
    std::string constant(source);
    constant.replace(constant.find("[$i == $j]"), std::string_view("[$i == $j]").size(), "1");
    check.template operator()<ProofReading::pattern>(constant, known, std::string_view(extent) == "4");
    check.template operator()<ProofReading::filter>(source, known, known);
    check.template operator()<ProofReading::normalization>(source, known, known);
    check.template operator()<ProofReading::circuit>(source, known, known);
  }
}

template <bool Disjunction, bool ProofFirst>
struct MixedProof : author::Construction<{.family = "test", .name = "mixed proof"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Condition when() const {
    const auto proof = is_power_of_two(author::row.range().size());
    if constexpr (Disjunction && ProofFirst)
      return proof || true;
    else if constexpr (Disjunction)
      return true || proof;
    else if constexpr (ProofFirst)
      return proof && false;
    else
      return false && proof;
  }
  [[nodiscard]] author::Circuit circuit() const { return author::sequence(); }
};

struct ReadsUnboundRange : author::Construction<{.family = "test", .name = "missing extent"}> {
  author::Matched<author::Index> absent;
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Condition when() const { return is_power_of_two(author::Index(absent).range().size()); }
  [[nodiscard]] author::Circuit circuit() const { return author::sequence(); }
};

TEST_F(CircuitClassTest, GuardProofsUseThreeValuedLogic) {
  withCircuit([&](auto &scope, auto &exact, auto, auto &, auto) {
    const auto check = [&]<class Header>(bool offered, bool undecided) {
      normalize::Build build(scope.queries);
      select::SearchOutcome outcome;
      const math::Names names{.params = {{"N", 4}}};
      construct::MatchContext match{
          .queries = scope.queries, .build = build, .exact = exact, .fixed = names, .searchOutcome = &outcome};
      const auto &adapter = declared::constructionFor<Header>();
      const auto candidates = adapter.match(match, scope.entry(), {});
      ASSERT_TRUE(mlir::succeeded(candidates));
      EXPECT_EQ(!candidates->empty(), offered);
      EXPECT_EQ(!outcome.unfinished().empty(), undecided);
    };
    check.template operator()<ReadsProof>(false, true);
    check.template operator()<MixedProof<true, true>>(true, false);
    check.template operator()<MixedProof<true, false>>(true, false);
    check.template operator()<MixedProof<false, true>>(false, false);
    check.template operator()<MixedProof<false, false>>(false, false);
    check.template operator()<ReadsUnboundRange>(false, true);
  });
}

TEST_F(CircuitClassTest, ARangeRetainsItsSubjectAndDistinguishesUnitFromAnUnboundIndex) {
  withCircuit([](auto &, auto &, auto, auto &, auto) {
    const declared::Index absent;
    EXPECT_EQ(declared::powerOfTwo(absent.range().size()).decide().truth, math::Tri::unknown);
    const declared::Index unit(declared::Range{});
    EXPECT_EQ(declared::powerOfTwo(unit.range().size()).decide().truth, math::Tri::true_);
    for (const auto [before, after] : {std::pair{3, 4}, {4, 3}, {5, 8}, {8, 5}}) {
      std::optional<declared::Index> owner(std::in_place, declared::Range(declared::Formula(before)));
      const auto range = declared::Range::ofIndex(declared::FrameworkAccess::expression(*owner));
      const auto expected = std::has_single_bit(static_cast<unsigned>(before)) ? math::Tri::true_ : math::Tri::false_;
      EXPECT_EQ(declared::powerOfTwo(range.size()).decide().truth, expected);
      owner.emplace(declared::Range(declared::Formula(after)));
      EXPECT_EQ(declared::powerOfTwo(range.size()).decide().truth, expected);
    }
  });
}

TEST_F(CircuitClassTest, EmptyKeptAllocationDoesNotReuseAnEarlierTripsWires) {
  for (const auto extent : {2U, 4U, 8U}) {
    for (const bool descending : {false, true}) {
      withCircuit([&](auto &scope, auto &exact, auto width, auto &insertion, auto location) {
        const auto bits = static_cast<unsigned>(math::register_width(math::Integer(extent)));
        declared::Circuit recorder(scope, exact, width);
        placeTerm(scope, recorder, exact, [&] {
          const auto target = column.qubits()[0];
          return repeat(Range(2), [&](Index trip) {
            return withTestRegisters(descending ? 1 - trip : trip, [&](Qubits workspace) {
              return sequence(x(workspace), parity_into(target, workspace), x(workspace));
            });
          });
        });
        const math::Names names{.params = {{"N", extent}}};
        circuit::CircuitBuilder builder(insertion, location, "empty_allocation");
        const auto input = builder.input(bits);
        const auto data = circuit::CircuitBuilder::qubits(input);
        construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
        ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(std::move(recorder).takePlan(), lower, data, data)));
        builder.output(input);
        const auto block = circuit::simulate(builder.circuit());
        ASSERT_TRUE(block) << block.error();
        for (unsigned column = 0; column < extent; ++column) {
          for (unsigned row = 0; row < extent; ++row)
            EXPECT_EQ(block->at(row, column), std::complex<double>(row == (column ^ 1U)));
        }
      });
    }
  }
}

TEST_F(CircuitClassTest, TheRepeatBodyDescribesEveryTrip) {
  for (const int trips : {0, 1, 3, 4}) {
    unsigned descriptions = 0;
    checkGates(2, static_cast<unsigned>(trips % 2), [&] {
      return repeat(Range(trips), [&](Index) {
        ++descriptions;
        return x(column.qubits()[0]);
      });
    });
    EXPECT_EQ(descriptions, 1U);
  }
}

TEST_F(CircuitClassTest, PlacedProjectionPredicatePricesTheFileForEitherPolarity) {
  for (const unsigned bits : {1U, 2U, 3U}) {
    for (const int accept : {0, 1}) {
      for (const int enable : {0, 1}) {
        checkGates(
            1U << bits, bits - static_cast<unsigned>(accept == enable),
            [&] {
              const auto data = column.qubits();
              return repeat(Range(data.width()), [&](Index bit) {
                return controlled_by(data[bit] == enable, postselect(data[0] == accept));
              });
            },
            [&](std::uint64_t index) {
              const bool allDisabled = enable == 1 ? index == 0 : index == (1U << bits) - 1;
              return (index & 1U) == static_cast<unsigned>(accept) || allDisabled;
            },
            true);
      }
    }
  }
}

TEST_F(CircuitClassTest, AnEmptyProjectionRepeatCanWriteAnIdentityAtAnyTripCount) {
  for (const unsigned exponent : {5U, 7U, 9U, 11U, 100U}) {
    checkGates(
        4, 0,
        [&] {
          const auto extent = Index(UINT64_C(1) << (exponent / 2)) * Index(UINT64_C(1) << (exponent - exponent / 2));
          return repeat(Range(extent), [](Index) { return postselect(row.in(row.range())); });
        },
        [](std::uint64_t) { return 1; });
  }
  for (const int extent : {3, 5}) {
    checkGates(
        extent, std::nullopt, [] { return repeat(Range(3), [](Index) { return postselect(row.in(row.range())); }); },
        [&](std::uint64_t index) { return index < static_cast<unsigned>(extent); });
  }
}

TEST_F(CircuitClassTest, UnequalInversePeriodsCancelInBulk) {
  for (const bool reverse : {false, true}) {
    withCircuit([&](auto &scope, auto &exact, auto width, auto &, auto) {
      const auto run = [&](std::int64_t number, bool large = false) {
        const auto &context = exact.context();
        context.settle_work();
        const auto before = context.work_spent();
        declared::Circuit recorder(scope, exact, width);
        placeTerm(scope, recorder, exact, [&] {
          const auto wire = column.qubits()[0];
          const Index copies = large ? Index(UINT64_C(1) << 50U) * Index(UINT64_C(1) << 50U) : Index(number);
          const auto shorter = repeat(Range(2 * copies), [&](Index) { return sequence(h(wire), z(wire)); });
          const auto longer =
              repeat(Range(copies), [&](Index) { return sequence(z(wire), h(wire), z(wire), h(wire)); });
          return reverse ? sequence(longer, shorter) : sequence(shorter, longer);
        });
        const auto inventory = recorder.count();
        EXPECT_TRUE(inventory);
        if (inventory) {
          const math::Names names{.params = {{"N", 4}}};
          EXPECT_EQ(exact.count(select::costOf(exact, *inventory, 0).gates, names), math::Integer(0));
        }
        context.settle_work();
        return context.work_spent() - before;
      };
      const auto smaller = run(512);
      const auto larger = run(8192);
      EXPECT_LE(larger, 4 * std::max<std::uint64_t>(1, smaller));
      const math::MeterScope allowance(exact.context(), math::ScopeKind::attempt,
                                       4 * std::max<std::uint64_t>(1, larger));
      run(0, true);
      EXPECT_FALSE(allowance.stopped());
    });
  }
}

} // namespace
} // namespace marble::compile::testing
