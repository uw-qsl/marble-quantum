#include "ConstructionCircuitTest.h"

namespace marble::compile::testing {
namespace {

using namespace marble::declaration;

TEST_F(CircuitClassTest, FixedAndRepeatedGateCanCancelAtEitherBoundary) {
  for (const bool fixedFirst : {false, true}) {
    for (const std::int64_t extent : {2, 3, 4, 5, 8}) {
      const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
      checkGates(extent, fixedFirst || width == 1 ? width - 1 : width + 1, [&] {
        const auto qubits = column.qubits();
        const auto fixed = x(qubits[0]);
        return fixedFirst ? sequence(fixed, x(qubits)) : sequence(x(qubits), fixed);
      });
    }
  }
}

TEST_F(CircuitClassTest, DefaultUndoPricesTheCapturedComputeInReverse) {
  for (const bool explicitUndo : {false, true}) {
    for (const std::int64_t extent : {2, 3, 4, 5}) {
      checkGates(extent, 3, [&] {
        const auto data = column.qubits()[0];
        if (explicitUndo)
          return Circuit(sequence(h(data), z(data), inverse(h(data))));
        return compute_use_uncompute({.temporary_qubits = 1,
                                      .compute = [&](Qubits) { return h(data); },
                                      .use = [&](Qubits) { return z(data); }});
      });
    }
  }
}

TEST_F(CircuitClassTest, LogicConsumedByPostselectionCostsOnlyItsWrittenGates) {
  for (const bool useOr : {false, true}) {
    for (const std::int64_t extent : {2, 3, 4, 5}) {
      checkGates(
          extent, useOr ? 2 : 3,
          [&] {
            const auto data = column.qubits()[0];
            return withTestRegisters(1, [&](Qubits workspace) {
              const auto auxiliary = workspace[0];
              return withTestRegisters(1, [&](Qubits output) {
                const auto result = output[0];
                if (useOr)
                  return sequence(testAnd(result, data == 0, auxiliary == 0), x(result), postselect(result == 0));
                return sequence(x(auxiliary), testAnd(result, data == 1, auxiliary == 1), x(auxiliary),
                                postselect(result == 0));
              });
            });
          },
          [](std::uint64_t index) { return std::complex<double>(index % 2 == 0); });
    }
  }
}

TEST_F(CircuitClassTest, SameControlPhasesMergeByExactResidue) {
  for (const bool controlled : {false, true}) {
    for (const int modulus : {2, 8}) {
      checkGates(
          2, modulus == 2 ? 0 : 1,
          [&] {
            const auto phaseGate = multiply_amplitude_by(phase(1, modulus));
            const auto twice = sequence(phaseGate, phaseGate);
            return controlled ? controlled_by(column.qubits()[0], twice) : twice;
          },
          [&](std::uint64_t index) {
            return modulus == 2 || (controlled && index == 0) ? std::complex<double>(1, 0) : std::complex<double>(0, 1);
          });
    }
  }
}

ReversibleCircuit nestedDefaultUndos(Qubit bit, unsigned depth) {
  std::optional body(h(bit));
  for (unsigned level = 0; level < depth; ++level)
    body.emplace(reversibleComputation(0, [&](Qubits) { return *body; }, [](Qubits) { return sequence(); }));
  return *body;
}

TEST_F(CircuitClassTest, CountingDoesNotExpandNestedDefaultUndos) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    std::size_t previous = 0;
    const auto check = [&]<unsigned Depth> {
      SCOPED_TRACE(Depth);
      declared::Circuit counting(scope, exact, width);
      placeTerm(scope, counting, exact, [] { return nestedDefaultUndos(column.qubits()[0], Depth); });
      ASSERT_FALSE(counting.failed());
      if (previous != 0) {
        EXPECT_LE(counting.visitedGates(), 3 * previous);
      }
      previous = counting.visitedGates();
    };
    check.template operator()<3>();
    check.template operator()<6>();
    check.template operator()<9>();
    check.template operator()<12>();
  });
}

struct IdentityAtTwo : author::Construction<{.family = "test", .name = "identity at two"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Condition when() const { return true; }
  [[nodiscard]] author::Formula subnormalization() const { return 2; }
  [[nodiscard]] author::Circuit circuit() const {
    using namespace marble::declaration;
    return sequence(postselect(row.in(row.range())),
                    compute_use_uncompute({
                        .temporary_qubits = 1,
                        .compute = [](Qubits temporary) { return h(temporary[0]); },
                        .use = [](Qubits temporary) { return postselect(temporary[0] == 0); },
                    }));
  }
};

TEST_F(CircuitClassTest, AnIdentityMatchDoesNotMakeArbitraryAlphaItsSingularValue) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
    normalize::Build build(scope.queries);
    construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = math::Names{}};
    const auto &construction = declared::constructionFor<IdentityAtTwo>();
    auto candidates = construction.match(match, scope.entry(), {});
    ASSERT_TRUE(mlir::succeeded(candidates));
    ASSERT_EQ(candidates->size(), 1U);
    auto &leaf = candidates->front();
    ASSERT_TRUE(mlir::succeeded(certify::certifyMatchedPiece(match, {}, leaf)));
    EXPECT_EQ(exact.equals(leaf.alpha, exact.number(math::Rational(2))), math::Truth::yes);
    EXPECT_TRUE(leaf.isometry);
    EXPECT_FALSE(leaf.sigma1);
  });
}

TEST_F(CircuitClassTest, PostselectingAComputedTemporaryProjectsBeforeItIsReversed) {
  checkGates(
      2, 3,
      [] {
        const auto input = column.qubits()[0];
        return compute_use_uncompute({.temporary_qubits = 1,
                                      .compute = [&](Qubits temporary) { return cx(input, temporary[0]); },
                                      .use = [](Qubits temporary) { return postselect(temporary[0] == 0); }});
      },
      [](std::uint64_t value) { return static_cast<double>(value == 0); }, true);
}

struct TwiceTheIdentity : author::Construction<{.family = "test", .name = "twice the identity"}> {
  author::Matched<author::Formula> entry;
  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Condition when() const { return matches(entry, 2 * bracket(author::row == author::column)); }
  [[nodiscard]] author::Formula subnormalization() const { return 2; }
  [[nodiscard]] author::Circuit circuit() const { return postselect(author::row.in(author::row.range())); }
};

TEST_F(CircuitClassTest, ThePatternCanReadTheConstantItAsksFor) {
  for (const int coefficient : {2, 3}) {
    std::string source(kIdentityProgram);
    source.insert(source.find("[$i"), std::to_string(coefficient) + " * ");
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names fixed;
          construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          const auto &construction = declared::constructionFor<TwiceTheIdentity>();
          const auto candidates = construction.match(match, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          EXPECT_EQ(candidates->size(), coefficient == 2 ? 1U : 0U);
        },
        source);
  }
}

TEST_F(CircuitClassTest, ReorderingControlsDoesNotChangeTheInverse) {
  for (const bool positive : {false, true}) {
    for (const bool reversed : {false, true}) {
      checkGates(2, 0, [&] {
        const auto target = column.qubits()[0];
        return withTestRegisters(2, [&](Qubits workspace) {
          const Condition first = workspace[0] == 0;
          const Condition second = workspace[1] == (positive ? 1 : 0);
          const auto write = [&](Condition left, Condition right) {
            return controlled_by(left, controlled_by(right, x(target)));
          };
          return sequence(write(first, second), reversed ? write(second, first) : write(first, second));
        });
      });
    }
  }
}

template <bool Enabled> struct OverloadedGuard : author::Construction<{.family = "test", .name = "guard"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Condition when() const { return Enabled; }
  [[nodiscard]] author::Condition when(int) const { return !Enabled; }
  [[nodiscard]] author::Circuit circuit() const { return x(author::column.qubits()[0]); }
};

TEST_F(CircuitClassTest, AnOverloadCannotDisableTheGuard) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names fixed;
    construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
    const auto &excluded = declared::constructionFor<OverloadedGuard<false>>();
    const auto &included = declared::constructionFor<OverloadedGuard<true>>();
    const auto denied = excluded.match(match, scope.entry(), {});
    ASSERT_TRUE(mlir::succeeded(denied));
    EXPECT_TRUE(denied->empty());
    const auto admitted = included.match(match, scope.entry(), {});
    ASSERT_TRUE(mlir::succeeded(admitted));
    EXPECT_EQ(admitted->size(), 1U);
  });
}

template <int Numerator, int Denominator>
struct AmplitudeOnIdentity : author::Construction<{.family = "test", .name = "amplitude on identity"}> {
  [[nodiscard]] author::Pattern lhs() const { return author::identity(); }
  [[nodiscard]] author::Condition when() const { return true; }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const {
    return multiply_amplitude_by(author::Formula(Numerator) / Denominator);
  }
};

TEST_F(CircuitClassTest, ReversibleAmplitudeMultiplicationRequiresAUnit) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, auto, auto &, auto) {
    normalize::Build build(scope.queries);
    const math::Names names;
    construct::MatchContext match{.queries = scope.queries, .build = build, .exact = exact, .fixed = names};
    const auto check = [&]<int Numerator, int Denominator>(bool valid) {
      SCOPED_TRACE(::testing::Message() << Numerator << "/" << Denominator);
      const auto &construction = declared::constructionFor<AmplitudeOnIdentity<Numerator, Denominator>>();
      const auto offered = construction.match(match, scope.entry(), {});
      if (valid) {
        ASSERT_TRUE(mlir::succeeded(offered));
        EXPECT_EQ(offered->size(), 1U);
      } else {
        EXPECT_TRUE(mlir::failed(offered));
      }
    };
    check.template operator()<1, 1>(true);
    check.template operator()<-1, 1>(true);
    check.template operator()<0, 1>(false);
    check.template operator()<2, 1>(false);
    check.template operator()<-2, 1>(false);
    check.template operator()<1, 2>(false);
    check.template operator()<-1, 2>(false);
  });
}

TEST_F(CircuitClassTest, RepeatsAndEmptyAllocationsPreserveAdjacency) {
  for (const std::int64_t extent : {2, 3, 4, 5, 8}) {
    checkGates(extent, extent <= 2 ? 0 : 2 * static_cast<unsigned>(math::register_width(math::Integer(extent))), [] {
      const auto data = column.qubits();
      return sequence(x(data[0]), withTestRegisters(0, [](Qubits) { return sequence(); }), x(data[0]), h(data),
                      h(data));
    });
  }
}

ReversibleCircuit nestedRepeats(Qubit bit, unsigned depth) {
  llvm::SmallVector<ReversibleCircuit> word;
  for (unsigned statement = 0; statement < depth; ++statement) {
    word.push_back(h(bit));
    word.push_back(z(bit));
  }
  std::optional body(sequenceTerms(llvm::ArrayRef(word)));
  for (unsigned level = 0; level < depth; ++level)
    body.emplace(repeat(row.range(), [&](Index) { return *body; }));
  return *body;
}

TEST_F(CircuitClassTest, NestedSymbolicLoopsVisitEachCapturedGateALinearNumberOfTimes) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    std::size_t previous = 0;
    const auto check = [&]<unsigned Depth> {
      SCOPED_TRACE(Depth);
      declared::Circuit counting(scope, exact, width);
      placeTerm(scope, counting, exact, [] {
        const auto data = column.qubits()[0];
        return compute_use_uncompute({.temporary_qubits = 0,
                                      .compute = [&](Qubits) { return nestedRepeats(data, Depth); },
                                      .use = [&](Qubits) { return x(data); }});
      });
      ASSERT_FALSE(counting.failed());
      const auto inventory = counting.count();
      ASSERT_TRUE(inventory);
      EXPECT_FALSE(inventory->groups.empty());
      const auto visits = counting.visitedGates();
      if constexpr (Depth == 12) {
        EXPECT_LE(visits, 3 * previous / 2);
      }
      previous = visits;
    };
    check.template operator()<3>();
    check.template operator()<6>();
    check.template operator()<9>();
    check.template operator()<12>();
  });
}

TEST_F(CircuitClassTest, AdjacentRepeatBodiesCanCancelMoreThanTheirEndGates) {
  for (const std::int64_t extent : {2, 3, 4, 5}) {
    const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
    checkGates(
        extent, width == 1 ? 0 : 6 * width,
        [] {
          const auto data = column.qubits();
          const auto word = repeat(Range(data.width()),
                                   [&](Index bit) { return sequence(h(data[bit]), z(data[bit]), h(data[bit])); });
          return sequence(word, word);
        },
        [](std::uint64_t) { return std::complex<double>(1, 0); });
  }
}

TEST_F(CircuitClassTest, AllocationThatIsEmptyAtThisTargetDoesNotSeparateInverses) {
  for (const std::int64_t extent : {2, 3, 4, 5}) {
    const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
    checkGates(
        extent, width == 1 ? 0 : 2,
        [] {
          const auto data = column.qubits();
          return sequence(x(data[0]), withTestRegisters(data.width() - 1, [](Qubits) { return sequence(); }),
                          x(data[0]));
        },
        [](std::uint64_t) { return std::complex<double>(1, 0); });
  }
}

TEST_F(CircuitClassTest, WritingDoesNotExpandNestedIdentityUndos) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &, math::XId width, auto &insertion, auto location) {
    std::size_t previous = 0;
    std::uint64_t previousWriting = 0;
    const auto check = [&]<unsigned depth> {
      SCOPED_TRACE(depth);
      const math::Names names{.params = {{"N", math::Integer(2)}}};
      const auto name = "nested_undo_" + std::to_string(depth);
      circuit::CircuitBuilder builder(insertion, location, name);
      const auto input = builder.input(1);
      builder.chargeWorkTo(scope.queries.context());
      const auto data = circuit::CircuitBuilder::qubits(input);
      auto &exact = builder.exact();
      construct::LowerContext lower{.builder = builder, .exact = exact, .queries = scope.queries, .names = names};
      declared::Circuit recording(scope, exact, width);
      placeTerm(scope, recording, exact, [] { return nestedDefaultUndos(column.qubits()[0], depth); });
      ASSERT_FALSE(recording.failed());
      const auto visits = recording.visitedGates();
      const auto plan = std::move(recording).takePlan();
      ASSERT_TRUE(mlir::succeeded(declared::Circuit::write(plan, lower, data, data)));
      const auto writing = builder.workToVisit().atMost(std::numeric_limits<std::uint64_t>::max());
      ASSERT_TRUE(writing);
      builder.output(input);
      ASSERT_FALSE(builder.failure());
      EXPECT_EQ(circuit::count(builder.circuit()).gates, 0U);
      if constexpr (depth == 12) {
        EXPECT_LE(visits, std::size_t{24} * previous / 9);
        EXPECT_LE(*writing, 24 * previousWriting / 9);
      }
      previous = visits;
      previousWriting = *writing;
    };
    check.template operator()<3>();
    check.template operator()<6>();
    check.template operator()<9>();
    check.template operator()<12>();
  });
}

TEST_F(CircuitClassTest, ControlsAtLoopBoundariesAreSetsInBothRuns) {
  for (const std::int64_t extent : {2, 3, 4, 5}) {
    for (const bool reverseOrder : {false, true}) {
      checkGates(
          extent, 0,
          [&] {
            const auto bit = column.qubits()[0];
            return withTestRegisters(2, [&](Qubits workspace) {
              const Condition first = workspace[0] == 0;
              const Condition second = workspace[1] == 0;
              const auto write = [&](Condition left, Condition right) {
                return repeat(row.range(), [&](Index) { return controlled_by(left, controlled_by(right, x(bit))); });
              };
              return sequence(write(first, second), reverseOrder ? write(second, first) : write(first, second));
            });
          },
          [](std::uint64_t) { return std::complex<double>(1, 0); });
    }
  }
}

TEST_F(CircuitClassTest, PhaseResiduesCanCancelOnlyAtSomeTargetSizes) {
  for (const bool controlled : {false, true}) {
    for (const std::int64_t extent : {2, 3, 4, 5, 8}) {
      checkGates(
          extent, extent == 2 ? 0 : 1,
          [&] {
            const auto factor = apply_phase_of(phase(1, row.range().size()));
            const auto multiply = sequence(factor, factor);
            return controlled ? controlled_by(column.qubits()[0], multiply) : multiply;
          },
          [&](std::uint64_t state) {
            if (controlled && state % 2 == 0) {
              return std::complex<double>(1, 0);
            }
            return std::polar(1.0, 4.0 * std::acos(-1.0) / static_cast<double>(extent));
          });
    }
  }
}

TEST_F(CircuitClassTest, CancellationExposesTheNextPairAtARepeatBoundary) {
  for (const std::int64_t extent : {2, 3, 5, 9}) {
    const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
    checkGates(extent, 2 * (width - 1), [] {
      const auto data = column.qubits();
      return sequence(h(data[0]), z(data[0]),
                      repeat(Range(data.width()), [&](Index bit) { return sequence(z(data[bit]), h(data[bit])); }));
    });
  }
}

TEST_F(CircuitClassTest, ARepeatedPhaseUsesTheExactResidueOfAllIterations) {
  for (const std::int64_t extent : {2, 4, 8}) {
    const auto phase = extent == 2   ? std::complex<double>(0, 1)
                       : extent == 4 ? std::complex<double>(-1, 0)
                                     : std::complex<double>(1, 0);
    checkGates(
        extent, extent == 8 ? 0 : 1,
        [] {
          const auto control = column.qubits()[0];
          return repeat(row.range(),
                        [&](Index) { return controlled_by(control, multiply_amplitude_by(author::phase(1, 8))); });
        },
        [phase](std::uint64_t index) { return index % 2 == 0 ? std::complex<double>(1, 0) : phase; });
  }
}

TEST_F(CircuitClassTest, AnInverseAtARepeatBoundaryUsesTheSameControlSet) {
  for (const std::int64_t extent : {2, 3, 5, 9}) {
    const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
    checkGates(extent, width == 1 ? 0 : width + 1, [] {
      const auto data = column.qubits();
      return withTestRegisters(2, [&](Qubits workspace) {
        const auto flag = workspace[0];
        const auto target = workspace[1];
        return sequence(repeat(Range(data.width()),
                               [&](Index bit) { return controlled_by(data[bit], controlled_by(flag, x(target))); }),
                        controlled_by(flag, controlled_by(data[0], x(target))));
      });
    });
  }
}

TEST_F(CircuitClassTest, InverseRepeatsCancelWithoutReadingTheirIterations) {
  withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, math::XId width, auto &, auto) {
    const auto check = [&](std::int64_t size, std::optional<int> exponent, const math::Names &names) {
      const auto &context = exact.context();
      context.settle_work();
      const auto before = context.work_spent();
      declared::Circuit circuit(scope, exact, width);
      placeTerm(scope, circuit, exact, [&] {
        const auto bit = column.qubits()[0];
        const Range range = exponent ? Range(Index(UINT64_C(1) << static_cast<unsigned>(*exponent / 2)) *
                                             Index(UINT64_C(1) << static_cast<unsigned>(*exponent - *exponent / 2)))
                                     : Range(size);
        return sequence(repeat(range, [&](Index) { return sequence(h(bit), z(bit)); }),
                        repeat(range, [&](Index) { return sequence(z(bit), h(bit)); }));
      });
      select::CountMemo memo;
      const auto inventory = circuit.count();
      EXPECT_TRUE(inventory);
      if (!inventory) {
        return std::uint64_t{0};
      }
      const auto tally = select::tallyAt(exact, *inventory, 0, 0, names, memo, true);
      EXPECT_FALSE(circuit.failed());
      EXPECT_TRUE(tally.has_value());
      if (tally) {
        EXPECT_EQ(tally->gates, math::OpenInteger());
      }
      context.settle_work();
      return context.work_spent() - before;
    };
    std::uint64_t earlier = 0;
    for (const std::int64_t extent : {4, 32, 256, 2048}) {
      SCOPED_TRACE(extent);
      const math::Names names{.params = {{"N", math::Integer(extent)}}};
      const auto work = check(extent, std::nullopt, names);
      if (extent == 2048) {
        EXPECT_LE(work, 3 * earlier);
      }
      earlier = work;
    }
    const math::Names names{.params = {{"N", math::Integer(2)}}};
    for (const int exponent : {32, 64, 96, 100}) {
      SCOPED_TRACE(exponent);
      const auto work = check(0, exponent, names);
      if (exponent == 100) {
        EXPECT_LE(work, 3 * earlier + 1);
      }
      earlier = work;
    }
  });
}

} // namespace
} // namespace marble::compile::testing
