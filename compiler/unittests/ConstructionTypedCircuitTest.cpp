#include <bit>

#include "ConstructionCircuitTest.h"
#include "Normalize/Declarations/DeclarationReading.h"

namespace marble::compile::testing {
namespace {

TEST_F(CircuitClassTest, AffineControlsInOneRepeatDenoteDifferentBits) {
  for (const int polarity : {0, 1}) {
    for (const bool reverse : {false, true}) {
      checkGates(
          8, std::nullopt,
          [&] {
            using namespace marble::declaration;
            const auto data = column.qubits();
            return repeat(Range(1), [&](Index k) {
              const Condition a = data[k] == 1;
              const Condition b = data[k + 1] == polarity;
              return reverse ? controlled_by(b, controlled_by(a, z(data[2])))
                             : controlled_by(a, controlled_by(b, z(data[2])));
            });
          },
          [=](std::uint64_t basis) {
            return (basis & 5U) == 5U && ((basis >> 1U) & 1U) == static_cast<unsigned>(polarity) ? -1.0 : 1.0;
          });
    }
  }
}

TEST_F(CircuitClassTest, ASharedBranchReadsEachDistinctNodeABoundedNumberOfTimes) {
  std::size_t previousVisits = 0;
  for (const unsigned depth : {4U, 8U, 12U, 16U}) {
    withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, auto width, auto &, auto) {
      declared::Circuit placed(scope, exact, width);
      placeTerm(scope, placed, exact, [&] {
        using namespace marble::declaration;
        const auto data = column.qubits();
        const Condition predicate = data[0] == 1;
        std::optional body(z(data[1]));
        for (unsigned k = 0; k < depth; ++k)
          body.emplace(if_(predicate, *body, *body));
        return *body;
      });
      ASSERT_FALSE(placed.failed());
      EXPECT_GT(placed.visitedGates(), 0U);
      if (depth >= 12U)
        EXPECT_LE(placed.visitedGates(), 2 * previousVisits) << depth;
      previousVisits = placed.visitedGates();
    });
  }
}

TEST_F(CircuitClassTest, IfReadsTheSameExactPredicatesAsTheGuard) {
  for (const int extent : {2, 3, 4, 5}) {
    withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, auto width, auto &, auto) {
      declared::Circuit placed(scope, exact, width);
      placeTerm(scope, placed, exact, [&] {
        using namespace marble::declaration;
        const auto data = column.qubits();
        return if_(is_power_of_two(Index(extent)), z(data[0]), sequence());
      });
      ASSERT_FALSE(scope.failed || placed.failed()) << extent;
      EXPECT_EQ(placed.visitedGates(), extent == 2 || extent == 4 ? 1U : 0U);
    });
  }
}

TEST_F(CircuitClassTest, ClosedPostselectionPredicatesHaveTheirLiteralMeaning) {
  for (const bool accept : {false, true}) {
    checkGates(
        8, std::nullopt, [&] { return author::postselect(author::Condition(accept)); },
        [=](std::uint64_t) { return accept ? 1.0 : 0.0; });
  }
}

TEST_F(CircuitClassTest, RejectingProjectionOnlyRejectsUnderItsControls) {
  for (const int polarity : {0, 1}) {
    for (const bool accept : {false, true}) {
      checkGates(
          4, std::nullopt,
          [&] {
            const auto data = author::column.qubits();
            return controlled_by(data[0] == polarity, postselect(author::Condition(accept)));
          },
          [=](std::uint64_t basis) { return accept || (basis & 1U) != static_cast<unsigned>(polarity); }, true);
    }
  }
}

TEST_F(CircuitClassTest, ClosedPostselectionWorksWithSymbolicControlWidths) {
  for (const auto extent : {1, 2, 3, 4, 5, 8}) {
    const auto width = static_cast<unsigned>(math::register_width(math::Integer(extent)));
    for (const bool accept : {false, true}) {
      checkGates(
          extent, std::nullopt,
          [&] { return controlled_by(author::column.qubits(), author::postselect(author::Condition(accept))); },
          [=](std::uint64_t basis) { return accept || basis != (std::uint64_t{1} << width) - 1; }, true);
    }
  }
}

TEST_F(CircuitClassTest, ProjectionControlsKeepDistinctPositionsInARepeat) {
  for (const int polarity : {0, 1}) {
    for (const bool reverse : {false, true}) {
      checkGates(
          8, std::nullopt,
          [&] {
            using namespace marble::declaration;
            const auto data = column.qubits();
            return repeat(Range(1), [&](Index k) {
              const auto first = data[k] == 1;
              const auto second = data[k + 1] == polarity;
              const auto keep = postselect(data[k + 2] == 1);
              return reverse ? controlled_by(second, controlled_by(first, keep))
                             : controlled_by(first, controlled_by(second, keep));
            });
          },
          [=](std::uint64_t basis) {
            return (basis & 1U) == 0 || ((basis >> 1U) & 1U) != static_cast<unsigned>(polarity) || (basis & 4U) != 0;
          });
    }
  }
}

TEST_F(CircuitClassTest, QubitFiltersPriceFamiliesWithSymbolicWidth) {
  for (const unsigned cutoff : {0U, 1U, 2U, 3U}) {
    for (const int extent : {1, 2, 3, 4, 5, 8}) {
      checkGates(
          extent, std::nullopt,
          [&] {
            using namespace marble::declaration;
            const auto data = column.qubits();
            return z(data.where([&](Index k) { return k < cutoff; }));
          },
          [=](std::uint64_t basis) {
            const auto mask = (std::uint64_t{1} << cutoff) - 1;
            return std::popcount(basis & mask) % 2 == 0 ? 1.0 : -1.0;
          });
    }
  }
}

TEST_F(CircuitClassTest, ComputedAffineControlsAndRelativePhaseAreUndone) {
  for (const unsigned depth : {0U, 1U, 2U, 3U}) {
    checkGates(
        16, std::nullopt,
        [&] {
          using namespace marble::declaration;
          const auto data = column.qubits();
          const auto conjugation = compute_use_uncompute({
              .temporary_qubits = 1,
              .compute =
                  [&](Qubits work) {
                    return sequence(x(work[0]), cx(data[0], work[0]), h(work[0]), multiply_amplitude_by(phase(1, 4)));
                  },
              .use = [&](Qubits work) { return x(work[0]); },
          });
          return controlled_by(data.from(1).lowest(depth), conjugation);
        },
        [=](std::uint64_t basis) {
          const auto mask = ((std::uint64_t{1} << depth) - 1) << 1U;
          return (basis & mask) == mask && (basis & 1U) == 0 ? -1.0 : 1.0;
        });
  }
}

TEST_F(CircuitClassTest, ExactComplexUnitsKeepTheirPhaseAndNearUnitsAreRejected) {
  for (const unsigned turn : {1U, 3U}) {
    checkGates(
        2, std::nullopt,
        [&] {
          using namespace marble::declaration;
          const Formula imaginary = phase(1, 4);
          const Formula unit = turn == 1 ? (3 + 4 * imaginary) / 5 : (3 - 4 * imaginary) / 5;
          return controlled_by(column.qubits()[0], multiply_amplitude_by(unit));
        },
        [=](std::uint64_t basis) {
          return basis == 0 ? std::complex<double>(1) : std::complex<double>(0.6, turn == 1 ? 0.8 : -0.8);
        });
  }
  for (const int delta : {-1, 1}) {
    withCircuit([&](declared::Scope &scope, math::ExactExprs &exact, auto width, auto &, auto) {
      declared::Circuit placed(scope, exact, width);
      placeTerm(scope, placed, exact, [&] {
        using namespace marble::declaration;
        const Formula denominator = power(Formula(2), Formula(100));
        return multiply_amplitude_by((denominator + delta) / denominator);
      });
      EXPECT_TRUE(scope.failed);
    });
  }
}

} // namespace
} // namespace marble::compile::testing
