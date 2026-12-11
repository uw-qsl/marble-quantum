#pragma once

#include "Entry/Compilation.h"
#include "Select/ExactSelectionBounds.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/STLExtras.h"

#include <array>
#include <cmath>
#include <format>

#include <gtest/gtest.h>

namespace marble::select::exact_selection {
namespace {

class PositiveScalarOffer final : public construct::Construction {
public:
  [[nodiscard]] std::string_view name() const override { return "scaled identity test offer"; }

  mlir::LogicalResult lower(construct::LowerContext &context, const construct::Leaf &offer,
                            llvm::ArrayRef<circuit::Qubit>, llvm::ArrayRef<circuit::Qubit>) const override {
    if (!offer.inventory.groups.empty()) {
      const auto flag = context.builder.alloc(1);
      context.builder.ry(circuit::CircuitBuilder::qubits(flag).front(), *offer.inventory.groups.front().angle);
      context.builder.postselect(flag);
    }
    return mlir::success();
  }
};

class FixedCycleOffers {
public:
  explicit FixedCycleOffers(saturate::Seeded &seeded)
      : seeded(seeded), type(seeded.terms->at(seeded.written).type),
        exact(seeded.queries->context(), seeded.queries->formulas()),
        combine{.exact = exact, .queries = *seeded.queries, .logParams = logarithmic},
        match{.queries = *seeded.queries, .build = *seeded.build, .exact = exact, .fixed = targets.fixedNames()},
        selector(seeded, combine, match, targets) {}

  math::XId number(int value) { return exact.number(math::Rational(value)); }
  math::XId fraction(int numerator, int denominator) { return exact.quotient(number(numerator), number(denominator)); }
  mlir::FailureOr<normalize::TermId> scaleTerm(int numerator, int denominator) {
    const auto value = math::parse_formula(seeded.queries->formulas(), std::format("{}/{}", numerator, denominator));
    if (!value) {
      return mlir::failure();
    }
    return seeded.terms->make(
        {.kind = normalize::Kind::scale, .type = type, .operands = {seeded.written}, .formula = *value});
  }
  Stage stage() const { return {.cls = seeded.root, .type = type}; }
  RealizationRef offer(math::XId alpha, std::optional<math::XId> amplitude = {}) {
    Inventory inventory{.width = number(1), .ancillas = number(amplitude ? 1 : 0), .temporaries = number(0)};
    if (amplitude) {
      const auto angle = exact.mul(number(2), exact.acos(exact.quotient(*amplitude, alpha)));
      inventory.groups.push_back({.kind = GateKind::ry, .angle = angle, .count = number(1)});
    }
    return leaf(
        combine, seeded.root, seeded.written, type,
        {.construction = &construction, .alpha = alpha, .inventory = std::move(inventory), .countClaim = ExactCount{}});
  }
  Stage scale(normalize::TermId term, StageId input, std::optional<std::size_t> component = {}) const {
    return {
        .cls = seeded.root, .type = type, .op = Op::scale, .term = term, .operands = {input}, .component = component};
  }

  saturate::Seeded &seeded;
  MatrixType type;
  math::ExactExprs exact;
  const std::set<std::string, std::less<>> logarithmic;
  const compile::TargetSet targets{{math::Names{}}, {}};
  Combine combine;
  construct::MatchContext match;
  Selector selector;
  PositiveScalarOffer construction;
};

// `check` run with a selector over the identity on one qubit, compiled under `budget`.
void withFixedOffers(llvm::function_ref<void(FixedCycleOffers &)> check, const math::Budget &budget = {}) {
  compiler::detail::Compilation compilation(budget);
  const auto program = compilation.read(R"mlir(module {
    marble.program "" {
      %id = marble.comp "i", "j" (#marble.scalar<"[$i == $j]">) : !marble.matrix<["2"], ["2"]>
      marble.return %id : !marble.matrix<["2"], ["2"]>
    }
  })mlir");
  ASSERT_TRUE(program);
  auto seed = saturate::seed(*program, {});
  ASSERT_TRUE(mlir::succeeded(seed));
  FixedCycleOffers fixture(**seed);
  ASSERT_TRUE(mlir::succeeded(fixture.selector.values(fixture.offer(fixture.number(1)))));
  check(fixture);
}

void checkWorkGrowth(llvm::ArrayRef<std::pair<std::size_t, std::uint64_t>> work, std::string_view measure,
                     int divisor) {
  const auto upperHalf = work.drop_front(work.size() / 2);
  const auto &[firstSize, firstWork] = upperHalf.front();
  const auto &[lastSize, lastWork] = upperHalf.back();
  double sumSize = 0;
  double sumWork = 0;
  double sumProduct = 0;
  double sumSizeSquared = 0;
  for (const auto &[size, measured] : upperHalf) {
    const auto logSize = std::log(static_cast<double>(size));
    const auto logWork = std::log(static_cast<double>(measured));
    sumSize += logSize;
    sumWork += logWork;
    sumProduct += logSize * logWork;
    sumSizeSquared += logSize * logSize;
  }
  const auto count = static_cast<double>(upperHalf.size());
  const auto slope = (count * sumProduct - sumSize * sumWork) / (count * sumSizeSquared - sumSize * sumSize);
  testing::Test::RecordProperty(std::format("{}_slope_divisor_{}", measure, divisor), std::to_string(slope));
  EXPECT_LE(slope, 1.2) << firstWork << " to " << lastWork << " against " << firstSize << " to " << lastSize;
}

} // namespace
} // namespace marble::select::exact_selection
