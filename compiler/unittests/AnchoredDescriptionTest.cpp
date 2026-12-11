// The anchored family's description (Construct/Anchored.h), at the owner: monomials made by hand, one qubit position
// each (the index k at qubit k, or at 2k), and the complications the description reports for them (none for operators
// on consecutive qubits with one coefficient, each one alone, all three together); the values of indices in mixed
// radix and what a shift adds at them; and the contracts a consumer is described by (describeIfHandled): a term or a
// group with a complication its contract does not handle has no description, and the products of gates keep every
// gate.

#include <gtest/gtest.h>
#include <type_traits>

#include "Construct/AnchoredPlan.h"
#include "Construct/AnchoredStars.h"
#include "Construct/Boundary.h"
#include "Construct/Diagonalization.h"
#include "Construct/ModularBitPhases.h"
#include "Construct/ProductsOfGatesWithEarlierQubitSigns.h"
#include "Construct/StepList.h"

namespace marble::construct {
namespace {

class Description : public ::testing::Test {
protected:
  math::Context ctx_{math::Domain(), math::Budget{}};
  math::Formulas formulas_;
  math::ExactExprs x_{ctx_, formulas_};

  [[nodiscard]] math::XId n(std::int64_t v) { return x_.number(math::Rational(v)); }
  // the qubit at stride·k for the index k (slot 0)
  [[nodiscard]] Anchor at(std::int64_t stride = 1) {
    return Anchor{
        .base = ctx_.constant(math::Rational(0)), .digits = {AnchorDigit{.slot = 0, .shift = {}}}, .stride = stride};
  }
  [[nodiscard]] Local z(const Anchor &a) { return Local{.anchors = {a}, .core = {{n(1), n(0)}, {n(0), n(-1)}}}; }
  [[nodiscard]] Local x(const Anchor &a) { return Local{.anchors = {a}, .core = {{n(0), n(1)}, {n(1), n(0)}}}; }
  [[nodiscard]] Local y(const Anchor &a) {
    return Local{.anchors = {a}, .core = {{n(0), x_.neg(x_.imag())}, {x_.imag(), n(0)}}};
  }
  // coef·Π factors summed over k (slot 0, of extent 8)
  [[nodiscard]] Monomial monomial(std::vector<Factor> factors) {
    return Monomial{.comp = {},
                    .slots = {IndexSlot{.id = 0, .name = "k", .extent = ctx_.constant(math::Rational(8)), .size = {}}},
                    .coef = n(1),
                    .weight = std::nullopt,
                    .factors = std::move(factors)};
  }
};

TEST_F(Description, OnlyADecidedMissingMirrorCanExcludeAStencil) {
  const DiagonalizationTerm plus{.dx = 1, .dy = 0, .h = n(1)};
  for (const auto &[coefficient, expected] : {std::pair{n(1), math::Truth::yes}, std::pair{n(2), math::Truth::no},
                                              std::pair{x_.found(17), math::Truth::unknown}}) {
    const DiagonalizationTerm minus{.dx = -1, .dy = 0, .h = coefficient};
    const auto symmetric = stencilIsSymmetric(x_, {plus, minus});
    EXPECT_EQ(symmetric, expected);
    const auto missing = MissingPrice::forPremise(symmetric, "mirror coefficient", "another size");
    EXPECT_EQ(missing.has_value(), expected != math::Truth::yes);
    if (missing)
      EXPECT_EQ(missing->exclusion() != nullptr, expected == math::Truth::no);
  }
}

TEST_F(Description, StarsAndBoundaryRequireADecidedSideForAnExclusion) {
  const auto side = ctx_.parse("L");
  ASSERT_TRUE(side);
  // Stars: the network's premise (L a power of two of at least 4), asked of the star's realisation by its steps;
  // Boundary: its condition on the sizes (accept_at_sizes_where, L == 4), a size premise of the step plan.
  const auto stars = TranslatedPauliOperands{.extents = {ctx_.constant(math::Rational(2)), *side, *side}};
  const steps::StepPlan boundary{
      .sizes = {steps::SizePremise{.size = x_.size(*side), .bound = n(4), .atLeast = false, .sizeText = "L"}}};
  for (const int length : {3, 4, 0}) {
    math::Names names;
    if (length != 0)
      names.params.emplace("L", math::Integer(length));
    for (const auto &missing : {stars.missingPrice(x_, names), boundary.missingPrice(x_, names)}) {
      ASSERT_EQ(missing.has_value(), length != 4);
      if (missing)
        EXPECT_EQ(missing->exclusion() != nullptr, length == 3);
    }
  }
}

TEST_F(Description, AnUnreadPhaseResidueSuppliesNoExclusion) {
  const auto phase = [&](math::XId slope) { return missingBinaryWeightPrice(x_, {}, slope, n(3), std::nullopt); };
  EXPECT_FALSE(phase(n(1)));
  const auto missing = phase(x_.found(17));
  ASSERT_TRUE(missing);
  EXPECT_EQ(missing->exclusion(), nullptr);
}

TEST_F(Description, ARefusedWeightPremiseLeavesTheDiagonalizationPriceUnknown) {
  for (const bool limitWork : {false, true}) {
    math::Context ctx(math::Domain{}, math::Budget{.number_bits = limitWork ? 1024U : 8U});
    math::Formulas formulas;
    math::ExactExprs exact(ctx, formulas);
    const auto formula = math::parse_formula(formulas, "1 + [$x < 0]");
    ASSERT_TRUE(formula);
    const auto two = ctx.constant(math::Rational(2));
    const auto extent = ctx.parse("2^N");
    ASSERT_TRUE(extent);
    math::Names names;
    names.params.emplace("N", math::Integer(8));
    // The weight equals one for every x in Range 256. Its range cannot be read in eight bits.

    const FourierStencil plan{.side = two,
                              .terms = {{.h = exact.number(math::Rational(1)), .whichWeight = 0}},
                              .weights = {{.weight = {.formula = *formula, .vars = {{"x", 0}}},
                                           .slots = {{.id = 0, .name = "x", .extent = *extent}}}}};
    const math::MeterScope scope(ctx, math::ScopeKind::attempt, limitWork ? 0 : ctx.budget().compilation_steps);
    if (limitWork)
      ASSERT_FALSE(ctx.spend_ops(math::SaturatingCount(math::kStepOps), "the last available work step"));
    const auto at = planIfApplicableAt(exact, plan, names);
    ASSERT_FALSE(at.has_value());
    EXPECT_EQ(at.error().exclusion(), nullptr);
  }
}

TEST_F(Description, NoneOnConsecutiveQubitsWithOneCoefficient) {
  // Σ_k Z(k), and the Majorana operator γ0(k) = (Z below k)·X(k): an earlier-qubit sign that is a factor of its own is
  // none
  EXPECT_TRUE(complicationsOf({monomial({z(at())})}).empty());
  EXPECT_TRUE(complicationsOf({monomial({Tail{.anchor = at(), .coef = n(1)}, x(at())})}).empty());
  EXPECT_TRUE(complicationsOf({}).empty());
}

TEST_F(Description, EachAloneAndAllTogether) {
  Local signed_ = z(at());
  signed_.earlierQubitSign = at(); // (−1)^(parity below k)·Z(k) in one factor
  Monomial weighted = monomial({z(at())});
  weighted.weight = Weight{.formula = {}, .vars = {{"k", 0}}, .below = {}}; // (k + 1)·Z(k), the formula aside
  const Monomial spaced = monomial({z(at(2))});
  const Monomial spacedTail = monomial({Tail{.anchor = at(2), .coef = n(1)}, x(at(2))});
  EXPECT_EQ(complicationsOf({monomial({signed_})}), std::vector{Complication::signInsideFactorDependsOnEarlierQubits});
  EXPECT_EQ(complicationsOf({spaced}), std::vector{Complication::qubitPositionsAreNotConsecutive});
  EXPECT_EQ(complicationsOf({spacedTail}), std::vector{Complication::qubitPositionsAreNotConsecutive});
  EXPECT_EQ(complicationsOf({weighted}), std::vector{Complication::weightReadsIndex});
  // a term's complications are its monomials' together, each once, in the enum's order
  EXPECT_EQ(complicationsOf({weighted, spaced, monomial({signed_}), monomial({z(at())})}),
            (std::vector{Complication::signInsideFactorDependsOnEarlierQubits,
                         Complication::qubitPositionsAreNotConsecutive, Complication::weightReadsIndex}));
}

TEST_F(Description, IndexValuesInMixedRadixTheLastFastest) {
  const auto slot = [&](std::size_t id, std::int64_t extent) {
    return IndexSlot{.id = id, .name = "v", .extent = ctx_.constant(math::Rational(extent)), .size = {}};
  };
  const std::optional<std::vector<IndexAssignment>> two =
      assignmentsOfIndicesIfWithinLimit(ctx_, {slot(4, 2), slot(1, 3)}, 6);
  ASSERT_TRUE(two.has_value());
  EXPECT_EQ(
      *two,
      (std::vector<IndexAssignment>{
          {{4, 0}, {1, 0}}, {{4, 0}, {1, 1}}, {{4, 0}, {1, 2}}, {{4, 1}, {1, 0}}, {{4, 1}, {1, 1}}, {{4, 1}, {1, 2}}}));
  EXPECT_FALSE(
      assignmentsOfIndicesIfWithinLimit(ctx_, {slot(4, 2), slot(1, 3)}, 5).has_value()); // more ways than the most
  EXPECT_EQ(assignmentsOfIndicesIfWithinLimit(ctx_, {}, 1),
            std::vector<IndexAssignment>{IndexAssignment{}}); // no index: one way
  EXPECT_FALSE(assignmentsOfIndicesIfWithinLimit(ctx_, {}, 0).has_value());
  EXPECT_FALSE(assignmentsOfIndicesIfWithinLimit(ctx_, {slot(0, 0)}, 8).has_value()); // an extent below 1
}

TEST_F(Description, AShiftAtTheIndicesValues) {
  const IndexAssignment values{{2, 1}};
  EXPECT_EQ(shiftIfKnownAt(ctx_, Shift{}, values), 0);
  EXPECT_EQ(
      shiftIfKnownAt(ctx_, Shift{.kind = ShiftKind::constant, .constant = ctx_.constant(math::Rational(-3))}, values),
      -3);
  EXPECT_FALSE(
      shiftIfKnownAt(
          ctx_, Shift{.kind = ShiftKind::constant, .constant = ctx_.constant(*math::Rational::fraction(1, 2))}, values)
          .has_value());
  const Shift table{.kind = ShiftKind::table, .table = "d", .by = 2, .amounts = {5, -5}};
  EXPECT_EQ(shiftIfKnownAt(ctx_, table, values), -5);
  EXPECT_FALSE(shiftIfKnownAt(ctx_, table, IndexAssignment{{3, 1}}).has_value()); // its index has no value
  EXPECT_FALSE(shiftIfKnownAt(ctx_, table, IndexAssignment{{2, 2}}).has_value()); // past its entries
}

// A weight's one value at a size, asked of the math library's canonical form with the index over its extent there:
// 1 - [x == 2] is 1 at L = 2 (x is 0 or 1) and has none at L = 3 (x = 2 is in range); x + 1 has none at any size;
// 2 + [x == 5] is 2 up to L = 5 and has none at L = 8.
TEST_F(Description, AWeightHasOneValueOnlyAtTheSizesWhereItIsConstant) {
  const std::expected<math::SymbolId, math::Error> L = ctx_.param("L");
  ASSERT_TRUE(L.has_value());
  const std::vector<IndexSlot> slots{IndexSlot{.id = 0, .name = "x", .extent = ctx_.symbol(*L), .size = {}}};
  const auto weightOf = [&](std::string_view text) {
    const std::expected<math::ExprId, math::Error> formula = math::parse_formula(formulas_, text);
    EXPECT_TRUE(formula.has_value()) << text;
    return Weight{.formula = *formula, .vars = {{"x", 0}}, .below = {}};
  };
  const auto valueAt = [&](const Weight &w, std::int64_t size) {
    math::Names names;
    names.params.emplace("L", math::Integer(size));
    return weightIfConstantAt(x_, w, slots, names);
  };
  const Weight oneExceptAtTwo = weightOf("1 - [$x == 2]");
  EXPECT_EQ(valueAt(oneExceptAtTwo, 2), math::Rational(1));
  EXPECT_FALSE(valueAt(oneExceptAtTwo, 3).has_value());
  const Weight growing = weightOf("$x + 1");
  EXPECT_FALSE(valueAt(growing, 2).has_value());
  EXPECT_FALSE(valueAt(growing, 8).has_value());
  const Weight twoExceptAtFive = weightOf("2 + [$x == 5]");
  EXPECT_EQ(valueAt(twoExceptAtFive, 5), math::Rational(2));
  EXPECT_FALSE(valueAt(twoExceptAtFive, 8).has_value());
  // at a size of 2^100: no value of the index is enumerated (an enumeration would not end)
  math::Names huge;
  huge.params.emplace("L", math::power2(100));
  EXPECT_FALSE(weightIfConstantAt(x_, oneExceptAtTwo, slots, huge).has_value());
}

// Every complication of Complications.def detected and given a bit of its own: an example monomial for each (a switch
// with no default, so a member added there does not compile here until it has one), complicationsOf reporting it
// alone, and a contract that declares it handling it and no other. HandledComplications takes the family's own enum
// and nothing else.
static_assert(!std::is_constructible_v<HandledComplications, std::initializer_list<int>>);
static_assert(!std::is_constructible_v<HandledComplications, std::initializer_list<ShiftKind>>);
TEST_F(Description, EveryComplicationIsDetectedAndHasABitOfItsOwn) {
  const auto example = [&](Complication c) {
    switch (c) {
    case Complication::signInsideFactorDependsOnEarlierQubits: {
      Local signed_ = z(at());
      signed_.earlierQubitSign = at();
      return monomial({signed_});
    }
    case Complication::qubitPositionsAreNotConsecutive:
      return monomial({z(at(2))});
    case Complication::weightReadsIndex: {
      Monomial weighted = monomial({z(at())});
      weighted.weight = Weight{.formula = {}, .vars = {{"k", 0}}, .below = {}};
      return weighted;
    }
    }
    return monomial({});
  };
  for (const Complication c : kComplications) {
    EXPECT_EQ(complicationsOf({example(c)}), std::vector{c}) << static_cast<int>(c);
    const HandledComplications declared{c};
    for (const Complication d : kComplications) {
      EXPECT_EQ(declared.contains(d), d == c) << static_cast<int>(c) << " " << static_cast<int>(d);
    }
  }
}

// Only describeIfHandled makes the words' description: no consumer can build one from words of its own, nor from a
// group
static_assert(!std::is_constructible_v<PauliWordsOfOneGroup, std::vector<PauliWord>, std::optional<Weight>>);
static_assert(!std::is_constructible_v<PauliWordsOfOneGroup, FamilyGroup>);
static_assert(!std::is_default_constructible_v<PauliWordsOfOneGroup>);

// The Pauli words' contract: a group with a stride, a Tail at a stride and a weight is described, the group whole; one
// with a sign inside a factor is not (Words::factorOf would have no gate for it)
TEST_F(Description, ThePauliWordsHandleAStrideAndAWeightButNotASignInsideAFactor) {
  Monomial weighted = monomial({Tail{.anchor = at(2), .coef = n(1)}, x(at(2)), z(at(2))});
  weighted.weight = Weight{.formula = {}, .vars = {{"k", 0}}, .below = {}};
  const std::vector<FamilyGroup> handled = groupMonomials({weighted});
  ASSERT_EQ(handled.size(), 1U);
  const std::optional<PauliWordsOfOneGroup> words = describeIfHandled<PauliWordsOfOneGroup>(x_, handled.front());
  ASSERT_TRUE(words.has_value());
  ASSERT_EQ(words->words().size(), 1U);
  EXPECT_EQ(words->weight(), weighted.weight);
  // the word as checked: the sign and the X on one qubit at stride 2 (one piece, the sign below it), then the Z
  ASSERT_EQ(words->words().front().pieces.size(), 1U);
  EXPECT_EQ(words->words().front().pieces.front().anchor.stride, 2);
  EXPECT_EQ(words->words().front().pieces.front().before, circuit::Mono::Z);
  Local signed_ = z(at());
  signed_.earlierQubitSign = at(1);
  signed_.anchors.front().base = ctx_.constant(math::Rational(-1)); // the gate at k − 1, the sign's anchor at k
  const std::vector<FamilyGroup> declined = groupMonomials({monomial({signed_})});
  ASSERT_EQ(declined.size(), 1U);
  EXPECT_FALSE(describeIfHandled<PauliWordsOfOneGroup>(x_, declined.front()).has_value());
}

// A contract that handles a weight that reads an index and nothing else, to check describeIfHandled's gate alone:
// it describes any term it is let through as nothing more than that.
struct WeightedOnly {
  static constexpr HandledComplications handles{Complication::weightReadsIndex};
  static std::optional<WeightedOnly> of(math::ExactExprs &, const std::vector<Monomial> &) { return WeightedOnly{}; }
};

TEST_F(Description, AContractIsGivenOnlyATermWhoseComplicationsItHandles) {
  Monomial weighted = monomial({z(at())});
  weighted.weight = Weight{.formula = {}, .vars = {{"k", 0}}, .below = {}};
  Local signed_ = z(at());
  signed_.earlierQubitSign = at();
  EXPECT_TRUE(describeIfHandled<WeightedOnly>(x_, {monomial({z(at())})}).has_value());
  EXPECT_TRUE(describeIfHandled<WeightedOnly>(x_, {weighted}).has_value());
  EXPECT_FALSE(describeIfHandled<WeightedOnly>(x_, {weighted, monomial({z(at(2))})}).has_value());
  EXPECT_FALSE(describeIfHandled<WeightedOnly>(x_, {monomial({signed_})}).has_value());
}

TEST_F(Description, TheProductsOfGatesWithEarlierQubitSignsHandleNoComplication) {
  Local signed_ = z(at());
  signed_.earlierQubitSign = at();
  Monomial weighted = monomial({z(at())});
  weighted.weight = Weight{.formula = {}, .vars = {{"k", 0}}, .below = {}};
  for (const std::vector<Monomial> &term : {std::vector{monomial({signed_})}, std::vector{monomial({z(at(2))})},
                                            std::vector{monomial({Tail{.anchor = at(2), .coef = n(1)}, x(at(2))})},
                                            std::vector{weighted}, std::vector{monomial({z(at())}), weighted}}) {
    EXPECT_FALSE(describeIfHandled<ProductsOfGatesWithEarlierQubitSigns>(x_, term).has_value());
  }
}

TEST_F(Description, TheProductsKeepEveryGateAndTheCoefficient) {
  const Monomial zk = monomial({z(at())}); // Z(k) = −i·γ0(k)·γ1(k)
  const Monomial hop = monomial(
      {Tail{.anchor = at(), .coef = n(1)}, x(at()), Tail{.anchor = at(), .coef = n(1)}, y(at())}); // γ0(k)·γ1(k)
  const std::optional<ProductsOfGatesWithEarlierQubitSigns> products =
      describeIfHandled<ProductsOfGatesWithEarlierQubitSigns>(x_, {zk, hop});
  ASSERT_TRUE(products.has_value());
  ASSERT_EQ(products->products().size(), 2U);
  const ConsecutiveQubitPosition k{.base = ctx_.constant(math::Rational(0)),
                                   .digits = {AnchorDigit{.slot = 0, .shift = {}}}};
  for (const GateProduct &product : products->products()) {
    ASSERT_EQ(product.gates.size(), 2U);
    EXPECT_EQ(product.gates[0].gate, XOrY::x);
    EXPECT_EQ(product.gates[1].gate, XOrY::y);
    EXPECT_EQ(product.gates[0].at, k);
    EXPECT_EQ(product.gates[1].at, k);
    EXPECT_EQ(product.slots.size(), 1U);
  }
  EXPECT_EQ(x_.equals(products->products()[0].coef, x_.neg(x_.imag())), math::Truth::yes);
  EXPECT_EQ(x_.equals(products->products()[1].coef, n(1)), math::Truth::yes);
}

TEST_F(Description, AFactorOfNoSuchGateHasNoProducts) {
  // an X with no earlier-qubit sign below it, such a sign with no X or Y after it, a window of two qubits
  const Local window{
      .anchors = {at(), Anchor{.base = ctx_.constant(math::Rational(1)), .digits = at().digits}},
      .core = {{n(1), n(0), n(0), n(0)}, {n(0), n(1), n(0), n(0)}, {n(0), n(0), n(1), n(0)}, {n(0), n(0), n(0), n(1)}}};
  for (const Monomial &m : {monomial({x(at())}), monomial({Tail{.anchor = at(), .coef = n(1)}, z(at())}),
                            monomial({Tail{.anchor = at(), .coef = n(1)}}), monomial({window})}) {
    EXPECT_FALSE(describeIfHandled<ProductsOfGatesWithEarlierQubitSigns>(x_, {m}).has_value());
  }
}

} // namespace
} // namespace marble::construct
