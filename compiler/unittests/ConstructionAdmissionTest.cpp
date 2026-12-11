#include <gtest/gtest.h>

#include "Circuit/QasmAngle.h"
#include "Compile/LowerAll.h"
#include "Compile/TargetValues.h"
#include "Construct/ConstructionAdapter.h"
#include "Construct/EntryLoader.h"
#include "Construct/IdentityDiagonal.h"
#include "Construct/MapConstruction.h"
#include "Construct/PerValueDiagonal.h"
#include "Construct/RegisterConstructionTerms.h"
#include "Entry/Compilation.h"
#include "Select/Selection.h"
#include "marble/Circuit/Qasm.h"
#include "marble/Dialect/Circuit/CircuitDialect.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Support/Check.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/JSON.h"

namespace marble::compile::testing {
namespace {

namespace declared = construct::declaration;

namespace author = marble::declaration;

template <author::FixedString Name, int Sign, bool OuterIsFixed>
struct RegisteredParityPhase
    : author::Construction<author::ConstructionNames<5, Name.text.size()>{.family = "test", .name = Name}> {
  author::Matched<author::Formula> entry;
  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Condition when() const { return true; }
  [[nodiscard]] author::Formula subnormalization() const { return 1; }
  [[nodiscard]] author::Circuit circuit() const {
    using namespace marble::declaration;
    const Index variable = column.range().size() - 1;
    const Index fixed = 3;
    const Qubit bit = column.qubits()[0];
    return repeat(Range(OuterIsFixed ? fixed : variable), [&](Index) {
      return repeat(Range(OuterIsFixed ? variable : fixed),
                    [&](Index) { return controlled_by(bit, multiply_amplitude_by(phase(Sign, 6))); });
    });
  }
};

TEST(ConstructionAdmissionTest, RegisteredParityPhaseAtTheFileLimit) {
  constexpr std::string_view source = R"mlir(module {
    marble.program "N >= 2" {
      %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j] * (-1) ^ ($j & 1)">) : !marble.matrix<["N"], ["N"]>
      marble.return %a : !marble.matrix<["N"], ["N"]>
    }
  })mlir";
  const auto registered = declared::constructionsFor(
      author::ConstructionList<RegisteredParityPhase<"positive fixed first", 1, true>,
                               RegisteredParityPhase<"negative fixed first", -1, true>,
                               RegisteredParityPhase<"positive variable first", 1, false>,
                               RegisteredParityPhase<"negative variable first", -1, false>>{});
  for (const auto *producer : registered) {
    for (const int extent : {2, 4, 8}) {
      for (const std::uint64_t limit : {0, 1}) {
        SCOPED_TRACE(::testing::Message() << extent << ", gate limit " << limit);
        compiler::detail::Compilation compilation(math::Budget{.circuit_gates = limit});
        auto program = compilation.read(source);
        ASSERT_TRUE(program) << program.error();
        const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
        ASSERT_TRUE(seeded.has_value());
        auto &queries = *(*seeded)->queries;
        auto *context = program->getContext();
        context->getOrLoadDialect<circuit::CircuitDialect>();
        math::ExactExprs exact(queries.context(), queries.formulas());
        auto &dialect = MarbleDialect::of(context);
        auto *previous = dialect.setExact(&exact);
        const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
        const auto piece = (*seeded)->written;
        const auto &term = queries.terms().at(piece);

        const TargetSet targets({{.params = {{"N", extent}}}}, {});
        construct::MatchContext match{
            .queries = queries, .build = *(*seeded)->build, .exact = exact, .fixed = targets.fixedNames()};
        const std::set<std::string, std::less<>> logParams;
        select::Combine combine{.exact = exact, .queries = queries, .logParams = logParams};
        select::Selector selector(**seeded, combine, match, targets);
        std::optional<std::vector<construct::Leaf>> offered = producer->match(match, term, {});
        ASSERT_TRUE(offered.has_value());
        ASSERT_EQ(offered->size(), 1U);
        ASSERT_EQ(offered->front().construction, producer);
        const auto made = select::leaf(combine, (*seeded)->root, piece, term.type, std::move(offered->front()));
        const std::optional<const select::Values *> price = selector.values(made);
        ASSERT_TRUE(price.has_value());
        EXPECT_EQ((*price)->gates, (std::vector<math::Integer>{1}));

        const std::array headlines{Lowering{.headline = made.get(), .values = *price, .mark = "both"}};
        compiler::Report report{.targets = {{{"N", std::to_string(extent)}}}};
        std::vector<circuit::CircuitOp> circuits;
        std::vector<math::XId> alphas;
        std::vector<math::WorkSite> sites;
        std::vector<circuit::PreparedAngles> angles;
        std::vector<const select::Realization *> writtenResults;
        bool failed = false;
        const auto noLadder = [](llvm::ArrayRef<const select::Realization *>, bool) {
          return mlir::FailureOr<std::optional<OnLadder>>(std::nullopt);
        };
        ASSERT_TRUE(mlir::succeeded(lowerAll((*program)->getParentOfType<mlir::ModuleOp>(), queries, exact,
                                             selector.targets(), headlines, noLadder, combine.model, false, report,
                                             circuits, alphas, sites, angles, writtenResults, failed)))
            << compilation.collected();
        ASSERT_EQ(report.circuits.size(), 1U);
        const auto &entry = report.circuits.front();
        ASSERT_EQ(circuits.size(), 1U);
        if (limit == 0) {
          EXPECT_FALSE(circuits.front());
          ASSERT_TRUE(entry.refusal);
          EXPECT_TRUE(entry.refusal->contains("circuit_gates"));
          continue;
        }
        ASSERT_FALSE(entry.refusal);
        ASSERT_TRUE(circuits.front());
        EXPECT_EQ(entry.gates, 1U);
        EXPECT_EQ(entry.afterPasses.gates, 1U);
        ASSERT_EQ(alphas.size(), 1U);
        EXPECT_EQ(exact.rational(alphas.front()), math::Rational(1));
        const auto files = circuit::emitQasm(circuits.front());
        ASSERT_TRUE(files) << files.error();
        llvm::outs() << "qasm-case "
                     << llvm::json::Value(llvm::json::Object{{.K = "extent", .V = extent},
                                                             {.K = "counted", .V = files->text},
                                                             {.K = "unitary", .V = files->unitary}})
                     << '\n';
        llvm::outs().flush();
      }
    }
  }
}

TEST(ConstructionAdmissionTest, EntryPlansRetainBothChildCandidatesInOrder) {
  constexpr std::string_view source = R"mlir(module {
    marble.program "N >= 1" {
      %a = marble.comp "i", "j" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
      marble.return %a : !marble.matrix<["N"], ["N"]>
    }
  })mlir";
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(source);
  ASSERT_TRUE(program) << program.error();
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
  ASSERT_TRUE(seeded.has_value());
  auto &queries = *(*seeded)->queries;
  math::ExactExprs exact(queries.context(), queries.formulas());
  auto &dialect = MarbleDialect::of(program->getContext());
  auto *previous = dialect.setExact(&exact);
  const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
  auto *context = program->getContext();
  context->getOrLoadDialect<circuit::CircuitDialect>();
  const std::array extents{1, 2, 3, 4, 5};
  std::vector<math::Names> sizes;
  sizes.reserve(extents.size());
  for (const auto extent : extents)
    sizes.push_back({.params = {{"N", extent}}});
  const TargetSet targets(sizes, {});
  construct::MatchContext match{
      .queries = queries, .build = *(*seeded)->build, .exact = exact, .fixed = targets.fixedNames()};
  using ChildOffers = mlir::FailureOr<std::vector<construct::ChildCircuit>>;
  match.loads = [&](const normalize::Term &diagonal, const normalize::Env &env,
                    construct::LoaderOffers offers) -> ChildOffers {
    EXPECT_EQ(offers, construct::LoaderOffers::withFallbacks);
    std::vector<construct::ChildCircuit> children;
    for (const auto *producer :
         declared::constructionsFor(author::ConstructionList<author::IdentityDiagonal, author::PerValueDiagonal>{})) {
      MARBLE_CHECK(leaves, producer->match(match, diagonal, env));
      EXPECT_EQ(leaves->size(), 1U);
      for (auto &leaf : *leaves)
        children.emplace_back(std::move(leaf));
    }
    return children;
  };

  const auto &term = queries.terms().at((*seeded)->written);
  std::optional<std::vector<construct::Leaf>> candidates =
      declared::constructionFor<author::EntryLoader>().match(match, term, {});
  ASSERT_TRUE(candidates.has_value());
  ASSERT_EQ(candidates->size(), 2U);
  EXPECT_FALSE(candidates->front().fallback);
  EXPECT_TRUE(candidates->back().fallback);
  EXPECT_FALSE(candidates->front().countClaim.boundAtEverySize());
  EXPECT_TRUE(candidates->back().countClaim.boundAtEverySize());
  const auto piece = (*seeded)->written;
  const std::set<std::string, std::less<>> logParams;
  select::Combine combine{.exact = exact, .queries = queries, .logParams = logParams};
  select::Selector selector(**seeded, combine, match, targets);
  std::vector<select::RealizationRef> realizations;
  std::vector<Lowering> headlines;
  for (auto &candidate : *candidates) {
    for (const auto [extent, names] : llvm::zip_equal(extents, sizes)) {
      const auto alpha = exact.at(candidate.alpha, names);
      ASSERT_TRUE(alpha);
      EXPECT_EQ(exact.rational(*alpha), math::Rational(extent));
      const auto *construction = candidate.construction;
      EXPECT_FALSE(construction->missingPrice(exact, names, candidate));
      EXPECT_FALSE(construction->refusal(exact, queries, names, candidate));
      EXPECT_FALSE(construction->foundRefusal(exact, queries, names, candidate));
    }
    const bool fallback = candidate.fallback;
    const auto &made =
        realizations.emplace_back(select::leaf(combine, (*seeded)->root, piece, term.type, std::move(candidate)));
    const std::optional<const select::Values *> price = selector.values(made);
    ASSERT_TRUE(price.has_value());
    headlines.push_back({.headline = made.get(), .values = *price, .mark = fallback ? "bound" : "exact"});
  }

  compiler::Report report;
  for (const auto extent : extents)
    report.targets.push_back({{"N", std::to_string(extent)}});
  std::vector<circuit::CircuitOp> circuits;
  std::vector<math::XId> alphas;
  std::vector<math::WorkSite> sites;
  std::vector<circuit::PreparedAngles> angles;
  std::vector<const select::Realization *> writtenResults;
  bool failed = false;
  const auto noLadder = [](llvm::ArrayRef<const select::Realization *>, bool) {
    return mlir::FailureOr<std::optional<OnLadder>>(std::nullopt);
  };
  ASSERT_TRUE(mlir::succeeded(lowerAll((*program)->getParentOfType<mlir::ModuleOp>(), queries, exact,
                                       selector.targets(), headlines, noLadder, combine.model, false, report, circuits,
                                       alphas, sites, angles, writtenResults, failed)))
      << compilation.collected();
  ASSERT_FALSE(failed);
  ASSERT_EQ(circuits.size(), extents.size() * realizations.size());
  ASSERT_EQ(circuits.size(), report.circuits.size());
  for (const auto [entry, circuit] : llvm::zip_equal(report.circuits, circuits)) {
    ASSERT_FALSE(entry.refusal);
    ASSERT_TRUE(circuit);
    const auto files = circuit::emitQasm(circuit);
    ASSERT_TRUE(files) << files.error();
    llvm::outs() << "qasm-case "
                 << llvm::json::Value(llvm::json::Object{{.K = "extent", .V = extents[entry.target]},
                                                         {.K = "counted", .V = files->text},
                                                         {.K = "unitary", .V = files->unitary}})
                 << '\n';
  }
  llvm::outs().flush();
}

#ifndef NDEBUG

template <bool ChangesCircuit>
struct PreparedParity : author::Construction<{.family = "test", .name = "prepared parity"}> {
  struct Prepared {
    author::Formula normalization;
    author::Qubits wires;
  };

  static inline unsigned circuitCalls = 0;
  author::Matched<author::Formula> entry;

  [[nodiscard]] author::Pattern lhs() const { return author::entry_comprehension(entry); }
  [[nodiscard]] author::Accepted<Prepared> when() const {
    return Prepared{.normalization = 1, .wires = author::column.qubits()};
  }
  [[nodiscard]] author::Formula subnormalization(const Prepared &prepared) const { return prepared.normalization; }
  [[nodiscard]] author::Circuit circuit(const Prepared &prepared) const {
    using namespace marble::declaration;
    ++circuitCalls;
    return repeat(Range(prepared.wires.width()), [&](Index index) {
      return ChangesCircuit && circuitCalls == 2 ? x(prepared.wires[index]) : h(prepared.wires[index]);
    });
  }
};

struct UnmatchedEntry : author::Construction<{.family = "test", .name = "unmatched entry"}> {
  struct Prepared {
    author::ExactNumber normalization;
  };

  [[nodiscard]] author::EntryPattern lhs() const { return author::scaled_coordinate_equalities(); }
  [[nodiscard]] author::Accepted<Prepared> when(author::EntryRegisters) const { return Prepared{1}; }
  [[nodiscard]] author::ExactNumber subnormalization(const Prepared &prepared) const { return prepared.normalization; }
  [[nodiscard]] author::PlacedCircuit circuit(const Prepared &) const {
    return author::detail::RegisterTermAccess::unavailableCircuit();
  }
};

// The map's reader and circuit offered by selection: one Prepared, or the same twice.
struct OfferedCoordinateShift : author::Construction<{.family = "test", .name = "offered shift"}>,
                                author::OfferedBySelection {
  struct FromSelection {
    bool offer;
    bool offerBoth = false;
  };
  using Prepared = author::Map::Prepared;

  [[nodiscard]] author::Accepted<Prepared> when(author::EntryRegisters registers, const FromSelection &piece) const {
    if (!piece.offer)
      return {};
    auto tracks = author::reversible_tracks(registers);
    if (!tracks)
      return {};
    const Prepared prepared{.rows = std::move(tracks->rows),
                            .pins = std::move(tracks->pins),
                            .coefficient = tracks->coefficient,
                            .facts = std::move(tracks->facts),
                            .table_values = std::move(tracks->table_values)};
    if (piece.offerBoth)
      return author::Accepted<Prepared>(std::vector<Prepared>{prepared, prepared});
    return prepared;
  }
  [[nodiscard]] author::Formula subnormalization(const Prepared &prepared) const {
    return author::Map{}.subnormalization(prepared);
  }
  [[nodiscard]] author::Circuit circuit(const Prepared &prepared) const { return author::Map{}.circuit(prepared); }
};

TEST(ConstructionAdmissionTest, RegistrationChecksThatAnAcceptedCircuitCanBeReadTwice) {
  constexpr std::string_view source = R"mlir(module {
    marble.program "" {
      %a = marble.comp "i", "j" (#marble.scalar<"[$i == $j + 1]">) : !marble.matrix<["4"], ["4"]>
      marble.return %a : !marble.matrix<["4"], ["4"]>
    }
  })mlir";
  compiler::detail::Compilation compilation(math::Budget{});
  auto program = compilation.read(source);
  ASSERT_TRUE(program) << program.error();
  const std::optional<std::unique_ptr<saturate::Seeded>> seeded = saturate::seed(*program, {});
  ASSERT_TRUE(seeded.has_value());
  auto &queries = *(*seeded)->queries;
  auto *context = program->getContext();
  math::ExactExprs exact(queries.context(), queries.formulas());
  auto &dialect = MarbleDialect::of(context);
  auto *previous = dialect.setExact(&exact);
  const llvm::scope_exit restore([&] { (void)dialect.setExact(previous); });
  const math::Names fixed;
  construct::MatchContext match{.queries = queries, .build = *(*seeded)->build, .exact = exact, .fixed = fixed};
  const auto &term = queries.terms().at((*seeded)->written);

  PreparedParity<false>::circuitCalls = 0;
  const std::optional<std::vector<construct::Leaf>> accepted =
      declared::constructionFor<PreparedParity<false>>().match(match, term, {});
  ASSERT_TRUE(accepted.has_value());
  ASSERT_EQ(accepted->size(), 1U);
  EXPECT_EQ(PreparedParity<false>::circuitCalls, 2U);

  std::vector<std::string> diagnostics;
  const mlir::ScopedDiagnosticHandler capture(
      context, [&](mlir::Diagnostic &diagnostic) { diagnostics.push_back(diagnostic.str()); });
  PreparedParity<true>::circuitCalls = 0;
  EXPECT_TRUE(mlir::failed(declared::constructionFor<PreparedParity<true>>().match(match, term, {})));
  EXPECT_EQ(PreparedParity<true>::circuitCalls, 2U);
  ASSERT_EQ(diagnostics.size(), 1U);
  EXPECT_TRUE(diagnostics.front().contains("test⟨prepared parity⟩"));
  EXPECT_TRUE(diagnostics.front().contains("Return the same circuit on every call to circuit() for one match"));

  diagnostics.clear();
  EXPECT_TRUE(mlir::failed(declared::constructionFor<UnmatchedEntry>().match(match, term, {})));
  ASSERT_EQ(diagnostics.size(), 1U);
  EXPECT_TRUE(diagnostics.front().contains("test⟨unmatched entry⟩"));
  EXPECT_TRUE(diagnostics.front().contains("match of the register entry pattern declared by lhs()"));
  diagnostics.clear();
  const std::optional<std::vector<construct::Leaf>> notRegisteredForMatching =
      declared::constructionFor<OfferedCoordinateShift>().match(match, term, {});
  ASSERT_TRUE(notRegisteredForMatching.has_value());
  EXPECT_TRUE(notRegisteredForMatching->empty());
  const std::optional<std::optional<construct::Leaf>> declined =
      declared::selectedLeaf<OfferedCoordinateShift>(match, term, {}, {.offer = false});
  ASSERT_TRUE(declined.has_value());
  EXPECT_FALSE(declined->has_value());
  const std::optional<std::optional<construct::Leaf>> offered =
      declared::selectedLeaf<OfferedCoordinateShift>(match, term, {}, {.offer = true});
  ASSERT_TRUE(offered.has_value()) << (diagnostics.empty() ? "" : diagnostics.front());
  ASSERT_TRUE(offered->has_value());
  EXPECT_EQ((**offered).alpha, exact.number(math::Rational(1)));
  const std::optional<std::vector<construct::Leaf>> alternatives =
      declared::selectedLeaves<OfferedCoordinateShift>(match, term, {}, {.offer = true, .offerBoth = true});
  ASSERT_TRUE(alternatives.has_value());
  ASSERT_EQ(alternatives->size(), 2U);
  EXPECT_EQ(alternatives->front().alpha, (**offered).alpha);
  EXPECT_EQ(alternatives->back().alpha, (**offered).alpha);
  EXPECT_EQ(alternatives->front().detail, (**offered).detail);
  EXPECT_EQ(alternatives->back().detail, (**offered).detail); // no table: the two ways are one circuit
  EXPECT_TRUE(diagnostics.empty());
}

#endif

} // namespace
} // namespace marble::compile::testing
