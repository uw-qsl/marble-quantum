#include "Construct/IndexedConstructionTerms.h"
#include "Construct/CircuitWords.h"
#include "Construct/StepFormsIndexed.h"

#include "Construct/StepFormsManyBody.h"

namespace marble::declaration {
namespace {
using detail::checked;
using detail::EntryRegistersAccess;
} // namespace

std::vector<FamilyGroup> shared_index_groups(const std::vector<Monomial> &monomials) {
  return construct::groupMonomials(monomials);
}

std::optional<math::PolyId> system_qubit_count(const EntryRegisters &registers) {
  auto &reading = EntryRegistersAccess::reading(registers);
  return checked(reading, construct::systemWidth(reading.context, reading.entry.type.getRows()));
}

std::optional<math::PolyId> flat_system_qubit_count(const EntryRegisters &registers) {
  auto &reading = EntryRegistersAccess::reading(registers);
  auto &cx = reading.context;
  const auto shape = cx.queries.extents(reading.entry.type.getRows());
  if (mlir::failed(shape) || shape->size() != 1)
    return std::nullopt;
  return checked(reading, construct::registerWidth(cx, shape->front()));
}

math::XId index_tuple_cardinality(const EntryRegisters &registers, llvm::ArrayRef<math::PolyId> extents) {
  return detail::index_tuple_cardinality(EntryRegistersAccess::reading(registers).context.exact, extents);
}

bool register_read_failed(const EntryRegisters &registers) { return EntryRegistersAccess::reading(registers).failed(); }

std::optional<IndexedPauliProducts> indexed_pauli_products(const EntryRegisters &registers, const FamilyGroup &group) {
  auto &reading = EntryRegistersAccess::reading(registers);
  auto &cx = reading.context;
  const auto products = construct::describeIfHandled<construct::PauliWordsOfOneGroup>(cx.exact, group);
  return products ? checked(reading, construct::wordsOf(cx, reading.environment, *products)) : std::nullopt;
}

std::optional<IndexWeight> sum_of_index_weights(const EntryRegisters &registers, const FamilyGroup &group) {
  auto &reading = EntryRegistersAccess::reading(registers);
  return checked(reading, construct::planWeight(reading.context, reading.environment, group));
}

std::optional<FamilyGroup> reindex_for_smaller_window(const EntryRegisters &registers, const FamilyGroup &group) {
  auto &reading = EntryRegistersAccess::reading(registers);
  return checked(reading, construct::symmetrized(reading.context, group));
}

std::optional<DenseWindow> dense_window(const EntryRegisters &registers, const FamilyGroup &group) {
  auto &reading = EntryRegistersAccess::reading(registers);
  return checked(reading, construct::denseOfGroup(reading.context, reading.environment, group));
}

namespace {

// The weight's found diagonal (none: no weight) and the total the subnormalization takes: the sum of the weight's
// magnitudes, or the number of index tuples.
struct IndexTotals {
  std::vector<Matrix> weight;
  Formula total;
};
IndexTotals index_totals(const EntryRegisters &registers, const FamilyGroup &group,
                         const std::optional<IndexWeight> &weight,
                         const std::shared_ptr<const construct::IndexedOperatorOperands> &family) {
  auto &reading = EntryRegistersAccess::reading(registers);
  if (!weight)
    return {.weight = {}, .total = exact_number(registers, index_tuple_cardinality(registers, group.extents))};
  return {.weight = {reading.found_value(
              construct::declaration::FoundValue::of(construct::steps::IndexedWeight{.family = family}))},
          .total = exact_number(registers, weight->total)};
}

std::vector<Index> index_extents(const EntryRegisters &registers, const FamilyGroup &group) {
  std::vector<Index> extents;
  extents.reserve(group.extents.size());
  for (const math::PolyId extent : group.extents)
    extents.push_back(exact_index(registers, exact_size(registers, extent)));
  return extents;
}

} // namespace

std::vector<IndexedWindowTerms> indexed_windows(const EntryRegisters &registers,
                                                const std::vector<Monomial> &monomials) {
  std::vector<IndexedWindowTerms> found;
  const auto groups = shared_index_groups(monomials);
  if (groups.size() != 1)
    return found;
  const FamilyGroup &group = groups.front();
  const auto width = system_qubit_count(registers);
  if (!width)
    return found;
  const auto weight = sum_of_index_weights(registers, group);
  if (register_read_failed(registers) || (group.weight && !weight))
    return found;
  const auto reindexed = reindex_for_smaller_window(registers, group);
  if (register_read_failed(registers))
    return found;
  auto &reading = EntryRegistersAccess::reading(registers);
  for (const FamilyGroup *variant : {&group, reindexed ? &*reindexed : nullptr}) {
    if (variant == nullptr)
      continue;
    auto window = dense_window(registers, *variant);
    if (register_read_failed(registers))
      return {};
    // Only a uniform state is the same under the shifts a window leaves in the index registers.
    if (!window || (weight && shifts_indices(*window)))
      continue;
    const Formula bound = exact_number(registers, window->core.alpha);
    const auto anchors = static_cast<std::int64_t>(window->anchors.size());
    const auto workWidth = static_cast<std::int64_t>(window->core.d);
    auto family = std::make_shared<const construct::IndexedOperatorOperands>(
        construct::IndexedOperatorOperands{.width = exact_size(registers, *width),
                                           .extents = group.extents,
                                           .weight = weight,
                                           .dense = std::move(window)});
    IndexTotals totals = index_totals(registers, group, weight, family);
    const std::optional<math::XId> multiplicity =
        weight ? std::nullopt : std::optional(index_tuple_cardinality(registers, group.extents));
    found.push_back(IndexedWindowTerms{
        .extents = index_extents(registers, group),
        .weight = std::move(totals.weight),
        .total = totals.total,
        .window = reading.found_value(construct::declaration::FoundValue::of(construct::steps::IndexedWindow{
            .family = std::move(family), .reindexed = variant != &group, .multiplicity = multiplicity})),
        .bound = bound,
        .anchors = Index(anchors),
        .work_width = Index(workWidth)});
  }
  return found;
}

std::optional<IndexedWordsTerms> indexed_words(const EntryRegisters &registers,
                                               const std::vector<Monomial> &monomials) {
  const auto groups = shared_index_groups(monomials);
  if (groups.size() != 1)
    return std::nullopt;
  const FamilyGroup &group = groups.front();
  const auto width = system_qubit_count(registers);
  if (!width)
    return std::nullopt;
  auto products = indexed_pauli_products(registers, group);
  if (register_read_failed(registers))
    return std::nullopt;
  const auto weight = sum_of_index_weights(registers, group);
  if (register_read_failed(registers) || (group.weight && !weight) || !products)
    return std::nullopt;
  auto &reading = EntryRegistersAccess::reading(registers);
  auto &exact = reading.context.exact;
  const std::vector<math::XId> moduli = coefficient_moduli(registers, *products);
  std::vector<Formula> coefficients;
  std::vector<Formula> amplitudes;
  for (std::size_t word = 0; word < products->words.size(); ++word) {
    coefficients.push_back(exact_number(registers, products->words[word].coef));
    amplitudes.push_back(exact_number(registers, exact.sqrt(moduli[word])));
  }
  const Formula magnitudes = sum_of_exact_numbers(moduli);
  auto family = std::make_shared<const construct::IndexedOperatorOperands>(
      construct::IndexedOperatorOperands{.width = exact_size(registers, *width),
                                         .extents = group.extents,
                                         .words = std::move(products->words),
                                         .restore = std::move(products->restore),
                                         .weight = weight});
  IndexTotals totals = index_totals(registers, group, weight, family);
  return IndexedWordsTerms{.extents = index_extents(registers, group),
                           .weight = std::move(totals.weight),
                           .total = totals.total,
                           .words = reading.found_value(construct::declaration::FoundValue::of(
                               construct::steps::IndexedWords{.family = std::move(family)})),
                           .coefficients = std::move(coefficients),
                           .amplitudes = std::move(amplitudes),
                           .magnitudes = magnitudes};
}

PositionsAtPointers anchor_positions(Matrix window) {
  return [window](const std::vector<Index> &pointers) {
    std::vector<Index> positions;
    const auto *reading = construct::declaration::RegisterMatch::active;
    const auto *found = reading ? reading->found_of(detail::Access::id(window)) : nullptr;
    const auto *held = found ? found->as<construct::steps::IndexedWindow>() : nullptr;
    if (held == nullptr || !held->family->dense) {
      detail::DeclarationBuild::reportIssue("anchor_positions takes a matrix found as a window with its anchors",
                                            source_location::current());
      return positions;
    }
    // each anchor's qubit: the window's found value read at the pointers' values
    llvm::SmallVector<detail::NodeId> operands{detail::Access::id(window)};
    for (const Index pointer : pointers)
      operands.push_back(detail::Access::id(pointer));
    for (std::size_t anchor = 0; anchor < held->family->dense->anchors.size(); ++anchor)
      positions.push_back(detail::build<Index>(detail::Operation::valueAt, operands, source_location::current(),
                                               detail::Literal::from(anchor)));
    return positions;
  };
}

bool shifts_indices(const DenseWindow &window) {
  return std::ranges::any_of(window.shifts, [](const auto &steps) { return !steps.empty(); });
}

std::vector<math::XId> coefficient_moduli(const EntryRegisters &registers, const IndexedPauliProducts &products) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  std::vector<math::XId> moduli;
  moduli.reserve(products.words.size());
  for (const auto &word : products.words)
    moduli.push_back(exact.abs(word.coef));
  return moduli;
}

std::optional<construct::ProductsOfGatesWithEarlierQubitSigns>
products_with_earlier_qubit_signs(const EntryRegisters &registers, const std::vector<Monomial> &monomials) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  return construct::describeIfHandled<construct::ProductsOfGatesWithEarlierQubitSigns>(exact, monomials);
}

std::optional<construct::WeightedProductsOfGatesWithEarlierQubitSigns>
weighted_products_with_earlier_qubit_signs(const EntryRegisters &registers, const std::vector<Monomial> &monomials) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  return construct::describeIfHandled<construct::WeightedProductsOfGatesWithEarlierQubitSigns>(exact, monomials);
}

bool has_x_heads(const construct::ProductsOfGatesWithEarlierQubitSigns &products) {
  return !products.products().empty() && std::ranges::all_of(products.products(), [](const auto &product) {
    return !product.gates.empty() && product.gates.front().gate == construct::XOrY::x;
  });
}

std::optional<construct::TranslationsOfPauliMembers>
relative_pauli_members(const EntryRegisters &registers,
                       const construct::ProductsOfGatesWithEarlierQubitSigns &products) {
  auto &reading = EntryRegistersAccess::reading(registers);
  return checked(reading, construct::readMembersInCommonFrame(reading.context, products.products()));
}

math::XId euclidean_norm(const EntryRegisters &registers, llvm::ArrayRef<math::XId> values) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  std::vector<math::XId> squares;
  squares.reserve(values.size());
  for (const auto value : values)
    squares.push_back(exact.mul(value, value));
  return exact.sqrt(exact.add(squares));
}

std::optional<SignedCoefficients> signed_coefficients(const EntryRegisters &registers,
                                                      llvm::ArrayRef<math::XId> values) {
  auto &cx = EntryRegistersAccess::reading(registers).context;
  auto &exact = cx.exact;
  SignedCoefficients out;
  out.negative.reserve(values.size());
  const auto zero = exact.number(math::Rational(0));
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto at = exact.at(values[index], cx.fixed);
    const auto absent = at ? exact.is_zero(*at) : math::Truth::unknown;
    const auto below = at && absent == math::Truth::no ? exact.less(*at, zero) : math::Truth::no;
    if (absent == math::Truth::unknown || below == math::Truth::unknown)
      return std::nullopt;
    out.negative.push_back(below == math::Truth::yes);
    if (absent == math::Truth::no) {
      out.nonzero.push_back(index);
      out.moduli.push_back(exact.abs(values[index]));
    }
  }
  return out;
}

BalancedPauliRotations balanced_pauli_rotations(const EntryRegisters &registers,
                                                const SignedCoefficients &coefficients) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  return construct::balancePauliRotations(exact, coefficients.nonzero, coefficients.moduli);
}

std::vector<Site> window_sites(llvm::ArrayRef<std::vector<StarSite>> members, llvm::ArrayRef<std::size_t> retained,
                               Site head) {
  std::vector<Site> sites{head};
  for (const auto member : retained) {
    for (const auto &site : members[member]) {
      const Site target = construct::siteInWindow(site, head);
      if (!std::ranges::contains(sites, target))
        sites.push_back(target);
    }
  }
  return sites;
}

std::optional<FourierStencil>
translated_xy_hops(const EntryRegisters &registers,
                   const construct::WeightedProductsOfGatesWithEarlierQubitSigns &products) {
  auto &reading = EntryRegistersAccess::reading(registers);
  return checked(reading, construct::readTranslatedHops(reading.context, products));
}

bool all_coefficients_are_zero(const EntryRegisters &registers, const FourierStencil &stencil) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  return std::ranges::all_of(stencil.terms,
                             [&](const auto &term) { return exact.is_zero(term.h) == math::Truth::yes; });
}

bool has_equal_mirror_coefficients(const EntryRegisters &registers, const FourierStencil &stencil) {
  auto &exact = EntryRegistersAccess::reading(registers).context.exact;
  return construct::stencilIsSymmetric(exact, stencil.terms) == math::Truth::yes;
}

FoundSum found_sum(const EntryRegisters &registers, normalize::TermId term) {
  auto &reading = EntryRegistersAccess::reading(registers);
  const auto id = construct::foundEnergySum(term);
  return {.id = id, .value = reading.exact_number(reading.context.exact.found(id))};
}

Matrix hopping_matrix(const EntryRegisters &registers, construct::FourierEnergyOperands operands) {
  return EntryRegistersAccess::reading(registers).found_value(
      construct::declaration::FoundValue::of(std::move(operands)));
}

Matrix torus_fourier_basis(const EntryRegisters &registers, std::int64_t lanes, math::XId side) {
  return EntryRegistersAccess::reading(registers).found_value(
      construct::declaration::FoundValue::of(construct::steps::TorusFourier{.lanes = lanes, .side = side}));
}

TranslatedPauliOperands translated_pauli_operands(const EntryRegisters &registers,
                                                  const construct::TranslationsOfPauliMembers &members,
                                                  const SignedCoefficients &coefficients, math::XId width) {
  static constexpr Site windowHead{.x = 1, .y = 1};
  return {.extents = members.extents,
          .width = width,
          .targets = window_sites(members.sites, coefficients.nonzero, windowHead),
          .head = windowHead,
          .members = members.sites,
          .balanced = balanced_pauli_rotations(registers, coefficients),
          .negative = coefficients.negative};
}

Matrix torus_pauli(const EntryRegisters &registers, const TranslatedPauliOperands &star, TorusPauliRole role,
                   std::size_t rotation) {
  return EntryRegistersAccess::reading(registers).found_value(
      construct::declaration::FoundValue::of(construct::steps::TorusPauli{
          .star = std::make_shared<const TranslatedPauliOperands>(star), .role = role, .rotation = rotation}));
}

construct::FourierEnergyOperands fourier_energy_operands(const FourierStencil &hops, math::XId width, FoundSum sum) {
  return {.plan = hops,
          .width = width,
          .found = sum.id,
          .energies = std::make_shared<construct::DiagonalizationEnergies>()};
}

std::optional<MomentumBasisTerms> momentum_basis_terms(const EntryRegisters &registers,
                                                       const std::vector<Monomial> &monomials, normalize::TermId term) {
  const auto width = flat_system_qubit_count(registers);
  if (!width)
    return std::nullopt;
  const auto products = weighted_products_with_earlier_qubit_signs(registers, monomials);
  if (!products)
    return std::nullopt;
  auto hops = translated_xy_hops(registers, *products);
  if (!hops || all_coefficients_are_zero(registers, *hops))
    return std::nullopt;
  // For index weights, the mirror coefficients are compared after evaluating the weights at the target.
  if (hops->weights.empty() && !has_equal_mirror_coefficients(registers, *hops))
    return std::nullopt;
  const auto sum = found_sum(registers, term);
  const math::XId side = exact_size(registers, hops->side);
  return MomentumBasisTerms{
      .lanes = Index(hops->lanes),
      .side = exact_index(registers, side),
      .hopping = hopping_matrix(registers, fourier_energy_operands(*hops, exact_size(registers, *width), sum)),
      .basis = torus_fourier_basis(registers, hops->lanes, side),
      .energies = sum.value};
}

std::optional<PauliCascadeTerms> pauli_cascade_terms(const EntryRegisters &registers,
                                                     const std::vector<Monomial> &monomials) {
  const auto width = flat_system_qubit_count(registers);
  if (!width)
    return std::nullopt;
  const auto products = products_with_earlier_qubit_signs(registers, monomials);
  if (!products || !has_x_heads(*products))
    return std::nullopt;
  auto members = relative_pauli_members(registers, *products);
  if (!members || !anticommute(members->sites))
    return std::nullopt;
  const auto norm = euclidean_norm(registers, members->weights);
  auto coefficients = signed_coefficients(registers, members->weights);
  if (!coefficients || coefficients->nonzero.empty())
    return std::nullopt;
  const auto star = translated_pauli_operands(registers, *members, *coefficients, exact_size(registers, *width));
  std::vector<Index> columns;
  std::vector<Index> rows;
  for (const Site &site : star.targets) {
    columns.push_back(Index(site.x));
    rows.push_back(Index(site.y));
  }
  std::vector<Matrix> generators;
  std::vector<Formula> angles;
  for (std::size_t r = 0; r < star.balanced.rotations.size(); ++r) {
    generators.push_back(torus_pauli(registers, star, TorusPauliRole::rotation, r));
    angles.push_back(exact_number(registers, star.balanced.rotations[r].theta));
  }
  return PauliCascadeTerms{.lanes = exact_index(registers, exact_size(registers, star.extents[0])),
                           .side = exact_index(registers, exact_size(registers, star.extents[1])),
                           .columns = std::move(columns),
                           .rows = std::move(rows),
                           .weight_norm = exact_number(registers, norm),
                           .generators = std::move(generators),
                           .angles = std::move(angles),
                           .carrier = torus_pauli(registers, star, TorusPauliRole::carrier),
                           .head = torus_pauli(registers, star, TorusPauliRole::head)};
}

} // namespace marble::declaration
