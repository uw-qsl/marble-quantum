#include "Construct/BasisCircuitTerms.h"

#include "Construct/RegisterPlanTerms.h"

#include "Construct/Registers.h"
#include "Construct/StepBases.h"
#include "marble/Support/Check.h"
#include <numeric>
#include <ranges>

namespace marble::declaration {
namespace {

using construct::LoaderAngles;
using construct::Slot;
using construct::SparseDiagonal;
using math::Rational;
using math::Truth;
using math::XId;

// ---- the fused sum's diagonal: the loader's and the sparse tree's circuits, as the children of a found matrix ----

// The slots of the keys: one per component, its extent the component's.
std::vector<Slot> keySlots(const std::vector<math::Integer> &extents) {
  std::vector<Slot> out;
  out.reserve(extents.size());
  for (std::size_t c = 0; c < extents.size(); ++c)
    out.push_back(Slot{.name = "k" + std::to_string(c), .extents = {extents[c]}});
  return out;
}

// D at a key tuple, 0 at a tuple no summand has.
XId middleAt(math::ExactExprs &x, const KeyedAmplitudes &d, const math::Denoter::Variables &at) {
  for (std::size_t k = 0; k < d.keys.size(); ++k) {
    bool same = true;
    for (std::size_t c = 0; c < d.keys[k].size() && same; ++c)
      same = at.at("k" + std::to_string(c)).front() == math::Integer(static_cast<std::int64_t>(d.keys[k][c]));
    if (same)
      return d.values[k];
  }
  return x.number(Rational(0));
}

// What a diagonal's circuit needs to be written at a target size.
struct DiagonalData final : construct::LeafData {
  DiagonalData(std::variant<LoaderAngles, SparseDiagonal> loaded, std::vector<math::Integer> extents,
               KeyedAmplitudes values, XId bound)
      : loaded(std::move(loaded)), extents(std::move(extents)), values(std::move(values)), bound(bound) {}
  std::variant<LoaderAngles, SparseDiagonal> loaded;
  std::vector<math::Integer> extents;
  KeyedAmplitudes values;
  XId bound;
};

// The circuit of a leaf of this construction: the diagonal on the keys' register, its scaling qubit allocated and
// postselected inside.
class KeyedDiagonal final : public construct::Construction {
public:
  [[nodiscard]] std::string_view name() const override { return "orthogonal"; }
  mlir::LogicalResult lower(construct::LowerContext &lx, const construct::Leaf &leaf,
                            llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit>) const override {
    const auto &data = static_cast<const DiagonalData &>(*leaf.data);
    if (const auto *sparse = std::get_if<SparseDiagonal>(&data.loaded)) {
      construct::writeSparseDiagonal(lx.builder, input, *sparse);
      return mlir::success();
    }
    const auto slots = keySlots(data.extents);
    const auto value = [&](math::Denoter::Variables &at) -> std::expected<XId, math::Error> {
      return middleAt(lx.exact, data.values, at);
    };
    return construct::load(lx, input, slots, data.bound, data.values.complex, value);
  }
};

const KeyedDiagonal &keyedDiagonal() {
  static const KeyedDiagonal construction;
  return construction;
}

// The leaf of one way of writing the diagonal: its gates counted as the diagonal's middle
// phase: the inventory of its Walsh rotations or of its sparse tree.
construct::Leaf diagonalLeaf(math::ExactExprs &exact, std::variant<LoaderAngles, SparseDiagonal> loaded,
                             const std::vector<math::Integer> &extents, const KeyedAmplitudes &amplitudes, XId bound) {
  const auto zero = exact.number(Rational(0));
  select::Inventory middle{.width = zero, .ancillas = zero, .temporaries = zero};
  if (const auto *sparse = std::get_if<SparseDiagonal>(&loaded)) {
    middle = construct::sparseDiagonalLemma(exact, *sparse);
  } else {
    const auto &angles = std::get<LoaderAngles>(loaded);
    construct::walshRotations(exact, angles.thetas, middle);
    if (amplitudes.complex)
      construct::walshRotations(exact, angles.phases, middle);
  }
  // The diagonal's one work qubit (the loader's scaling qubit, allocated and postselected inside the leaf) is the
  // ancilla of the whole circuit, for either way of writing the diagonal.
  middle.ancillas = exact.number(Rational(1));
  const bool countsAreExact = select::rotationClassesAreProved(exact, middle);
  return construct::Leaf{.construction = &keyedDiagonal(),
                         .alpha = bound,
                         .inventory = std::move(middle),
                         .data = std::make_shared<const DiagonalData>(std::move(loaded), extents, amplitudes, bound),
                         .detail = "",
                         .countClaim = countsAreExact ? select::CountClaim(select::ExactCount{})
                                                      : select::CountClaim(select::CountBound{})};
}

} // namespace

std::optional<Condition> bits_hold(Qubits q, llvm::ArrayRef<Index> bits, llvm::ArrayRef<Index> values) {
  std::optional<Condition> all;
  for (const auto [bit, value] : llvm::zip_equal(bits, values)) {
    const Condition test = q.bit(bit) == value;
    if (all)
      all.emplace(*all && test);
    else
      all.emplace(test);
  }
  return all;
}

Qubits qubits_at(Qubits q, llvm::ArrayRef<unsigned> positions) {
  std::vector<Qubits> parts;
  for (const unsigned position : positions)
    parts.push_back(q.slice(Index(position), Index(1)));
  return joined(parts);
}

Qubits qubits_at(Qubits q, llvm::ArrayRef<Index> positions) {
  std::vector<Qubits> parts;
  for (const Index position : positions)
    parts.push_back(q.slice(position, Index(1)));
  return joined(parts);
}

Matrix found_basis(const EntryRegisters &registers, llvm::ArrayRef<TwoLevel> reduction, unsigned width) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  construct::steps::BasisRotations basis{.width = width};
  for (const TwoLevel &turn : std::views::reverse(reduction)) {
    TwoLevel inverted = turn;
    inverted.angle = reading.context.exact.neg(turn.angle);
    basis.rotations.push_back(std::move(inverted));
  }
  return reading.found_value(construct::declaration::FoundValue::of(std::move(basis)));
}

CouplingSpaces coupling_spaces(const EntryRegisters &registers, unsigned width,
                               llvm::ArrayRef<TwoLevel> input_reduction, llvm::ArrayRef<TwoLevel> output_reduction,
                               std::uint64_t input_dimension, std::uint64_t output_dimension, const DenseCore &core,
                               unsigned core_width) {
  return CouplingSpaces{.inputs = found_basis(registers, input_reduction, width),
                        .outputs = found_basis(registers, output_reduction, width),
                        .input_dimension = Index(static_cast<std::int64_t>(input_dimension)),
                        .output_dimension = Index(static_cast<std::int64_t>(output_dimension)),
                        .core = completed_matrix(registers, core),
                        .core_normalization = formula_of(registers, core.alpha),
                        .core_width = Index(core_width)};
}

std::vector<ComponentBasis> side_basis(const EntryRegisters &registers, Qubits side,
                                       const std::vector<math::Integer> &extents, const BasisTurns &reductions,
                                       llvm::ArrayRef<std::size_t> sharedPrefix) {
  std::vector<ComponentBasis> out;
  for (std::size_t c = 0; c < reductions.size(); ++c) {
    const auto width = static_cast<unsigned>(math::register_width(extents[c]));
    const llvm::ArrayRef<TwoLevel> all = reductions[c];
    const std::size_t shared = sharedPrefix.empty() ? 0 : sharedPrefix[c];
    out.push_back({.tail = found_basis(registers, all.drop_front(shared), width),
                   .head = found_basis(registers, all.take_front(shared), width),
                   .part = side.component(Index(c))});
  }
  return out;
}

std::vector<Transposition> transpositions_of(llvm::ArrayRef<CodeTransposition> flips, unsigned width, bool lastFirst) {
  std::vector<Transposition> out;
  const auto add = [&](const CodeTransposition &flip) {
    Transposition one{.bit = Index(flip.bit), .others = {}, .values = {}};
    for (std::size_t bit = 0; bit < width; ++bit) {
      if (bit != flip.bit) {
        one.others.emplace_back(bit);
        one.values.emplace_back(static_cast<unsigned>((flip.at >> bit) & 1U));
      }
    }
    out.push_back(std::move(one));
  };
  if (lastFirst) {
    for (const CodeTransposition &flip : std::views::reverse(flips))
      add(flip);
  } else {
    for (const CodeTransposition &flip : flips)
      add(flip);
  }
  return out;
}

FusedCoreWindow fused_core_window(const DenseCore &core, unsigned rowWidth, unsigned columnWidth, unsigned inputBits) {
  const std::size_t coreData = core.d - 1;
  const std::size_t available = std::max(rowWidth, columnWidth);
  const std::size_t used = std::min(coreData, available);
  return {.used = used,
          .fresh = coreData - used,
          .unusedHigh = columnWidth - inputBits,
          .rowsWider = rowWidth > columnWidth};
}

FusedCoreBases fused_core_bases(const EntryRegisters &registers, Qubits columns, Qubits rows,
                                const std::vector<math::Integer> &row_extents,
                                const std::vector<math::Integer> &column_extents, unsigned row_width,
                                unsigned column_width, unsigned input_bits, const BasisTurns &row_turns,
                                const BasisTurns &column_turns, llvm::ArrayRef<CodeTransposition> row_order,
                                llvm::ArrayRef<CodeTransposition> column_order, const DenseCore &core) {
  const FusedCoreWindow window = fused_core_window(core, row_width, column_width, input_bits);
  const Qubits both = window.rowsWider ? joined({columns, rows.from(Index(column_width))}) : columns;
  return {.input = side_basis(registers, columns, column_extents, column_turns),
          .output = side_basis(registers, rows, row_extents, row_turns),
          .input_order = transpositions_of(column_order, column_width),
          .output_order = transpositions_of(row_order, row_width, true),
          .core = completed_matrix(registers, core),
          .normalization = formula_of(registers, core.alpha),
          .data = both.lowest(Index(window.used)),
          .fresh_data = Index(window.fresh),
          .input_bits = Index(input_bits),
          .unused_high = Index(window.unusedHigh)};
}

std::optional<OrthogonalSumBases> orthogonal_sum_bases(const EntryRegisters &registers, Qubits side,
                                                       const std::vector<math::Integer> &extents,
                                                       const BasisTurns &right, const BasisTurns &left,
                                                       const KeyedAmplitudes &diagonal,
                                                       llvm::ArrayRef<std::size_t> sharedPrefix, math::XId maximum) {
  auto diagonals = keyed_diagonals(registers, extents, diagonal, maximum);
  if (!diagonals)
    return std::nullopt;
  return OrthogonalSumBases{.right = side_basis(registers, side, extents, right, sharedPrefix),
                            .left = side_basis(registers, side, extents, left, sharedPrefix),
                            .diagonals = *std::move(diagonals),
                            .maximum = formula_of(registers, maximum)};
}

std::optional<std::vector<Matrix>> keyed_diagonals(const EntryRegisters &registers,
                                                   const std::vector<math::Integer> &extents,
                                                   const KeyedAmplitudes &amplitudes, XId bound) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  auto &exact = match.exact;
  auto width = construct::widthOrReportedFault(match.queries.terms().here(), "pricing the fused sum's loader", extents);
  if (mlir::failed(width)) {
    reading.recordFailure();
    return std::nullopt;
  }
  const auto slots = keySlots(extents);
  const auto value = [&](math::Denoter::Variables &at) -> std::expected<XId, math::Error> {
    return middleAt(exact, amplitudes, at);
  };
  auto angles = construct::loaderAngles(exact, *width, slots, bound, amplitudes.complex, value);
  if (!angles) {
    reading.recordFailure();
    if (math::implementation_fault(angles.error().code))
      (void)reportInternalError(match.queries.terms().here(), "pricing the fused sum's loader", angles.error());
    else
      mlir::emitError(match.queries.terms().here()) << "cannot price a fused sum: " << angles.error().message;
    return std::nullopt;
  }
  std::vector<std::pair<std::uint64_t, XId>> values;
  values.reserve(amplitudes.keys.size());
  for (const auto [key, entry] : llvm::zip_equal(amplitudes.keys, amplitudes.values)) {
    std::uint64_t code = 0;
    for (const auto [extent, coordinate] : llvm::zip_equal(extents, key))
      code = (code << math::register_width(extent)) | coordinate;
    if (exact.is_zero(entry) != Truth::yes)
      values.emplace_back(code, entry);
  }
  auto sparse = construct::sparseDiagonal(exact, extents, values, bound, amplitudes.complex,
                                          match.queries.context().budget().construction_plan_size);
  // The loader's multiplexed rotations first, then each sparse form, as the candidates were offered.
  std::vector<Matrix> diagonals;
  diagonals.push_back(found_matrix(
      registers, {construct::ChildCircuit(diagonalLeaf(exact, *std::move(angles), extents, amplitudes, bound))}));
  for (auto &form : sparse)
    diagonals.push_back(found_matrix(
        registers, {construct::ChildCircuit(diagonalLeaf(exact, std::move(form), extents, amplitudes, bound))}));
  return diagonals;
}

} // namespace marble::declaration
