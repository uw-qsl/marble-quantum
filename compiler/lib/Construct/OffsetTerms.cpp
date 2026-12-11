#include "Construct/OffsetTerms.h"
#include "Construct/RegisterPlanTerms.h"

#include <format>
#include <limits>

#include "Construct/TightGatherCircuit.h"

namespace marble::declaration {
namespace {

using math::Rational;

} // namespace

std::optional<ResidueImages>
distinct_low_bit_images(const EntryRegisters &registers, const ResidueTranslations &translations,
                        std::string_view construction,
                        llvm::function_ref<ClosedInteger(const ResidueTranslation &)> imageOf) {
  const auto &reading = detail::EntryRegistersAccess::reading(registers);
  const auto &[extent, bits, pieces] = translations;
  if (!pieces || bits == 0 ||
      !reading.context.permits(bits < std::numeric_limits<std::size_t>::digits, construction,
                               select::UnfinishedReason::numberLimit) ||
      pieces->size() != std::size_t{1} << bits)
    return {};

  std::vector<ClosedInteger> images;
  images.reserve(pieces->size());
  std::vector<bool> taken(pieces->size(), false);
  for (const auto &[source, piece] : llvm::enumerate(*pieces)) {
    auto image = math::modulo_power2(imageOf(piece), bits);
    const auto target = image.as_natural_at_most(pieces->size() - 1);
    if (piece.residue != ClosedInteger(static_cast<std::int64_t>(source)) || !target || taken[*target])
      return {};
    taken[*target] = true;
    images.push_back(std::move(image));
  }
  return images;
}

std::optional<IndependentOffsets> independent_offsets(const EntryRegisters &registers) {
  const auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (reading.entry.kind != normalize::Kind::comp)
    return std::nullopt;
  return detail::readRegisterEntry(registers, scaled_coordinate_equalities(), construct::readIndependentOffsets);
}

Index offset_register_width(const EntryRegisters &registers, const IndependentOffsets &offsets) {
  auto &exact = detail::EntryRegistersAccess::reading(registers).context.exact;
  return exact_index(registers, exact.width(exact_size(registers, offsets.wide.back())));
}

Index extension_qubits(const EntryRegisters &registers, const IndependentOffsets &offsets, std::size_t dimension) {
  auto &exact = detail::EntryRegistersAccess::reading(registers).context.exact;
  const RegisterExtent own = offsets.data.mirror ? offsets.narrow[dimension] : offsets.wide[dimension];
  return exact_index(registers,
                     exact.max(exact.number(Rational(0)),
                               exact.sub(offsets.data.dims[dimension].width, exact.width(exact_size(registers, own)))));
}

bool offset_count_equals_power_of_two(const EntryRegisters &registers, const IndependentOffsets &offsets,
                                      std::size_t exponent, std::string_view construction) {
  const auto &match = detail::EntryRegistersAccess::reading(registers).context;
  const auto count = match.queries.context().constant_value(offsets.wide.back());
  return count &&
         match.permits(exponent < std::numeric_limits<std::size_t>::digits, construction,
                       select::UnfinishedReason::numberLimit) &&
         count->numerator() == math::power2(exponent);
}

bool narrow_extents_are_one_larger(const EntryRegisters &registers, const IndependentOffsets &offsets) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &queries = reading.context.queries;
  auto &context = queries.context();
  const auto &match = offsets;
  for (std::size_t axis = 0; axis < offsets.data.dims.size(); ++axis) {
    const auto difference = queries.answered(context.sub(match.narrow[axis], match.wide[axis]));
    if (mlir::failed(difference)) {
      reading.recordFailure();
      return false;
    }
    if (context.constant_value(*difference) != Rational(1))
      return false;
  }
  return true;
}

std::optional<CornerCoordinates> corner_coordinates(const IndependentOffsets &offsets) {
  return construct::cornerBits(offsets.data);
}

std::optional<ResiduePermutation> residue_permutation(const EntryRegisters &registers,
                                                      const ResidueTranslations &translations,
                                                      std::string_view construction) {
  auto images = distinct_low_bit_images(registers, translations, construction,
                                        [](const ResidueTranslation &piece) { return piece.residue + piece.shift; });
  if (!images)
    return std::nullopt;
  ResiduePermutation permutation{.extent = extent_range(registers, translations.extent),
                                 .bits = Index(translations.bits),
                                 .shifts = {},
                                 .images = {}};
  for (const ResidueTranslation &piece : *translations.pieces)
    permutation.shifts.push_back(integer_index(registers, piece.shift));
  for (const ClosedInteger &image : *images)
    permutation.images.push_back(integer_index(registers, image));
  return permutation;
}

std::optional<GatherByOffsets> gather_by_offsets(const EntryRegisters &registers) {
  const auto offsets = independent_offsets(registers);
  if (!offsets)
    return std::nullopt;
  const auto &data = offsets->data;
  const bool mirror = data.mirror;
  GatherByOffsets gather{.input_extent = {},
                         .count = extent_range(registers, offsets->wide.back()),
                         .offset_width = {},
                         .extension = {},
                         .by_value = {},
                         .modulus = {},
                         .row_extent = {},
                         .kept_extent = {}};
  for (const RegisterExtent extent : mirror ? offsets->narrow : offsets->wide)
    gather.input_extent.push_back(extent_range(registers, extent));
  if (mirror)
    gather.offset_width.push_back(offset_register_width(registers, *offsets));
  for (std::size_t d = 0; d < data.dims.size(); ++d) {
    const auto &dimension = data.dims[d];
    gather.extension.push_back(extension_qubits(registers, *offsets, d));
    gather.kept_extent.push_back(extent_range(registers, mirror ? offsets->wide[d] : offsets->narrow[d]));
    // The mirror subtracts what the forward adds.
    const auto signed_offset = [&](const math::Integer &offset) {
      return integer_index(registers, mirror ? math::Integer(0) - offset : offset);
    };
    std::vector<Index> by_value;
    if (dimension.tabled) {
      for (const math::Integer &offset : dimension.offsets)
        by_value.push_back(signed_offset(offset));
    }
    gather.by_value.push_back(std::move(by_value));
    if (data.modular)
      gather.modulus.push_back(exact_index(registers, dimension.modulus));
    if (data.rowFlag)
      gather.row_extent.push_back(extent_range(registers, offsets->wide[d]));
  }
  return gather;
}

std::optional<NormalizedCornerGather> normalized_corner_gather(const EntryRegisters &registers,
                                                               std::string_view construction) {
  auto offsets = independent_offsets(registers);
  if (!offsets || offsets->data.modular ||
      !offset_count_equals_power_of_two(registers, *offsets, offsets->data.dims.size(), construction) ||
      (offsets->data.mirror && !narrow_extents_are_one_larger(registers, *offsets)))
    return std::nullopt;
  if (!corner_coordinates(*offsets)) // every corner of the box once: a condition of the match only
    return std::nullopt;
  const bool mirror = offsets->data.mirror;
  NormalizedCornerGather gather{
      .input_extent = {}, .offset_width = {}, .extension = {}, .node_extent = {}, .kept_extent = {}};
  for (const RegisterExtent extent : mirror ? offsets->narrow : offsets->wide)
    gather.input_extent.push_back(extent_range(registers, extent));
  if (mirror)
    gather.offset_width.push_back(Index(offsets->data.dims.size()));
  for (std::size_t k = 0; k < offsets->data.dims.size(); ++k) {
    // the mirror's x_k never leaves its own qubits (b_k is 1 only where x_k >= 1)
    gather.extension.push_back(mirror ? Index(0) : extension_qubits(registers, *offsets, k));
    gather.node_extent.push_back(exact_index(registers, exact_size(registers, offsets->wide[k])));
    gather.kept_extent.push_back(extent_range(registers, mirror ? offsets->wide[k] : offsets->narrow[k]));
  }
  return gather;
}

} // namespace marble::declaration
