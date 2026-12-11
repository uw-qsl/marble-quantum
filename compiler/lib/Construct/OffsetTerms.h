#pragma once

#include "Construct/RegisterConstructionTerms.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace marble::declaration {

// On one residue, add the shift. For example, on the even residue add one.
struct ResidueTranslation {
  ClosedInteger residue;
  ClosedInteger shift;
};
struct ResidueTranslations {
  RegisterExtent extent;
  unsigned bits;
  std::shared_ptr<const std::vector<ResidueTranslation>> pieces;
};
using ResidueImages = std::vector<ClosedInteger>;

[[nodiscard]] std::optional<ResidueImages>
distinct_low_bit_images(const EntryRegisters &registers, const ResidueTranslations &translations,
                        std::string_view construction,
                        llvm::function_ref<ClosedInteger(const ResidueTranslation &)> image);

// An index map given by a quotient, a residue, or a tuple projection.
enum class FibreForm : std::uint8_t { shift, low, project };

struct FibreCoordinates {
  FibreForm form = FibreForm::shift;
  bool adjoint = false;
  RegisterShape wide;
  RegisterShape narrow;
  math::XId k;
  math::XId fibre;
  std::vector<std::optional<std::size_t>> held;
  friend bool operator==(const FibreCoordinates &, const FibreCoordinates &) = default;
};

struct FibreRegisters {
  FibreCoordinates coordinates;
  std::vector<RegisterExtent> wideExtents;
  std::vector<RegisterExtent> narrowExtents;
  math::XId rowWidth;
  math::XId columnWidth;
  math::XId wideFlag;
  math::XId narrowFlag;
  friend bool operator==(const FibreRegisters &, const FibreRegisters &) = default;
};

struct UniformFibre {
  Formula coefficient;
  Formula multiplicity;
  FibreRegisters registers;
};

// One dimension of the gather.
struct OffsetCoordinate {
  bool tabled = false;                // t_d = T_d[z], else z itself
  std::vector<math::Integer> offsets; // T_d[0 .. c), each in [0, M_d) (tabled)
  math::XId modulus;                  // M_d (modular), else 0
  math::XId width;                    // e_d's working register
};

struct OffsetCoordinates {
  bool mirror = false;  // from x to (e, z)
  bool modular = false; // (e_d + t_d) mod M_d
  bool rowFlag = false; // the plain mirror's [e_d ≥ m_d] each: a value that went below 0, or past m_d
  ShapeType wide;       // (e_1 .. e_D, z)'s shape
  ShapeType narrow;     // x's
  std::vector<OffsetCoordinate> dims;
};

// Extents of the translated coordinates.
struct IndependentOffsets {
  OffsetCoordinates data;
  std::vector<RegisterExtent> wide;
  std::vector<RegisterExtent> narrow;
};
using CornerCoordinates = std::vector<std::size_t>;

[[nodiscard]] std::optional<UniformFibre> uniform_fibre(const EntryRegisters &registers);
[[nodiscard]] std::optional<IndependentOffsets> independent_offsets(const EntryRegisters &registers);
// The width of the offset register z (the mirror makes it fresh), and how many qubits e_d has above its own while it is
// added to (its working width less its own register's).
[[nodiscard]] Index offset_register_width(const EntryRegisters &registers, const IndependentOffsets &offsets);
[[nodiscard]] Index extension_qubits(const EntryRegisters &registers, const IndependentOffsets &offsets,
                                     std::size_t dimension);
[[nodiscard]] bool offset_count_equals_power_of_two(const EntryRegisters &registers, const IndependentOffsets &offsets,
                                                    std::size_t exponent, std::string_view construction);
[[nodiscard]] bool narrow_extents_are_one_larger(const EntryRegisters &registers, const IndependentOffsets &offsets);
[[nodiscard]] std::optional<CornerCoordinates> corner_coordinates(const IndependentOffsets &offsets);

// Guarded translations whose images permute the residues of one register, in the nouns a header writes with: the
// register's extent, b where the pieces number 2^b (one for each residue), each piece's shift t_r, and the residue
// (r + t_r) mod 2^b each leaves.
struct ResiduePermutation {
  Range extent;
  Index bits;
  std::vector<Index> shifts;
  std::vector<Index> images;
};
// None where the images are not distinct residues (a permutation of them); `construction` names the construction for a
// limit reached.
[[nodiscard]] std::optional<ResiduePermutation> residue_permutation(const EntryRegisters &registers,
                                                                    const ResidueTranslations &translations,
                                                                    std::string_view construction);

// What a gather by an independent offset register is read as, in the nouns its header writes with. A list of at most
// one entry is an optional: `offset_width` has an entry where the gather is the mirror, `modulus` one for each
// dimension where it is modular, `row_extent` one for each dimension where the mirror is plain, `by_value[d]` is empty
// where t_d is z itself.
struct GatherByOffsets {
  std::vector<Range> input_extent;
  Range count;
  std::vector<Index> offset_width;
  std::vector<Index> extension;
  std::vector<std::vector<Index>> by_value;
  std::vector<Index> modulus;
  std::vector<Range> row_extent;
  std::vector<Range> kept_extent;
};
// The matrix as a gather by an independent offset register, none where it is not one.
[[nodiscard]] std::optional<GatherByOffsets> gather_by_offsets(const EntryRegisters &registers);

// What a box gather normalized at each node is read as: one offset bit a dimension, so the offset count is a power of
// two with one exponent per dimension, the mirror's narrow extents each one larger than the wide ones, and every corner
// of the box reached once. `offset_width` has one entry where the gather is the mirror.
struct NormalizedCornerGather {
  std::vector<Range> input_extent;
  std::vector<Index> offset_width;
  std::vector<Index> extension;
  std::vector<Index> node_extent;
  std::vector<Range> kept_extent;
};
// The matrix as such a gather, none where it is not one; `construction` names the construction for a limit reached.
[[nodiscard]] std::optional<NormalizedCornerGather> normalized_corner_gather(const EntryRegisters &registers,
                                                                             std::string_view construction);

} // namespace marble::declaration
