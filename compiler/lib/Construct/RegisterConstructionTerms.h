#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "Construct/ChildCircuit.h"
#include "Construct/Declaration.h"
#include "Construct/Dense.h"
#include "Construct/MatrixFacts.h"
#include "marble/Dialect/Marble/MarbleTypes.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Ids.h"
#include "llvm/ADT/ArrayRef.h"

namespace marble::construct {
struct CoordinateTracks;
struct DenseCore;
struct MapPlan;
} // namespace marble::construct

namespace marble::construct {
struct BoundaryClass;
struct BoundaryRegime;
struct Literal;
} // namespace marble::construct

namespace marble::declaration {

using construct::DenseCore;

// Entry patterns for exact register readers.
enum class EntryPattern : std::uint8_t {
  coordinateEqualities,
  diagonalEntries,
  productOfBitEntries,
  bilinearPhase,
  separatedEntryFactors,
  fixedRationalEntries,
  arbitraryEntries
};

// c times a product of coordinate equalities, including equations on tuple components.
[[nodiscard]] constexpr EntryPattern scaled_coordinate_equalities() { return EntryPattern::coordinateEqualities; }

// A diagonal with arbitrary weights, and a product of matrices acting on corresponding bits.
[[nodiscard]] constexpr EntryPattern diagonal_entries() { return EntryPattern::diagonalEntries; }
[[nodiscard]] constexpr EntryPattern product_of_bit_entries() { return EntryPattern::productOfBitEntries; }

// Entries formed from row-only and column-only factors, entries that are fixed rationals, and any entries at all.
[[nodiscard]] constexpr EntryPattern separable_entries() { return EntryPattern::separatedEntryFactors; }
[[nodiscard]] constexpr EntryPattern fixed_rational_entries() { return EntryPattern::fixedRationalEntries; }
[[nodiscard]] constexpr EntryPattern all_entries() { return EntryPattern::arbitraryEntries; }

enum class EntrySide : std::uint8_t { row, column };

using RegisterExtent = math::PolyId;
using RegisterShape = ShapeType;
using ClosedInteger = math::Integer;
using GlobalPhase = std::optional<math::XId>;

[[nodiscard]] ExactNumber exact_number(const EntryRegisters &registers, math::XId value);
[[nodiscard]] ExactNumber exact_number(const EntryRegisters &registers, const math::Rational &value);
[[nodiscard]] math::XId exact_size(const EntryRegisters &registers, RegisterExtent extent);
// An Index of an exact value found from the entry, given as an integer.
[[nodiscard]] Index exact_index(const EntryRegisters &registers, const math::Integer &value);
// The sizes of the row's (or the column's) components, the first (the highest qubits) first.
[[nodiscard]] std::vector<Index> component_sizes(const EntryRegisters &registers, EntrySide side);
// A matrix of known entries that selection solved at a bound, held as its unitary completion there (none: the zero
// matrix, whose completion is X on the added qubit): unitary_completion(matrix, that bound, q) writes it.
[[nodiscard]] Matrix matrix_with_completion(const EntryRegisters &registers,
                                            std::optional<construct::DenseCore> completion);
// A box of coordinate comparisons selecting two blocks, in the nouns a header writes with: per comparison the
// component it reads (by place), its threshold t (the flag is [component >= t]), and the flag's value where it holds
// and where it fails; and the blocks inside then outside the box, each held as its completion (the inside one is listed
// as the box's: the record's text, StepFormsManyBody.h BlockListing).
struct BoxBlocks {
  std::vector<Index> compared;
  std::vector<Index> thresholds;
  std::vector<Index> holding_values;
  std::vector<Index> failing_values;
  Matrix inside;
  Matrix outside;
};
[[nodiscard]] BoxBlocks box_blocks(const EntryRegisters &registers, const std::vector<construct::Literal> &box,
                                   std::optional<construct::DenseCore> inside,
                                   std::optional<construct::DenseCore> outside);
// What a grid with free boundaries is read as: the classes' blocks, each held as its completion (the first is listed
// with the classes' count and the regime of the first `free` components: their exact sizes or least ones); where the
// regime holds, per free component, as a condition on its size; and the free components that have flags (the ones whose
// size is not exactly 1), with their sizes and, per class, the values of its two flags there ([e >= 1] is 0 where the
// class touches the first side, [e >= m - 1] is 1 where it touches the last).
struct ClassBlocks {
  std::vector<Matrix> blocks;
  std::vector<Condition> regime;
  std::vector<Index> flagged_components; // by place among the components
  std::vector<Index> flagged_sizes;
  std::vector<Index> flag_values;
};
[[nodiscard]] ClassBlocks class_blocks(const EntryRegisters &registers,
                                       const std::vector<construct::BoundaryClass> &classes,
                                       const construct::BoundaryRegime &regime, const std::vector<std::size_t> &free);
// How many qubits the unitary completion of each of these matrices acts on besides its added qubit (the first
// matrix that is not zero: they share one width).
[[nodiscard]] Index completion_width(const EntryRegisters &registers, const std::vector<Matrix> &matrices);
[[nodiscard]] ExactNumber sqrt(ExactNumber value);

// The general entry readers' nouns for a construction's Prepared: an exact value of the entry as an Index or a Formula,
// an integer constant as an Index, and a register extent as a Range (0 .. its size). A value the framework evaluates at
// each target size, as the numbers of the original readers were.
[[nodiscard]] Formula exact_formula(const EntryRegisters &registers, math::XId value);
[[nodiscard]] Index integer_index(const EntryRegisters &registers, const math::Integer &value);
[[nodiscard]] Range extent_range(const EntryRegisters &registers, RegisterExtent extent);
// The exact expressions of the entry's reading, for a reader that builds a value from others.
[[nodiscard]] math::ExactExprs &exact_expressions(const EntryRegisters &registers);
// The range [0, m) where the indicator is positive (a check that cuts the register's padding is written), else all the
// values of a register of `width` qubits (nothing to cut): postselect(q.in(range)) then writes the check or none.
[[nodiscard]] Range range_cut_where_positive(const EntryRegisters &registers, math::XId extent, math::XId indicator,
                                             math::XId width);
// The product of all the factors as one exact number, such as |c| * ‖u‖ * ‖v‖.
[[nodiscard]] ExactNumber product_of(std::initializer_list<ExactNumber> factors);

// A layout of reversible coordinate equations, with its scalar factored out.
using EntryFactors = std::vector<math::ExprId>;

[[nodiscard]] std::optional<math::ExprId> entry_factor_product(const EntryRegisters &registers,
                                                               llvm::ArrayRef<math::ExprId> factors);
// The exact value of a closed product, with its factors kept apart: 2^n * 3 stays a product.
[[nodiscard]] ExactNumber factored_exact_number(const EntryRegisters &registers, math::ExprId product);

// An Index of an exact value found from the entry (a width, a shift, a count).
[[nodiscard]] Index exact_index(const EntryRegisters &registers, math::XId value);
// Component `component` of the innermost enclosing family named `family`, as an Index: qubits_holding(it) is
// that component's qubits of the family's register.
[[nodiscard]] Index family_index(const EntryRegisters &registers, std::string_view family, unsigned component);
// A matrix found from the entry, held as its admitted circuits, best first: circuit_of(matrix, q) offers each.
[[nodiscard]] Matrix found_matrix(const EntryRegisters &registers, std::vector<construct::ChildCircuit> circuits);
// The subnormalization of the matrix's circuit (of each in turn, where it has several).
[[nodiscard]] Formula subnormalization_of(Matrix matrix);

[[nodiscard]] PlacedCircuit alternatives(PlacedCircuit first, PlacedCircuit second);
[[nodiscard]] PlacedCircuit alternatives(llvm::ArrayRef<PlacedCircuit> choices);

// ---- arithmetic-maps: the reader of reversible coordinate equations, in nouns (Map) ----
// One track of a row component: a chain of reversible steps that builds the component's value from the column
// component it starts at, on a register of the row's width.
struct CoordinateTrack {
  std::vector<Index> column; // the column component it starts at; none for a constant, built on fresh qubits alone
  Index extension;           // the fresh qubits that widen the column component to the row's width
  Index image;               // the value it builds, an expression of the value it starts at (0 for a constant)
  Formula padded;            // 1 where values past the column's extent reach a modular step, else 0
  Range column_check;        // the column component's check: its extent, or all of its values where none is written
};
// One row component: every track builds the same value; the host's register becomes the row.
struct RowComponent {
  Range extent;
  Index width;                         // W: the width of every track's register
  std::vector<CoordinateTrack> tracks; // in the order they are built
  std::size_t host_position;           // the position in `tracks` of the track whose register becomes the row
  Range check;                         // the row's check on the host's register: its extent, or all of its values
  Index padding; // the row component's qubits above its working width: none where the tracks reach them
};
// A column component pinned to a constant: its register (widened by fresh qubits) is checked against the constant.
struct PinnedColumn {
  Index column;
  Index value;
  Index extension;
  Range check; // the column component's check, as a track's
};
// A scalar times a partial injection given by reversible coordinate equations: each row component built from the
// column by its tracks, the pinned column components, the facts of the matrix, and the values of the tables the images
// read (none where no image reads a table).
struct ReversibleTracks {
  std::vector<RowComponent> rows;
  std::vector<PinnedColumn> pins;
  Formula coefficient;
  MatrixFacts facts;
  std::vector<Index> table_values;
  std::string steps; // the tracks' steps as the record names them
};
// The matrix read forward, else as its mirror; none where it is not a map with tracks (or where it is diagonal).
[[nodiscard]] std::optional<ReversibleTracks> reversible_tracks(const EntryRegisters &registers);
// An enclosing family's index, component `component` of it.
[[nodiscard]] Index family_index(const EntryRegisters &registers, std::string_view family, unsigned component);

} // namespace marble::declaration
