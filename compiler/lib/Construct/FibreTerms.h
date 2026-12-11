#pragma once

// The family readers of the constructions with fibres: a scalar times a uniform-fibre relation between a narrow and a
// wide register, three forms (x >> k, x mod 2^k, a tuple projection), each read in two orientations (the narrow side to
// the wide side, whose fibre is prepared on fresh qubits, and its adjoint, whose fibre is un-prepared). Each reader
// returns the nouns its header's Prepared holds, or none where the entry is not of its form and orientation.
//
// A check that cuts a register's padding is a range: where the match drops it (another check implies it) the range is
// all the values of the register and the postselect on it writes nothing.

#include "Construct/OffsetTerms.h"

namespace marble::declaration {

// x >> k, narrow to wide: the wide register is k fresh low qubits under H, then the narrow register.
struct ShiftFibreTerms {
  Range narrow_cut;
  Range wide_cut;
  Index shift;
  Formula coefficient;
  Formula multiplicity; // 2^k
};
[[nodiscard]] std::optional<ShiftFibreTerms> shift_fibre_terms(const EntryRegisters &registers);

// x >> k, wide to narrow: the k low qubits of the wide register are un-prepared.
struct ShiftFibreAdjointTerms {
  Range wide;
  Range narrow_cut;
  Index low_width; // min(k, the wide register's width), the qubits un-prepared
  Formula coefficient;
  Formula multiplicity; // 2^k
};
[[nodiscard]] std::optional<ShiftFibreAdjointTerms> shift_fibre_adjoint_terms(const EntryRegisters &registers);

// x mod 2^k, narrow to wide: the wide register is the narrow register, zeros up to bit k, then a fresh register in the
// uniform state over the Z values of the fibre.
struct ModuloFibreTerms {
  Range narrow;
  Range wide_cut;
  Index zeros; // the qubits between the narrow register and bit k
  Index fibre; // Z, the values of the high register
  Formula coefficient;
  Formula multiplicity; // Z
};
[[nodiscard]] std::optional<ModuloFibreTerms> modulo_fibre_terms(const EntryRegisters &registers);

// x mod 2^k, wide to narrow: the fresh register of the forward orientation is un-prepared.
struct ModuloFibreAdjointTerms {
  Range wide;
  Range narrow_cut;
  Index low_width; // min(k, the wide register's width)
  Index fibre;     // Z, the values of the high register
  Formula coefficient;
  Formula multiplicity; // Z
};
[[nodiscard]] std::optional<ModuloFibreAdjointTerms> modulo_fibre_adjoint_terms(const EntryRegisters &registers);

// A tuple projection, narrow to wide: the output keeps some components of the input; the others are fresh and uniform.
// `held` has an entry for each wide component that the narrow side keeps (which narrow component it is), and
// `source` one for each narrow component (which wide component holds it).
struct ProjectionFibreTerms {
  std::vector<Range> wide;              // the wide side's extents, a component each
  std::vector<Range> narrow;            // the narrow side's extents
  std::vector<std::vector<Index>> held; // per wide component: the narrow component it keeps, or none
  std::vector<Index> source;            // per narrow component: the wide component that keeps it
  Formula coefficient;
  Formula multiplicity; // the product of the free components' sizes
};
[[nodiscard]] std::optional<ProjectionFibreTerms> projection_fibre_terms(const EntryRegisters &registers);
// The same, wide to narrow: the components the projection drops are un-prepared.
[[nodiscard]] std::optional<ProjectionFibreTerms> projection_fibre_adjoint_terms(const EntryRegisters &registers);

} // namespace marble::declaration
