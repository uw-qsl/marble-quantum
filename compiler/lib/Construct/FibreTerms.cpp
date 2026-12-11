#include "Construct/FibreTerms.h"

#include "Construct/RegisterPlanTerms.h"
#include "marble/Transforms/Faults.h"

namespace marble::declaration {
namespace {

// What the two orientations of x >> k and of x mod 2^k read alike: the fibre, the sizes and the shift.
struct FibreSides {
  UniformFibre fibre;
  math::XId zero;
  math::XId wide;         // the wide side's size
  math::XId narrow;       // the narrow side's size
  math::XId wide_width;   // qubits of the wide register
  math::XId narrow_width; // qubits of the narrow register
  math::XId k;
  math::XId min_k; // min(k, the wide register's width)
};

std::optional<FibreSides> read_fibre_sides(const EntryRegisters &registers, FibreForm form, bool adjoint) {
  auto fibre = uniform_fibre(registers);
  if (!fibre || fibre->registers.coordinates.form != form || fibre->registers.coordinates.adjoint != adjoint)
    return std::nullopt;
  const auto &data = fibre->registers;
  auto &exact = exact_expressions(registers);
  const math::XId wide = exact_size(registers, data.wideExtents.front());
  const math::XId narrow = exact_size(registers, data.narrowExtents.front());
  const math::XId wide_width = exact.width(wide);
  const math::XId k = data.coordinates.k;
  return FibreSides{.fibre = *std::move(fibre),
                    .zero = exact.number(math::Rational(0)),
                    .wide = wide,
                    .narrow = narrow,
                    .wide_width = wide_width,
                    .narrow_width = exact.width(narrow),
                    .k = k,
                    .min_k = exact.neg(exact.max(exact.neg(k), exact.neg(wide_width)))};
}

std::optional<ProjectionFibreTerms> read_fibre_projection(const EntryRegisters &registers, bool adjoint) {
  auto fibre = uniform_fibre(registers);
  if (!fibre || fibre->registers.coordinates.form != FibreForm::project ||
      fibre->registers.coordinates.adjoint != adjoint)
    return std::nullopt;
  const auto &data = fibre->registers;
  ProjectionFibreTerms sides{.wide = {},
                             .narrow = {},
                             .held = {},
                             .source = {},
                             .coefficient = fibre->coefficient,
                             .multiplicity = fibre->multiplicity};
  for (const RegisterExtent extent : data.wideExtents)
    sides.wide.push_back(extent_range(registers, extent));
  for (const RegisterExtent extent : data.narrowExtents)
    sides.narrow.push_back(extent_range(registers, extent));
  for (const auto &held : data.coordinates.held) {
    std::vector<Index> kept;
    if (held)
      kept.push_back(integer_index(registers, math::Integer(static_cast<std::int64_t>(*held))));
    sides.held.push_back(std::move(kept));
  }
  for (std::size_t narrow = 0; narrow < data.narrowExtents.size(); ++narrow) {
    for (std::size_t wide = 0; wide < data.coordinates.held.size(); ++wide) {
      if (data.coordinates.held[wide] == narrow)
        sides.source.push_back(integer_index(registers, math::Integer(static_cast<std::int64_t>(wide))));
    }
  }
  return sides;
}

} // namespace

std::optional<ShiftFibreTerms> shift_fibre_terms(const EntryRegisters &registers) {
  const auto sides = read_fibre_sides(registers, FibreForm::shift, false);
  if (!sides)
    return std::nullopt;
  const auto &data = sides->fibre.registers;
  auto &exact = exact_expressions(registers);
  return ShiftFibreTerms{
      .narrow_cut = range_cut_where_positive(registers, sides->narrow, data.narrowFlag, sides->narrow_width),
      .wide_cut =
          range_cut_where_positive(registers, sides->wide, data.wideFlag, exact.add(sides->k, sides->narrow_width)),
      .shift = exact_index(registers, sides->k),
      .coefficient = sides->fibre.coefficient,
      .multiplicity = sides->fibre.multiplicity};
}

std::optional<ShiftFibreAdjointTerms> shift_fibre_adjoint_terms(const EntryRegisters &registers) {
  const auto sides = read_fibre_sides(registers, FibreForm::shift, true);
  if (!sides)
    return std::nullopt;
  const auto &data = sides->fibre.registers;
  auto &exact = exact_expressions(registers);
  const math::XId unprepared = exact.max(sides->zero, exact.sub(sides->wide_width, sides->k));
  // Fault `fibres-shift-hadamard-skip`: one of the low qubits is not un-prepared (their width is one short).
  const math::XId lowWidth = compilerFault(CompilerFault::fibres_shift_hadamard_skip)
                                 ? exact.max(sides->zero, exact.sub(sides->min_k, exact.number(math::Rational(1))))
                                 : sides->min_k;
  return ShiftFibreAdjointTerms{.wide = extent_range(registers, data.wideExtents.front()),
                                .narrow_cut =
                                    range_cut_where_positive(registers, sides->narrow, data.narrowFlag, unprepared),
                                .low_width = exact_index(registers, lowWidth),
                                .coefficient = sides->fibre.coefficient,
                                .multiplicity = sides->fibre.multiplicity};
}

std::optional<ModuloFibreTerms> modulo_fibre_terms(const EntryRegisters &registers) {
  const auto sides = read_fibre_sides(registers, FibreForm::low, false);
  if (!sides)
    return std::nullopt;
  const auto &data = sides->fibre.registers;
  auto &exact = exact_expressions(registers);
  return ModuloFibreTerms{
      .narrow = extent_range(registers, data.narrowExtents.front()),
      .wide_cut = range_cut_where_positive(registers, sides->wide, data.wideFlag,
                                           exact.add(sides->k, exact.width(data.coordinates.fibre))),
      .zeros = exact_index(registers, exact.max(sides->zero, exact.sub(sides->k, sides->narrow_width))),
      .fibre = exact_index(registers, data.coordinates.fibre),
      .coefficient = sides->fibre.coefficient,
      .multiplicity = sides->fibre.multiplicity};
}

std::optional<ModuloFibreAdjointTerms> modulo_fibre_adjoint_terms(const EntryRegisters &registers) {
  const auto sides = read_fibre_sides(registers, FibreForm::low, true);
  if (!sides)
    return std::nullopt;
  const auto &data = sides->fibre.registers;
  return ModuloFibreAdjointTerms{.wide = extent_range(registers, data.wideExtents.front()),
                                 .narrow_cut =
                                     range_cut_where_positive(registers, sides->narrow, data.narrowFlag, sides->min_k),
                                 .low_width = exact_index(registers, sides->min_k),
                                 .fibre = exact_index(registers, data.coordinates.fibre),
                                 .coefficient = sides->fibre.coefficient,
                                 .multiplicity = sides->fibre.multiplicity};
}

std::optional<ProjectionFibreTerms> projection_fibre_terms(const EntryRegisters &registers) {
  return read_fibre_projection(registers, false);
}

std::optional<ProjectionFibreTerms> projection_fibre_adjoint_terms(const EntryRegisters &registers) {
  return read_fibre_projection(registers, true);
}

} // namespace marble::declaration
