// The map with fibres' reading: the exact register sizes, the checks each orientation writes (FibresConstruction.h).

#include "marble/Support/Check.h"
#include <array>

#include "Construct/Fibres.h"
#include "Construct/RegisterPlanTerms.h"
#include "Construct/Registers.h"
#include "Construct/Uniform.h"
#include "Select/Combinators.h"

namespace marble::construct {

using marble::declaration::FibreForm;
using math::XId;

} // namespace marble::construct

namespace marble::declaration {

using math::XId;

std::optional<UniformFibre> uniform_fibre(const EntryRegisters &registers) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto matched = detail::readRegisterEntry(registers, scaled_coordinate_equalities(), construct::readFibres);
  if (!matched)
    return std::nullopt;
  auto &match = reading.context;
  auto &exact = match.exact;
  const auto &coordinates = matched->coordinates;
  auto &queries = match.queries;
  auto wide = queries.extents(coordinates.wide);
  auto narrow = queries.extents(coordinates.narrow);
  const auto rows = select::widthOf(exact, queries, reading.entry.type.getRows());
  const auto columns = select::widthOf(exact, queries, reading.entry.type.getCols());
  const auto coefficient = match.build.product(matched->constants);
  if (mlir::failed(wide) || mlir::failed(narrow) || mlir::failed(rows) || mlir::failed(columns) ||
      mlir::failed(coefficient)) {
    reading.recordFailure();
    return std::nullopt;
  }
  using math::Rational;
  const XId zero = exact.number(Rational(0));
  const XId one = exact.number(Rational(1));
  XId wideFlag = zero;
  XId narrowFlag = zero;
  XId multiplicity = coordinates.fibre;
  if (coordinates.form == FibreForm::project) {
    for (const auto &[held, extent] : llvm::zip_equal(coordinates.held, *wide)) {
      if (!held)
        multiplicity = exact.mul(multiplicity, exact.size(extent));
    }
  } else {
    const XId wideSize = exact.size(wide->front());
    const XId narrowSize = exact.size(narrow->front());
    const XId two = exact.number(Rational(2));
    const XId block = exact.pow(two, coordinates.k);
    if (coordinates.form == FibreForm::shift) {
      multiplicity = block;
      const XId past = exact.positive(exact.sub(wideSize, exact.mul(narrowSize, block)));
      narrowFlag = past;
      if (!coordinates.adjoint) {
        const XId padded = exact.positive(exact.sub(exact.popcount(narrowSize), one));
        narrowFlag = exact.mul(padded, past);
        wideFlag =
            exact.positive(exact.sub(exact.pow(two, exact.add(exact.width(narrowSize), coordinates.k)), wideSize));
      }
    } else if (coordinates.adjoint) {
      narrowFlag =
          exact.mul(exact.positive(exact.sub(block, narrowSize)), exact.positive(exact.sub(wideSize, narrowSize)));
    } else {
      wideFlag = exact.positive(exact.sub(exact.mul(coordinates.fibre, block), wideSize));
    }
  }
  return UniformFibre{.coefficient =
                          detail::RegisterTermAccess::formula(reading.exact_number(exact.scalar(*coefficient))),
                      .multiplicity = detail::RegisterTermAccess::formula(reading.exact_number(multiplicity)),
                      .registers = {.coordinates = std::move(matched->coordinates),
                                    .wideExtents = *std::move(wide),
                                    .narrowExtents = *std::move(narrow),
                                    .rowWidth = *rows,
                                    .columnWidth = *columns,
                                    .wideFlag = wideFlag,
                                    .narrowFlag = narrowFlag}};
}

} // namespace marble::declaration
