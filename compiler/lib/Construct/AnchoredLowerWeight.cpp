// The weight of an anchored family at a target, lowered (IndexedOperatorRegisters.h, AnchoredWeight.h): the table of
// √|w| over the indices' joint register, and the sign pass.

#include "marble/Support/Check.h"
#include <algorithm>
#include <format>
#include <string>

#include "Construct/IndexedOperatorRegisters.h"
#include "Construct/Registers.h"

namespace marble::construct {

using circuit::Control;

mlir::FailureOr<WeightTables> IndexedOperatorRegisters::weightTables() {
  const IndexWeight &w = *data_.weight;
  std::uint64_t bits = 0;
  std::vector<std::uint64_t> offset;
  offset.reserve(index_.size());
  for (const auto &reg : index_) {
    offset.push_back(bits);
    bits += reg.size();
  }
  const auto allowed = lx_.queries.context().budget().construction_plan_size;
  constexpr std::uint64_t widest = 62; // a code of the table's entries in a 64-bit word, its count one bit more
  if (bits > widest) {
    return lx_.declineOrReportFault("preparing an anchored family's weights", "cannot prepare an anchored family",
                                    math::over_resource("compiler.weight-table-width", "register width", bits, widest,
                                                        "the weight's table exceeds its fixed register width",
                                                        std::nullopt,
                                                        math::BudgetRemedy{.kind = math::BudgetRemedy::Kind::fixed,
                                                                           .limit = "register width",
                                                                           .need = std::to_string(bits),
                                                                           .maximum = widest})
                                        .error());
  }
  const std::string_view plan = math::knobName(math::Knob::construction_plan_size);
  const std::uint64_t codes = std::uint64_t{1} << bits;
  if (codes > allowed) {
    return lx_.declineOrReportFault("preparing an anchored family's weights", "cannot prepare an anchored family",
                                    math::over_resource("compiler.weight-table-size", plan, codes, allowed,
                                                        std::format("the weight's table exceeds {}", plan))
                                        .error());
  }
  std::uint64_t tuples = 1;
  for (const auto extent : extents_) {
    tuples *= extent; // the stored tuples fit in the codes
  }
  // The padded amplitudes are initialized once, and each stored tuple's code uses its index components.
  const auto work = math::SaturatingCount(codes) + math::SaturatingCount(tuples) * (index_.size() + 1);
  if (const auto charged = x_.context().spend_ops(work, "preparing an anchored family's weight table"); !charged) {
    return lx_.declineOrReportFault("preparing an anchored family's weights", "cannot prepare an anchored family",
                                    charged.error());
  }
  WeightTables out{.amplitudes = std::vector(codes, x_.number(math::Rational(0))),
                   .negative = std::vector<bool>(tuples, false)};
  std::vector<std::uint64_t> at(index_.size());
  for (std::uint64_t p = 0; p < tuples; ++p) {
    std::uint64_t rest = p;
    std::uint64_t code = 0;
    for (std::size_t v = index_.size(); v-- > 0;) {
      at[v] = rest % extents_[v];
      rest /= extents_[v];
      code |= at[v] << offset[v];
    }
    MARBLE_CHECK(value, weightAt(lx_, w, at));
    MARBLE_CHECK(amplitude, valueAt(lx_, x_.sqrt(x_.abs(*value)), "an anchored family's weight"));
    out.amplitudes[code] = *amplitude;
    const math::Truth below = x_.less(*value, x_.number(math::Rational(0)));
    if (below == math::Truth::unknown) {
      if (const auto &cut = x_.context().meter_refusal()) {
        return lx_.declineOrReportFault("preparing an anchored family's weights", "cannot prepare an anchored family",
                                        *cut);
      }
      return lx_.reportInternalError("lowering an anchored family's weights",
                                     std::format("The sign of the weight {} must be decided", x_.text(*value)));
    }
    out.negative[p] = below == math::Truth::yes;
  }
  return out;
}

void IndexedOperatorRegisters::signPass(const WeightTables &tables) {
  if (std::ranges::none_of(tables.negative, [](bool below) { return below; })) {
    return; // every weight is nonnegative: the pass would write nothing
  }
  std::vector<circuit::Digit> digits;
  digits.reserve(index_.size());
  for (std::size_t v = 0; v < index_.size(); ++v) {
    digits.push_back(circuit::Digit{.reg = index_[v], .extent = extents_[v]});
  }
  circuit::iterate(b_, digits, Control{.qubit = root_, .value = true}, [&](std::uint64_t p, Control flag) {
    if (tables.negative[p]) {
      b_.gphase(x_.pi(), {flag});
    }
  });
}

} // namespace marble::construct
