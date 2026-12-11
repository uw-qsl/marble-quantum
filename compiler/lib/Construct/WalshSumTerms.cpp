#include "Construct/WalshSumTerms.h"

#include <algorithm>

#include "Construct/WalshSumPlan.h"
#include "marble/Support/Check.h"

namespace marble::declaration {
namespace {

std::vector<math::XId> weights_of(math::ExactExprs &exact, llvm::ArrayRef<SignProduct> groups) {
  std::vector<math::XId> weights;
  for (const SignProduct &group : groups)
    weights.push_back(sign_product_weight(exact, group));
  return weights;
}

} // namespace

namespace {

// At x = 0 every sign is +1; at the last x of a full register every sign is -1. A reading's subnormalization is reached
// where every form reaches its largest magnitude there and the groups' coefficients have one sign: a form
// c0 + u * (...) has c0 at least 0 (SignProducts.h), so it is largest where the signs agree with u's. The first
// reading whose subnormalization is reached gives sigma_1.
MatrixFacts entry_facts(const EntryRegisters &registers, math::ExactExprs &exact,
                        llvm::ArrayRef<std::vector<SignProduct>> readings, math::XId coefficient, bool full) {
  const auto entryMagnitude = [&](llvm::ArrayRef<SignProduct> groups, bool allBitsOne) {
    std::vector<math::XId> terms;
    for (const auto &group : groups) {
      std::vector<math::XId> factors{group.coef, group.extent};
      for (const auto &form : group.forms) {
        const auto swing = exact.mul(form.u, sign_window_mass(exact, form));
        factors.push_back(allBitsOne ? exact.sub(form.c0, swing) : exact.add(form.c0, swing));
      }
      terms.push_back(exact.mul(factors));
    }
    return exact.abs(exact.mul(coefficient, exact.add(terms)));
  };
  const auto sign = [&](math::XId value) -> std::optional<int> {
    const auto &node = exact.node(value);
    return node.op == math::XOp::number ? std::optional(node.number.sign()) : std::nullopt;
  };
  const auto attains = [&](llvm::ArrayRef<SignProduct> groups, bool allBitsOne) {
    std::optional<int> groupSign;
    for (const auto &group : groups) {
      const auto coefficientSign = sign(group.coef);
      if (!coefficientSign || (groupSign && *coefficientSign != 0 && *groupSign != *coefficientSign))
        return false;
      if (*coefficientSign != 0)
        groupSign = coefficientSign;
      if (!std::ranges::all_of(group.forms, [&](const SignWindow &form) {
            const auto slopeSign = sign(form.u);
            return slopeSign && (allBitsOne ? *slopeSign <= 0 : *slopeSign >= 0);
          }))
        return false;
    }
    return true;
  };
  const auto reached = [&](llvm::ArrayRef<SignProduct> groups) {
    return attains(groups, false) || (full && attains(groups, true));
  };
  MatrixFacts facts{.largest_singular_value_is_subnormalization = reached(readings.front()) ? 1 : 0,
                    .isometry = 0,
                    .coisometry = 0,
                    .largest_singular_value = {},
                    .row_sum = {},
                    .column_sum = {},
                    .first_diagonal_entry_magnitude = {},
                    .last_diagonal_entry_magnitude = {}};
  for (const auto &groups : readings) {
    if (reached(groups)) {
      facts.largest_singular_value.push_back(
          exact_number(registers, exact.mul(exact.abs(coefficient), exact.add(weights_of(exact, groups)))));
      break;
    }
  }
  facts.first_diagonal_entry_magnitude.push_back(exact_number(registers, entryMagnitude(readings.front(), false)));
  if (full)
    facts.last_diagonal_entry_magnitude.push_back(exact_number(registers, entryMagnitude(readings.front(), true)));
  return facts;
}

} // namespace

std::optional<WalshSumTerms> walsh_sum_terms(const EntryRegisters &registers) {
  return read_diagonal_entry_as<WalshSumTerms>(
      registers, [&](const DiagonalEntry &entry) -> mlir::FailureOr<std::optional<WalshSumTerms>> {
        if (entry.reads_family_indices() || entry.varying_factors().empty())
          return std::optional<WalshSumTerms>{};
        MARBLE_CHECK(body, entry.varying_product());
        MARBLE_CHECK(closedFactor, entry.closed_coefficient());
        MARBLE_CHECK(readings, entry.sign_product_groupings(*body));
        if (readings->empty())
          return std::optional<WalshSumTerms>{};
        auto &exact = entry.exact();
        MARBLE_CHECK(extents, entry.extents());
        WalshSumTerms terms{.scale = exact_number(registers, exact.scalar(*closedFactor)),
                            .readings = {},
                            .facts = entry_facts(registers, exact, *readings, exact.scalar(*closedFactor),
                                                 entry.fills_binary_register(extents->front()))};
        for (const auto &groups : *readings) {
          WalshReading reading{.weight = exact_number(registers, exact.add(weights_of(exact, groups))), .groups = {}};
          for (const SignProduct &group : groups) {
            WalshGroup written{.extent = exact_number(registers, group.extent),
                               .amplitude = exact_number(registers, exact.sqrt(sign_product_weight(exact, group))),
                               .phase = std::nullopt,
                               .windows = {}};
            if (const auto turn = sign_product_phase(exact, group))
              written.phase.emplace(exact_number(registers, *turn));
            for (const SignWindow &form : group.forms) {
              const auto slot = sign_window_slot(exact, form);
              written.windows.push_back(WalshWindow{
                  .start = exact_number(registers, form.pos.start),
                  .step = exact_number(registers, form.pos.step),
                  .modulus = form.pos.modulus ? std::optional(Formula(exact_number(registers, *form.pos.modulus)))
                                              : std::nullopt,
                  .n = exact_number(registers, form.n),
                  .doubling = form.doubling,
                  .headed = slot.headed,
                  .theta = exact_number(registers, slot.theta),
                  .turn = slot.phase ? std::optional(Formula(exact_number(registers, *slot.phase))) : std::nullopt});
            }
            reading.groups.push_back(std::move(written));
          }
          terms.readings.push_back(std::move(reading));
        }
        return std::optional(std::move(terms));
      });
}

} // namespace marble::declaration
