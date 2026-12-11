#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <string>
#include <string_view>
#include <variant>

namespace marble::math {

inline constexpr auto kLargestTableWidth = static_cast<unsigned>(std::numeric_limits<std::int64_t>::digits - 1);

// Each row declares a field and the metadata used by the compilation interfaces. The maximum bounds
// values supplied through those interfaces. C++ can set an allowance directly for an internal computation.
#define MARBLE_KNOBS(KNOB)                                                                                             \
  KNOB(compilation_steps, std::uint64_t, 10'000'000, 1ULL << 62U, "steps", "The compilation is refused.")              \
  KNOB(attempt_steps, std::uint64_t, 5'000'000, 1ULL << 62U, "steps", "The attempt is reported unfinished.")           \
  KNOB(decision_steps, std::uint64_t, 5'000'000, 1ULL << 62U, "steps", "The decision answers unknown.")                \
  KNOB(certificate_steps_per_size, std::uint64_t, 10'000'000, 1ULL << 62U, "steps", "The certificate is cut short.")   \
  KNOB(value_size, std::uint64_t, 100'000, 1ULL << 48U, "nodes", "The exact value is refused.")                        \
  KNOB(number_bits, std::uint64_t, 1ULL << 24U, 1ULL << 48U, "bits",                                                   \
       "The number is refused or kept as an exact power.")                                                             \
  KNOB(decider_degree, std::uint32_t, 4'096, (1ULL << 32U) - 1, "degree", "The question is refused.")                  \
  KNOB(text_size, std::uint64_t, 100'000, 1ULL << 48U, "nodes", "The formula text is refused.")                        \
  KNOB(unfolded_program_size, std::uint64_t, 100'000, 1ULL << 48U, "operations",                                       \
       "The program is refused before unfolding.")                                                                     \
  KNOB(exploration_nodes, std::uint64_t, 1'000'000, 1ULL << 48U, "nodes", "Exploration stops early.")                  \
  KNOB(construction_plan_size, std::uint64_t, 100'000, 1ULL << 48U, "entries", "The construction plan is declined.")   \
  KNOB(largest_table, std::uint64_t, 256, 1ULL << kLargestTableWidth, "values", "The table construction is declined.") \
  KNOB(candidates_per_class, std::uint64_t, 64, 1ULL << 48U, "candidates",                                             \
       "The class's set of candidates is thinned.")                                                                    \
  KNOB(certificate_bounds_per_class, std::uint64_t, 64, 1ULL << 48U, "bounds", "The weakest bounds are dropped.")      \
  KNOB(circuit_gates, std::uint64_t, 1ULL << 20U, 1ULL << 48U, "gates",                                                \
       "The next result on the headline's ladder that fits is written; where none fits, no circuit is written at the " \
       "size.")                                                                                                        \
  KNOB(stencil_span, std::uint32_t, 4'096, (1ULL << 32U) - 1, "offsets", "The stencil is declined.")                   \
  KNOB(stencil_polynomial_terms, std::uint64_t, 100'000, 1ULL << 48U, "terms", "The class's symbol is declined.")      \
  KNOB(class_matrix_cache_entries, std::uint64_t, 100'000, 1ULL << 48U, "entries", "The cache is cleared.")            \
  KNOB(closed_sum_degree, std::uint32_t, 4'096, (1ULL << 32U) - 1, "degree", "The closed form of a sum is declined.")  \
  KNOB(phase_count_gates, std::uint64_t, 1ULL << 20U, 1ULL << 48U, "phase gates", "The count uses an upper bound.")

struct Budget {
#define MARBLE_BUDGET_MEMBER(field, type, initial, maximum, unit, outcome) type field = initial;
  MARBLE_KNOBS(MARBLE_BUDGET_MEMBER)
#undef MARBLE_BUDGET_MEMBER

  // Relative precision of numeric bounds, given by 2^(-tau).
  std::uint64_t tau = 32;
};

enum class Knob : std::uint8_t {
#define MARBLE_KNOB_ENUM(field, type, initial, maximum, unit, outcome) field,
  MARBLE_KNOBS(MARBLE_KNOB_ENUM)
#undef MARBLE_KNOB_ENUM
};

struct BudgetKnob {
  const char *name;
  std::variant<std::uint64_t Budget::*, std::uint32_t Budget::*> member;
  std::uint64_t initial;
  std::uint64_t maximum;
  std::string_view unit;
  std::string_view outcome;

  [[nodiscard]] constexpr std::uint64_t value(const Budget &budget) const {
    return std::visit([&](auto field) -> std::uint64_t { return budget.*field; }, member);
  }
};

inline constexpr std::array budgetKnobs = {
#define MARBLE_KNOB_ROW(field, type, initial, maximum, unit, outcome)                                                  \
  BudgetKnob{#field, &Budget::field, initial, maximum, unit, outcome},
    MARBLE_KNOBS(MARBLE_KNOB_ROW)
#undef MARBLE_KNOB_ROW
};

#undef MARBLE_KNOBS

[[nodiscard]] constexpr const BudgetKnob &knob(Knob id) { return budgetKnobs[static_cast<std::size_t>(id)]; }
[[nodiscard]] constexpr std::string_view knobName(Knob id) { return knob(id).name; }
[[nodiscard]] const BudgetKnob *find_budget_knob(std::string_view name);
// The diagnostic for a formerly adjustable budget, empty for any other name.
std::string removed_budget_option(std::string_view name);

// The shared entry point for a user-supplied decimal value. A refusal leaves the budget as it was.
[[nodiscard]] std::expected<void, std::string> set_budget_knob(Budget &budget, const BudgetKnob &field,
                                                               std::string_view text);

} // namespace marble::math
