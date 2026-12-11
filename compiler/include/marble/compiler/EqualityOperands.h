#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace marble::compiler {

// Equality admits Index operands, including Index tuples. Each representation supplies
// its contextual type and, for a fraction, the literal factor that clears its denominator.
inline constexpr std::string_view promotionRule = "a Value never becomes an Index or a Bool (the promotion rule)";
// The names (math::name) of the operations whose result is an Index when their operands are (FormulaOps.def): a
// Value result of one, read as an Index where its numeric operands are Indices.
std::vector<std::string_view> indexPreservingOperations();
std::optional<std::string> equalityOperandError(bool isIndex, bool left, std::string_view denominator);

} // namespace marble::compiler
