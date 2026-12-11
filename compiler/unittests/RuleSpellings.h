#pragma once

#include "Normalize/Build.h"

namespace marble::normalize::testing {

enum class Spelling : std::uint8_t { operandOrder, doubleNegation, arithmeticComplement, deMorgan, definition };
mlir::FailureOr<TermId> spell(Build &build, TermId subject, Spelling spelling);

} // namespace marble::normalize::testing
