#pragma once

#include "Normalize/Declarations/LegacyRule.h"

namespace marble::normalize::testing {

std::optional<std::vector<TermId>> generatedTerms(Build &build, MatrixType type, const declaration::Matrix &pattern);
std::optional<std::vector<TermId>> adversarialEntryTerms(Build &build, MatrixType type, bool symbolic);
void exerciseDeclaredConditions(Build &build, MatrixType type, const declaration::Matrix &pattern);

} // namespace marble::normalize::testing
