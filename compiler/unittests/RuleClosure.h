#pragma once

#include "Saturate/Seed.h"

namespace marble::compile::testing {

std::vector<std::vector<std::string>> membersOf(const saturate::Seeded &seed);
std::vector<std::string> frontierOf(saturate::Seeded &seed, int exponent);
void checkGeneratedPriorities(ProgramOp program, std::string_view rule, bool onePass);
void checkGeneratedClosure(ProgramOp program, std::string_view rule);

} // namespace marble::compile::testing
