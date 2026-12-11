#pragma once

// The names of the files a compilation writes (CompileResult::files and the report's `file` and `unitaryFile`): one
// naming, read by every entry point, so that each circuit has a file of its own. Internal to lib/Entry.

#include <optional>
#include <string>
#include <vector>

#include "marble/compiler/Report.h"

namespace marble::compiler::detail {

// A circuit's two files: the circuit's (counted) and, beside it, its unitary file.
struct CircuitFiles {
  std::string circuit;
  std::string unitary;
};

// Each circuit's files, one entry per report circuit: its target's name and its own part, none for the least α (or
// both headlines), `.cost` for the second headline (the least α·cost, costHeadline), `.frontier-k` for a frontier
// result's circuit (marked `frontier k`, CompileRequest::frontier); where an earlier circuit of the target already has
// that part (two frontier results published as one, so marked alike), the count of those before it too
// (`n=3.frontier-2-2.qasm`). Every circuit's names are its own (a refused circuit's too, though no file is written
// for it). None for a circuit of a target the report does not list.
std::vector<std::optional<CircuitFiles>> circuitFiles(const Report &report);

} // namespace marble::compiler::detail
