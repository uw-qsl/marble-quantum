#pragma once

// Where a diagnostic at a location is shown: the first file location under it, in the order MLIR's own rendering
// reads (a name's child, a call site's callee then its caller, a fused location's parts in turn); and the use it was
// reached through, the caller of the first call site under it, which the rendering lists as "called from".
//
// A term's origin is the fused location of the origins it was rewritten from, each rule's name on it, so a term many
// rewrites deep has an origin that shares its parts many times over. MLIR's source-manager handler walks such a
// location as a tree, once for each path to a part: work exponential in the depth of the rewriting, on every warning
// and error, and counted by no meter. This walk reads each distinct location once, and the compilation renders its
// diagnostics at the location it finds (Entry/Compilation.h).

#include <cstddef>
#include <optional>

#include "mlir/IR/Location.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace marble {

struct ShownLocation {
  std::optional<mlir::FileLineColLoc> file; // none where no file location is under it
  std::size_t read = 0;                     // the distinct locations read to find it
};

inline ShownLocation shownLocation(mlir::Location at) {
  ShownLocation out;
  llvm::SmallVector<mlir::Location, 16> open{at}; // the next to read last: the parts of one location in their order
  llvm::DenseSet<mlir::Location> seen;
  while (!open.empty()) {
    const mlir::Location next = open.pop_back_val();
    if (!seen.insert(next).second) {
      continue; // read before, with everything under it: no file location there
    }
    ++out.read;
    if (const auto file = llvm::dyn_cast<mlir::FileLineColLoc>(next)) {
      out.file = file;
      return out;
    }
    if (const auto name = llvm::dyn_cast<mlir::NameLoc>(next)) {
      open.push_back(name.getChildLoc());
    } else if (const auto call = llvm::dyn_cast<mlir::CallSiteLoc>(next)) {
      open.push_back(call.getCaller());
      open.push_back(call.getCallee());
    } else if (const auto opaque = llvm::dyn_cast<mlir::OpaqueLoc>(next)) {
      open.push_back(opaque.getFallbackLocation());
    } else if (const auto fused = llvm::dyn_cast<mlir::FusedLoc>(next)) {
      for (const mlir::Location part : llvm::reverse(fused.getLocations())) {
        open.push_back(part);
      }
    }
  }
  return out;
}

// The caller of the first call site under `at`, through names and fused locations, each distinct location read once:
// where a definition's use is recorded, the use; none where no call site is under it.
inline std::optional<mlir::Location> callerOf(mlir::Location at) {
  llvm::SmallVector<mlir::Location, 16> open{at};
  llvm::DenseSet<mlir::Location> seen;
  while (!open.empty()) {
    const mlir::Location next = open.pop_back_val();
    if (!seen.insert(next).second) {
      continue;
    }
    if (const auto call = llvm::dyn_cast<mlir::CallSiteLoc>(next)) {
      return call.getCaller();
    }
    if (const auto name = llvm::dyn_cast<mlir::NameLoc>(next)) {
      open.push_back(name.getChildLoc());
    } else if (const auto fused = llvm::dyn_cast<mlir::FusedLoc>(next)) {
      for (const mlir::Location part : llvm::reverse(fused.getLocations())) {
        open.push_back(part);
      }
    }
  }
  return std::nullopt;
}

} // namespace marble
