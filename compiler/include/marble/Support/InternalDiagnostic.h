#pragma once

#include <span>
#include <string_view>

#include "marble/math/Error.h"
#include "mlir/IR/Diagnostics.h"

namespace marble::math {
struct Names;
}

namespace marble {

// Report a failed compiler check at its originating operation. A stage before selection has no cost model or target.
// Only an error of the implementation (math::implementation_fault) is reported as the compiler's fault; any other (a
// budget's refusal, an undecided answer, a rejected request) is emitted as the plain error it is, its advice in its
// message, so that the optional scope around it can absorb it as it absorbs every refusal.
mlir::LogicalResult reportInternalError(mlir::Location where, std::string_view stage, const math::Error &error,
                                        std::string_view model = {}, std::span<const math::Names> targets = {},
                                        std::string_view prefix = {});

// Retain the operation's diagnostic prefix for ordinary errors.
mlir::LogicalResult reportInternalError(mlir::Operation *op, std::string_view stage, const math::Error &error,
                                        std::string_view prefix = {});

// Report a fault of a header's own text at `where`, as its plain message: a construct the matcher does not read, say.
// Marked as the compiler's fault, as reportInternalError's diagnostics are (isCompilerFault), so that no optional scope
// keeps it as an attempt's decline: a header that cannot be read fails loudly, never silently does not apply.
mlir::LogicalResult reportHeaderFault(mlir::Location where, std::string_view message);

// True for a diagnostic emitted by reportInternalError or reportHeaderFault, even inside a scope that exhausted its
// budget.
bool isCompilerFault(mlir::Diagnostic &diagnostic);

} // namespace marble
