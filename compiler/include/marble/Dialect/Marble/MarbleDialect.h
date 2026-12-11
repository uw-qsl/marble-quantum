#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "mlir/IR/Dialect.h"

#include "marble/math/Context.h"
#include "marble/math/Domain.h"
#include "marble/math/Error.h"
#include "marble/math/ExactExpr.h"
#include "marble/math/Formula.h"

#include "marble/Dialect/Marble/MarbleDialect.h.inc"

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace marble {

// Adds the marble dialect to `registry`. The only way the dialect is registered: never statically.
void registerMarbleDialect(mlir::DialectRegistry &registry);

// Sets the domain and budget when the marble dialect is loaded, before anything is parsed.
void registerMarbleDomain(mlir::DialectRegistry &registry, math::Domain domain, math::Budget budget = {});

} // namespace marble
