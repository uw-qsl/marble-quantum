#pragma once

#include "Normalize/Rule.h"

namespace marble::normalize {

// Whether an axis is a row or column coordinate of this comprehension.
bool isComprehensionAxis(const Term &entry, const math::Axis &axis);

// The right side of index-map extraction and image extraction.
mlir::FailureOr<TermId> buildIndexMap(Build &build, const Redex &redex, const Env &env);

// Rename a free index while preserving the scope of every nested binder.
mlir::FailureOr<math::ExprId> renamed(Build &build, math::ExprId value, const std::string &from, const std::string &to);

} // namespace marble::normalize
