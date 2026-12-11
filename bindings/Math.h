#pragma once

// The submodule marble_quantum._native.math, bound in parts, one per source file. nanobind converts a default argument
// when its function is defined, so each type is bound before the functions whose defaults use it.

#include <nanobind/nanobind.h>

namespace marble::bindings {

void bind_numbers(nanobind::module_ &m);       // MathNumbers.cpp: Integer, Rational, the denotation, Error, Budget
void bind_poly(nanobind::module_ &m);          // MathPoly.cpp: Poly, Domain, Tri, Sign, the decider; and the Context
void bind_context(const nanobind::module_ &m); // MathContext.cpp: Context
void bind_formula(nanobind::module_ &m); // MathFormula.cpp: Formula, declarations, canonical forms, views, intervals

void bind_exact_expressions(nanobind::module_ &m);

} // namespace marble::bindings
