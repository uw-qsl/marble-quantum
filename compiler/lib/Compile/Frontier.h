#pragma once

// Turns selection's outcome into the report's results (Report.h): every point of the root's frontier, the two
// headlines first, each with its realization, its costs as expressions and at each target size, its verdicts
// (efficient, α polylog) and the fallback pieces that block it. Also the warnings that say where a result is weaker
// than it looks: fallbacks, unfinished selection attempts, undecided decisions and pieces that are the zero matrix.

#include "Saturate/Seed.h"
#include "Select/Selection.h"
#include "marble/compiler/Report.h"

namespace marble::compile {

// Significant digits of the decimal shown beside α's exact value, in the results and in the realization's text.
inline constexpr int kAlphaDigits = 10;

// The realization as text: each leaf by its construction and form, joined by the combinators. Past Budget::text_size
// nodes, a part shared by several parents is written once as #k=(…) and then as #k, so heavy sharing stays short:
// X_{k+1} = X_k + 2·X_k has 2^depth leaves as a tree, with depth parts shared.
std::string describe(const select::Realization &p, math::ExactExprs &x);
// A scalar recovered from a comprehension belongs to its emitted phase, while the comprehension keeps its
// position among tied candidates.
std::string describeForOrder(const select::Realization &p, math::ExactExprs &x);
// The constructions and combinators the realization uses, each once, in order of first use (ResultReport::parts).
std::vector<std::string> partsOf(const select::Realization &p);

// Fills report.frontier, the two headlines first and marked; warns where a headline's order is not proved, and of each
// fallback a headline uses, also as a diagnostic at its piece (an error under `strict`). Returns true when one is an
// error, failure() after a diagnostic.
mlir::FailureOr<bool> reportFrontier(select::Selector &selector, const select::Selector::Headlines &headlines,
                                     const std::set<std::string, std::less<>> &logParams, bool boxIsDomain,
                                     math::ExactExprs &x, const normalize::Terms &terms, bool strict,
                                     compiler::Report &report,
                                     llvm::ArrayRef<const select::Realization *> writtenResults,
                                     llvm::MutableArrayRef<std::optional<math::XId>> lowerBounds = {});

// Warns (warning[selection]) for each class thinned past Budget::candidates_per_class and for candidates cut at their
// limit. The warning identifies the budget to raise. Errors under `strict`; returns whether one was raised.
bool reportSelectionStops(const saturate::Seeded &seeded, const select::Selector &selector,
                          const normalize::Terms &terms, bool strict, compiler::Report &report);

// Warns (warning[`code`]) that `count` exact decisions in a phase (`where`, e.g. "in selection") hit their limit
// (math::ScopeKind::decision) and were left undecided, and what that means (`consequence`). Errors
// under `strict`; returns whether one was raised.
bool reportUndecided(std::uint64_t count, std::string_view where, std::string_view code, std::string_view consequence,
                     const normalize::Terms &terms, bool strict, compiler::Report &report);

// Warns (warning[zero-matrix]) once for each headline piece that exploration decided is the zero matrix
// (Saturate/ZeroClasses.h), also as a diagnostic at the piece (an error under `strict`); returns true when one is an
// error. The realization is kept as selected: the LCU of its summands is still an encoding of 0 at a finite α.
bool reportZero(const saturate::Seeded &seeded, const select::Selector::Headlines &headlines, math::ExactExprs &x,
                const normalize::Terms &terms, bool strict, compiler::Report &report);

} // namespace marble::compile
