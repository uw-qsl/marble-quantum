// The pieces check: each comprehension a normal form reaches is one of the pieces (a diagonal, a map, or one read
// through bare axes), or a remark says which side condition kept index-map extraction from it.

#include "marble/Support/Check.h"
#include <string>

#include "OneRule.h"
#include "RuleReads.h"

namespace marble::normalize {
namespace {

// A comprehension classified: a piece, or a remark with what kept index-map extraction from it, or an error for one
// that nothing explains (checkPieces).
mlir::LogicalResult piece(Queries &queries, const Term &comp, TermId t, const Env &env) {
  mlir::FailureOr<bool> diagonal = queries.isDiagonal(comp, env);
  MARBLE_CHECK(map, mlir::succeeded(diagonal) ? queries.isMap(comp, env) : mlir::FailureOr<bool>());
  if (*diagonal || *map) {
    return mlir::success();
  }
  mlir::FailureOr<math::ExprId> body = partsAsRead(queries, comp, env); // as index-map extraction reads them
  MARBLE_CHECK_OK(body);
  std::string unranged;  // a side's parts with no extent where one is not bare: why index-map extraction did not
  bool explained = true; // apply (its match: some part not bare, and every part's range known, its width a size)
  for (const math::Reading side : {math::Reading::row_only, math::Reading::column_only}) {
    MARBLE_CHECK(parts, indexParts(queries, comp, env, *body, side));
    bool some = false;
    std::string missing;
    for (const IndexPart &part : *parts) {
      some = some || !part.bare;
      if (part.found.exprs.empty()) {
        missing += std::string(missing.empty() ? "" : ", and ") + "the range of " +
                   math::text(queries.formulas(), part.expr) +
                   (part.found.hasRange() ? ", whose width is not a size" : ", which range analysis does not know");
      }
    }
    if (some && missing.empty()) {
      explained = false;
    } else if (some) {
      unranged += (unranged.empty() ? "" : ", and ") + missing;
    }
  }
  if (unranged.empty() && explained) {
    return mlir::success(); // read through bare axes only
  }
  if (!explained) {
    return mlir::emitError(queries.terms().origin(t))
           << "has " << described(queries, comp)
           << " that is none of the normal-form pieces, though index-map extraction's side conditions hold";
  }
  mlir::emitRemark(queries.terms().origin(t))
      << described(queries, comp) << " is none of the normal-form pieces: index-map extraction needs " << unranged;
  return mlir::success();
}

} // namespace

mlir::LogicalResult checkPieces(ProgramOp program) {
  return onResult(program, /*innerSumProduct=*/true, [](Queries &queries, TermId root, ReturnOp) {
    return eachTerm(queries.terms(), root, {}, [&](const Term &term, TermId t, const Env &env) {
      return term.kind == Kind::comp ? piece(queries, term, t, env) : mlir::success();
    });
  });
}

} // namespace marble::normalize
