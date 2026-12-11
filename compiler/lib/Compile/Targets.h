#pragma once

// Reads a compile request against the program (Compile.h): the target sizes and the consts' values, checked against
// the program's domain; the program's names at each target size (ExactExpr.h's Names), in which lowering and the
// per-size costs are evaluated; and the parameters in exponents of the result's size N, in which a polynomial cost is
// polylog in N (the basis of the efficient mark).

#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "Compile/TargetValues.h"
#include "Normalize/Queries.h"
#include "Select/CostModel.h"
#include "marble/compiler/Compile.h"
#include "marble/math/ExactExpr.h"

namespace marble::compile {

struct Given {
  std::vector<std::map<std::string, math::Integer>> targets; // every parameter's value, at each target size
  std::vector<std::pair<std::string, math::Integer>> minima; // each parameter's least target
  std::map<std::string, math::ExprId> consts; // each const's value, a closed number of the dialect's formulas
  select::CostModel cost;
};

// Reads and validates the request: each target names every parameter of the program and only those, each a natural
// number in decimal digits, at least its minimum; a program without parameters has one target size. Each given const
// is one of the program's and an exact number (obligations::parseConst), and every const needs a value, since the costs
// read them; the cost model is one CostModel::parse reads. failure() after a diagnostic at the program.
mlir::FailureOr<Given> readRequest(ProgramOp program, const Request &request);

// The values `given` to consts of `program`, by name: each one of the program's consts and an exact number
// (obligations::parseConst), a closed formula of the dialect's formulas; or why not. A const not given stays a const.
std::expected<std::map<std::string, math::ExprId>, std::string>
readConsts(ProgramOp program, const std::map<std::string, std::string> &given);

// A target's size from its text, a natural number in decimal digits read under `budget`, or why not ("the target
// n = 6/2: a size is a natural number, in decimal digits"). It is the only reader of a target (Entry's cut and
// product, readRequest), so every caller accepts and refuses the same texts.
std::expected<math::Integer, std::string> targetSize(std::string_view name, std::string_view text,
                                                     const math::Budget &budget);

// The compile's target sizes, made once: the program's names at each size (the parameters, the consts as numbers,
// every table's extents there and its entries) and its fixed names (the consts and tables, which one compilation fixes,
// but no parameter: MatchContext::fixed). Every value kept per size is a TargetValues of this set. failure() after a
// diagnostic (a refused size).
mlir::FailureOr<TargetSet> targetSetOf(ProgramOp program, math::ExactExprs &x, normalize::Queries &queries,
                                       const Given &given);

// Checks that every constraint of the program's domain holds at each target size (every size at least 1, every
// power's exponent in a size at least 0; domainConstraints): a target can be outside the domain though at least each
// parameter's minimum, as Range (5 − n) at n = 7. Returns whether the box of the parameters' minima is the domain,
// i.e. every constraint is proved on it. If not, the box holds points outside the domain (Range (n − m) at n = m), so
// a claim that a value grows past every polylog, read off the box, has no witness in the domain, and the existential
// verdicts (bounded and tight "no", α polylog "no", norm grows) are withheld.
// failure() after a diagnostic (a target outside the domain).
mlir::FailureOr<bool> checkDomain(ProgramOp program, math::ExactExprs &x, normalize::Queries &queries,
                                  const TargetSet &targets);

// The parameters in an exponent of the result's size N (Qubits n's n; L in Qubits (2·L·L)): those in which log N grows
// at least linearly, so that a cost polynomial in them is polylog in N.
mlir::FailureOr<std::set<std::string, std::less<>>> logParams(ProgramOp program, normalize::Queries &queries);

// The parameters N is at most polynomial in, or does not read: those in no exponent of N's extents (nor inside any
// other symbol of them), so that a cost growing in one is not polylog in N (ExactExprs::declare_size_params). A
// parameter in an exponent is not one, though logParams may not prove it log-scale (Range (2^p − 1)).
mlir::FailureOr<std::set<std::string, std::less<>>> sizeParams(ProgramOp program, normalize::Queries &queries);

} // namespace marble::compile
