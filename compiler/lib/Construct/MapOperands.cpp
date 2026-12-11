// The arguments of a step's node told apart, and the registers a step adds (MapStepReader.h).

#include "Construct/MapStepReader.h"
#include "marble/Support/Check.h"

#include <ranges>

#include "marble/math/Canonical.h"
#include "marble/math/FormulaWalk.h"

namespace marble::construct {

using math::ExprId;
using math::FormulaOp;

namespace {

// Whether e reads a table (an index table's lookup or a scalar one) anywhere.
bool readsTable(const math::Formulas &formulas, ExprId e) {
  return math::anySubformula(formulas, e, [](const math::Formula &f) {
    return f.op == FormulaOp::lookup || f.op == FormulaOp::scalar_lookup ? math::AtSubformula::found
                                                                         : math::AtSubformula::readArguments;
  });
}

} // namespace

// The register `term` reads, nullopt where it is not a component of the column or a family's index: read directly,
// through a table (T[z]), or through any other function of it alone that reads no table (z·z: its values tabulated
// where the register's extent is a number, MapRegister.cpp); anything else is no step here.
mlir::FailureOr<std::optional<Operand>> StepReader::operandOf(ExprId term) {
  const math::Formula &f = math::node(formulas_, term);
  Operand out;
  ExprId at = term;
  if (f.op == FormulaOp::lookup && f.args.size() == 1) {
    out.read = term;
    at = f.args[0];
  } else if (f.op != FormulaOp::variable) {
    std::optional<std::vector<math::Axis>> axes = cx_.queries.reads(comp_, env_, term);
    if (!axes) {
      return mlir::failure();
    }
    if (axes->size() != 1 || readsTable(formulas_, term)) {
      return std::optional<Operand>();
    }
    MARBLE_CHECK(variable, cx_.build.variable(axes->front().name, axes->front().path));
    out.read = term;
    at = *variable;
  }
  const math::Formula &v = math::node(formulas_, at);
  if (v.op != FormulaOp::variable || v.bound != 0 || v.path.size() > 1) {
    return std::optional<Operand>();
  }
  out.component = v.path.empty() ? 0 : v.path.front() - 1;
  out.term = at;
  if (v.name == comp_.col) {
    return std::optional(out);
  }
  const auto family =
      std::ranges::find_if(std::views::reverse(env_), [&](const normalize::Family &g) { return g.name == v.name; });
  if (family == env_.rend() || v.name == comp_.row) {
    return std::optional<Operand>();
  }
  out.family = true;
  out.name = v.name;
  return std::optional(out);
}

// The arguments told apart; nullopt unless exactly one reads the track's variable and the rest read nothing, but for
// at most one that is a register.
mlir::FailureOr<std::optional<Split>> StepReader::open(llvm::ArrayRef<ExprId> args) {
  Split out;
  std::optional<ExprId> operand;
  for (const ExprId a : args) {
    std::optional<std::vector<math::Axis>> axes = cx_.queries.reads(comp_, env_, a);
    if (!axes) {
      return mlir::failure();
    }
    if (math::sort(formulas_, a) != math::Sort::index) {
      return std::optional<Split>();
    }
    if (axes->empty()) {
      out.closed.push_back(a);
    } else if (std::ranges::find(*axes, track_) != axes->end()) {
      if (operand.has_value()) {
        return std::optional<Split>();
      }
      operand = a;
    } else {
      std::optional<std::optional<Operand>> reg = operandOf(a);
      if (!reg) {
        return mlir::failure();
      }
      if (!reg->has_value() || out.reg.has_value()) {
        return std::optional<Split>();
      }
      out.reg = **reg;
    }
  }
  if (!operand.has_value()) {
    return std::optional<Split>();
  }
  out.operand = *operand;
  return std::optional(std::move(out));
}

} // namespace marble::construct
