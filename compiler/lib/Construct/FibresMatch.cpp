#include "Construct/Fibres.h"
#include "Construct/Registers.h"
#include "marble/math/Decide.h"

namespace marble::construct {
namespace {

using marble::declaration::FibreCoordinates;
using marble::declaration::FibreForm;
using math::ExprId;
using math::FormulaOp;
using math::PolyId;

// The pieces matched: an A of one component (x >> k, x div 2^k, x mod 2^k), or the pins of a projection.
class FibreReader {
public:
  FibreReader(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env)
      : cx_(cx), x_(cx.exact), comp_(comp), env_(env) {}

  // A(x) of the wide variable `wide` (one component): its form and k, with Z for mod; nullopt where it is none.
  mlir::FailureOr<std::optional<FibreCoordinates>> single(ExprId image, std::string_view wide, PolyId wideExtent,
                                                          PolyId narrowExtent) {
    using Out = std::optional<FibreCoordinates>;
    const math::Formula &f = math::node(cx_.queries.formulas(), image);
    const bool form = f.op == FormulaOp::shr || f.op == FormulaOp::div || f.op == FormulaOp::mod;
    if (!form || f.args.size() != 2 || !bare(f.args[0], wide)) {
      return Out();
    }
    std::optional<std::vector<math::Axis>> reads = cx_.queries.reads(comp_, env_, f.args[1]);
    std::optional<PolyId> operand = canonical(f.args[1]);
    if (!reads || !operand) {
      return mlir::failure();
    }
    if (!reads->empty()) {
      return Out();
    }
    math::Context &ctx = cx_.queries.context();
    FibreCoordinates out = blank();
    out.form = f.op == FormulaOp::mod ? FibreForm::low : FibreForm::shift;
    PolyId power = *operand; // 2^k
    if (f.op == FormulaOp::shr) {
      std::optional<bool> natural = decided(*operand);
      if (!natural || !*natural) {
        return !natural ? mlir::FailureOr<Out>(mlir::failure()) : Out();
      }
      out.k = x_.size(*operand);
      std::optional<PolyId> p = cx_.queries.answered(
          ctx.opaque(math::OpaqueOp::shl, std::vector<PolyId>{ctx.constant(math::Rational(1)), *operand}));
      if (!p) {
        return mlir::failure();
      }
      power = *p;
    } else {
      const std::optional<math::XId> k = construct::powerOf2(x_, ctx, *operand);
      if (!k.has_value()) {
        return Out();
      }
      out.k = *k;
    }
    if (out.form == FibreForm::shift) { // The side condition m_wide ≥ 2^k: z takes k whole bits of the wide side
      std::optional<PolyId> gap = cx_.queries.answered(ctx.sub(wideExtent, power));
      std::optional<bool> fits = !gap ? mlir::FailureOr<bool>(mlir::failure()) : decided(*gap);
      if (!fits || !*fits) {
        return !fits ? mlir::FailureOr<Out>(mlir::failure()) : Out();
      }
    }
    if (out.form == FibreForm::low) { // A's value below 2^k: the narrow side fits in z's complement
      std::optional<PolyId> gap = cx_.queries.answered(ctx.sub(power, narrowExtent));
      std::optional<bool> fits = !gap ? mlir::FailureOr<bool>(mlir::failure()) : decided(*gap);
      if (!fits || !*fits) {
        return !fits ? mlir::FailureOr<Out>(mlir::failure()) : Out();
      }
      // Z = ⌈m_wide / 2^k⌉ = (m_wide + 2^k − 1) div 2^k
      std::optional<PolyId> top = cx_.queries.answered(ctx.add(wideExtent, power));
      std::optional<PolyId> less = !top ? top : cx_.queries.answered(ctx.sub(*top, ctx.constant(math::Rational(1))));
      std::optional<PolyId> z =
          !less ? less : cx_.queries.answered(ctx.opaque(math::OpaqueOp::div, std::vector<PolyId>{*less, power}));
      if (!z) {
        return mlir::failure();
      }
      out.fibre = x_.size(*z);
    }
    return Out(std::move(out));
  }

  // Every expression a form does not set: no flag, one value of z.
  FibreCoordinates blank() {
    FibreCoordinates out;
    out.k = x_.number(math::Rational(0));
    out.fibre = x_.number(math::Rational(1));
    return out;
  }

  // The variable `name` itself, one component.
  [[nodiscard]] bool bare(ExprId e, std::string_view name) const {
    return math::is_free_variable(cx_.queries.formulas(), e, name);
  }

  mlir::FailureOr<PolyId> canonical(ExprId e) { return cx_.queries.canonicalIn(comp_, env_, e); }
  mlir::FailureOr<bool> decided(PolyId p) { return cx_.queries.decidedNonnegative(comp_, env_, p); }

private:
  MatchContext &cx_;
  math::ExactExprs &x_;
  const normalize::Term &comp_;
  const normalize::Env &env_;
};

} // namespace

// Read the bit fibres or tuple projection of one entry.
mlir::FailureOr<std::optional<FibreMatch>> readFibres(MatchContext &cx, const normalize::Term &comp,
                                                      const normalize::Env &env) {
  std::optional<std::vector<ExprId>> factors = cx.queries.factors(comp, env, comp.formula);
  std::optional<std::vector<PolyId>> rowExtents = cx.queries.extents(comp.type.getRows());
  std::optional<std::vector<PolyId>> colExtents = cx.queries.extents(comp.type.getCols());
  if (!factors || !rowExtents || !colExtents) {
    return mlir::failure();
  }
  std::vector<ExprId> constants;
  std::vector<ExprId> pins;
  for (const ExprId f : *factors) {
    std::optional<std::vector<math::Axis>> axes = cx.queries.reads(comp, env, f);
    if (!axes) {
      return mlir::failure();
    }
    (axes->empty() ? constants : pins).push_back(f);
  }
  FibreReader reader(cx, comp, env);
  const std::size_t rows = rowExtents->size();
  const std::size_t cols = colExtents->size();
  if (rows == 1 && cols == 1 && pins.size() == 1) { // [A(x) = y], or its adjoint [x = A(y)]
    for (const bool adjoint : {false, true}) {
      const std::string &bareSide = adjoint ? comp.row : comp.col;
      const std::string_view wideSide = adjoint ? comp.col : comp.row;
      const std::optional<normalize::Queries::Pin> pin = cx.queries.pinOn(pins[0], bareSide, 1);
      if (!pin.has_value()) {
        continue;
      }
      const PolyId wide = (adjoint ? *colExtents : *rowExtents)[0];
      const PolyId narrow = (adjoint ? *rowExtents : *colExtents)[0];
      std::optional<std::optional<FibreCoordinates>> data = reader.single(pin->image, wideSide, wide, narrow);
      if (!data) {
        return mlir::failure();
      }
      if (data->has_value()) {
        (*data)->adjoint = adjoint;
        (*data)->wide = adjoint ? comp.type.getCols() : comp.type.getRows();
        (*data)->narrow = adjoint ? comp.type.getRows() : comp.type.getCols();
        return std::optional(FibreMatch{.coordinates = std::move(**data), .constants = std::move(constants)});
      }
    }
    return std::optional<FibreMatch>();
  }
  if (rows == cols || pins.empty()) {
    return std::optional<FibreMatch>();
  }
  // a projection: each narrow component pinned to its own wide component of the same extent, the rest free
  const bool adjoint = cols > rows;
  const std::string_view wideSide = adjoint ? comp.col : comp.row;
  const std::string &narrowSide = adjoint ? comp.row : comp.col;
  const std::vector<PolyId> &wide = adjoint ? *colExtents : *rowExtents;
  const std::vector<PolyId> &narrow = adjoint ? *rowExtents : *colExtents;
  FibreCoordinates data = reader.blank();
  data.form = FibreForm::project;
  data.adjoint = adjoint;
  data.wide = adjoint ? comp.type.getCols() : comp.type.getRows();
  data.narrow = adjoint ? comp.type.getRows() : comp.type.getCols();
  data.held.assign(wide.size(), std::nullopt);
  std::vector<bool> pinned(narrow.size(), false);
  for (const ExprId f : pins) {
    const std::optional<normalize::Queries::Pin> pin = cx.queries.pinOn(f, narrowSide, narrow.size());
    if (!pin.has_value() || (pin->slot.whole && narrow.size() > 1)) {
      return std::optional<FibreMatch>();
    }
    const std::size_t j = pin->slot.whole ? 0 : pin->slot.axis;
    const math::Formula &v = math::node(cx.queries.formulas(), pin->image);
    if (v.op != FormulaOp::variable || v.bound != 0 || v.name != wideSide || v.path.size() != 1 || pinned[j]) {
      return std::optional<FibreMatch>();
    }
    const std::size_t r = v.path.front() - 1;
    if (data.held[r].has_value() || wide[r] != narrow[j]) {
      return std::optional<FibreMatch>();
    }
    data.held[r] = j;
    pinned[j] = true;
  }
  if (!std::ranges::all_of(pinned, [](bool p) { return p; })) {
    return std::optional<FibreMatch>();
  }
  return std::optional(FibreMatch{.coordinates = std::move(data), .constants = std::move(constants)});
}

} // namespace marble::construct
