#include "Construct/Loader.h"

#include <algorithm>
#include <format>
#include <ranges>

#include "Construct/Registers.h"
#include "Select/Combinators.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/WalshTransform.h"

namespace marble::construct {

using circuit::Qubit;
using math::Integer;
using math::XId;

bool permitsTable(const MatchContext &cx, std::uint64_t codes, std::string_view table) {
  const auto allowed = cx.queries.context().budget().largest_table;
  if (codes <= allowed) {
    return true;
  }
  if (cx.searchOutcome) {
    const auto setting = math::knobName(math::Knob::largest_table);
    const auto refusal = math::over_resource("compiler.table-size", setting, math::SaturatingCount(codes), allowed,
                                             "cannot prepare the " + std::string(table));
    cx.searchOutcome->include(select::NotFinished::fromRefusal(table, refusal.error()));
  }
  return false;
}

mlir::FailureOr<FamilyReads> familiesRead(MatchContext &cx, const normalize::Term &comp, const normalize::Env &env,
                                          math::ExprId e) {
  FamilyReads out{.families = {}, .width = cx.exact.number(math::Rational(0))};
  if (env.empty()) {
    return out;
  }
  std::optional<std::vector<math::Axis>> axes = cx.queries.reads(comp, env, e);
  if (!axes) {
    return mlir::failure();
  }
  std::vector<XId> widths;
  for (std::size_t f = 0; f < env.size(); ++f) {
    const std::string &name = env[f].name;
    const bool shadowed = name == comp.row || name == comp.col ||
                          std::any_of(env.begin() + static_cast<std::ptrdiff_t>(f) + 1, env.end(),
                                      [&](const normalize::Family &g) { return g.name == name; });
    if (shadowed || !std::ranges::any_of(*axes, [&](const math::Axis &a) { return a.name == name; })) {
      continue;
    }
    std::optional<XId> w = select::widthOf(cx.exact, cx.queries, env[f].shape);
    if (!w) {
      return mlir::failure();
    }
    out.families.push_back(f);
    widths.push_back(*w);
  }
  out.width = cx.exact.add(widths);
  return out;
}

std::optional<math::Denoter::Variables> decode(std::uint64_t code, llvm::ArrayRef<Slot> slots) {
  math::Denoter::Variables out;
  unsigned shift = 0;
  for (const auto &slot : std::views::reverse(slots)) { // the last slot lowest
    math::IndexValue value(slot.extents.size());
    for (std::size_t k = slot.extents.size(); k-- > 0;) { // within a slot, the last component lowest
      const auto w = static_cast<unsigned>(math::register_width(slot.extents[k]));
      const Integer v(static_cast<std::int64_t>((code >> shift) & ((std::uint64_t{1} << w) - 1)));
      if (!(v < slot.extents[k])) {
        return std::nullopt;
      }
      value[k] = v;
      shift += w;
    }
    out[slot.name] = std::move(value);
  }
  return out;
}

math::SaturatingCount fixedTableReadOps(llvm::ArrayRef<Integer> extents, std::uint64_t codes, std::size_t components) {
  math::SaturatingCount points(1);
  for (const Integer &extent : extents) {
    points = points * math::count_of(extent);
  }
  return points * math::kStepOps + math::SaturatingCount(codes) * (components + 1);
}

void walshRotations(math::ExactExprs &x, llvm::ArrayRef<XId> thetas, select::Inventory &inventory) {
  countWalshRotations(x, circuit::walshAngles(x, thetas), inventory);
}

void countWalshRotations(math::ExactExprs &x, llvm::ArrayRef<XId> angles, select::Inventory &inventory) {
  const auto n = static_cast<std::int64_t>(angles.size());
  if (angles.empty()) {
    return;
  }
  for (const XId angle : angles) {
    inventory.groups.push_back(
        select::GateGroup{.kind = select::GateKind::ry, .angle = angle, .count = x.number(math::Rational(1))});
  }
  if (n > 1) { // a CNOT after each rotation
    inventory.groups.push_back(select::GateGroup{
        .kind = select::GateKind::x, .controls = 1, .count = x.number(math::Rational(n)), .cancels = true});
  }
}

namespace {

using ValueAtCode = llvm::function_ref<std::expected<std::optional<XId>, math::Error>(std::uint64_t)>;

std::expected<LoaderAngles, math::Error> anglesAtCodes(math::ExactExprs &x, std::uint64_t codes, XId bound,
                                                       bool complex, ValueAtCode valueAtCode) {
  LoaderAngles out;
  for (std::uint64_t code = 0; code < codes; ++code) {
    MARBLE_RETURN_IF_ERROR(math::check_for_compilation_stop(x.context()));
    MARBLE_TRY(v, valueAtCode(code));
    if (!v) { // padding: amplitude 0
      out.thetas.push_back(x.pi());
      out.phases.push_back(x.number(math::Rational(0)));
      continue;
    }
    // a real value's sign by the angle (cos(θ/2) = v/A, θ in [0, 2π]); a complex one's modulus, and its phase by Rz
    out.thetas.push_back(x.mul(x.number(math::Rational(2)), x.acos(x.quotient(complex ? x.abs(*v) : *v, bound))));
    out.phases.push_back(x.mul(x.number(math::Rational(-2)), x.arg(*v)));
    if (const auto &cut = x.context().meter_refusal()) {
      return std::unexpected(*cut);
    }
  }
  return out;
}
} // namespace

std::expected<LoaderAngles, math::Error>
loaderAngles(math::ExactExprs &x, unsigned width, llvm::ArrayRef<Slot> slots, XId bound, bool complex,
             llvm::function_ref<std::expected<XId, math::Error>(math::Denoter::Variables &)> value) {
  if (width >= 64) { // the lowering budget keeps a loader's 2^W values far below 2^64 (Budget::circuit_gates)
    return math::internal_error(
        std::format("A loader with {} qubits needs 2^{} codes, exceeding the 64-bit count", width, width));
  }
  const std::uint64_t n = std::uint64_t{1} << width;
  math::SaturatingCount workPerValue(1);
  for (const Slot &slot : slots) {
    workPerValue = workPerValue + slot.extents.size();
  }
  MARBLE_RETURN_IF_ERROR(x.context().spend_ops(workPerValue * n, "reading a loader's stored codes"));
  return anglesAtCodes(x, n, bound, complex, [&](std::uint64_t code) -> std::expected<std::optional<XId>, math::Error> {
    auto at = decode(code, slots);
    if (!at) {
      return std::nullopt;
    }
    return value(*at);
  });
}

std::expected<LoaderAngles, math::Error> loaderAngles(math::ExactExprs &x, llvm::ArrayRef<std::optional<XId>> values,
                                                      XId bound, bool complex) {
  MARBLE_RETURN_IF_ERROR(
      x.context().spend_ops(math::SaturatingCount(values.size()), "reading a loader's stored codes"));
  return anglesAtCodes(x, values.size(), bound, complex, [&](std::uint64_t code) { return values[code]; });
}

namespace {

// Work every loader charges before it reads a value: an operation for each code, and each Walsh transform's charge
// before it reads an angle (circuit::walshAngles: math::walsh_transform_ops), one for the rotations' angles and one for
// a complex value's phases.
struct AngleWork {
  std::uint64_t values;
  math::SaturatingCount ops;
};

std::optional<AngleWork> angleWork(unsigned qubits, bool complex) {
  if (qubits > math::kLargestTableWidth) {
    return std::nullopt;
  }
  const std::uint64_t values = std::uint64_t{1} << qubits;
  math::SaturatingCount ops(values);
  if (qubits != 0) {
    ops = ops + math::walsh_transform_ops(values) * (complex ? 2 : 1);
  }
  return AngleWork{.values = values, .ops = ops};
}

std::string tooWide(unsigned qubits) {
  return std::format("has a loader over a register of {} qubits, past the fixed {}-qubit limit for stored values{}",
                     qubits, math::kLargestTableWidth,
                     math::refusal_text("compiler.loader-register-width", "stored values register width", qubits,
                                        math::kLargestTableWidth));
}

std::string describe(const AngleWork &work) {
  return std::format("has a loader of {} values whose stored codes and angle transforms need at least {} operations",
                     work.values, work.ops.decimal().value());
}

} // namespace

std::optional<std::string> angleRefusal(const math::Context &ctx, unsigned qubits, bool complex,
                                        math::SaturatingCount valueWork) {
  const std::optional<AngleWork> work = angleWork(qubits, complex);
  if (!work) {
    return tooWide(qubits);
  }
  if (ctx.fits_ops(valueWork + work->ops, "a loader's value evaluation, stored codes and angle transforms")) {
    return std::nullopt;
  }
  const auto &refusal = ctx.meter_refusal();
  return std::format("{}. {}", describe(*work), refusal ? refusal->message : "The work allowance was exhausted");
}

std::optional<std::string> angleRefusalInBudget(const math::Budget &budget, unsigned qubits, bool complex) {
  const std::optional<AngleWork> work = angleWork(qubits, complex);
  if (!work) {
    return tooWide(qubits);
  }
  const math::SaturatingCount steps = work->ops.dividedBy(math::kStepOps);
  if (!steps.exceeds(budget.compilation_steps)) {
    return std::nullopt;
  }
  const std::string_view name = math::knobName(math::Knob::compilation_steps);
  return std::format("{} (at least {} steps) against the {} limit ({}){}", describe(*work), steps.decimal().value(),
                     name, budget.compilation_steps,
                     math::refusal_text("compiler.loader-angles", name, steps, budget.compilation_steps));
}

mlir::LogicalResult load(LowerContext &lx, llvm::ArrayRef<Qubit> reg, llvm::ArrayRef<Slot> slots, XId bound,
                         bool complex,
                         llvm::function_ref<std::expected<XId, math::Error>(math::Denoter::Variables &)> value) {
  const auto qubits = static_cast<unsigned>(reg.size());
  lx.declined = angleRefusal(lx.queries.context(), qubits, complex);
  if (lx.declined) {
    return mlir::failure();
  }
  std::expected<LoaderAngles, math::Error> angles =
      loaderAngles(lx.exact, static_cast<unsigned>(reg.size()), slots, bound, complex, value);
  if (!angles.has_value()) {
    if (math::implementation_fault(angles.error().code)) {
      lx.builder.reject(angles.error());
      return mlir::failure();
    }
    return lx.declineOrReportFault("evaluating a stored value", "cannot evaluate a stored value", angles.error());
  }
  const std::vector<XId> &thetas = angles->thetas;
  const std::vector<XId> &phases = angles->phases;
  const mlir::Value scaling = lx.builder.alloc(1);
  const std::vector<Qubit> controls(reg.rbegin(), reg.rend()); // the most significant first
  circuit::multiplexedRy(lx.builder, controls, {.reg = scaling, .bit = 0}, thetas);
  if (complex) {
    circuit::multiplexedRz(lx.builder, controls, {.reg = scaling, .bit = 0}, phases);
  }
  lx.builder.postselect(scaling);
  return mlir::success();
}

} // namespace marble::construct
