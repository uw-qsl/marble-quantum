#include "Construct/StepFormsLoadedValues.h"

#include <algorithm>
#include <format>

#include "Circuit/ComparisonBits.h"
#include "Construct/CircuitWords.h"
#include "Construct/Loader.h"
#include "Construct/Registers.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Predicate.h"
#include "marble/math/CheckForCompilationStop.h"
#include "marble/math/IntervalPartitionValues.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace marble::construct::steps {

using circuit::Qubit;
using math::Integer;
using math::Rational;
using math::XId;

namespace {

constexpr std::uint8_t gatesPass = std::uint8_t{1} << static_cast<unsigned>(PricePass::gates);

// ---------------------------------------------------------------------------------------------------------------
// A rotation of one qubit multiplexed on the values of the coordinates (circuit::multiplexedRy / multiplexedRz)
// ---------------------------------------------------------------------------------------------------------------

// What the step keeps besides its operands. Operands: wires[0] = the coordinates' registers, joined, the last
// coordinate lowest; wires[1] = the qubit rotated; values = {Ry angle, Ry angle at a padding code, and, where the
// values are complex, Rz angle, Rz angle at a padding code}.
struct Multiplexer {
  // One binder for each axis of the coordinates and the extent of that axis, most significant first: the coordinates
  // in order (the last lowest), within a coordinate its axes in order (the last lowest), as Loader.cpp's decode reads
  // a code.
  std::vector<Binder> binders;
  std::vector<Value> extents;
  // The values are not all real: the Rz multiplexer is written after the Ry one, at -2 arg v.
  bool complex = false;
  // The construction is a fallback: its rotations are counted by the lemma that bounds them (2^W each), whatever the
  // angles are.
  bool bounded = false;
  // The values are divided by their largest magnitude over the coordinates (maximum_over): the subnormalization is
  // the largest magnitude of a fixed diagonal.
  bool normalizedByMaximum = false;
  friend bool operator==(const Multiplexer &, const Multiplexer &) = default;
};

const Multiplexer &multiplexerOf(const Step &step) { return *static_cast<const Multiplexer *>(step.payload.get()); }

bool sameMultiplexer(const void *left, const void *right) {
  return *static_cast<const Multiplexer *>(left) == *static_cast<const Multiplexer *>(right);
}

// The values of the axes at a code of the joined registers, most significant first (the last lowest, each axis
// register_width(extent) qubits); nothing at a padding code (an axis's value at or past its extent).
std::optional<std::vector<Integer>> valuesAtCode(std::uint64_t code, llvm::ArrayRef<Integer> extents) {
  std::vector<Integer> values(extents.size());
  unsigned shift = 0;
  for (std::size_t axis = extents.size(); axis-- > 0;) {
    const auto width = static_cast<unsigned>(math::register_width(extents[axis]));
    const Integer value(static_cast<std::int64_t>((code >> shift) & ((std::uint64_t{1} << width) - 1)));
    if (!(value < extents[axis]))
      return std::nullopt;
    values[axis] = value;
    shift += width;
  }
  return values;
}

// The Ry angles (and, where complex, the Rz angles) at every code of the registers: at a padding code `otherwise`.
struct CodeAngles {
  std::vector<XId> thetas;
  std::vector<XId> phases;
};

mlir::FailureOr<CodeAngles> anglesAtCodes(const Step &step, const Multiplexer &plan, unsigned width,
                                          llvm::ArrayRef<Integer> extents,
                                          llvm::function_ref<mlir::FailureOr<XId>(Value, llvm::ArrayRef<Integer>)> at) {
  CodeAngles out;
  const std::uint64_t codes = std::uint64_t{1} << width;
  for (std::uint64_t code = 0; code < codes; ++code) {
    const auto values = valuesAtCode(code, extents);
    const std::size_t padding = values ? 0 : 1;
    // values: {Ry, Ry at padding, [Rz, Rz at padding]}
    const auto angle = [&](std::size_t which) -> mlir::FailureOr<XId> {
      return at(step.values[2 * which + padding],
                values ? llvm::ArrayRef<Integer>(*values) : llvm::ArrayRef<Integer>());
    };
    MARBLE_CHECK(theta, angle(0));
    out.thetas.push_back(*theta);
    if (plan.complex) {
      MARBLE_CHECK(phase, angle(1));
      out.phases.push_back(*phase);
    }
  }
  return out;
}

std::uint64_t sumOfWidths(llvm::ArrayRef<Integer> extents) {
  std::uint64_t width = 0;
  for (const Integer &extent : extents)
    width += math::register_width(extent);
  return width;
}

// The loader's lemma over a register of `width` qubits (Loader.cpp's loaderGates, without the scaling qubit, which the
// allocation step of the list counts): 2^W Ry and 2^W CNOTs (one Ry for W = 0), as many again in Rz where complex.
void boundedRotationGates(math::ExactExprs &x, XId width, bool complex, select::Inventory &inventory) {
  const XId values = x.pow(x.number(Rational(2)), width);
  const XId zero = x.number(Rational(0));
  const XId one = x.number(Rational(1));
  const XId cnots = x.mul(values, x.sub(one, x.max(zero, x.sub(one, width)))); // none where W = 0
  for (int axis = 0; axis < (complex ? 2 : 1); ++axis) {
    inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::ry, .count = values});
    inventory.groups.push_back(
        select::GateGroup{.kind = select::GateKind::x, .controls = 1, .count = cnots, .cancels = true});
  }
}

// The extents at the target, each a number.
mlir::FailureOr<std::vector<Integer>> extentsAt(math::ExactExprs &x, const Multiplexer &plan,
                                                const math::Names &names) {
  std::vector<Integer> extents;
  for (const Value extent : plan.extents) {
    const auto number = x.count(extent, names);
    if (!number)
      return mlir::failure();
    extents.push_back(*number);
  }
  return extents;
}

mlir::LogicalResult priceMultiplexedRotation(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  const Multiplexer &plan = multiplexerOf(step);
  math::ExactExprs &x = ctx.exact;
  if (plan.bounded) {
    // The width as the loader adds it: the row's, then the families' together (IndexedAmplitudes::width).
    llvm::SmallVector<XId> rows;
    llvm::SmallVector<XId> families;
    for (const Span &span : step.wires[0].spans)
      (span.slot.isFamily() ? families : rows).push_back(span.width);
    const XId familyWidth = x.add(families);
    const XId width = rows.empty() ? familyWidth : families.empty() ? x.add(rows) : x.add(x.add(rows), familyWidth);
    boundedRotationGates(x, width, plan.complex, ctx.inventory);
    ctx.weaken(select::CountBound{});
    return mlir::success();
  }
  // A closed table: its codes are evaluated where it is matched (fixed_register and sample_diagonal), each Walsh
  // angle of the values classified (Loader.cpp's countWalshRotations).
  const auto extents = extentsAt(x, plan, math::Names{});
  if (mlir::failed(extents))
    return ctx.stop(step, "a multiplexed rotation over an extent that is not a number");
  const std::uint64_t wide = sumOfWidths(*extents);
  if (wide > math::kLargestTableWidth)
    return ctx.decline(select::NotFinished{.attempt = "diagonal table",
                                           .reason = select::UnfinishedReason::sizeLimit,
                                           .remedy = {.kind = math::BudgetRemedy::Kind::fixed,
                                                      .limit = "register width in bits",
                                                      .need = std::to_string(wide),
                                                      .maximum = math::kLargestTableWidth}});
  const auto width = static_cast<unsigned>(wide);
  const std::uint64_t codes = std::uint64_t{1} << width;
  const auto &context = ctx.queries.context();
  if (codes > context.budget().largest_table) {
    const auto refusal = math::over_resource("compiler.table-size", math::knobName(math::Knob::largest_table),
                                             math::SaturatingCount(codes), context.budget().largest_table,
                                             "cannot prepare the diagonal table");
    return ctx.decline(select::NotFinished::fromRefusal("diagonal table", refusal.error()));
  }
  const auto readWork = fixedTableReadOps(*extents, codes, extents->size());
  if (angleRefusal(context, width, false, readWork) || // as sample_diagonal, before the values are read
      !context.spend_ops(readWork, "evaluating a diagonal table"))
    return mlir::failure();
  const auto angles = anglesAtCodes(step, plan, width, *extents,
                                    [&](Value angle, llvm::ArrayRef<Integer> values) -> mlir::FailureOr<XId> {
                                      llvm::SmallVector<std::pair<std::uint32_t, Integer>> bound;
                                      for (std::size_t axis = 0; axis < values.size(); ++axis)
                                        bound.emplace_back(plan.binders[axis].id, values[axis]);
                                      // a closed table's values are numbers, as its angles are written
                                      return exactValue(ctx, angle, bound, math::Powers::numbers);
                                    });
  if (mlir::failed(angles))
    return mlir::failure();
  countWalshRotations(x, circuit::walshAngles(x, angles->thetas), ctx.inventory);
  if (plan.complex)
    countWalshRotations(x, circuit::walshAngles(x, angles->phases), ctx.inventory);
  // The claim reads the list's global phases with the rotations, as the table's price did when the coefficient's
  // phase was its own gate: a phase whose class is not decided by form (a constant's argument) makes the counts a
  // bound (the ladder reads the claim; the scaled table, whose phase is outside, is exact).
  select::Inventory claimed = ctx.inventory;
  for (const Step &other : ctx.list.steps())
    if (other.kind == &steps::phase && !other.values.empty())
      phaseLemma(x, phaseOf(x, other.values.front()), claimed);
  ctx.weaken(select::rotationClassesAreProved(x, claimed) ? select::CountClaim(select::ExactCount{})
                                                          : select::CountClaim(select::CountBound{}));
  return mlir::success();
}

// Why the rotations can never be written at a target: the loader's exact angles are past the whole work budget
// (IndexedAmplitudes::refusal: angleRefusal's lower bound before any value is read, against the compilation's
// budget). Nothing where the width is not known here: the writer decides, with its own check against the work it has
// left.
// NOLINTNEXTLINE(misc-const-correctness): the signature is the one of StepKind::refusal.
std::optional<std::string> refuseMultiplexedRotation(const Step &step, math::ExactExprs &x, normalize::Queries &queries,
                                                     const math::Names &names) {
  llvm::SmallVector<XId> widths;
  for (const Span &span : step.wires[0].spans)
    widths.push_back(span.width);
  const auto width = x.count(x.add(widths), names);
  if (!width)
    return std::nullopt;
  const std::optional<std::uint64_t> w = width->as_natural_at_most(62);
  const unsigned qubits = w ? static_cast<unsigned>(*w) : 63; // 63: past every budget
  const auto why = angleRefusalInBudget(queries.context().budget(), qubits, multiplexerOf(step).complex);
  return why ? std::optional(std::format("the lowering budget: the circuit {}", *why)) : std::nullopt;
}

void multiplexedRotationFacts(const Step &step, DerivedFacts &facts) {
  if (multiplexerOf(step).normalizedByMaximum)
    facts.provesFixedDiagonalNorm = true;
}

mlir::LogicalResult writeMultiplexedRotation(WriteContext &ctx, const Step &step) {
  const Multiplexer &plan = multiplexerOf(step);
  auto &lower = ctx.lower;
  MARBLE_CHECK(controls, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(target, ctx.qubits(step.wires[1]));
  std::vector<Integer> extents;
  for (const Value extent : plan.extents) {
    MARBLE_CHECK(number, ctx.count(extent));
    extents.push_back(*number);
  }
  lower.declined = angleRefusal(lower.queries.context(), static_cast<unsigned>(controls->size()), plan.complex);
  if (lower.declined)
    return mlir::failure();
  const auto angles =
      anglesAtCodes(step, plan, static_cast<unsigned>(controls->size()), extents,
                    [&](Value angle, llvm::ArrayRef<Integer> values) -> mlir::FailureOr<XId> {
                      for (std::size_t axis = 0; axis < values.size(); ++axis)
                        ctx.bound.emplace_back(plan.binders[axis].id, values[axis]);
                      const llvm::SaveAndRestore codes(ctx.visitingCodes, true);
                      // A closed table's values are numbers (a power within the bits budget is
                      // its value: two values a tiny power apart have angles whose signs their
                      // exact arithmetic decides); a loader's, whose counts are bounds, keep
                      // their powers open.
                      const auto result = exactValue(
                          ctx, angle, plan.bounded ? math::Powers::open : math::Powers::numbers, "a stored value");
                      ctx.bound.resize(ctx.bound.size() - values.size());
                      return result;
                    });
  if (mlir::failed(angles))
    return mlir::failure();
  const Qubit signal = (*target)[0];
  const std::vector<Qubit> mostSignificantFirst(controls->rbegin(), controls->rend());
  circuit::multiplexedRy(lower.builder, mostSignificantFirst, signal, angles->thetas);
  if (plan.complex)
    circuit::multiplexedRz(lower.builder, mostSignificantFirst, signal, angles->phases);
  return mlir::success();
}

// ---------------------------------------------------------------------------------------------------------------
// The rotations of a step function above its cuts (circuit::withAtLeast)
// ---------------------------------------------------------------------------------------------------------------

// Operands: wires[0] = the coordinate's register, wires[1] = the qubit rotated. The first rotation (at the value at 0)
// is its own step.
struct Thresholds {
  std::vector<Value> arguments;
  // The step also writes the first rotation, to the value at 0 (a rotation then its changes above cuts).
  bool withFirst = false;
  friend bool operator==(const Thresholds &, const Thresholds &) = default;
};

const Thresholds &thresholdsOf(const Step &step) { return *static_cast<const Thresholds *>(step.payload.get()); }

bool sameThresholds(const void *left, const void *right) {
  return *static_cast<const Thresholds *>(left) == *static_cast<const Thresholds *>(right);
}

// Count the actual comparison ladder at a fitted threshold, before its result is used.
// Grouping the symbolic totals keeps a large extent expression from being copied for every cut.
struct IntervalComparisonCounts {
  Integer comparisons;
  Integer andPairs;
  Integer bitFlips;
  Integer scratch;
};

std::expected<IntervalComparisonCounts, math::Error> comparisonCounts(std::span<const Integer> args,
                                                                      const math::Context &context) {
  const auto charge = context.spend_ops(math::SaturatingCount(args.size()), "pricing interval comparisons");
  if (!charge)
    return std::unexpected(charge.error());
  IntervalComparisonCounts counts;
  const auto &extent = args.front();
  const auto width = math::register_width(extent);
  llvm::DenseMap<std::uint64_t, llvm::SmallVector<const Integer *, 1>> distinct;
  for (const auto &cut : args.subspan(1)) {
    if (cut.sign() <= 0 || cut >= extent)
      continue;
    auto &sameHash = distinct[cut.hash()];
    if (llvm::any_of(sameHash, [&](const Integer *known) { return *known == cut; }))
      continue;
    sameHash.push_back(&cut);
    const auto comparison = circuit::comparisonBits(width, cut);
    if (!comparison)
      return math::internal_error("The interval threshold must fit its positive extent");
    const auto ands = static_cast<std::int64_t>(comparison->combinations);
    counts.comparisons += 1;
    counts.andPairs += ands;
    counts.bitFlips += 2 * static_cast<std::int64_t>(comparison->invertedCombinations);
    counts.scratch = std::max(counts.scratch, Integer(ands));
  }
  return counts;
}

std::string comparisonArguments(std::span<const std::string> arguments) {
  return std::format("extent={}, cuts=[{}]", arguments.front(),
                     llvm::join(arguments.begin() + 1, arguments.end(), ", "));
}

template <auto Member>
std::expected<XId, math::Error> countIn(math::ExactExprs &exact, std::string name, llvm::ArrayRef<XId> arguments) {
  const auto function = exact.function(
      std::move(name),
      [](std::span<const Integer> values,
         const math::Context &context) -> std::expected<std::optional<Integer>, math::Error> {
        auto counts = comparisonCounts(values, context);
        if (!counts)
          return std::unexpected(counts.error());
        return std::move((*counts).*Member);
      },
      math::Growth::polylog, comparisonArguments);
  return exact.call(function, arguments);
}

mlir::LogicalResult priceRotationAboveCuts(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  // Every distinct cut inside the coordinate can require one rotation and one comparison.
  // At the target, equal successive angles need neither.
  const auto &arguments = thresholdsOf(step).arguments;
  llvm::SmallVector<XId> cuts{arguments.front()};
  constexpr std::size_t valuesPerPartition = 3; // cut, weight below, weight at or above
  for (std::size_t index = 1; index < arguments.size(); index += valuesPerPartition)
    cuts.push_back(arguments[index]);
  math::ExactExprs &x = ctx.exact;
  using Counts = IntervalComparisonCounts;
  const auto count = [&]<auto Member>(std::string reason) -> std::optional<XId> {
    const auto answered = ctx.queries.answered(countIn<Member>(x, std::move(reason), cuts));
    return mlir::succeeded(answered) ? std::optional<XId>(answered) : std::nullopt;
  };
  const auto comparisons = count.template operator()<&Counts::comparisons>("interval product comparisons");
  const auto ands = count.template operator()<&Counts::andPairs>("interval product AND gates");
  const auto flips = count.template operator()<&Counts::bitFlips>("interval product X gates");
  const auto scratch = count.template operator()<&Counts::scratch>("interval product scratch qubits");
  if (!comparisons || !ands || !flips || !scratch)
    return mlir::failure();
  if (thresholdsOf(step).withFirst) // the first rotation's angle class is not decided for the symbolic count
    select::append(x, ctx.inventory,
                   {.kind = select::GateKind::ry, .count = x.number(Rational(1)), .unclassified = true});
  select::append(x, ctx.inventory, {.kind = select::GateKind::andGate, .count = *ands, .cancels = true});
  select::append(x, ctx.inventory, {.kind = select::GateKind::x, .count = *flips, .cancels = true});
  select::append(x, ctx.inventory,
                 {.kind = select::GateKind::ry, .controls = 1, .count = *comparisons, .unclassified = true});
  ctx.workspace.push_back(*scratch);
  ctx.weaken(select::CountBound{}); // the angle classes are not decided for the symbolic count
  return mlir::success();
}

mlir::LogicalResult writeRotationAboveCuts(WriteContext &ctx, const Step &step) {
  auto &lower = ctx.lower;
  llvm::SmallVector<Integer> arguments;
  for (const Value argument : thresholdsOf(step).arguments) {
    const auto value = ctx.count(argument);
    if (mlir::failed(value))
      return mlir::failure();
    arguments.push_back(*value);
  }
  const auto values = math::interval_partition_values(arguments, lower.queries.context());
  if (!values)
    return lower.declineOrReportFault("lowering an interval product", "cannot lower an interval product",
                                      values.error());
  math::ExactExprs &exact = lower.exact;
  const auto angleOf = [&](const Integer &value) {
    const auto normalized = values->maximum.is_zero() ? Rational(0) : *Rational::fraction(value, values->maximum);
    return exact.mul(exact.number(Rational(2)), exact.acos(exact.number(normalized)));
  };
  const auto data = ctx.qubits(step.wires[0]);
  const auto flag = ctx.qubits(step.wires[1]);
  if (mlir::failed(data) || mlir::failed(flag))
    return mlir::failure();
  auto &builder = lower.builder;
  const Qubit target = (*flag)[0];
  auto previous = angleOf(values->first);
  if (thresholdsOf(step).withFirst)
    builder.ry(target, previous);
  for (const auto &[cut, value] : values->changes) {
    const auto angle = angleOf(value);
    if (angle != previous)
      circuit::withAtLeast(builder, *data, cut, [&](circuit::Control predicate) {
        builder.ry(target, exact.sub(angle, previous), {predicate});
      });
    previous = angle;
  }
  return mlir::success();
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// The forms
// ---------------------------------------------------------------------------------------------------------------

namespace {

using Op = marble::declaration::detail::Operation;

constexpr auto ofCoordinates = static_cast<std::int64_t>(marble::declaration::detail::EachValue::ofCoordinates);
constexpr auto axisY = static_cast<std::int64_t>(marble::declaration::detail::Axis::y);
constexpr auto axisZ = static_cast<std::int64_t>(marble::declaration::detail::Axis::z);

bool isRotation(const StepBuilder &builder, Term term, std::int64_t axis) {
  return builder.verbOf(term) == Op::rotate && builder.literalOf(term) == axis;
}

// The rotations of the body of a multiplexer: Ry, and optionally Rz, in this order.
std::optional<llvm::SmallVector<Term, 2>> rotationsOf(const StepBuilder &builder, Term body);

// Whether a value term divides by a maximum_over (the largest magnitude over the coordinates).
bool dividesByItsMaximum(const StepBuilder &builder, Term term) {
  llvm::SmallVector<Term, 8> pending{term};
  while (!pending.empty()) {
    const Term next = pending.pop_back_val();
    if (builder.verbOf(next) == Op::maximumOver)
      return true;
    llvm::append_range(pending, builder.operands(next));
  }
  return false;
}

std::optional<llvm::SmallVector<Term, 2>> rotationsOf(const StepBuilder &builder, Term body) {
  llvm::SmallVector<Term, 2> rotations;
  if (builder.verbOf(body) == Op::rotate) {
    rotations.push_back(body);
  } else if (builder.verbOf(body) == Op::sequence) {
    llvm::append_range(rotations, builder.operands(body));
  } else {
    return std::nullopt;
  }
  if (rotations.empty() || rotations.size() > 2 || !isRotation(builder, rotations[0], axisY) ||
      (rotations.size() == 2 && !isRotation(builder, rotations[1], axisZ)))
    return std::nullopt;
  return rotations;
}

} // namespace

// for_each_value_of(coordinates, body, otherwise): the coordinates are the list a match found, or one Index each.
bool acceptsMultiplexedRotation(const StepBuilder &builder, Term node) {
  if (builder.verbOf(node) != Verb::eachValue || builder.literalOf(node) != ofCoordinates)
    return false;
  const auto parts = builder.operands(node);
  if (parts.size() < 4)
    return false;
  const Term body = parts[parts.size() - 2];
  const Term otherwise = parts.back();
  if (!rotationsOf(builder, body) || !isRotation(builder, otherwise, axisY))
    return false;
  const bool foundList = builder.verbOf(parts.front()) == Op::coordinatesReadBy;
  return foundList ? parts.size() == 4 : parts.size() % 2 == 0;
}

mlir::LogicalResult emitMultiplexedRotation(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const Term body = parts[parts.size() - 2];
  const Term otherwise = parts.back();
  // The coordinates: a found list (coordinates_read_by), read whole: its registers joined and the extent of each of its
  // axes, most significant first, its one binder holding axis k as element k; or one Index each with its own binder,
  // axis k as element k.
  std::vector<Term> coordinates;
  std::vector<Term> binderTerms;
  if (builder.verbOf(parts.front()) == Op::coordinatesReadBy) {
    coordinates.push_back(parts.front());
    binderTerms.push_back(parts[1]);
  } else {
    const std::size_t count = (parts.size() - 2) / 2;
    coordinates.assign(parts.begin(), parts.begin() + static_cast<std::ptrdiff_t>(count));
    binderTerms.assign(parts.begin() + static_cast<std::ptrdiff_t>(count),
                       parts.begin() + 2 * static_cast<std::ptrdiff_t>(count));
  }

  Multiplexer plan;
  Wires controls;
  for (std::size_t next = 0; next < coordinates.size(); ++next) {
    // A found list may hold no coordinate (a weight that reads none: one code, an uncontrolled rotation).
    const auto extents = coordinateExtents(builder.reader(), coordinates[next]);
    if (!extents || (extents->empty() && builder.verbOf(coordinates[next]) != Op::coordinatesReadBy))
      return builder.stop(node, "a coordinate's extents");
    for (std::size_t axis = 0; axis < extents->size(); ++axis) {
      plan.binders.push_back(builder.bind(binderTerms[next], static_cast<std::uint32_t>(axis)));
      plan.extents.push_back((*extents)[axis]);
    }
  }
  // The registers joined from the last coordinate (lowest) to the first.
  for (std::size_t next = coordinates.size(); next-- > 0;) {
    const auto wires = coordinateWires(builder.reader(), coordinates[next]);
    if (!wires)
      return builder.stop(node, "a coordinate's register");
    llvm::append_range(controls.spans, wires->spans);
  }

  const auto rotations = *rotationsOf(builder, body);
  const auto target = builder.wires(builder.operands(rotations[0])[0]);
  if (!target)
    return builder.stop(node, "the qubit a multiplexer rotates");
  if (rotations.size() == 2) {
    const auto second = builder.wires(builder.operands(rotations[1])[0]);
    if (!second || !(*second == *target))
      return builder.stop(node, "a multiplexer that rotates two qubits");
    // The values are complex unless the condition inside the Rz angle is decided: the Rz multiplexer is then not
    // written.
    const Term angle = builder.operands(rotations[1])[1];
    plan.complex = true;
    if (builder.verbOf(angle) == Op::selectFormula) {
      const auto real = decided(builder.reader(), builder.operands(angle).front());
      plan.complex = !real.value_or(false);
    }
  }
  plan.bounded = builder.fallback();
  const Term ryAngle = builder.operands(rotations[0])[1];
  plan.normalizedByMaximum = !plan.bounded && dividesByItsMaximum(builder, ryAngle);

  Step step;
  step.kind = &rotationMultiplexedOnRegister;
  step.wires = {std::move(controls), *target};
  step.source = builder.sourceOf(node);
  const auto angleOf = [&](Term rotation) { return builder.value(builder.operands(rotation)[1]); };
  const auto ry = angleOf(rotations[0]);
  if (!ry)
    return builder.stop(node, "the angle of a multiplexed rotation about Y");
  const auto ryPadding = angleOf(otherwise);
  if (!ryPadding)
    return builder.stop(node, "the angle of a multiplexed rotation at a padding code");
  step.values = {*ry, *ryPadding};
  if (plan.complex) {
    const auto rz = angleOf(rotations[1]);
    if (!rz)
      return builder.stop(node, "the angle of a multiplexed rotation about Z");
    step.values.push_back(*rz);
    step.values.push_back(builder.exact().number(Rational(0))); // no phase at a padding code
  }
  step.payload = std::make_shared<const Multiplexer>(std::move(plan));
  builder.emit(std::move(step));
  return mlir::success();
}

// repeat(steps.changes(), change -> controlled_by(row.qubits() >= steps.cut(change), rotate_y(q, angle difference))).
bool acceptsRotationAboveCuts(const StepBuilder &builder, Term node) {
  if (builder.verbOf(node) != Verb::repeat)
    return false;
  const auto parts = builder.operands(node);
  if (parts.size() != 3 || builder.verbOf(parts[0]) != Op::stepsChanges || builder.verbOf(parts[2]) != Op::controlled)
    return false;
  const auto guarded = builder.operands(parts[2]);
  if (builder.verbOf(guarded[0]) != Op::registerAtLeast || !isRotation(builder, guarded[1], axisY))
    return false;
  return builder.verbOf(builder.operands(guarded[0])[1]) == Op::stepsCut;
}

// Two terms written alike: the same verb, literal and operands; a leaf other than a written integer only itself.
bool sameTerm(const StepBuilder &builder, Term first, Term second) {
  llvm::SmallVector<std::pair<Term, Term>, 8> pending{{first, second}};
  while (!pending.empty()) {
    const auto [a, b] = pending.pop_back_val();
    if (a == b)
      continue;
    if (builder.verbOf(a) != builder.verbOf(b) || builder.literalOf(a) != builder.literalOf(b))
      return false;
    const auto left = builder.operands(a);
    const auto right = builder.operands(b);
    if (left.empty()) { // a leaf: a written integer is its value; any other (a binder, a register) is itself
      if (builder.verbOf(a) != Op::integer)
        return false;
      continue;
    }
    if (left.size() != right.size())
      return false;
    for (const auto &[x, y] : llvm::zip(left, right))
      pending.emplace_back(x, y);
  }
  return true;
}

// sequence(rotate_y(q, a), repeat(steps.changes(), ... rotate_y(q, ...)), ...): a rotation then its changes above
// cuts on the same qubit, as one step (the rest of the sequence read as usual).
bool acceptsRotationThenChanges(const StepBuilder &builder, Term node) {
  if (builder.verbOf(node) != Verb::sequence)
    return false;
  const auto parts = builder.operands(node);
  if (parts.size() < 2 || !isRotation(builder, parts[0], axisY) || !acceptsRotationAboveCuts(builder, parts[1]))
    return false;
  const auto guarded = builder.operands(builder.operands(parts[1])[2]);
  return sameTerm(builder, builder.operands(parts[0])[0], builder.operands(guarded[1])[0]);
}

mlir::LogicalResult emitRotationThenChanges(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  MARBLE_CHECK_OK(emitRotationAboveCuts(builder, parts[1], true));
  for (const Term rest : parts.drop_front(2))
    MARBLE_CHECK_OK(builder.interpret(rest));
  return mlir::success();
}

mlir::LogicalResult emitRotationAboveCuts(StepBuilder &builder, Term node) {
  return emitRotationAboveCuts(builder, node, false);
}

mlir::LogicalResult emitRotationAboveCuts(StepBuilder &builder, Term node, bool withFirst) {
  const auto parts = builder.operands(node);
  const auto guarded = builder.operands(parts[2]);
  const auto atLeast = builder.operands(guarded[0]);
  const auto arguments = stepArguments(builder.reader(), builder.operands(parts[0]).front());
  const auto data = builder.wires(atLeast[0]);
  const auto flag = builder.wires(builder.operands(guarded[1])[0]);
  if (!arguments || !data || !flag)
    return builder.stop(node, "the rotations of a step function above its cuts");
  Step step;
  step.kind = &rotationAboveCuts;
  step.wires = {*data, *flag};
  step.source = builder.sourceOf(node);
  step.payload = std::make_shared<const Thresholds>(Thresholds{.arguments = *arguments, .withFirst = withFirst});
  builder.emit(std::move(step));
  return mlir::success();
}

const StepKind rotationMultiplexedOnRegister{.name = "multiplexed rotation",
                                             .passes = gatesPass,
                                             .price = priceMultiplexedRotation,
                                             .write = writeMultiplexedRotation,
                                             .samePayload = sameMultiplexer,
                                             .writtenWires = 0b10,
                                             .refusal = refuseMultiplexedRotation,
                                             .facts = multiplexedRotationFacts};

const StepKind rotationAboveCuts{.name = "rotations above cuts",
                                 .passes = gatesPass,
                                 .price = priceRotationAboveCuts,
                                 .write = writeRotationAboveCuts,
                                 .samePayload = sameThresholds,
                                 .writtenWires = 0b10};

} // namespace marble::construct::steps
