// The views of formulas and terms that the rules read (Queries.h): a tuple's components, a body's factors and
// summands (the flattening view), a binder's body, an operand's boundary, and fresh names.

#include "Queries.h"
#include "RuleReads.h"
#include "marble/Support/Check.h"

#include "llvm/ADT/Sequence.h"
#include <algorithm>
#include <format>

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/AffineBounds.h"
#include "marble/math/CompactViews.h"
#include "marble/math/Decide.h"
#include "marble/math/Formula.h"
#include "marble/math/Interval.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize {

namespace {

std::optional<math::PolyId> axisExtent(const math::Scope &scope, const math::Axis &axis) {
  const auto *variable = scope.find(axis.name);
  if (variable == nullptr || !math::path_names_component(axis.path, variable->extents.size())) {
    return std::nullopt;
  }
  return variable->extents[axis.path.empty() ? 0U : axis.path.front() - 1];
}

// Whether e names the axis `path` of the free variable `name` (the whole variable where `path` is empty, or where e
// names it whole).
bool namesAxis(const math::Formulas &formulas, math::ExprId e, llvm::StringRef name,
               const std::vector<std::uint32_t> &path) {
  llvm::DenseSet<std::uint32_t> seen;
  std::vector<math::ExprId> work = {e};
  while (!work.empty()) {
    const math::ExprId x = work.back();
    work.pop_back();
    if (!math::reads_free(formulas, x) || !seen.insert(x.value()).second) {
      continue;
    }
    const math::Formula &f = math::node(formulas, x);
    if (f.op == math::FormulaOp::variable && f.bound == 0 && f.name == name &&
        (f.path.empty() || path.empty() || f.path == path)) {
      return true;
    }
    work.insert(work.end(), f.args.begin(), f.args.end());
  }
  return false;
}

} // namespace

mlir::FailureOr<std::optional<Queries::ReadBitComparison>> Queries::readBitComparison(const Term &comp, const Env &env,
                                                                                      math::ExprId e) {
  using Out = std::optional<ReadBitComparison>;
  MARBLE_CHECK(test, remembered(coordinateBitTests_, e.value(),
                                [&] { return answered(math::as_coordinate_bit_test(context(), formulas(), e)); }));
  if (!*test) {
    return Out();
  }
  MARBLE_CHECK(scope, scopeOf(comp, env));
  const auto extent = axisExtent(*scope, (*test)->axis);
  if (!extent) {
    return Out();
  }
  const auto one = context().constant(math::Rational(1));
  MARBLE_CHECK(width, remembered(extentWidths_, extent->value(), [&]() -> mlir::FailureOr<std::optional<math::PolyId>> {
                 MARBLE_CHECK(last, answered(context().sub(*extent, one)));
                 return answered(math::width(context(), {.lo = context().constant(math::Rational(0)), .hi = *last}));
               }));
  if (!*width) {
    return Out();
  }
  const auto &testBit = **test;
  const auto literal = context().constant_value(**width);
  bool nonlinear = testBit.position.sign() > 0;
  if (literal) {
    if (testBit.position >= literal->numerator()) {
      return Out();
    }
    nonlinear = *literal > math::Rational(1);
  } else {
    MARBLE_CHECK(minimum, answered(math::affine_lower_bound(context(), **width)));
    const math::Rational position(testBit.position);
    if (!*minimum || **minimum <= position) {
      MARBLE_CHECK(distance, answered(context().sub(**width, context().constant(position))));
      MARBLE_CHECK(past, answered(context().sub(*distance, one)));
      MARBLE_CHECK(present, answered(math::nonneg(context(), *past)));
      if (*present != math::Tri::true_) {
        return Out();
      }
    }
    if (!nonlinear) {
      if (*minimum && **minimum > math::Rational(1)) {
        nonlinear = true;
      } else {
        MARBLE_CHECK(beyondOne, answered(context().sub(**width, context().constant(math::Rational(2)))));
        MARBLE_CHECK(wider, answered(math::nonneg(context(), *beyondOne)));
        nonlinear = *wider == math::Tri::true_;
      }
    }
  }
  return Out(ReadBitComparison{.axis = testBit.axis,
                               .position = testBit.position,
                               .failsOnOdd = testBit.fails_on_odd,
                               .indexIsNonlinear = nonlinear});
}

mlir::LogicalResult Queries::rememberProjectedReadings(const Term &source, const Term &target, const Env &env,
                                                       llvm::ArrayRef<ProjectedAxis> projection,
                                                       llvm::ArrayRef<math::ExprId> factors,
                                                       llvm::ArrayRef<math::ExprId> images) {
  if (math::development_check_running() || ctx_->meter_refused()) {
    return mlir::success();
  }
  MARBLE_CHECK(sourceScope, scopeIndexOf(source, env, CoordinateOrder::interchangeable));
  MARBLE_CHECK(targetScope, scopeIndexOf(target, env, CoordinateOrder::interchangeable));
  const auto *row = scopes_[*targetScope].find(target.row);
  if (row == nullptr) {
    return mlir::success();
  }
  using AxisKey = std::pair<llvm::StringRef, llvm::ArrayRef<std::uint32_t>>;
  llvm::DenseMap<AxisKey, std::size_t> components;
  MARBLE_CHECK_OK(
      answered(context()
                   .spend_ops(math::SaturatingCount(projection.size()) + math::SaturatingCount(factors.size()),
                              "projecting formula support")
                   .transform([] { return true; })));
  for (const auto &axis : projection) {
    const auto extent = axisExtent(scopes_[*sourceScope], axis.source);
    if (extent && axis.component < row->extents.size() && *extent == row->extents[axis.component]) {
      components.try_emplace({axis.source.name, axis.source.path}, axis.component);
    }
  }

  // Counting sort the factor/axis incidences by target component, whose order is canonical.
  // The buckets are shared across factors, so a factor pays only for the axes it reads.
  std::vector<llvm::SmallVector<std::size_t>> readers(row->extents.size());
  std::vector<std::optional<std::vector<math::Axis>>> support(factors.size());
  for (const auto [index, factor] : llvm::enumerate(factors)) {
    const auto read = readsMemory_.find(ScopedFormula(*sourceScope, factor.value()));
    if (read == readsMemory_.end()) {
      continue;
    }
    MARBLE_CHECK_OK(answered(
        context().spend_ops(math::SaturatingCount(read->second.size()), "projecting formula support").transform([] {
          return true;
        })));
    llvm::SmallDenseSet<std::size_t, 4> used;
    bool injective = true;
    for (const auto &axis : read->second) {
      const auto component = components.find({axis.name, axis.path});
      if (component == components.end() || !used.insert(component->second).second) {
        injective = false;
        break;
      }
      readers[component->second].push_back(index);
    }
    if (injective) {
      support[index].emplace().reserve(read->second.size());
    }
  }
  for (const auto [component, readingFactors] : llvm::enumerate(readers)) {
    const math::Axis targetAxis{.name = target.row,
                                .path = readers.size() == 1 ? std::vector<std::uint32_t>()
                                                            : std::vector{static_cast<std::uint32_t>(component + 1)}};
    for (const std::size_t index : readingFactors) {
      if (support[index]) {
        support[index]->push_back(targetAxis);
      }
    }
  }
  for (auto [image, axes] : llvm::zip_equal(images, support)) {
    if (axes) {
      const ScopedFormula key(*targetScope, image.value());
      readsMemory_.try_emplace(key, std::move(*axes));
      asReadMemory_.try_emplace(key, image);
    }
  }
  return mlir::success();
}

mlir::FailureOr<math::ExprId> Queries::component(math::ExprId e, std::uint32_t j, std::size_t axes) {
  if (axes == 1) {
    return e;
  }
  math::Formula f = math::node(formulas(), e);
  if (f.op == math::FormulaOp::variable && f.path.empty()) {
    f.path = {j};
    return answered(math::formula(formulas(), std::move(f), dialect_->getBudget()));
  }
  if (f.op == math::FormulaOp::tuple && j >= 1 && j <= f.args.size()) {
    return f.args[j - 1];
  }
  return answered(math::formula(formulas(), math::Formula{.op = math::FormulaOp::project, .args = {e}, .path = {j}},
                                dialect_->getBudget()));
}

mlir::FailureOr<std::vector<math::ExprId>> Queries::factors(const Term &comp, const Env &env, math::ExprId e,
                                                            bool solved) {
  MARBLE_CHECK(scope, scopeIndexOf(comp, env, solved ? CoordinateOrder::asWritten : CoordinateOrder::interchangeable));
  return remembered(factorsMemory_, ScopedFlags(*scope, e.value(), solved ? 1U : 0U),
                    [&] { return factorsOf(comp, env, e, solved); });
}

mlir::FailureOr<std::vector<math::ExprId>> Queries::factorsOf(const Term &comp, const Env &env, math::ExprId e,
                                                              bool solved) {
  MARBLE_CHECK(parts, writtenFactors(e));
  // The axes of a side of a bracket, where its form shows them: a whole variable's, a tuple's items.
  const auto arity = [&](math::ExprId side) -> std::size_t {
    const math::Formula &f = math::node(formulas(), side);
    if (f.op == math::FormulaOp::tuple) {
      return f.args.size();
    }
    if (f.op == math::FormulaOp::variable && f.bound == 0 && f.path.empty()) {
      return axesOf(comp, env, f.name).value_or(1);
    }
    return 1;
  };
  std::vector<math::ExprId> pins;
  for (const math::ExprId part : *parts) {
    const math::Formula &bracket = math::node(formulas(), part);
    const std::size_t axes =
        bracket.op == math::FormulaOp::eq ? std::max(arity(bracket.args[0]), arity(bracket.args[1])) : 1;
    if (axes < 2) {
      pins.push_back(part);
      continue;
    }
    const math::ExprId a = bracket.args[0];
    const math::ExprId b = bracket.args[1];
    for (std::uint32_t j = 1; j <= axes; ++j) {
      mlir::FailureOr<math::ExprId> left = component(a, j, axes);
      mlir::FailureOr<math::ExprId> right = component(b, j, axes);
      if (mlir::failed(left) || mlir::failed(right)) {
        return mlir::failure();
      }
      MARBLE_CHECK(pin,
                   answered(math::formula(formulas(), math::Formula{.op = math::FormulaOp::eq, .args = {*left, *right}},
                                          dialect_->getBudget())));
      pins.push_back(*pin);
    }
  }
  // A factor written 1 is dropped; one that only reads as 1 stays, closed, for constant extraction to take out.
  // Dropping that one too would leave the body as written, still naming i ([$i <= $i] reads as 1), and no rule would
  // make it J.
  std::vector<math::ExprId> out;
  for (const math::ExprId part : pins) {
    if (math::is_one(formulas(), part)) {
      continue;
    }
    mlir::FailureOr<math::ExprId> read = asRead(comp, env, part);
    // A pin is presented as its axis reads it, so [i + j = c] is [i = c − j] to every reader. One that reads another
    // variable (a sum's opened index, a family's) is left for pinned-sum collapse to read and write solved (solvedPin).
    if (solved && mlir::succeeded(read) &&
        llvm::all_of(math::free_variables(formulas(), *read),
                     [&](const std::string &name) { return name == comp.row || name == comp.col; })) {
      read = isolatedPin(*this, comp, env, *read);
      // Then the isolated pin is read again, since its form can decide what the written one did not:
      // [−((3y − x) + (2x − 3y)) − 2N = y] reads x and y by its ranges, but isolated as [2N + x + y = 0] reads
      // neither, and constant extraction would otherwise take it out still naming x and y.
      read = mlir::failed(read) ? read : asRead(comp, env, *read);
    }
    MARBLE_CHECK_OK(read);
    out.push_back(*read);
  }
  // The other factors read at a pin's value. Under a pin [x = r] of an axis x of the row or the column, a factor f is
  // f at x = r wherever the product is not 0, so a factor that reads no index there is that closed value: in
  // [i = j]·[i ≠ (j + 1) mod N] the second factor is [j ≠ (j + 1) mod N], which is 1 where N ≥ 2, and in
  // [i = j]·[i < j] it is [j < j], 0. Such a factor is written closed, as one that only reads as 1 is, for constant
  // extraction to take out; a factor that still reads an index there stays as written (nothing moves across the pin).
  // One pin an axis, the first that still stands when its turn comes (a pin already read closed under another is no
  // factor any more), so each factor is read once per axis of the comprehension. A reading is asRead's answer for the
  // factor at the pin's value, which the queries remember by that formula (asRead's memory, the one for this fact), so
  // the views of one entry (solved or not, a factor more or less) share it; the factors come from writtenFactors.
  struct AxisPin {
    std::size_t at;
    math::ExprId factor;
    unsigned side;
    math::Substitution value;
    // The pin's other side where it is an axis of the same extent, [x = y]: then a factor that does not name y is, at
    // x = y, itself with x renamed, and reads y as it read x; only a factor that names both can read no index there.
    std::optional<math::Axis> renamedTo;
    // Whether the pin holds somewhere (pinHoldsSomewhere): asked at once for a pin that another pin of its axis could
    // take the place of (the first that holds stands), otherwise only when a factor reads closed at it, since the
    // answer changes nothing else.
    std::optional<bool> holds;
  };
  std::vector<AxisPin> axisPins;
  for (const unsigned side : {0U, 1U}) {
    const std::string &name = side == 0 ? comp.row : comp.col;
    const std::size_t axes = axesOf(comp, env, name).value_or(1);
    for (std::size_t at = 0; at < out.size(); ++at) {
      const std::optional<Pin> pin = pinOn(out[at], name, axes);
      if (!pin || (pin->slot.whole && axes > 1)) {
        continue;
      }
      const math::Formula &bracket = math::node(formulas(), out[at]);
      const math::Formula &variable = math::node(formulas(), bracket.args[bracket.args[1] == pin->image ? 0 : 1]);
      const bool taken = llvm::any_of(
          axisPins, [&](const AxisPin &held) { return held.side == side && held.value.path == variable.path; });
      if (taken || namesAxis(formulas(), pin->image, name, variable.path)) {
        continue;
      }
      const math::Axis axis{.name = name, .path = variable.path};
      std::optional<bool> holds;
      const bool anotherPinOfTheAxis = llvm::any_of(llvm::seq<std::size_t>(0, out.size()), [&](std::size_t other) {
        if (other == at) {
          return false;
        }
        const std::optional<Pin> rival = pinOn(out[other], name, axes);
        if (!rival || (rival->slot.whole && axes > 1)) {
          return false;
        }
        const math::Formula &rivalBracket = math::node(formulas(), out[other]);
        const math::Formula &rivalVariable =
            math::node(formulas(), rivalBracket.args[rivalBracket.args[1] == rival->image ? 0 : 1]);
        return rivalVariable.path == variable.path && !namesAxis(formulas(), rival->image, name, variable.path);
      });
      if (anotherPinOfTheAxis) {
        MARBLE_CHECK(asked, pinHoldsSomewhere(comp, env, axis, pin->image));
        if (!*asked) {
          continue;
        }
        holds = true;
      }
      std::optional<math::Axis> renamedTo;
      if (const math::Formula &image = math::node(formulas(), pin->image);
          image.op == math::FormulaOp::variable && image.bound == 0) {
        MARBLE_CHECK(scope, scopeOf(comp, env));
        const std::optional<math::PolyId> from = axisExtent(*scope, math::Axis{.name = name, .path = variable.path});
        const std::optional<math::PolyId> to = axisExtent(*scope, math::Axis{.name = image.name, .path = image.path});
        if (from && to && *from == *to) {
          renamedTo = math::Axis{.name = image.name, .path = image.path};
        }
      }
      axisPins.push_back(AxisPin{.at = at,
                                 .factor = out[at],
                                 .side = side,
                                 .value = math::Substitution{.name = name, .path = variable.path, .image = pin->image},
                                 .renamedTo = std::move(renamedTo),
                                 .holds = holds});
    }
  }
  if (axisPins.empty()) {
    return out;
  }
  for (AxisPin &pin : axisPins) {
    if (out[pin.at] != pin.factor || pin.holds == false) {
      continue;
    }
    for (std::size_t at = 0; at < out.size(); ++at) {
      if (at == pin.at || !namesAxis(formulas(), out[at], pin.value.name, pin.value.path) ||
          (pin.renamedTo && !namesAxis(formulas(), out[at], pin.renamedTo->name, pin.renamedTo->path))) {
        continue;
      }
      MARBLE_CHECK(there,
                   answered(math::substitute(formulas(), out[at], std::span<const math::Substitution>(&pin.value, 1),
                                             dialect_->getBudget())));
      MARBLE_CHECK(closed, asRead(comp, env, *there));
      if (!math::reads_free(formulas(), *closed)) {
        if (!pin.holds) {
          MARBLE_CHECK(asked, pinHoldsSomewhere(comp, env, math::Axis{.name = pin.value.name, .path = pin.value.path},
                                                pin.value.image));
          pin.holds.emplace(*asked);
        }
        if (!*pin.holds) {
          break;
        }
        out[at] = *closed;
      }
    }
  }
  return out;
}

mlir::FailureOr<std::vector<math::ExprId>>
Queries::viewed(math::ExprId e, FormulaView view,
                llvm::function_ref<std::expected<std::vector<math::ExprId>, math::Error>()> read) {
  return remembered(viewMemory_, ViewedFormula(e.value(), static_cast<std::uint8_t>(view)),
                    [&] { return answered(read()); });
}

mlir::FailureOr<std::vector<math::ExprId>> Queries::summands(math::ExprId e) {
  return viewed(e, FormulaView::summands, [&] { return math::compact_summands(context(), formulas(), e); });
}

mlir::FailureOr<std::vector<math::ExprId>> Queries::additiveSummands(math::ExprId e) {
  return viewed(e, FormulaView::additiveSummands,
                [&] { return math::compact_summands_with_complements(context(), formulas(), e); });
}

mlir::FailureOr<std::vector<math::ExprId>> Queries::distributedSummands(math::ExprId e) {
  return viewed(e, FormulaView::distributedSummands,
                [&] { return math::compact_summands(context(), formulas(), e, true); });
}

// A point is tried where every axis the image reads is 0, then one where every such axis is at its last value (a
// shift down, [i = j - 1], holds at the last j, not at j = 0). At a size where the pin holds nowhere the product is the
// zero matrix while a factor read at the pin is a value it never takes there: in [j = 2]·(1 + 2j) on j : Range (N + 1)
// the factor reads 5 at the pin, and at N = 1 no j is 2, so 5 would be charged against a zero matrix where the factor
// as written is at most 3 on the range. Where the pin holds at a point at every size, a factor that reads a number
// there takes that number on the product's support, so reading it closed charges no more than the factor's range.
mlir::FailureOr<bool> Queries::pinHoldsSomewhere(const Term &comp, const Env &env, const math::Axis &axis,
                                                 math::ExprId image) {
  MARBLE_CHECK(scope, scopeOf(comp, env));
  const std::optional<math::PolyId> extent = axisExtent(*scope, axis);
  if (!extent) {
    return false;
  }
  // An axis of the same extent ([i = j] on i, j : Range N) takes every value of the pinned one.
  if (const math::Formula &f = math::node(formulas(), image); f.op == math::FormulaOp::variable && f.bound == 0) {
    if (const std::optional<math::PolyId> other = axisExtent(*scope, math::Axis{.name = f.name, .path = f.path});
        other && *other == *extent) {
      return true;
    }
  }
  // One answer a pin of a scope: the pin is asked of every product that holds it.
  MARBLE_CHECK(index, scopeIndexOf(comp, env, CoordinateOrder::interchangeable));
  const unsigned component = axis.path.empty() ? 0U : axis.path.front();
  const unsigned side = axis.name == comp.row ? 0U : 1U;
  return remembered(pinHoldsMemory_, ScopedFlags(*index, image.value(), (component << 1U) | side),
                    [&] { return pinHoldsAtAWitness(comp, env, axis, image); });
}

mlir::FailureOr<bool> Queries::pinHoldsAtAWitness(const Term &comp, const Env &env, const math::Axis &axis,
                                                  math::ExprId image) {
  MARBLE_CHECK(scope, scopeOf(comp, env));
  const std::optional<math::PolyId> extent = axisExtent(*scope, axis);
  if (!extent) {
    return false;
  }
  std::vector<math::Axis> named;
  llvm::DenseSet<std::uint32_t> seen;
  std::vector<math::ExprId> work = {image};
  while (!work.empty()) {
    const math::ExprId x = work.back();
    work.pop_back();
    if (!math::reads_free(formulas(), x) || !seen.insert(x.value()).second) {
      continue;
    }
    const math::Formula &f = math::node(formulas(), x);
    if (f.op == math::FormulaOp::variable && f.bound == 0) {
      const math::Axis read{.name = f.name, .path = f.path};
      if (!llvm::is_contained(named, read)) {
        named.push_back(read);
      }
      continue;
    }
    work.insert(work.end(), f.args.begin(), f.args.end());
  }
  const math::PolyId one = context().constant(math::Rational(1));
  MARBLE_CHECK(last, answered(context().sub(*extent, one)));
  MARBLE_CHECK(zero, answered(math::formula(formulas(),
                                            math::Formula{.op = math::FormulaOp::integer, .number = math::Rational(0)},
                                            dialect_->getBudget())));
  for (const bool atLast : {false, true}) {
    if (atLast && named.empty()) {
      break;
    }
    std::vector<math::Substitution> values;
    bool known = true;
    for (const math::Axis &read : named) {
      math::ExprId value = *zero;
      if (atLast) {
        const std::optional<math::PolyId> readExtent = axisExtent(*scope, read);
        if (!readExtent) {
          known = false;
          break;
        }
        MARBLE_CHECK(readLast, answered(context().sub(*readExtent, one)));
        MARBLE_CHECK(written, answered(math::formula_of(context(), formulas(), *readLast, dialect_->getBudget())));
        value = *written;
      }
      values.push_back(math::Substitution{.name = read.name, .path = read.path, .image = value});
    }
    if (!known) {
      continue;
    }
    MARBLE_CHECK(witness, answered(math::substitute(formulas(), image, values, dialect_->getBudget())));
    if (math::reads_free(formulas(), *witness)) {
      continue;
    }
    MARBLE_CHECK(at, canonicalIn(comp, env, *witness));
    MARBLE_CHECK(low, nonnegative(comp, env, *at));
    if (*low != math::Tri::true_) {
      continue;
    }
    MARBLE_CHECK(room, answered(context().sub(*last, *at)));
    MARBLE_CHECK(high, nonnegative(comp, env, *room));
    if (*high == math::Tri::true_) {
      return true;
    }
  }
  return false;
}

mlir::FailureOr<std::vector<math::ExprId>> Queries::writtenFactors(math::ExprId e) {
  return viewed(e, FormulaView::writtenFactors, [&] { return math::compact_factors(context(), formulas(), e); });
}

std::string Queries::fresh(const std::string &base) {
  // Each base counts on from the last number it took, so n fresh names cost O(n) tries, not O(n²) from 1 each time.
  std::uint64_t &last = next_[base];
  std::string name = std::format("{}{}", base, ++last);
  while (!taken_.insert(name).second) {
    name = std::format("{}{}", base, ++last);
  }
  return name;
}

const std::string &Queries::freshAt(const std::string &base, std::size_t position) {
  std::vector<std::string> &names = freshAt_[base];
  while (names.size() <= position) {
    names.push_back(fresh(base));
  }
  return names[position];
}

mlir::FailureOr<Queries::Opened> Queries::opened(math::ExprId binder, const Env &env) {
  const math::Formula &f = math::node(formulas(), binder);
  const auto depth = static_cast<std::size_t>(llvm::count_if(env, [&](const Family &e) { return isProbe(e.name); }));
  if (depth == probes_.size()) {
    probes_.push_back(fresh("probe"));
  }
  const std::string &name = probes_[depth];
  MARBLE_CHECK(probe, answered(math::formula(formulas(), math::Formula{.op = math::FormulaOp::variable, .name = name},
                                             dialect_->getBudget())));
  mlir::FailureOr<math::ExprId> body =
      answered(math::instantiate(formulas(), f.args.front(), *probe, dialect_->getBudget()));
  MARBLE_CHECK_OK(body);
  Env inner = env;
  inner.push_back(Family{.name = name, .shape = ShapeType::get(program_->getContext(), f.shape)});
  return Opened{.body = *body, .env = std::move(inner)};
}

TermId Queries::boundary(TermId t, bool last) {
  const Kind kind = terms_->at(t).kind;
  if (compilerFault(CompilerFault::view_stops_at_shared) && !terms_->at(t).operands.empty() &&
      (kind == Kind::add || kind == Kind::matmul || kind == Kind::kron)) {
    const llvm::SmallVector<TermId, 2> &operands = terms_->at(t).operands;
    return last ? operands.back() : operands.front(); // stops at an operand of the same operation, shared or not
  }
  while (terms_->at(t).kind == kind && !terms_->at(t).operands.empty() &&
         (kind == Kind::add || kind == Kind::matmul || kind == Kind::kron)) {
    const llvm::SmallVector<TermId, 2> &operands = terms_->at(t).operands;
    t = last ? operands.back() : operands.front();
  }
  return t;
}

} // namespace marble::normalize
