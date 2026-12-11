#include "Construct/Registers.h"
#include "Support/PowerOfTwo.h"

#include "Circuit/ComparisonBits.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include <format>

#include "marble/Circuit/Gadgets.h"
#include "marble/Circuit/Predicate.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/CompactScalar.h"

namespace marble::construct {

using circuit::Qubit;
using math::Integer;
using math::XId;

mlir::LogicalResult LowerContext::declineOrReportFault(std::string_view stage, std::string_view what,
                                                       const math::Error &error, std::optional<mlir::Location> where) {
  if (error.code == math::ErrorCode::budget_exceeded) {
    declined = std::format("{}: {}", what, error.message);
    return mlir::failure();
  }
  const mlir::Location at = where.value_or(queries.terms().here());
  if (math::implementation_fault(error.code)) { // an outside stop's message too stands as it is
    return marble::reportInternalError(at, stage, error, model, {&names, 1});
  }
  return marble::reportInternalError(
      at, stage,
      math::Error{.code = math::ErrorCode::internal,
                  .message = std::format("{}: {} (a {} error)", what, error.message, math::name(error.code))},
      model, {&names, 1});
}

mlir::FailureOr<std::vector<Integer>> extentsAt(LowerContext &lx, ShapeType shape) {
  const std::optional<std::vector<math::PolyId>> extents = lx.queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  std::vector<Integer> out;
  for (const math::PolyId p : *extents) {
    std::expected<Integer, math::Error> v = lx.exact.count(lx.exact.size(p), lx.names);
    if (!v) {
      return lx.declineOrReportFault("sizing a circuit register", "cannot size a register", v.error());
    }
    out.push_back(*v);
  }
  return out;
}

mlir::FailureOr<std::uint64_t> indexOf(const LowerContext &lx, const Integer &v, llvm::StringRef what) {
  const std::optional<std::uint64_t> small = v.as_natural_at_most(std::numeric_limits<std::int64_t>::max());
  if (!small) {
    return mlir::emitError(lx.queries.terms().here()) << what << "'s size is past a circuit's";
  }
  return *small;
}

mlir::FailureOr<std::uint64_t> indexAt(LowerContext &lx, XId e, llvm::StringRef what) {
  MARBLE_CHECK(v, countAt(lx, e, what));
  return indexOf(lx, *v, what);
}

namespace {
std::unexpected<math::Error> registerTooWide(std::string_view component, unsigned assigned, unsigned limit) {
  return math::internal_error(std::format("The register needs {} qubits plus {} already assigned, with {} available",
                                          component, assigned, limit));
}

std::expected<unsigned, math::Error> widthAfter(std::uint64_t component, unsigned assigned, unsigned limit) {
  if (component > limit - assigned) {
    return registerTooWide(std::to_string(component), assigned, limit);
  }
  return assigned + static_cast<unsigned>(component);
}

std::expected<unsigned, math::Error> widthWithin(llvm::ArrayRef<Integer> extents, unsigned limit) {
  unsigned bits = 0;
  for (const Integer &extent : extents) {
    MARBLE_TRY(next, widthAfter(math::register_width(extent), bits, limit));
    bits = next;
  }
  return bits;
}
} // namespace

namespace {
mlir::FailureOr<unsigned> acceptWidth(circuit::CircuitBuilder &builder, std::expected<unsigned, math::Error> width) {
  if (!width) {
    builder.reject(width.error());
    return mlir::failure();
  }
  return *width;
}
} // namespace

mlir::FailureOr<unsigned> widthOf(circuit::CircuitBuilder &builder, llvm::ArrayRef<Integer> extents) {
  return acceptWidth(builder, widthWithin(extents, std::numeric_limits<unsigned>::max()));
}

mlir::FailureOr<unsigned> registerWidthIfRepresentable(circuit::CircuitBuilder &builder, const Integer &width) {
  constexpr unsigned limit = std::numeric_limits<unsigned>::max();
  if (const auto narrowed = width.as_natural_at_most(limit)) {
    return static_cast<unsigned>(*narrowed);
  }
  if (width.sign() < 0) {
    return acceptWidth(builder, math::internal_error(std::format(
                                    "The register needs a nonnegative width, found {} qubits", width.text())));
  }
  return acceptWidth(builder, registerTooWide(width.text(), 0, limit));
}

mlir::FailureOr<unsigned> widthOrReportedFault(mlir::Location where, std::string_view stage,
                                               llvm::ArrayRef<Integer> extents) {
  const auto width = widthWithin(extents, std::numeric_limits<unsigned>::max());
  if (!width) {
    return reportInternalError(where, stage, width.error());
  }
  return *width;
}

std::uint64_t unnarrowedWidthOf(llvm::ArrayRef<Integer> extents) {
  std::uint64_t bits = 0;
  for (const Integer &extent : extents) {
    const std::uint64_t component = math::register_width(extent);
    bits = component > std::numeric_limits<std::uint64_t>::max() - bits ? std::numeric_limits<std::uint64_t>::max()
                                                                        : bits + component;
  }
  return bits;
}

std::vector<std::vector<Qubit>> components(llvm::ArrayRef<Qubit> reg, llvm::ArrayRef<Integer> extents) {
  std::vector<std::vector<Qubit>> out(extents.size());
  std::size_t at = 0;
  for (std::size_t k = extents.size(); k-- > 0;) { // the last component lowest
    const std::uint64_t w = math::register_width(extents[k]);
    out[k].assign(reg.begin() + static_cast<std::ptrdiff_t>(at), reg.begin() + static_cast<std::ptrdiff_t>(at + w));
    at += w;
  }
  return out;
}

std::expected<std::vector<Stored>, math::Error> storedValuesIfEncodable(llvm::ArrayRef<Integer> extents) {
  std::vector<Stored> out;
  std::vector<Integer> value(extents.size(), Integer(0));
  for (const Integer &m : extents) {
    if (m.sign() <= 0) {
      return out;
    }
  }
  MARBLE_RETURN_IF_ERROR(widthWithin(extents, std::numeric_limits<std::uint64_t>::digits - 1));
  while (true) {
    std::uint64_t code = 0;
    unsigned shift = 0;
    for (std::size_t k = extents.size(); k-- > 0;) {
      const std::optional<std::uint64_t> v =
          value[k].as_natural_at_most(std::numeric_limits<std::uint64_t>::max()); // below its extent, so below 2^w
      if (!v) {
        return math::internal_error(
            std::format("Stored value {} in component {} exceeds its 64-bit code; its extent is {}", value[k].text(), k,
                        extents[k].text()));
      }
      code |= *v << shift;
      shift += static_cast<unsigned>(math::register_width(extents[k])); // checked by widthWithin
    }
    out.push_back(Stored{.value = value, .code = code});
    std::size_t k = extents.size();
    while (k > 0) {
      --k;
      value[k] += Integer(1);
      if (value[k] < extents[k]) {
        break;
      }
      value[k] = Integer(0);
      if (k == 0) {
        return out;
      }
    }
    if (extents.empty()) {
      return out;
    }
  }
}

mlir::FailureOr<std::vector<Stored>> storedValuesOrReportedFault(mlir::Location where, std::string_view stage,
                                                                 llvm::ArrayRef<Integer> extents) {
  std::expected<std::vector<Stored>, math::Error> values = storedValuesIfEncodable(extents);
  if (!values) {
    return reportInternalError(where, stage, values.error());
  }
  return *std::move(values);
}

void flagAtLeast(circuit::CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const Integer &m) {
  const mlir::Value flag = b.alloc(1);
  circuit::compareAtLeast(b, reg, m, {.reg = flag, .bit = 0});
  b.postselect(flag);
}

void paddingFlags(LowerContext &lx, llvm::ArrayRef<Qubit> reg, llvm::ArrayRef<Integer> extents, bool tolerant) {
  const circuit::CircuitBuilder::Without branches(lx.builder, tolerant ? llvm::ArrayRef(lx.branches)
                                                                       : llvm::ArrayRef<circuit::Control>());
  const std::vector<std::vector<Qubit>> parts = components(reg, extents);
  for (std::size_t k = 0; k < extents.size(); ++k) {
    if (circuit::hasPadding(extents[k]) &&
        !compilerFault(CompilerFault::padding_flag_missing)) { // a power of 2 (or 1) has no padding code
      flagAtLeast(lx.builder, parts[k], extents[k]);
    }
  }
}

std::optional<XId> phaseOf(math::ExactExprs &x, XId angle) {
  return x.is_zero(angle) == math::Truth::yes ? std::nullopt : std::optional(angle);
}

void phaseLemma(math::ExactExprs &x, std::optional<XId> phase, select::Inventory &inventory) {
  if (phase.has_value()) {
    select::append(
        x, inventory,
        select::GateGroup{.kind = select::GateKind::gphase, .angle = phase, .count = x.number(math::Rational(1))});
  }
}

mlir::LogicalResult writePhase(LowerContext &lx, std::optional<XId> phase) {
  if (!phase.has_value()) {
    return mlir::success();
  }
  std::expected<XId, math::Error> at = lx.exact.at(*phase, lx.names);
  if (!at.has_value()) {
    return lx.declineOrReportFault("lowering a phase", "cannot lower a phase", at.error());
  }
  lx.builder.gphase(*at);
  return mlir::success();
}

ScaleFactor readScaleFactor(math::ExactExprs &x, math::ExprId factor) {
  const XId value = math::factored_scalar(x, factor);
  return {.value = value, .phase = phaseOf(x, x.arg(value))};
}

mlir::LogicalResult writeScalePhase(LowerContext &lx, math::ExprId factor, bool recoveredFromEntry) {
  auto phase = readScaleFactor(lx.exact, factor).phase;
  if (phase && recoveredFromEntry && compilerFault(CompilerFault::constant_phase_sign)) {
    phase = lx.exact.neg(*phase);
  }
  return writePhase(lx, phase);
}

XId comparatorLemma(math::ExactExprs &x, XId w, XId k, XId times, select::Inventory &inventory) {
  const XId two = x.number(math::Rational(2));
  const auto comparison = circuit::comparisonBits(x, w, k);
  const auto ands = comparison.combinations;
  const auto flips = x.mul(two, comparison.invertedCombinations);
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::andGate, .count = x.mul(times, ands)});
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .count = x.mul(times, flips)});
  inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::x, .controls = 1, .count = times});
  return x.mul(x.positive(times), ands); // one at a time
}

void endFlags(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> v, const math::Integer &high,
              circuit::Qubit lo, circuit::Qubit hi) {
  circuit::compareAtLeast(b, v, math::Integer(1), lo);
  circuit::compareAtLeast(b, v, high, hi);
}

XId endFlagsLemma(math::ExactExprs &x, XId w, XId high, select::Inventory &inventory) {
  const std::size_t from = inventory.groups.size();
  const XId two = x.number(math::Rational(2));
  const XId peak = x.max(comparatorLemma(x, w, x.number(math::Rational(1)), two, inventory),
                         comparatorLemma(x, w, high, two, inventory));
  for (std::size_t g = from; g < inventory.groups.size(); ++g) {
    inventory.groups[g].cancels = true;
  }
  return peak;
}

// Per padded component, the comparator with k = m and one flag qubit. A power of 2 has no padding: its popcount is 1,
// so its indicator is 0.
mlir::LogicalResult paddingLemma(math::ExactExprs &x, normalize::Queries &queries, ShapeType shape,
                                 select::Inventory &inventory, bool tolerant) {
  const std::optional<std::vector<math::PolyId>> extents = queries.extents(shape);
  if (!extents) {
    return mlir::failure();
  }
  paddingLemma(x, *extents, inventory, tolerant);
  return mlir::success();
}

void paddingLemma(math::ExactExprs &x, llvm::ArrayRef<math::PolyId> extents, select::Inventory &inventory,
                  bool tolerant) {
  std::vector<XId> sizes;
  for (const math::PolyId p : extents) {
    sizes.push_back(x.size(p));
  }
  paddingLemma(x, llvm::ArrayRef<XId>(sizes), inventory, tolerant);
}

void paddingLemma(math::ExactExprs &x, llvm::ArrayRef<XId> sizes, select::Inventory &inventory, bool tolerant) {
  const std::size_t first = inventory.groups.size();
  std::vector<XId> flags;
  std::vector<XId> temporaries{inventory.temporaries};
  for (const XId m : sizes) {
    const XId padded = circuit::hasPadding(x, m);
    temporaries.push_back(comparatorLemma(x, x.width(m), m, padded, inventory));
    flags.push_back(padded);
  }
  inventory.ancillas = x.add(inventory.ancillas, x.add(flags));
  inventory.temporaries = x.max(temporaries);
  for (std::size_t k = first; k < inventory.groups.size(); ++k) {
    inventory.groups[k].tolerant = tolerant;
  }
}

std::optional<XId> powerOf2(math::ExactExprs &x, const math::Context &ctx, math::PolyId p) {
  const std::optional<std::variant<math::Integer, math::PolyId>> k = compiler::exponentOfTwo(ctx, p);
  if (!k) {
    return std::nullopt;
  }
  return std::holds_alternative<math::Integer>(*k) ? x.number(math::Rational(std::get<math::Integer>(*k)))
                                                   : x.size(std::get<math::PolyId>(*k));
}

std::expected<std::optional<Linear>, math::Error> linear(math::Context &ctx, math::PolyId p, math::SymbolId variable) {
  // Decided by p's form where it can be, so that no value of p is made for the answer no: a term with the variable
  // squared, or a symbol that reads it (an operation's argument, a power's exponent), stays in p − (a·x + b) whatever
  // a and b are. Substituting first would make (x + 1)^k at x = 1, the number 2^k, for every k a number may have.
  if (ctx.degree_in(p, variable) > 1 || ctx.reads_below_a_symbol(p, variable)) {
    return std::optional<Linear>();
  }
  const math::PolyId x = ctx.symbol(variable);
  const std::pair<math::SymbolId, math::PolyId> zero{variable, ctx.constant(math::Rational(0))};
  const std::pair<math::SymbolId, math::PolyId> one{variable, ctx.constant(math::Rational(1))};
  MARBLE_TRY(b, ctx.substitute(p, std::span(&zero, 1)));
  MARBLE_TRY(at1, ctx.substitute(p, std::span(&one, 1)));
  MARBLE_TRY(a, ctx.sub(at1, b));
  MARBLE_TRY(ax, ctx.mul(a, x));
  MARBLE_TRY(rebuilt, ctx.add(ax, b));
  MARBLE_TRY(rest, ctx.sub(p, rebuilt));
  if (ctx.constant_value(rest) != std::optional(math::Rational(0))) {
    return std::optional<Linear>();
  }
  return std::optional(Linear{.a = a, .b = b});
}

mlir::FailureOr<XId> valueAt(LowerContext &lx, XId e, llvm::StringRef what) {
  std::expected<XId, math::Error> v = lx.exact.at(e, lx.names);
  if (!v.has_value()) {
    return lx.declineOrReportFault("lowering a circuit value", std::format("cannot lower {}", what.str()), v.error());
  }
  return *v;
}

mlir::FailureOr<Integer> countAt(LowerContext &lx, XId e, llvm::StringRef what) {
  std::expected<Integer, math::Error> v = lx.exact.count(e, lx.names);
  if (!v.has_value()) {
    return lx.declineOrReportFault("lowering a circuit value", std::format("cannot lower {}", what.str()), v.error());
  }
  return *v;
}

} // namespace marble::construct
