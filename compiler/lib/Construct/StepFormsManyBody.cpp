// The many-body constructions' verb forms and step kinds (StepFormsManyBody.h): each kind calls its gadget and prices
// with its lemma.

#include "Construct/StepFormsManyBody.h"

#include <array>
#include <format>

#include "Construct/Registers.h"
#include "Construct/StarsNetwork.h"
#include "Construct/TranslatedPauliRegisters.h"
#include "marble/Circuit/Gadgets.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

namespace marble::construct::steps {
namespace manybody {

using marble::declaration::detail::Sort;
using math::Rational;
using math::XId;

// Marks the groups a step appended as written without the outer controls where it was (uncontrolled(c)).
void markUncontrolled(PriceContext &ctx, const Step &, std::size_t from) {
  for (std::size_t group = from; group < ctx.inventory.groups.size(); ++group)
    ctx.inventory.groups[group].cancels = ctx.controls.outerOff;
}

template <class T> const T &payloadOf(const Step &step) { return *static_cast<const T *>(step.payload.get()); }

template <class T> bool samePayloadAs(const void *left, const void *right) {
  return *static_cast<const T *>(left) == *static_cast<const T *>(right);
}

// ---- andChain: the conjunction of qubit literals on the last of a chain of qubits at 0 ----

mlir::LogicalResult priceAndChain(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates || step.pairedWithEarlier)
    return mlir::success(); // the chain's undoing is priced with it (an AND's uncompute is free of T)
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back({.kind = select::GateKind::andGate, .count = ctx.width(step.wires[0])});
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeAndChain(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(ands, ctx.qubits(step.wires[0]));
  if (!step.condition || step.condition->any || step.condition->tests.size() != ands->size() + 1)
    return ctx.internalError(step, "A chain of ANDs holds one qubit fewer than its literals");
  llvm::SmallVector<circuit::Control, 4> literals;
  for (const Test &test : step.condition->tests) {
    MARBLE_CHECK(qubit, ctx.qubits(test.wires));
    literals.push_back({.qubit = qubit->front(), .value = !test.negated});
  }
  auto &builder = ctx.builder();
  const auto combine = [&](std::size_t at) {
    return std::pair(at == 0 ? literals[0] : circuit::Control{.qubit = (*ands)[at - 1], .value = true},
                     literals[at + 1]);
  };
  if (!step.inverse) {
    for (std::size_t at = 0; at < ands->size(); ++at) {
      const auto [previous, next] = combine(at);
      builder.andGate((*ands)[at], previous, next);
    }
  } else {
    for (std::size_t at = ands->size(); at-- > 0;) {
      const auto [previous, next] = combine(at);
      builder.unand((*ands)[at], previous, next);
    }
  }
  return mlir::success();
}

std::optional<Step> noInverse(const Step &) { return std::nullopt; }

// ---- the torus's Fourier basis change on its modes ----

// The transform's gates (DiagonalizationTransform.cpp) as groups in the side L (b = w(L), n = lanes L^2 modes), for
// `transforms` passes: moved verbatim from DiagonalizationLemma.cpp.
void transformLemma(math::ExactExprs &x, XId lanes, XId side, std::int64_t transforms, select::Inventory &into) {
  const auto own = [](select::GateKind kind, unsigned controls, XId count, std::optional<XId> angle = {}) {
    return select::GateGroup{.kind = kind, .controls = controls, .angle = angle, .count = count, .cancels = true};
  };
  using select::GateKind;
  const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
  const auto fraction = [&](std::int64_t p, std::int64_t q) {
    return x.number(*Rational::fraction(math::Integer(p), math::Integer(q)));
  };
  const XId zero = n(0);
  const XId L = side;
  const XId bits = x.width(L);
  const XId modes = x.mul(lanes, x.mul(L, L));
  const XId passes = n(transforms);
  const XId pairs = x.mul(bits, modes);
  const XId windowed = x.mul(x.max(zero, x.sub(x.mul(n(2), bits), n(1))), x.mul(fraction(1, 2), modes));
  const XId quarter = x.mul(fraction(1, 4), x.pi());
  into.groups.push_back(own(GateKind::ry, 0, x.mul(passes, x.mul(n(2), pairs)), quarter));
  into.groups.push_back(own(GateKind::x, 1, x.mul(passes, x.mul(n(4), pairs))));
  into.groups.push_back(own(GateKind::z, 0, x.mul(passes, pairs)));
  into.groups.push_back(own(GateKind::z, 1, x.mul(passes, x.mul(n(2), windowed))));
  into.groups.push_back(
      own(GateKind::x, 1,
          x.mul(passes, x.max(zero, x.add(x.mul(n(4), x.mul(modes, x.sub(bits, n(1)))), x.mul(n(4), lanes))))));
  const XId lines = x.mul(x.mul(n(2), lanes), L);
  const XId half = x.mul(fraction(1, 2), L);
  const XId tPhases = x.max(zero, x.sub(half, n(2)));
  const XId rPhases = x.mul(x.positive(x.sub(bits, n(1))), x.max(zero, x.add(x.mul(x.sub(bits, n(4)), half), n(4))));
  const XId cPhases = x.max(zero, x.sub(half, n(1)));
  into.groups.push_back(own(GateKind::phase, 0, x.mul(passes, x.mul(lines, tPhases)), quarter));
  into.groups.push_back(own(GateKind::phase, 0, x.mul(passes, x.mul(lines, rPhases)), x.mul(fraction(1, 8), x.pi())));
  into.groups.push_back(own(GateKind::phase, 0, x.mul(passes, x.mul(lines, cPhases)), x.mul(fraction(1, 2), x.pi())));
}

// How many passes a step of a compute pair prices: both by the first half, none by the second.
std::int64_t passesOf(const Step &step) {
  if (step.pairedWithEarlier)
    return 0;
  return step.pairedWithLater ? 2 : 1;
}

mlir::LogicalResult priceModeFourier(PriceContext &ctx, const Step &step, PricePass pass) {
  const auto passes = passesOf(step);
  if (pass != PricePass::gates || passes == 0)
    return mlir::success();
  const auto &basis = payloadOf<TorusFourier>(step);
  transformLemma(ctx.exact, ctx.exact.number(Rational(basis.lanes)), step.values[0], passes, ctx.inventory);
  return mlir::success();
}

mlir::LogicalResult writeModeFourier(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(modes, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(workspace, ctx.qubits(step.wires[1]));
  MARBLE_CHECK(side, ctx.count(step.values[0]));
  const auto sideValue = side->as_int64_safe_to_add();
  if (!sideValue || workspace->size() != 1)
    return ctx.internalError(step, "A torus's basis change needs a side that fits and one workspace qubit");
  transform(ctx.builder(), *modes, static_cast<std::uint64_t>(*sideValue), workspace->front(), step.inverse);
  return mlir::success();
}

// ---- the eigenvalues of a one-body matrix in the torus's Fourier basis, at one side ----

mlir::FailureOr<std::shared_ptr<const std::vector<Energy>>>
energiesAt(WriteContext &ctx, const Step &step, const FourierEnergyOperands &matrix, Value side) {
  auto &lx = ctx.lower;
  MARBLE_CHECK(count, ctx.count(side));
  const auto sideValue = count->as_int64_safe_to_add();
  if (!sideValue)
    return ctx.internalError(step, "A torus's side must fit a machine integer");
  const std::expected<FourierStencil, MissingPrice> atSize = planIfApplicableAt(lx.exact, matrix.plan, lx.names);
  if (!atSize.has_value())
    return ctx.internalError(step, atSize.error().reason());
  auto made = energiesOf(lx.exact, lx.queries, matrix, *atSize, static_cast<std::uint64_t>(*sideValue));
  if (!made.has_value())
    return mlir::emitError(lx.queries.terms().here()) << made.error();
  return *made;
}

mlir::LogicalResult priceDiagonalWeights(PriceContext &ctx, const Step &step, PricePass pass) {
  const auto passes = passesOf(step);
  if (pass != PricePass::gates || passes == 0)
    return mlir::success();
  auto &x = ctx.exact;
  const XId nodes =
      x.mul(x.number(Rational(passes)), x.sub(x.mul(step.values[0], step.values[0]), x.number(Rational(1))));
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back({.kind = select::GateKind::ry, .count = nodes});
  ctx.inventory.groups.push_back({.kind = select::GateKind::x, .controls = 1, .count = nodes});
  markUncontrolled(ctx, step, from);
  ctx.claim = select::CountBound{}; // one rotation a momentum: a bound
  return mlir::success();
}

mlir::LogicalResult writeDiagonalWeights(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(q, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(energies, energiesAt(ctx, step, payloadOf<FourierEnergyOperands>(step), step.values[0]));
  std::vector<XId> weights;
  weights.reserve((*energies)->size());
  for (const Energy &energy : **energies)
    weights.push_back(energy.weight);
  if (auto done = circuit::weightState(ctx.builder(), *q, weights, step.inverse); !done)
    return mlir::emitError(ctx.lower.queries.terms().here()) << "cannot prepare the weights' state: " << done.error();
  return mlir::success();
}

// ---- a unary iteration under a root qubit: z on the mode at each value, and the sign of the eigenvalue there ----

mlir::LogicalResult priceRootedIteration(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  auto &x = ctx.exact;
  using select::GateKind;
  const XId modes = step.values[0];
  const XId nodes = x.sub(modes, x.number(Rational(1)));
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back({.kind = GateKind::andGate, .count = nodes});
  ctx.inventory.groups.push_back({.kind = GateKind::z, .controls = 1, .count = modes});
  ctx.inventory.groups.push_back({.kind = GateKind::x, .controls = 1, .count = x.mul(x.number(Rational(2)), nodes)});
  ctx.inventory.groups.push_back({.kind = GateKind::gphase, .controls = 1, .angle = x.pi(), .count = modes});
  for (std::size_t group = from; group < ctx.inventory.groups.size(); ++group)
    ctx.inventory.groups[group].cancels = true; // under its own root: no control in force reaches it
  ctx.workspace.push_back(ctx.width(step.wires[2]));
  ctx.claim = select::CountBound{}; // the sign on every mode: a bound
  return mlir::success();
}

mlir::LogicalResult writeRootedIteration(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(root, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(modes, ctx.qubits(step.wires[1]));
  MARBLE_CHECK(count, ctx.count(step.values[0]));
  MARBLE_CHECK(energies, energiesAt(ctx, step, payloadOf<FourierEnergyOperands>(step), step.values[1]));
  MARBLE_CHECK(side, ctx.count(step.values[1]));
  const auto total = count->as_int64_safe_to_add();
  const auto sideValue = side->as_int64_safe_to_add();
  if (!total || !sideValue || root->size() != 1)
    return ctx.internalError(step, "A rooted iteration needs counts that fit and one root qubit");
  // the digits, highest first: each span 2^width values, the highest what is left of the count
  std::vector<circuit::Digit> digits;
  std::uint64_t below = 1;
  const auto &spans = step.wires[2].spans;
  for (std::size_t place = 0; place < spans.size(); ++place) {
    MARBLE_CHECK(qubits, ctx.qubits(Wires{.spans = {spans[place]}}));
    const bool highest = place + 1 == spans.size();
    const std::uint64_t extent =
        highest ? static_cast<std::uint64_t>(*total) / below : std::uint64_t{1} << qubits->size();
    digits.insert(digits.begin(), circuit::Digit{.reg = std::vector(qubits->begin(), qubits->end()), .extent = extent});
    below *= extent;
  }
  auto &b = ctx.builder();
  const auto momenta = static_cast<std::uint64_t>(*sideValue) * static_cast<std::uint64_t>(*sideValue);
  circuit::iterate(b, digits, circuit::Control{.qubit = root->front(), .value = true},
                   [&](std::uint64_t mode, circuit::Control flag) {
                     b.z((*modes)[mode], {flag});
                     if ((**energies)[mode % momenta].positive) // the coefficient -eigenvalue / 2 is negative
                       b.gphase(ctx.lower.exact.pi(), {flag});
                   });
  return mlir::success();
}

// ---- forms ----

// The literals of a conjunction of qubit tests (qubit == 0 / 1), in order; none where it is not one.
bool collectLiterals(const StepBuilder &builder, Term condition, llvm::SmallVectorImpl<Term> &literals) {
  // The conjuncts left to right: a conjunction is replaced by its parts, the first part next.
  llvm::SmallVector<Term, 8> pending{condition};
  while (!pending.empty()) {
    const Term next = pending.pop_back_val();
    const auto verb = builder.verbOf(next);
    if (verb == Verb::conjunction) {
      const auto parts = builder.operands(next);
      pending.append(parts.rbegin(), parts.rend());
      continue;
    }
    if (verb != Verb::wireIs)
      return false;
    const auto parts = builder.operands(next);
    if (parts.size() != 2 || builder.verbOf(parts[1]) != Verb::integer)
      return false;
    literals.push_back(next);
  }
  return true;
}

// compute(a && b && ..., chain): a conjunction of qubit literals into a list of qubits at 0, one fewer than the
// literals (an AND chain: the conjunction on its last qubit).
bool acceptsAndChain(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  llvm::SmallVector<Term, 4> literals;
  return parts.size() == 2 && builder.verbOf(parts[0]) == Verb::conjunction &&
         builder.sortOf(parts[1]) == Sort::qubits && collectLiterals(builder, parts[0], literals);
}

mlir::LogicalResult emitAndChain(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  llvm::SmallVector<Term, 4> literals;
  (void)collectLiterals(builder, parts[0], literals);
  Condition condition;
  for (const Term literal : literals) {
    const auto test = builder.operands(literal);
    const auto qubit = builder.wires(test[0]);
    if (!qubit)
      return builder.stop(node, "a conjunction of literals on unresolved qubits");
    condition.tests.push_back(
        Test{.kind = Test::Kind::one, .wires = *qubit, .negated = builder.literalOf(test[1]) == 0});
  }
  const auto ands = builder.wires(parts[1]);
  if (!ands)
    return builder.stop(node, "a chain of ANDs on unresolved qubits");
  builder.emit(Step{.kind = &andChain, .wires = {*ands}, .condition = condition, .source = builder.sourceOf(node)});
  return mlir::success();
}

// A listed block's text: the held completion is in the use, written once.
std::string blockListingDescription(const BlockListing &listing) {
  if (listing.kind == BlockListing::Kind::box)
    return "a box, A ≥ ‖B_p‖";
  std::string where;
  for (std::size_t index = 0; index < listing.exact.size(); ++index)
    where +=
        std::format("{}{} {}", index == 0 ? "" : ", ", listing.exact[index] ? "=" : "≥", listing.least[index].text());
  return std::format("{} classes at {}, A ≥ ‖k + Z_c‖", listing.classes, where);
}

// unitary_completion(matrix, alpha, q) of a matrix held as its completion LISTED with its blocks (the core's form takes
// the unlisted one): the core's kind, with the listing's text as the step's description.
bool acceptsListedCompletion(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = parts.size() == 3 ? builder.found(parts[0]) : nullptr;
  return found && found->as<ListedCompletion>();
}

mlir::LogicalResult emitListedCompletion(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = builder.found(parts[0]);
  const auto *listed = found ? found->as<ListedCompletion>() : nullptr;
  const auto alpha = builder.value(parts[1]);
  const auto q = builder.wires(parts[2]);
  if (!listed || !alpha || !q)
    return builder.stop(node, "unitary_completion of a matrix that holds no completion");
  const auto &held = *listed->completion;
  if (held.core && builder.exact().is_zero(builder.exact().sub(held.core->alpha, *alpha)) != math::Truth::yes)
    return builder.stop(node, "unitary_completion at a bound other than the one its matrix was solved at");
  builder.noteFound(
      std::make_shared<const declaration::FoundValue>(declaration::FoundValue::sharing(listed->completion)));
  builder.emit(Step{.kind = &unitaryCompletion,
                    .wires = {*q},
                    .values = {*alpha},
                    .payload = listed->completion,
                    .source = builder.sourceOf(node),
                    .description = blockListingDescription(listed->listing)});
  return mlir::success();
}

template <Verb V> bool isVerb(const StepBuilder &builder, Term term) { return builder.verbOf(term) == V; }

bool always(const StepBuilder &, Term) { return true; }

// The diagonal_in_basis node under a term (the term itself, or below a magnitude, an argument or a product), if any.
// NOLINTNEXTLINE(misc-no-recursion): one level per nesting below the term, at most 3 (stops at depth 3)
std::optional<Term> diagonalUnder(const StepBuilder &builder, Term term, unsigned depth = 0) {
  if (builder.verbOf(term) == Verb::diagonalInBasis)
    return term;
  if (depth == 3)
    return std::nullopt;
  for (const Term part : builder.operands(term))
    if (const auto found = diagonalUnder(builder, part, depth + 1))
      return found;
  return std::nullopt;
}

// The matrix a diagonal_in_basis reads, as found: its held one-body matrix (and the found value holding it) and the
// side of its torus's basis.
struct FoundDiagonal {
  const FourierEnergyOperands *matrix = nullptr;
  const TorusFourier *basis = nullptr;
  const declaration::FoundValue *held = nullptr;
};
FoundDiagonal foundDiagonal(const StepBuilder &builder, Term diagonal) {
  const auto parts = builder.operands(diagonal);
  const auto *matrix = builder.found(parts[0]);
  const auto *basis = builder.found(parts[1]);
  return {.matrix = matrix ? matrix->as<FourierEnergyOperands>() : nullptr,
          .basis = basis ? basis->as<TorusFourier>() : nullptr,
          .held = matrix};
}

// prepare_state(k -> abs(diagonal_in_basis(matrix, basis, k)), q): the state of the magnitudes of a diagonal.
bool acceptsDiagonalWeights(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return builder.literalOf(node) == static_cast<int>(marble::declaration::detail::TableKind::byIndex) &&
         parts.size() == 3 && builder.verbOf(parts[2]) == Verb::magnitude &&
         builder.verbOf(builder.operands(parts[2]).front()) == Verb::diagonalInBasis;
}

mlir::LogicalResult emitDiagonalWeights(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto q = builder.wires(parts[0]);
  const auto found = foundDiagonal(builder, builder.operands(parts[2]).front());
  if (!q || !found.matrix || !found.basis)
    return builder.stop(node, "prepare_state of a diagonal of matrices that were not found");
  // the one-body matrix's found value: the magnitude sum of its eigenvalues is the subnormalization's found bound, and
  // its refusal and missing price are the plan's (FourierEnergyOperands), asked by the list
  builder.noteFound(std::make_shared<const declaration::FoundValue>(*found.held));
  builder.emit(Step{.kind = &diagonalWeights,
                    .wires = {*q},
                    .values = {found.basis->side},
                    .payload = std::make_shared<const FourierEnergyOperands>(*found.matrix),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

// change_mode_basis(modes, a torus's Fourier basis, workspace).
bool acceptsModeFourier(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return parts.size() == 3 && builder.verbOf(parts[1]) == Verb::exactNumber;
}

mlir::LogicalResult emitModeFourier(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto modes = builder.wires(parts[0]);
  const auto workspace = builder.wires(parts[2]);
  const auto *found = builder.found(parts[1]);
  const auto *basis = found ? found->as<TorusFourier>() : nullptr;
  if (!modes || !workspace || !basis)
    return builder.stop(node, "change_mode_basis by a matrix that is no torus's Fourier basis");
  builder.emit(Step{.kind = &modeFourier,
                    .wires = {*modes, *workspace},
                    .values = {basis->side},
                    .payload = std::make_shared<const TorusFourier>(*basis),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

// controlled_by(root, for_each_value_of(q, Range(n), v -> sequence(z(modes.bit(v)), phase(arg(-diagonal(v mod ..))))))
bool acceptsRootedIteration(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  if (parts.size() != 2 || builder.sortOf(parts[0]) != Sort::condition || builder.verbOf(parts[1]) != Verb::eachValue)
    return false;
  if (builder.verbOf(parts[0]) != Verb::wireIs)
    return false;
  const auto each = builder.operands(parts[1]);
  if (builder.literalOf(parts[1]) != static_cast<int>(marble::declaration::detail::EachValue::inRange) ||
      each.size() != 5)
    return false;
  const auto body = builder.operands(each[3]);
  return builder.verbOf(each[3]) == Verb::sequence && body.size() == 2 && builder.verbOf(body[0]) == Verb::z &&
         builder.verbOf(body[1]) == Verb::phaseBy && diagonalUnder(builder, body[1]).has_value();
}

// The one-body matrix's terms give the record's "N terms": the rooted iteration is
// in the use, written once (never inverted).
std::string rootedIterationDescription(const FourierEnergyOperands &matrix) {
  return std::format("{} terms", matrix.plan.terms.size());
}

mlir::LogicalResult emitRootedIteration(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto each = builder.operands(parts[1]);
  const auto body = builder.operands(each[3]);
  const auto root = builder.wires(builder.operands(parts[0]).front());
  const auto iterated = builder.wires(each[0]);
  const auto range = builder.operands(each[1]);
  const auto count = range.size() == 2 ? builder.value(range[1]) : std::nullopt;
  // the modes: the register z's qubit is taken from (z(modes.bit(value)))
  const auto atValue = builder.operands(body[0]).front();
  const auto modes =
      builder.verbOf(atValue) == Verb::qubitAt ? builder.wires(builder.operands(atValue).front()) : std::nullopt;
  const auto found = foundDiagonal(builder, *diagonalUnder(builder, body[1]));
  if (!root || !iterated || !count || !modes || !found.matrix || !found.basis)
    return builder.stop(node, "a rooted iteration whose registers or matrices are not resolved");
  builder.emit(Step{.kind = &rootedIteration,
                    .wires = {*root, *modes, *iterated},
                    .values = {*count, found.basis->side},
                    .payload = std::make_shared<const FourierEnergyOperands>(*found.matrix),
                    .source = builder.sourceOf(node),
                    .description = rootedIterationDescription(*found.matrix)});
  return mlir::success();
}

constexpr std::uint8_t passBit(PricePass pass) { return static_cast<std::uint8_t>(1U << static_cast<unsigned>(pass)); }

// ---- Stars: the anchor's window on a torus (StarsNetwork) and the local action's Pauli words ----

// The terms a sum or a product is made of (the term itself when it is neither).
void termsOf(const StepBuilder &builder, Term term, Verb verb, llvm::SmallVectorImpl<Term> &out) {
  llvm::SmallVector<Term, 8> pending{term};
  while (!pending.empty()) {
    const Term next = pending.pop_back_val();
    if (builder.verbOf(next) != verb) {
      out.push_back(next);
      continue;
    }
    const auto parts = builder.operands(next);
    pending.append(parts.rbegin(), parts.rend());
  }
}

// NOLINTNEXTLINE(misc-no-recursion): one level per nesting below the term, at most 6 (stops at depth 6)
bool readsBinder(const StepBuilder &builder, Term term, unsigned depth = 0) {
  if (builder.verbOf(term) == Verb::binder)
    return true;
  if (depth == 6)
    return true; // too deep to tell: counted as reading one (not an offset)
  for (const Term part : builder.operands(term))
    if (readsBinder(builder, part, depth + 1))
      return true;
  return false;
}

// One summand stride * mod(binder + offset, extent) of a torus position (stride and offset absent where 1 and 0).
struct TorusSummand {
  llvm::SmallVector<Term, 2> strides; // their product is the stride (none: 1)
  Term binder;
  std::optional<Term> offset;
  Term extent;
};

std::optional<TorusSummand> torusSummand(const StepBuilder &builder, Term summand) {
  llvm::SmallVector<Term, 3> factors;
  termsOf(builder, summand, Verb::multiply, factors);
  std::optional<Term> modulo;
  llvm::SmallVector<Term, 2> strides;
  for (const Term factor : factors) {
    if (builder.verbOf(factor) == Verb::modulo && !modulo)
      modulo = factor;
    else if (!readsBinder(builder, factor))
      strides.push_back(factor);
    else
      return std::nullopt;
  }
  if (!modulo)
    return std::nullopt;
  const auto parts = builder.operands(*modulo);
  if (parts.size() != 2 || readsBinder(builder, parts[1]))
    return std::nullopt;
  llvm::SmallVector<Term, 2> added;
  termsOf(builder, parts[0], Verb::add, added);
  std::optional<Term> binder;
  std::optional<Term> offset;
  for (const Term term : added) {
    if (builder.verbOf(term) == Verb::binder && !binder)
      binder = term;
    else if (!readsBinder(builder, term) && !offset)
      offset = term;
    else
      return std::nullopt;
  }
  if (!binder)
    return std::nullopt;
  return TorusSummand{.strides = std::move(strides), .binder = *binder, .offset = offset, .extent = parts[1]};
}

// gather's operands: q, places, the n pointers, their n binders, the positions.
struct GatherParts {
  Term modes;
  Term places;
  llvm::ArrayRef<Term> pointers;
  llvm::ArrayRef<Term> binders;
  llvm::ArrayRef<Term> positions;
};
std::optional<GatherParts> gatherParts(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto n = static_cast<std::size_t>(builder.literalOf(node));
  if (parts.size() < 2 + (2 * n))
    return std::nullopt;
  return GatherParts{.modes = parts[0],
                     .places = parts[1],
                     .pointers = parts.slice(2, n),
                     .binders = parts.slice(2 + n, n),
                     .positions = parts.drop_front(2 + (2 * n))};
}

// The torus form: every position a sum over the pointers of stride * mod(pointer + offset, extent). (The anchored
// form's positions hold no modulo: exactly one of the two accepts a gather.)
bool acceptsTorusGather(const StepBuilder &builder, Term node) {
  const auto parts = gatherParts(builder, node);
  if (!parts || parts->pointers.size() != 3 || parts->positions.empty())
    return false;
  for (const Term position : parts->positions) {
    llvm::SmallVector<Term, 3> summands;
    termsOf(builder, position, Verb::add, summands);
    if (summands.size() != parts->pointers.size())
      return false;
    for (const Term summand : summands)
      if (!torusSummand(builder, summand))
        return false;
  }
  return true;
}

// Reads the torus's geometry and checks it is the network's: the pointers are (lane, x, y) with strides (L^2, L, 1)
// and extents (2, L, L); each position k reads the window's site (t_x, t_y) in lane l at the anchor as
// mod(lane + l, 2), mod(x + t_x - 1, L), mod(y + t_y - 1, L) (the anchor at the window's (1, 1)); place k is that
// site's mode at the anchor 0: l L^2 + t_x L + t_y.
mlir::LogicalResult emitTorusGather(StepBuilder &builder, Term node) {
  const auto parts = gatherParts(builder, node);
  auto &x = builder.exact();
  const auto modes = builder.wires(parts->modes);
  const auto places = builder.wires(parts->places);
  std::array<std::optional<Wires>, 3> pointers;
  for (std::size_t k = 0; k < 3; ++k)
    pointers[k] = builder.wires(parts->pointers[k]);
  if (!modes || !places || !pointers[0] || !pointers[1] || !pointers[2] || modes->spans.size() != 1 ||
      places->spans.size() != parts->positions.size())
    return builder.stop(node, "a gather on a torus whose registers are not resolved");
  const auto equal = [&](XId left, XId right) { return x.is_zero(x.sub(left, right)) == math::Truth::yes; };
  const auto valueOr = [&](std::optional<Term> term, std::int64_t fallback) -> std::optional<XId> {
    return term ? builder.value(*term) : std::optional<XId>(x.number(Rational(fallback)));
  };
  std::optional<XId> side;
  TorusWindow window;
  for (const auto [k, position] : llvm::enumerate(parts->positions)) {
    llvm::SmallVector<Term, 3> summands;
    termsOf(builder, position, Verb::add, summands);
    std::array<std::optional<std::int64_t>, 3> offsets;
    std::array<std::optional<XId>, 3> strides;
    std::array<std::optional<XId>, 3> extents;
    for (const Term term : summands) {
      const auto summand = torusSummand(builder, term);
      const auto pointer =
          llvm::find_if(parts->binders, [&](Term binder) { return binder.position == summand->binder.position; });
      if (pointer == parts->binders.end())
        return builder.stop(node, "a gather position that reads no pointer of its own");
      const auto at = static_cast<std::size_t>(pointer - parts->binders.begin());
      const auto offset = valueOr(summand->offset, 0);
      const auto rational = offset ? x.rational(*offset) : std::nullopt;
      const auto whole =
          rational && rational->is_integer() ? rational->numerator().as_int64_safe_to_add() : std::nullopt;
      if (offsets[at] || !whole)
        return builder.stop(node, "a gather position whose offsets are not whole numbers, one a pointer");
      offsets[at] = whole;
      strides[at] = x.number(Rational(1));
      for (const Term factor : summand->strides) {
        const auto stride = builder.value(factor);
        strides[at] = stride && strides[at] ? std::optional<XId>(x.mul(*strides[at], *stride)) : std::nullopt;
      }
      extents[at] = builder.value(summand->extent);
    }
    if (!strides[0] || !strides[1] || !strides[2] || !extents[0] || !extents[1] || !extents[2])
      return builder.stop(node, "a gather position on a torus whose sizes are not resolved");
    if (!side)
      side = *extents[1];
    const XId L = *side;
    if (!equal(*extents[0], x.number(Rational(2))) || !equal(*extents[1], L) || !equal(*extents[2], L) ||
        !equal(*strides[0], x.mul(L, L)) || !equal(*strides[1], L) || !equal(*strides[2], x.number(Rational(1))) ||
        *offsets[0] < 0 || *offsets[0] > 1 || *offsets[1] < -1 || *offsets[2] < -1)
      return builder.stop(node, "a gather on a torus other than two lanes of L x L sites at strides L^2, L, 1");
    const Site site{.x = static_cast<std::uint64_t>(*offsets[1] + 1), .y = static_cast<std::uint64_t>(*offsets[2] + 1)};
    const Span &place = places->spans[k];
    const XId mode = x.add(std::vector<XId>{x.mul(x.number(Rational(*offsets[0])), x.mul(L, L)),
                                            x.mul(x.number(Rational(static_cast<std::int64_t>(site.x))), L),
                                            x.number(Rational(static_cast<std::int64_t>(site.y)))});
    if (place.slot != modes->spans.front().slot || !equal(place.width, x.number(Rational(1))) ||
        !equal(x.sub(place.start, modes->spans.front().start), mode))
      return builder.stop(node, "a gather whose places are not its window's sites at the anchor 0");
    // the targets, once each, in the order the positions name them (each in both lanes)
    if (*offsets[0] == 0)
      window.targets.push_back(site);
  }
  builder.emit(Step{.kind = &torusNetwork,
                    .wires = {*modes, *pointers[0], *pointers[1], *pointers[2]},
                    .values = {*side, x.mul(*side, *side), *side, x.number(Rational(1))},
                    .payload = std::make_shared<const TorusWindow>(std::move(window)),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

mlir::LogicalResult priceTorusNetwork(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates || step.pairedWithEarlier)
    return mlir::success(); // a compute pair is priced once, by its first half (both passes)
  auto &x = ctx.exact;
  const auto n = [&](std::int64_t v) { return x.number(Rational(v)); };
  const auto &targets = payloadOf<TorusWindow>(step).targets;
  const XId L = step.values[0];
  const XId passes = n(step.pairedWithLater ? 2 : 1);
  // the lemma, by L: the trees' site exchanges and the root network's, two lanes each, and the targets' lane
  // exchanges, each one AND, both directions; the chains' ANDs once; the network's Cliffords both ways
  const XId sites =
      x.add(StarsNetwork::treeExchanges(x, L), n(static_cast<std::int64_t>(StarsNetwork::rootExchanges(targets))));
  const XId lanes = n(static_cast<std::int64_t>(targets.size()));
  const XId toggleAnds = StarsNetwork::chainAnds(x, L);
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::andGate, .count = x.add(x.mul(passes, x.add(x.mul(n(2), sites), lanes)), toggleAnds)});
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::x, .controls = 1, .count = x.mul(passes, StarsNetwork::cliffords(x, L, targets))});
  ctx.workspace.push_back(x.add(toggleAnds, n(1)));
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

// The networks whose forward pass is written and backward pass is not yet, by the lane qubit they run on: the chains a
// forward pass opens stay open to the backward pass (which the inverse step, read again from the term, writes). Kept
// by the write (WriteContext::kept), so a write that stops between the two passes leaves nothing for the next.
using OpenNetworks = std::vector<std::pair<circuit::Qubit, std::shared_ptr<StarsNetwork>>>;
const char kOpenNetworks = 0; // the key of the write's open networks among what it keeps

OpenNetworks &openNetworksOf(WriteContext &ctx) {
  const auto kept = llvm::find_if(ctx.kept, [](const auto &entry) { return entry.first == &kOpenNetworks; });
  if (kept != ctx.kept.end())
    return *std::static_pointer_cast<OpenNetworks>(std::const_pointer_cast<void>(kept->second));
  auto made = std::make_shared<OpenNetworks>();
  OpenNetworks &networks = *made;
  ctx.kept.emplace_back(&kOpenNetworks, std::move(made));
  return networks;
}

mlir::LogicalResult writeTorusNetwork(WriteContext &ctx, const Step &step) {
  OpenNetworks &openNetworks = openNetworksOf(ctx);
  MARBLE_CHECK(modes, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(lane, ctx.qubits(step.wires[1]));
  MARBLE_CHECK(xs, ctx.qubits(step.wires[2]));
  MARBLE_CHECK(ys, ctx.qubits(step.wires[3]));
  MARBLE_CHECK(side, indexAt(ctx.lower, step.values[0], "a star"));
  std::array<std::uint64_t, 3> strides{};
  for (std::size_t k = 0; k < 3; ++k) {
    MARBLE_CHECK(stride, indexAt(ctx.lower, step.values[1 + k], "a star"));
    strides[k] = *stride;
  }
  if (lane->size() != 1)
    return ctx.internalError(step, "A torus's lane is one qubit");
  const circuit::Qubit key = lane->front();
  const TorusRegisters registers{.modes = *modes,
                                 .x = *xs,
                                 .y = *ys,
                                 .lane = key,
                                 .mode = [strides](std::uint64_t l, std::uint64_t sx, std::uint64_t sy) {
                                   return (l * strides[0]) + (sx * strides[1]) + (sy * strides[2]);
                                 }};
  if (!step.inverse) {
    auto made = StarsNetwork::forSide(*side, payloadOf<TorusWindow>(step).targets);
    if (!made) {
      ctx.builder().reject(std::move(made).error());
      return mlir::failure();
    }
    auto network = std::make_shared<StarsNetwork>(std::move(*made));
    network->forward(ctx.builder(), registers);
    std::erase_if(openNetworks, [&](const auto &open) { return open.first == key; });
    openNetworks.emplace_back(key, std::move(network));
    return mlir::success();
  }
  const auto open = llvm::find_if(openNetworks, [&](const auto &entry) { return entry.first == key; });
  if (open == openNetworks.end())
    return ctx.internalError(step, "A torus network's backward pass is written after its forward pass");
  const auto network = open->second;
  openNetworks.erase(open);
  network->backward(ctx.builder(), registers);
  return mlir::success();
}

const TorusPauli *torusPauliOf(const StepBuilder &builder, Term matrix) {
  const auto *found = builder.found(matrix);
  return found ? found->as<TorusPauli>() : nullptr;
}

// rotate_about(a rotation's generator -i P_b P_a, modes, angle): the angle is -theta (the cascade W') or +theta
// (W'^dagger).
bool acceptsTorusRotation(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return parts.size() == 3 && builder.verbOf(parts[0]) == Verb::exactNumber;
}

mlir::LogicalResult emitTorusRotation(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *word = torusPauliOf(builder, parts[0]);
  const auto modes = builder.wires(parts[1]);
  const auto angle = builder.value(parts[2]);
  if (!word || word->role != TorusPauliRole::rotation || !modes || !angle)
    return builder.stop(node, "rotate_about a matrix that holds no rotation of a star's cascade");
  auto &x = builder.exact();
  const XId theta = word->star->balanced.rotations[word->rotation].theta;
  std::int64_t sign = 0;
  if (x.is_zero(x.add(*angle, theta)) == math::Truth::yes)
    sign = 1;
  else if (x.is_zero(x.sub(*angle, theta)) == math::Truth::yes)
    sign = -1;
  else
    return builder.stop(node, "rotate_about a star's generator at an angle other than its rotation's");
  builder.noteFound(std::make_shared<const declaration::FoundValue>(*builder.found(parts[0])));
  builder.emit(Step{.kind = &torusRotation,
                    .wires = {*modes},
                    .values = {x.number(Rational(sign))},
                    .payload = std::make_shared<const TorusPauli>(*word),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

mlir::LogicalResult priceTorusRotation(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  auto &x = ctx.exact;
  const auto &word = payloadOf<TorusPauli>(step);
  const XId L = x.size(word.star->extents[kXDigit]);
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::x, .controls = 1, .count = rotationCliffords(x, *word.star, L, word.rotation)});
  ctx.inventory.groups.push_back(select::GateGroup{.kind = select::GateKind::ry,
                                                   .angle = word.star->balanced.rotations[word.rotation].theta,
                                                   .count = x.number(Rational(1))});
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeTorusRotation(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(modes, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(sign, ctx.count(step.values[0]));
  const auto &word = payloadOf<TorusPauli>(step);
  auto &exact = ctx.lower.exact;
  MARBLE_CHECK(side, indexAt(ctx.lower, exact.size(word.star->extents[kXDigit]), "a star"));
  MARBLE_CHECK(theta, valueAt(ctx.lower, word.star->balanced.rotations[word.rotation].theta, "a star's rotation"));
  const std::int64_t written =
      static_cast<std::int64_t>((*sign == math::Integer(1) ? 1 : -1) * (step.inverse ? -1 : 1));
  TranslatedPauliFrame(ctx.builder(), exact, *word.star, *modes, *side).pair_rotation(word.rotation, written, *theta);
  return mlir::success();
}

// pauli_word(the carrier member, or -i times the head's Majorana, modes): written under the controls in force.
bool acceptsTorusPauli(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return parts.size() == 2 && builder.verbOf(parts[0]) == Verb::exactNumber;
}

// The carrier's word gives the record's "N members": the cascade's rotations
// and its carrier.
std::string torusPauliDescription(const TorusPauli &word) {
  return word.role == TorusPauliRole::carrier ? std::format("{} members", word.star->balanced.rotations.size() + 1)
                                              : std::string();
}

mlir::LogicalResult emitTorusPauli(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *word = torusPauliOf(builder, parts[0]);
  const auto modes = builder.wires(parts[1]);
  if (!word || word->role == TorusPauliRole::rotation || !modes)
    return builder.stop(node, "pauli_word of a matrix that holds no word of a star's window");
  builder.noteFound(std::make_shared<const declaration::FoundValue>(*builder.found(parts[0])));
  builder.emit(Step{.kind = &torusPauli,
                    .wires = {*modes},
                    .payload = std::make_shared<const TorusPauli>(*word),
                    .source = builder.sourceOf(node),
                    .description = torusPauliDescription(*word)});
  return mlir::success();
}

mlir::LogicalResult priceTorusPauli(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  auto &x = ctx.exact;
  const auto &word = payloadOf<TorusPauli>(step);
  const auto &star = *word.star;
  const XId L = x.size(star.extents[kXDigit]);
  const bool carrier = word.role == TorusPauliRole::carrier;
  const auto gates =
      carrier ? memberGatesInWindow(star, star.balanced.carrier)
              : std::vector<GateWithEarlierQubitSignInWindow>{{.lane = 0, .x = star.head.x, .y = star.head.y}};
  const auto from = ctx.inventory.groups.size();
  ctx.inventory.groups.push_back(select::GateGroup{
      .kind = select::GateKind::x, .controls = ctx.controls.count, .count = pauliCliffords(x, gates, L)});
  // the carrier's phase and the head's (-i), on the controls
  const int phase = carrier ? memberPhase(star, star.balanced.carrier, product(gates).phase) : 3;
  if (phase != 0)
    ctx.inventory.groups.push_back(
        select::GateGroup{.kind = select::GateKind::gphase,
                          .controls = ctx.controls.count,
                          .angle = x.mul(x.number(*Rational::fraction(math::Integer(phase), math::Integer(2))), x.pi()),
                          .count = x.number(Rational(1))});
  markUncontrolled(ctx, step, from);
  return mlir::success();
}

mlir::LogicalResult writeTorusPauli(WriteContext &ctx, const Step &step) {
  MARBLE_CHECK(modes, ctx.qubits(step.wires[0]));
  const auto &word = payloadOf<TorusPauli>(step);
  auto &exact = ctx.lower.exact;
  MARBLE_CHECK(side, indexAt(ctx.lower, exact.size(word.star->extents[kXDigit]), "a star"));
  TranslatedPauliFrame frame(ctx.builder(), exact, *word.star, *modes, *side);
  // the controls in force go on the word's own gates only: a Y is S·X·S† with only its X controlled,
  // which the builder's controls in force would put on the S and S† too (two controlled phases, 6 T the price has not)
  const std::vector<circuit::Control> own(ctx.builder().inForce().begin(), ctx.builder().inForce().end());
  const circuit::CircuitBuilder::Uncontrolled none(ctx.builder());
  if (word.role == TorusPauliRole::carrier)
    frame.carrier(own);
  else
    frame.head(own);
  return mlir::success();
}

// Where the star has no price at a target: the network needs L a power of two of at least 4.
std::optional<MissingPrice> torusMissingPrice(const Step &step, math::ExactExprs &exact, const math::Names &names) {
  return payloadOf<TorusPauli>(step).star->missingPrice(exact, names);
}

} // namespace manybody

using namespace manybody;

const StepKind andChain{
    .name = "chain of ANDs", .passes = passBit(PricePass::gates), .price = priceAndChain, .write = writeAndChain};
const StepKind modeFourier{.name = "basis change of a torus's modes",
                           .passes = passBit(PricePass::gates),
                           .price = priceModeFourier,
                           .write = writeModeFourier,
                           .samePayload = samePayloadAs<TorusFourier>};
const StepKind diagonalWeights{.name = "state of a diagonal's magnitudes",
                               .passes = passBit(PricePass::gates),
                               .price = priceDiagonalWeights,
                               .write = writeDiagonalWeights,
                               .samePayload = samePayloadAs<FourierEnergyOperands>};
const StepKind rootedIteration{.name = "rooted unary iteration",
                               .passes = passBit(PricePass::gates),
                               .price = priceRootedIteration,
                               .write = writeRootedIteration,
                               .inverse = noInverse,
                               .samePayload = samePayloadAs<FourierEnergyOperands>};

const StepKind torusNetwork{.name = "network of a torus's window",
                            .passes = passBit(PricePass::gates),
                            .price = priceTorusNetwork,
                            .write = writeTorusNetwork,
                            .samePayload = samePayloadAs<TorusWindow>,
                            .writtenWires = 0b0001}; // the modes; the pointers are read
const StepKind torusRotation{.name = "rotation of a star's cascade",
                             .passes = passBit(PricePass::gates),
                             .price = priceTorusRotation,
                             .write = writeTorusRotation,
                             .samePayload = samePayloadAs<TorusPauli>,
                             .missingPrice = torusMissingPrice};
const StepKind torusPauli{.name = "Pauli word of a star's window",
                          .passes = passBit(PricePass::gates),
                          .price = priceTorusPauli,
                          .write = writeTorusPauli,
                          .samePayload = samePayloadAs<TorusPauli>,
                          .underControls = true,
                          .missingPrice = torusMissingPrice};

} // namespace marble::construct::steps
