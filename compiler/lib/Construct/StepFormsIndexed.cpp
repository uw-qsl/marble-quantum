// The kinds and forms of a family of operators indexed by a tuple (StepFormsIndexed.h): each kind writes with the
// family's writer (IndexedOperatorRegisters) on the registers the list opened and prices with its lemma
// (AnchoredLemma), stage by stage.

#include "Construct/StepFormsIndexed.h"

#include <utility>

#include "Construct/AnchoredLemma.h"
#include "Construct/IndexedOperatorRegisters.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/StateTerm.h"
#include "marble/Support/Check.h"

namespace marble::construct::steps {
namespace indexed {
namespace {

const IndexedWindow &windowOf(const Step &step) { return *static_cast<const IndexedWindow *>(step.payload.get()); }

bool sameWindow(const void *left, const void *right) {
  return *static_cast<const IndexedWindow *>(left) == *static_cast<const IndexedWindow *>(right);
}

// The window a gather's position names: anchor_positions(window) writes each position as the window's found value
// read at the pointers' values.
const IndexedWindow *windowOfPosition(const StepBuilder &builder, Term position) {
  if (builder.verbOf(position) != Verb::valueAt)
    return nullptr;
  const auto operands = builder.operands(position);
  const auto *found = operands.empty() ? nullptr : builder.found(operands.front());
  return found ? found->as<IndexedWindow>() : nullptr;
}

// gather's operands: the qubits, the places, the pointers, a binder a pointer, then the positions.
struct GatherOperands {
  Term qubits;
  Term places;
  llvm::ArrayRef<Term> pointers;
  llvm::ArrayRef<Term> binders;
  llvm::ArrayRef<Term> positions;
};
std::optional<GatherOperands> gatherOperands(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto pointers = static_cast<std::size_t>(builder.literalOf(node));
  if (parts.size() < 2 + (2 * pointers))
    return std::nullopt;
  return GatherOperands{.qubits = parts[0],
                        .places = parts[1],
                        .pointers = parts.slice(2, pointers),
                        .binders = parts.slice(2 + pointers, pointers),
                        .positions = parts.drop_front(2 + (2 * pointers))};
}

mlir::LogicalResult priceWindowGather(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  AnchoredLemma lemma(ctx.exact, ctx.queries, *windowOf(step).family);
  std::vector<select::Inventory> passes;
  lemma.windowPasses(passes, step.inverse);
  for (select::Inventory &one : passes) {
    llvm::append_range(ctx.inventory.groups, one.groups);
    ctx.workspace.push_back(one.temporaries);
  }
  ctx.weaken(select::CountBound{});
  return mlir::success();
}

mlir::LogicalResult writeWindowGather(WriteContext &ctx, const Step &step) {
  const IndexedWindow &window = windowOf(step);
  MARBLE_CHECK(system, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(places, ctx.qubits(step.wires[1]));
  std::vector<std::vector<circuit::Qubit>> index;
  for (const Wires &wires : llvm::ArrayRef(step.wires).drop_front(2)) {
    MARBLE_CHECK(qubits, ctx.qubits(wires));
    index.emplace_back(qubits->begin(), qubits->end());
  }
  // every gate runs under controls of its own, which start at the one qubit the step is written under
  const auto inForce = ctx.builder().inForce();
  if (inForce.size() != 1 || !inForce.front().value)
    return ctx.internalError(step, "A window is gathered under one qubit, the one that holds the controls in force");
  const circuit::Qubit root = inForce.front().qubit;
  const circuit::CircuitBuilder::Uncontrolled none(ctx.builder());
  IndexedOperatorRegisters registers(ctx.lower, *window.family, *system);
  MARBLE_CHECK_OK(registers.adopt(std::move(index), root, std::vector<circuit::Qubit>(places->begin(), places->end())));
  const std::size_t anchors = window.family->dense->anchors.size();
  return step.inverse ? registers.passes(anchors, 2 * anchors) : registers.passes(0, anchors);
}

std::optional<Step> noInverse(const Step &) { return std::nullopt; }

const IndexedWords &wordsOf(const Step &step) { return *static_cast<const IndexedWords *>(step.payload.get()); }

bool sameWords(const void *left, const void *right) {
  return *static_cast<const IndexedWords *>(left) == *static_cast<const IndexedWords *>(right);
}

mlir::LogicalResult priceWordsIteration(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  AnchoredLemma lemma(ctx.exact, ctx.queries, *wordsOf(step).family);
  std::vector<select::Inventory> stretches;
  lemma.wordsIteration(stretches);
  if (!wordsOf(step).family->restore.empty())
    stretches.push_back(lemma.shifts(wordsOf(step).family->restore));
  for (select::Inventory &one : stretches) {
    llvm::append_range(ctx.inventory.groups, one.groups);
    ctx.workspace.push_back(one.temporaries);
  }
  ctx.weaken(select::CountBound{});
  return mlir::success();
}

mlir::LogicalResult writeWordsIteration(WriteContext &ctx, const Step &step) {
  const IndexedWords &words = wordsOf(step);
  MARBLE_CHECK(system, ctx.qubits(step.wires[0]));
  MARBLE_CHECK(choice, ctx.qubits(step.wires[1]));
  std::vector<std::vector<circuit::Qubit>> index;
  for (const Wires &wires : llvm::ArrayRef(step.wires).drop_front(2)) {
    MARBLE_CHECK(qubits, ctx.qubits(wires));
    index.emplace_back(qubits->begin(), qubits->end());
  }
  // the root, and with more than one word its copy for the monomials' tree; every gate runs under controls of its own
  const auto inForce = ctx.builder().inForce();
  const bool several = words.family->words.size() > 1;
  if (inForce.size() != (several ? 2U : 1U) || llvm::any_of(inForce, [](circuit::Control c) { return !c.value; }))
    return ctx.internalError(step, "An indexed family's words run under the qubit that holds the controls in force, "
                                   "and under a copy of it where there are several");
  const circuit::Qubit root = inForce.front().qubit;
  const std::optional<circuit::Qubit> tree = several ? std::optional(inForce.back().qubit) : std::nullopt;
  const circuit::CircuitBuilder::Uncontrolled none(ctx.builder());
  IndexedOperatorRegisters registers(ctx.lower, *words.family, *system);
  MARBLE_CHECK_OK(registers.adopt(std::move(index), root, {}));
  MARBLE_CHECK_OK(registers.apply_words(*choice, tree));
  // a weight's state is unprepared from the registers' own values: the shifts the words left are undone
  return registers.shifts(words.family->restore);
}

// What the words' form reads of its term.
struct WordsUse {
  Term root;
  std::optional<Term> copy;
  std::optional<Term> choice;
  Term indices;
  Term system;
  Term coefficients; // the phase's angle
  const IndexedWords *words = nullptr;
};

// controlled_by(a qubit, body): the qubit and the body.
std::optional<std::pair<Term, Term>> underQubit(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  if (builder.verbOf(node) != Verb::controlled || parts.size() != 2 || builder.verbOf(parts[0]) != Verb::wireIs ||
      builder.operands(parts[0]).empty())
    return std::nullopt;
  return std::pair(builder.operands(parts[0]).front(), parts[1]);
}

// sequence(for_each_value_of(indices, t -> pauli_word(value_at(value_at(words, m), t), q)), phase(angle)) into `use`.
bool readWord(const StepBuilder &builder, Term body, WordsUse &use) {
  using marble::declaration::detail::EachValue;
  const auto steps = builder.operands(body);
  if (builder.verbOf(body) != Verb::sequence || steps.size() != 2 || builder.verbOf(steps[0]) != Verb::eachValue ||
      builder.literalOf(steps[0]) != static_cast<int>(EachValue::everyCode) ||
      builder.verbOf(steps[1]) != Verb::phaseBy)
    return false;
  const auto each = builder.operands(steps[0]);
  if (each.size() != 3 || builder.verbOf(each[2]) != Verb::pauliWord)
    return false;
  const auto word = builder.operands(each[2]);
  // value_at(value_at(words, m), t): operands {t, {m, words}}
  const auto atTuple =
      word.size() == 2 && builder.verbOf(word[0]) == Verb::valueAt ? builder.operands(word[0]) : llvm::ArrayRef<Term>();
  const auto atMonomial =
      atTuple.size() == 2 && atTuple[0].position == each[1].position && builder.verbOf(atTuple[1]) == Verb::valueAt
          ? builder.operands(atTuple[1])
          : llvm::ArrayRef<Term>();
  const auto *found = atMonomial.size() == 2 ? builder.found(atMonomial[1]) : nullptr;
  use.words = found ? found->as<IndexedWords>() : nullptr;
  use.indices = each[0];
  use.system = word.size() == 2 ? word[1] : each[0];
  use.coefficients = steps[1];
  return use.words != nullptr;
}

std::optional<WordsUse> wordsUse(const StepBuilder &builder, Term node) {
  using marble::declaration::detail::EachValue;
  const auto outer = underQubit(builder, node);
  if (!outer)
    return std::nullopt;
  WordsUse use{.root = outer->first, .indices = node, .system = node, .coefficients = node};
  if (const auto inner = underQubit(builder, outer->second)) {
    // several words: under the root's copy, for each value of the choice register
    const auto each = builder.operands(inner->second);
    if (builder.verbOf(inner->second) != Verb::eachValue ||
        builder.literalOf(inner->second) != static_cast<int>(EachValue::inRange) || each.size() != 5 ||
        !readWord(builder, each[3], use))
      return std::nullopt;
    use.copy = inner->first;
    use.choice = each[0];
    return use;
  }
  return readWord(builder, outer->second, use) ? std::optional(use) : std::nullopt;
}

// ---- the weight ----

const IndexedWeight &weightOf(const Step &step) { return *static_cast<const IndexedWeight *>(step.payload.get()); }

bool sameWeight(const void *left, const void *right) {
  return *static_cast<const IndexedWeight *>(left) == *static_cast<const IndexedWeight *>(right);
}

// The weight's tables at the target, made where its state is prepared and kept by the write (WriteContext::kept) until
// that state is unprepared: the sign pass and the unpreparation between read the same tables.
mlir::FailureOr<std::shared_ptr<const WeightTables>> tablesOf(WriteContext &ctx, IndexedOperatorRegisters &registers,
                                                              const IndexedOperatorOperands *family) {
  const auto open = llvm::find_if(ctx.kept, [&](const auto &entry) { return entry.first == family; });
  if (open != ctx.kept.end())
    return std::static_pointer_cast<const WeightTables>(open->second);
  MARBLE_CHECK(made, registers.weightTables());
  auto tables = std::make_shared<const WeightTables>(*std::move(made));
  ctx.kept.emplace_back(family, tables);
  return tables;
}

mlir::FailureOr<std::vector<std::vector<circuit::Qubit>>> indexQubits(WriteContext &ctx, llvm::ArrayRef<Wires> wires) {
  std::vector<std::vector<circuit::Qubit>> index;
  for (const Wires &one : wires) {
    MARBLE_CHECK(qubits, ctx.qubits(one));
    index.emplace_back(qubits->begin(), qubits->end());
  }
  return index;
}

mlir::LogicalResult priceWeightedIndexState(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  AnchoredLemma lemma(ctx.exact, ctx.queries, *weightOf(step).family);
  select::Inventory state = lemma.prepare();
  llvm::append_range(ctx.inventory.groups, state.groups);
  ctx.workspace.push_back(state.temporaries);
  ctx.weaken(select::CountBound{});
  return mlir::success();
}

mlir::LogicalResult writeWeightedIndexState(WriteContext &ctx, const Step &step) {
  const IndexedOperatorOperands *family = weightOf(step).family.get();
  MARBLE_CHECK(index, indexQubits(ctx, step.wires));
  const llvm::ArrayRef<circuit::Qubit> none;
  IndexedOperatorRegisters registers(ctx.lower, *family, none);
  MARBLE_CHECK_OK(registers.adopt(*std::move(index), std::nullopt, {}));
  MARBLE_CHECK(tables, tablesOf(ctx, registers, family));
  const mlir::LogicalResult written = registers.prepare(step.inverse, tables->get());
  if (step.inverse)
    std::erase_if(ctx.kept, [&](const auto &entry) { return entry.first == family; });
  return written;
}

mlir::LogicalResult priceWeightSign(PriceContext &ctx, const Step &step, PricePass pass) {
  if (pass != PricePass::gates)
    return mlir::success();
  const IndexedOperatorOperands &family = *weightOf(step).family;
  if (ctx.exact.is_zero(family.weight->negatives) == math::Truth::yes)
    return mlir::success();
  const AnchoredLemma lemma(ctx.exact, ctx.queries, family);
  select::Inventory sign = lemma.signPass();
  llvm::append_range(ctx.inventory.groups, sign.groups);
  ctx.workspace.push_back(sign.temporaries);
  ctx.weaken(select::CountBound{});
  return mlir::success();
}

mlir::LogicalResult writeWeightSign(WriteContext &ctx, const Step &step) {
  const IndexedOperatorOperands *family = weightOf(step).family.get();
  MARBLE_CHECK(index, indexQubits(ctx, step.wires));
  const auto inForce = ctx.builder().inForce();
  if (inForce.size() != 1 || !inForce.front().value)
    return ctx.internalError(step, "A weight's sign is written under one qubit, the one that holds the controls in "
                                   "force");
  const circuit::Qubit root = inForce.front().qubit;
  const circuit::CircuitBuilder::Uncontrolled none(ctx.builder());
  const llvm::ArrayRef<circuit::Qubit> system;
  IndexedOperatorRegisters registers(ctx.lower, *family, system);
  MARBLE_CHECK_OK(registers.adopt(*std::move(index), root, {}));
  MARBLE_CHECK(tables, tablesOf(ctx, registers, family));
  registers.signPass(**tables);
  return mlir::success();
}

// diagonal_entry(weight, t) of a matrix found as an indexed family's weight, read at the binder `at`.
const IndexedWeight *weightAt(const StepBuilder &builder, Term entry, Term at) {
  const auto operands = builder.operands(entry);
  if (builder.verbOf(entry) != Verb::valueAt || operands.size() != 2 || operands[0].position != at.position)
    return nullptr;
  const auto *found = builder.found(operands[1]);
  return found ? found->as<IndexedWeight>() : nullptr;
}

// f(g(x)): the operand of `inner` under `outer`, where the term is outer(inner(x), ...).
std::optional<Term> under(const StepBuilder &builder, Term term, Verb outer, Verb inner) {
  const auto first = builder.operands(term);
  if (builder.verbOf(term) != outer || first.empty() || builder.verbOf(first[0]) != inner ||
      builder.operands(first[0]).empty())
    return std::nullopt;
  return builder.operands(first[0]).front();
}

// The index registers a joined(...) names, one an index of the family.
std::optional<std::vector<Wires>> indexWires(StepBuilder &builder, Term joinedIndices,
                                             const IndexedOperatorOperands &family) {
  const auto registers = builder.operands(joinedIndices);
  if (builder.verbOf(joinedIndices) != Verb::joined || registers.size() != family.extents.size())
    return std::nullopt;
  std::vector<Wires> wires;
  for (const Term one : registers) {
    const auto read = builder.wires(one);
    if (!read)
      return std::nullopt;
    wires.push_back(*read);
  }
  return wires;
}

void windowFacts(const Step &step, DerivedFacts &facts) {
  const IndexedWindow &window = windowOf(step);
  if (!window.multiplicity) {
    facts.states.clear();
    return;
  }
  const DenseWindow &dense = *window.family->dense;
  facts.states = {StateTerm{.multiplicity = *window.multiplicity,
                            .width = static_cast<unsigned>(dense.anchors.size()),
                            .kappa = dense.kappa}};
}

} // namespace

bool acceptsWindowGather(const StepBuilder &builder, Term node) {
  const auto parts = gatherOperands(builder, node);
  return parts && !parts->positions.empty() &&
         llvm::all_of(parts->positions, [&](Term position) { return windowOfPosition(builder, position) != nullptr; });
}

mlir::LogicalResult emitWindowGather(StepBuilder &builder, Term node) {
  const auto parts = gatherOperands(builder, node);
  const IndexedWindow *window = windowOfPosition(builder, parts->positions.front());
  const auto system = builder.wires(parts->qubits);
  const auto places = builder.wires(parts->places);
  if (!system || !places)
    return builder.stop(node, "a gather of a window whose qubits are not resolved");
  const std::size_t anchors = window->family->dense ? window->family->dense->anchors.size() : 0;
  if (anchors == 0 || parts->positions.size() != anchors || parts->pointers.size() != window->family->extents.size())
    return builder.stop(node, "a gather of a window takes a position an anchor and a pointer an index");
  for (const auto [anchor, position] : llvm::enumerate(parts->positions)) {
    const auto read = builder.operands(position);
    const bool binders = read.size() == 1 + parts->binders.size() &&
                         llvm::all_of(llvm::zip(read.drop_front(), parts->binders), [](const auto &pair) {
                           return std::get<0>(pair).position == std::get<1>(pair).position;
                         });
    if (windowOfPosition(builder, position) != window || !binders ||
        std::cmp_not_equal(builder.literalOf(position), anchor))
      return builder.stop(node, "a gather of a window takes anchor_positions(window), its anchors in order");
  }
  Step step{.kind = &windowGather,
            .wires = {*system, *places},
            .payload = std::make_shared<const IndexedWindow>(*window),
            .source = builder.sourceOf(node)};
  for (const Term pointer : parts->pointers) {
    const auto wires = builder.wires(pointer);
    if (!wires)
      return builder.stop(node, "a gather of a window whose index registers are not resolved");
    step.wires.push_back(*wires);
  }
  builder.emit(std::move(step));
  return mlir::success();
}

bool acceptsWordsIteration(const StepBuilder &builder, Term node) { return wordsUse(builder, node).has_value(); }

mlir::LogicalResult emitWordsIteration(StepBuilder &builder, Term node) {
  const auto use = wordsUse(builder, node);
  const IndexedOperatorOperands &family = *use->words->family;
  const auto root = builder.wires(use->root);
  const auto system = builder.wires(use->system);
  const auto indices = builder.wires(use->indices);
  if (!root || !system || !indices)
    return builder.stop(node, "the words of an indexed family on qubits that are not resolved");
  if (use->choice.has_value() != (family.words.size() > 1))
    return builder.stop(node,
                        "the words of an indexed family are chosen by a register exactly where there are several");
  // the phase turns by the argument of the word's own coefficient
  const auto angle = builder.operands(use->coefficients);
  const auto argument = angle.size() == 1 && builder.verbOf(angle[0]) == Verb::argument ? builder.operands(angle[0])
                                                                                        : llvm::ArrayRef<Term>();
  llvm::SmallVector<Term, 4> coefficients;
  if (argument.size() == 1 && builder.verbOf(argument[0]) == Verb::valueAt)
    llvm::append_range(coefficients, builder.operands(argument[0]).drop_front());
  else if (argument.size() == 1)
    coefficients.push_back(argument[0]);
  bool same = coefficients.size() == family.words.size();
  for (std::size_t m = 0; same && m < coefficients.size(); ++m) {
    const auto value = builder.value(coefficients[m]);
    same = value && builder.exact().is_zero(builder.exact().sub(*value, family.words[m].coef)) == math::Truth::yes;
  }
  if (!same)
    return builder.stop(node, "the phase of each word of an indexed family is the argument of its coefficient");
  // one register an index, the first index first: joined(indices) keeps one span a register that has a qubit
  Step step{.kind = &wordsIteration,
            .wires = {*system, Wires{}},
            .payload = std::make_shared<const IndexedWords>(*use->words),
            .source = builder.sourceOf(node),
            .description = "Pauli words"};
  if (use->choice) {
    const auto choice = builder.wires(*use->choice);
    if (!choice)
      return builder.stop(node, "the choice register of an indexed family's words is not resolved");
    step.wires[1] = *choice;
  }
  const auto registers = builder.operands(use->indices);
  if (builder.verbOf(use->indices) != Verb::joined || registers.size() != family.extents.size())
    return builder.stop(node, "the words of an indexed family run over joined(its index registers), one an index");
  for (const Term one : registers) {
    const auto wires = builder.wires(one);
    if (!wires)
      return builder.stop(node, "an index register of an indexed family's words is not resolved");
    step.wires.push_back(*wires);
  }
  // the two controls in force where written: the root, then its copy
  Condition condition{.tests = {Test{.kind = Test::Kind::one, .wires = *root}}};
  if (use->copy) {
    const auto copy = builder.wires(*use->copy);
    if (!copy)
      return builder.stop(node, "the copy of the root of an indexed family's words is not resolved");
    condition.tests.push_back(Test{.kind = Test::Kind::one, .wires = *copy});
  }
  MARBLE_CHECK(body, builder.block([&] {
    builder.emit(std::move(step));
    return mlir::success();
  }));
  builder.emit(Step{
      .kind = &controlled, .condition = std::move(condition), .blocks = {*body}, .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsWeightedIndexState(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  if (builder.literalOf(node) != static_cast<int>(marble::declaration::detail::TableKind::byIndex) || parts.size() != 3)
    return false;
  const auto magnitude = under(builder, parts[2], Verb::power, Verb::magnitude);
  return magnitude && weightAt(builder, *magnitude, parts[1]) != nullptr;
}

mlir::LogicalResult emitWeightedIndexState(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const IndexedWeight *weight = weightAt(builder, *under(builder, parts[2], Verb::power, Verb::magnitude), parts[1]);
  const auto exponent =
      builder.operands(parts[2]).size() == 2 ? builder.value(builder.operands(parts[2])[1]) : std::nullopt;
  const auto half =
      builder.exact().quotient(builder.exact().number(math::Rational(1)), builder.exact().number(math::Rational(2)));
  if (!exponent || builder.exact().is_zero(builder.exact().sub(*exponent, half)) != math::Truth::yes)
    return builder.stop(node, "the state of an indexed family's weight has the square roots of its magnitudes");
  const auto wires = indexWires(builder, parts[0], *weight->family);
  if (!wires || !weight->family->weight)
    return builder.stop(node, "the state of an indexed family's weight is prepared on joined(its index registers)");
  Step step{.kind = &weightedIndexState,
            .payload = std::make_shared<const IndexedWeight>(*weight),
            .source = builder.sourceOf(node)};
  step.wires.assign(wires->begin(), wires->end());
  builder.emit(std::move(step));
  return mlir::success();
}

// controlled_by(root, for_each_value_of(q, t -> phase(arg(diagonal_entry(weight, t))))): the weight and q.
std::optional<std::pair<const IndexedWeight *, Term>> weightSignOf(const StepBuilder &builder, Term node) {
  using marble::declaration::detail::EachValue;
  const auto outer = underQubit(builder, node);
  if (!outer || builder.verbOf(outer->second) != Verb::eachValue ||
      builder.literalOf(outer->second) != static_cast<int>(EachValue::everyCode))
    return std::nullopt;
  const auto each = builder.operands(outer->second);
  const auto entry = each.size() == 3 ? under(builder, each[2], Verb::phaseBy, Verb::argument) : std::nullopt;
  const IndexedWeight *weight = entry ? weightAt(builder, *entry, each[1]) : nullptr;
  return weight ? std::optional(std::pair(weight, each[0])) : std::nullopt;
}

bool acceptsWeightSign(const StepBuilder &builder, Term node) { return weightSignOf(builder, node).has_value(); }

mlir::LogicalResult emitWeightSign(StepBuilder &builder, Term node) {
  const auto sign = weightSignOf(builder, node);
  const auto root = builder.wires(underQubit(builder, node)->first);
  const auto wires = indexWires(builder, sign->second, *sign->first->family);
  if (!root || !wires || !sign->first->family->weight)
    return builder.stop(node, "the sign of an indexed family's weight runs over joined(its index registers)");
  Step step{.kind = &weightSign,
            .payload = std::make_shared<const IndexedWeight>(*sign->first),
            .source = builder.sourceOf(node)};
  step.wires.assign(wires->begin(), wires->end());
  MARBLE_CHECK(body, builder.block([&] {
    builder.emit(std::move(step));
    return mlir::success();
  }));
  builder.emit(Step{.kind = &controlled,
                    .condition = Condition{.tests = {Test{.kind = Test::Kind::one, .wires = *root}}},
                    .blocks = {*body},
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsWindowCompletion(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = parts.size() == 3 ? builder.found(parts[0]) : nullptr;
  return found && found->as<IndexedWindow>();
}

mlir::LogicalResult emitWindowCompletion(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = builder.found(parts[0]);
  const auto *window = found ? found->as<IndexedWindow>() : nullptr;
  const auto alpha = builder.value(parts[1]);
  const auto q = builder.wires(parts[2]);
  if (!window || !window->family->dense || !alpha || !q)
    return builder.stop(node, "unitary_completion of a window that holds no dense core");
  const DenseCore &core = window->family->dense->core;
  if (builder.exact().is_zero(builder.exact().sub(core.alpha, *alpha)) != math::Truth::yes)
    return builder.stop(node, "unitary_completion at a bound other than the one its window was solved at");
  builder.emit(Step{.kind = &unitaryCompletion,
                    .wires = {*q},
                    .values = {*alpha},
                    .payload = std::make_shared<const UnitaryCompletion>(UnitaryCompletion{.core = core}),
                    .source = builder.sourceOf(node),
                    .description = window->reindexed ? "dense window, reindexed" : "dense window"});
  return mlir::success();
}

} // namespace indexed

const StepKind windowGather{.name = "gather of an indexed window",
                            .passes = 1U << static_cast<unsigned>(PricePass::gates),
                            .price = indexed::priceWindowGather,
                            .write = indexed::writeWindowGather,
                            .samePayload = indexed::sameWindow,
                            .underControls = true,
                            .facts = indexed::windowFacts};
const StepKind weightedIndexState{.name = "state of an indexed family's weight",
                                  .passes = 1U << static_cast<unsigned>(PricePass::gates),
                                  .price = indexed::priceWeightedIndexState,
                                  .write = indexed::writeWeightedIndexState,
                                  .samePayload = indexed::sameWeight};
const StepKind weightSign{.name = "sign of an indexed family's weight",
                          .passes = 1U << static_cast<unsigned>(PricePass::gates),
                          .price = indexed::priceWeightSign,
                          .write = indexed::writeWeightSign,
                          .samePayload = indexed::sameWeight,
                          .underControls = true};
const StepKind wordsIteration{.name = "words of an indexed family",
                              .passes = 1U << static_cast<unsigned>(PricePass::gates),
                              .price = indexed::priceWordsIteration,
                              .write = indexed::writeWordsIteration,
                              .inverse = indexed::noInverse,
                              .samePayload = indexed::sameWords,
                              .underControls = true};

} // namespace marble::construct::steps
