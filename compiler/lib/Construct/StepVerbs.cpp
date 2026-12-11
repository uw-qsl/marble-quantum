// From CircuitWords.h's verbs to the step list: the builder and the one table of verb forms.

#include <format>
#include <mutex>
#include <numeric>
#include <set>
#include <string>

#include "Construct/CircuitWords.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/Registers.h"
#include "Construct/StepBases.h"
#include "Construct/StepFormsArithmeticMaps.h"
#include "Construct/StepFormsBlocks.h"
#include "Construct/StepFormsIndexed.h"
#include "Construct/StepFormsLoadedValues.h"
#include "Construct/StepFormsManyBody.h"
#include "Construct/StepFormsPhasesBits.h"
#include "Construct/StepFormsTransformsBases.h"
#include "Construct/StepList.h"
#include "Construct/StepPredicates.h"
#include "Construct/StepResidues.h"
#include "marble/Support/Check.h"
#include "marble/math/ExponentOfTwo.h"
#include "marble/math/Sorting.h"

namespace marble::construct::steps {
namespace {

using marble::declaration::detail::DeclarationBuild;
using marble::declaration::detail::Sort;
using marble::declaration::detail::TableKind;

Value number(math::ExactExprs &exact, std::int64_t value) { return exact.number(math::Rational(value)); }

// A declaration issue holds a view of its message: a stop's message is kept here, once per distinct text (stops are
// internal errors, so the set stays small).
std::string_view kept(std::string text) {
  static std::mutex guard;
  static std::set<std::string, std::less<>> messages;
  const std::scoped_lock lock(guard);
  return *messages.insert(std::move(text)).first;
}

} // namespace

// ---- the builder ----

StepBuilder::StepBuilder(OperandReader &reader, const marble::declaration::detail::Arena &terms,
                         math::ExactExprs &exact, std::string_view header, Value inputWidth, Value outputWidth)
    : reader_(reader), terms_(terms), exact_(exact) {
  list_.header_ = std::string(header);
  list_.inputWidth_ = inputWidth;
  list_.outputWidth_ = outputWidth;
  list_.blocks_.emplace_back();
  list_.root_ = 0;
  open_.push_back(0);
}

llvm::ArrayRef<Term> StepBuilder::operands(Term verb) const {
  const auto *node = terms_.find(verb);
  return node ? terms_.operands(*node) : llvm::ArrayRef<Term>();
}

Verb StepBuilder::verbOf(Term term) const {
  const auto *node = terms_.find(term);
  return node ? node->operation : Verb::wildcard;
}

std::int64_t StepBuilder::literalOf(Term term) const {
  const auto *node = terms_.find(term);
  if (!node)
    return 0;
  const auto magnitude = static_cast<std::int64_t>(node->literal.magnitude);
  return node->literal.negative ? -magnitude : magnitude;
}

std::optional<Wires> StepBuilder::wires(Term term) {
  return Traversal<std::optional<Wires>>::run(visit(&StepBuilder::wiresStep, this, term));
}

Traversal<std::optional<Wires>> StepBuilder::wiresStep(Term term) {
  const auto *node = terms_.find(term);
  if (!node)
    co_return std::nullopt;
  if (const auto relabelled = relabelled_.find(term.position); relabelled != relabelled_.end())
    co_return relabelled->second;
  const auto parts = terms_.operands(*node);
  const auto operation = node->operation;
  if (operation == Verb::temporary) {
    const auto found = fresh_.find(term.position);
    co_return found != fresh_.end() ? std::optional(found->second) : std::nullopt;
  }
  // qubits_holding(an enclosing family's index): that component of the family's register.
  if (operation == Verb::qubitsHolding) {
    if (auto coordinate = reader_.coordinateWires(parts[0])) // a coordinate: its register
      co_return coordinate;
    const auto held = reader_.familyComponent(parts[0]);
    if (!held)
      co_return std::nullopt;
    Wires family = familyRegister(held->family, held->registerWidth);
    family.spans.front().start = held->start;
    family.spans.front().width = held->width;
    co_return family;
  }
  if (operation == Verb::joined) {
    Wires joined;
    for (const Term listed : parts) {
      const auto list = co_await visit(&StepBuilder::wiresStep, this, listed);
      if (!list)
        co_return std::nullopt;
      llvm::append_range(joined.spans, list->spans);
    }
    co_return joined;
  }
  if (operation == Verb::lowest || operation == Verb::from || operation == Verb::qubitAt) {
    const auto base = co_await visit(&StepBuilder::wiresStep, this, parts[0]);
    const auto amount = co_await visit(&StepBuilder::valueStep, this, parts[1]);
    if (!base || !amount)
      co_return std::nullopt;
    if (base->spans.empty()) {
      // None of no qubits is no qubits (a component of one value has none); any more of them is not resolved.
      const auto none = exact_.rational(*amount);
      co_return operation != Verb::qubitAt && none && none->is_zero() ? std::optional(Wires{}) : std::nullopt;
    }
    if (base->spans.size() > 1) { // a joined or relabelled list: cut by the spans' decided places
      llvm::SmallVector<Value, 2> widths;
      for (const auto &span : base->spans)
        widths.push_back(span.width);
      const Value total = exact_.add(widths);
      if (operation == Verb::lowest)
        co_return slice(*base, number(exact_, 0), *amount);
      if (operation == Verb::from)
        co_return slice(*base, *amount, exact_.sub(total, *amount));
      co_return slice(*base, *amount, number(exact_, 1));
    }
    Span span = base->spans.front();
    if (operation == Verb::lowest) {
      span.width = *amount;
    } else if (operation == Verb::from) {
      span.start = exact_.add(span.start, *amount);
      span.width = exact_.sub(span.width, *amount);
    } else {
      span.start = exact_.add(span.start, *amount);
      span.width = number(exact_, 1);
    }
    co_return Wires{.spans = {span}};
  }
  if (operation == Verb::component)
    co_return co_await visit(&StepBuilder::componentWiresStep, this, parts[0], parts[1]);
  co_return reader_.wires(term);
}

Traversal<std::optional<Wires>> StepBuilder::componentWiresStep(Term held, Term component) {
  // Component k of the coordinate whose qubits these are (coordinate.qubits() or qubits_holding(coordinate)): its
  // axis's width, above the components after it (the last lowest). k must be decided; the reader gives the
  // coordinate's extents.
  const auto *qubits = terms_.find(held);
  if (!qubits || (qubits->operation != Verb::qubits && qubits->operation != Verb::qubitsHolding))
    co_return std::nullopt;
  const auto base = co_await visit(&StepBuilder::wiresStep, this, held);
  const auto k = co_await visit(&StepBuilder::valueStep, this, component);
  const auto extents = reader_.coordinateExtents(terms_.operands(*qubits).front());
  if (!base || !k || !extents)
    co_return std::nullopt;
  const auto decided = exact_.rational(*k);
  const auto at = decided && decided->is_integer() && !extents->empty()
                      ? decided->numerator().as_natural_at_most(extents->size() - 1)
                      : std::nullopt;
  if (!at)
    co_return std::nullopt;
  co_return componentOf(*base, *extents, *at);
}

std::optional<Wires> StepBuilder::componentOf(const Wires &whole, llvm::ArrayRef<Value> extents, std::size_t k) {
  if (whole.spans.empty() || k >= extents.size())
    return std::nullopt;
  llvm::SmallVector<Value, 4> below;
  for (std::size_t after = k + 1; after < extents.size(); ++after)
    below.push_back(exact_.width(extents[after]));
  const Value start = below.empty() ? number(exact_, 0) : exact_.add(below);
  const Value width = exact_.width(extents[k]);
  if (whole.spans.size() > 1) // relabelled: cut by the spans' decided places
    return slice(whole, start, width);
  Span span = whole.spans.front();
  span.start = exact_.add(span.start, start);
  span.width = width;
  return Wires{.spans = {span}};
}

std::optional<Value> StepBuilder::paddedComponent(Term qubits, const Wires &q, Value bound) {
  // The register q slices (q itself, or q through component / lowest / from / bit): a coordinate's qubits.
  Term base = qubits;
  for (const auto *node = terms_.find(base);
       node && (node->operation == Verb::component || node->operation == Verb::lowest ||
                node->operation == Verb::from || node->operation == Verb::qubitAt);
       node = terms_.find(base))
    base = terms_.operands(*node).front();
  const auto *held = terms_.find(base);
  if (!held || (held->operation != Verb::qubits && held->operation != Verb::qubitsHolding))
    return std::nullopt;
  const auto extents = reader_.coordinateExtents(terms_.operands(*held).front());
  if (!extents)
    return std::nullopt;
  const auto whole = wires(base);
  if (!whole)
    return std::nullopt;
  // The component whose wires and extent are q's and the bound: by the expressions themselves first (a component
  // written as itself is found without a question), then by value, where a decision tells two forms of one place
  // apart from two places (a width that is 0 at some size against an offset of 0).
  using Same = llvm::function_ref<bool(Value, Value)>;
  const auto componentBy = [&](Same same) -> std::optional<Value> {
    for (std::size_t k = 0; k < extents->size(); ++k) {
      const auto component = componentOf(*whole, *extents, k);
      if (!component || component->spans.size() != q.spans.size() || !same(bound, (*extents)[k]))
        continue;
      if (llvm::all_of(llvm::zip(component->spans, q.spans), [&](const auto &pair) {
            const auto &[x, y] = pair;
            return x.slot == y.slot && same(x.start, y.start) && same(x.width, y.width);
          }))
        return (*extents)[k];
    }
    return std::nullopt;
  };
  if (const auto written = componentBy([](Value a, Value b) { return a == b; }))
    return written;
  return componentBy([&](Value a, Value b) { return a == b || exact_.equals(a, b) == math::Truth::yes; });
}

std::optional<Wires> StepBuilder::slice(const Wires &wires, Value start, Value width) {
  const auto atMost = [&](Value a, Value b) {
    return a == b || exact_.less(a, b) == math::Truth::yes || exact_.equals(a, b) == math::Truth::yes;
  };
  const auto below = [&](Value a, Value b) { return a != b && exact_.less(a, b) == math::Truth::yes; };
  const Value zero = number(exact_, 0);
  Wires out;
  Value offset = start; // into the current span
  Value left = width;   // still to take
  for (std::size_t k = 0; k < wires.spans.size(); ++k) {
    const auto &span = wires.spans[k];
    if (atMost(left, zero))
      break;
    if (offset != zero) { // a slice from the start of a span takes of it whatever its width (none of an empty one)
      if (atMost(span.width, offset)) { // the slice starts past this span
        offset = exact_.sub(offset, span.width);
        continue;
      }
      if (!below(offset, span.width))
        return std::nullopt;
    }
    const Value room = exact_.sub(span.width, offset);
    const bool all = atMost(room, left);
    Value taken = all ? room : left;
    if (!all && !below(left, room)) {
      // Which of the two is smaller is not decided for every size (a register of w(C) qubits cut at w(R)): the cut is
      // by value. From a span before the last, what it has or what is still to take, the smaller: min(room, left).
      // From the last span, what is still to take: a slice fits its list, so that the widths of the pieces add up to
      // the width asked, as a formula (the min of the earlier pieces cancels).
      if (k + 1 < wires.spans.size())
        taken = exact_.neg(exact_.max(exact_.neg(room), exact_.neg(left)));
    }
    out.spans.push_back(Span{.slot = span.slot, .start = exact_.add(span.start, offset), .width = taken});
    left = exact_.sub(left, taken);
    offset = zero;
  }
  if (below(zero, left)) // decided longer than the list
    return std::nullopt;
  return out;
}

Wires StepBuilder::relabel(Term qubits, Wires now, std::source_location source) {
  emit(Step{.kind = &steps::relabel, .wires = {now}, .source = source});
  relabelled_.insert_or_assign(qubits.position, now);
  return now;
}

std::optional<Value> StepBuilder::value(Term term) {
  return Traversal<std::optional<Value>>::run(visit(&StepBuilder::valueStep, this, term));
}

Traversal<std::optional<Value>> StepBuilder::valueStep(Term term) {
  const auto *node = terms_.find(term);
  if (!node)
    co_return std::nullopt;
  if (node->operation == Verb::binder)
    if (const auto binder = binderOf(term))
      co_return binder->variable;
  if (node->operation == Verb::width) {
    const auto list = co_await visit(&StepBuilder::wiresStep, this, terms_.operands(*node).front());
    if (!list)
      co_return std::nullopt;
    if (list->spans.empty())
      co_return number(exact_, 0);
    if (list->spans.size() == 1)
      co_return list->spans.front().width;
    llvm::SmallVector<Value, 2> widths;
    for (const auto &span : list->spans)
      widths.push_back(span.width);
    co_return exact_.add(widths);
  }
  co_return reader_.value(term);
}

std::optional<StepBuilder::TableAt> StepBuilder::tableAt(Term valueAt) {
  if (verbOf(valueAt) != Verb::valueAt)
    return std::nullopt;
  const auto parts = operands(valueAt);
  const auto at = value(parts.front());
  if (!at)
    return std::nullopt;
  TableAt table{.at = *at};
  for (const Term entry : parts.drop_front()) {
    const auto read = value(entry);
    if (!read)
      return std::nullopt;
    table.entries.push_back(*read);
  }
  return table;
}

marble::declaration::detail::Sort StepBuilder::sortOf(Term term) const {
  const auto *node = terms_.find(term);
  return node ? node->sort : Sort::formula;
}

std::source_location StepBuilder::sourceOf(Term term) const {
  const auto *node = terms_.find(term);
  return node ? node->source : std::source_location::current();
}

bool StepBuilder::isWholeFreshRegister(const Span &span) const {
  const auto opened = static_cast<std::size_t>(span.slot.id) - 2;
  return span.slot.id >= 2 && !span.slot.isFamily() && opened < list_.fresh_.size() &&
         span.width == list_.fresh_[opened].width && span.start == number(exact_, 0);
}

Wires StepBuilder::openFor(Term fresh, Value width, std::source_location source) {
  auto wires = openSlot(width, source);
  fresh_.insert_or_assign(fresh.position, wires);
  return wires;
}

Wires StepBuilder::openListEntry(Term fresh, Value width, std::source_location source) {
  if (const auto decided = exact_.rational(width); decided && decided->is_zero()) {
    fresh_.insert_or_assign(fresh.position, Wires{});
    return Wires{};
  }
  auto wires = openFor(fresh, width, source);
  list_.fresh_.back().listEntry = true;
  list_.fresh_.back().closedByScope = true;
  return wires;
}

std::size_t StepBuilder::beginScope(std::source_location source) {
  emit(Step{.kind = &scopeBegin, .source = source});
  return list_.fresh_.size();
}

void StepBuilder::endScope(std::size_t first, std::source_location source) {
  Step end{.kind = &scopeEnd, .source = source};
  for (std::size_t opened = first; opened < list_.fresh_.size(); ++opened) {
    const Slot slot = Slot::fresh(static_cast<std::uint16_t>(opened));
    const auto &info = list_.fresh_[opened];
    // a register some of whose qubits are the output's closes its others
    if (!info.closedByScope || (info.onOutput && info.onOutput->whole) || llvm::is_contained(closed_, slot))
      continue;
    end.wires.push_back(Wires{.spans = {Span{.slot = slot, .start = number(exact_, 0), .width = info.width}}});
  }
  emit(std::move(end));
  for (const auto &wires : list_.steps_.back().wires) {
    closed_.push_back(wires.spans.front().slot);
    list_.fresh_[wires.spans.front().slot.id - 2].postselected = true;
  }
}

bool StepBuilder::takeAsOutput(const Wires &from, const Wires &onto) {
  if (from.spans.size() != 1 || onto.spans.size() != 1 || !isWholeFreshRegister(from.spans.front()) || writesOutput_)
    return false;
  const Span &register_ = from.spans.front();
  const Span &target = onto.spans.front();
  auto &info = list_.fresh_[register_.slot.id - 2];
  if (target.slot != Slot::output() || info.onOutput || llvm::is_contained(closed_, register_.slot) ||
      (target.width != register_.width && exact_.equals(target.width, register_.width) != math::Truth::yes))
    return false;
  const auto atMost = [&](Value a, Value b) {
    return a == b || exact_.less(a, b) == math::Truth::yes || exact_.equals(a, b) == math::Truth::yes;
  };
  const auto end = [&](const Span &span) { return exact_.add(span.start, span.width); };
  for (const Span &before : taken_)
    if (!atMost(end(before), target.start) && !atMost(end(target), before.start))
      return false;
  taken_.push_back(target);
  // SlotInfo::onOutput
  info.onOutput =
      SlotInfo::OnOutput{.from = number(exact_, 0), .count = register_.width, .at = target.start, .whole = true};
  list_.touchesOutput_ = true;
  return true;
}

mlir::LogicalResult StepBuilder::interpretCompute(Term forward, Term use) {
  const auto first = list_.blocks_[open_.back()].size();
  const auto before = relabelled_;
  MARBLE_CHECK_OK(interpret(forward));
  for (std::size_t position = first; position < list_.blocks_[open_.back()].size(); ++position)
    list_.steps_[list_.blocks_[open_.back()][position]].pairedWithLater = true;
  const auto computed = relabelled_;
  MARBLE_CHECK_OK(interpret(use));
  // The uncompute reads the terms as the compute read them; afterwards the compute's relabellings are undone and the
  // use's kept.
  auto after = before;
  for (const auto &[term, now] : relabelled_)
    if (const auto found = computed.find(term); found == computed.end() || found->second != now)
      after.insert_or_assign(term, now);
  relabelled_ = before;
  MARBLE_CHECK_OK(interpretInverse(forward, true));
  relabelled_ = std::move(after);
  return mlir::success();
}

mlir::LogicalResult StepBuilder::interpretWithoutOuterControls(Term circuit) {
  const auto first = list_.blocks_[open_.back()].size();
  MARBLE_CHECK_OK(interpret(circuit));
  for (std::size_t position = first; position < list_.blocks_[open_.back()].size(); ++position)
    list_.steps_[list_.blocks_[open_.back()][position]].keepOuterControls = false;
  return mlir::success();
}

void StepBuilder::emit(Step step) {
  const auto writesOutput = [](const Wires &wires) {
    return llvm::any_of(wires.spans, [](const Span &span) { return span.slot == Slot::output(); });
  };
  const auto closed = [&](const Wires &wires) {
    return llvm::any_of(wires.spans, [&](const Span &span) { return llvm::is_contained(closed_, span.slot); });
  };
  if (llvm::any_of(step.wires, closed) || (step.condition && llvm::any_of(step.condition->tests, [&](const Test &test) {
                                             return closed(test.wires) || (test.other && closed(*test.other));
                                           })))
    actsOnClosed_ = true;
  if (step.kind->touchesAllRegisters || llvm::any_of(step.wires, writesOutput) ||
      (step.condition && llvm::any_of(step.condition->tests, [&](const Test &test) {
         return writesOutput(test.wires) || (test.other && writesOutput(*test.other));
       }))) {
    list_.touchesOutput_ = true;
    writesOutput_ = true;
  }
  // A phase under qubit tests is one P on the last test's qubit, the earlier tests (and every other control in force)
  // its controls: each phase step in the body that has no target yet takes the innermost
  // controlled step's last literal. One written without the outer controls stays a global phase.
  if (step.kind == &controlled && step.condition && !step.condition->tests.empty() &&
      step.condition->tests.back().kind == Test::Kind::one) {
    const Test &last = step.condition->tests.back();
    llvm::SmallVector<BlockId, 16> pending;
    for (const BlockId body : llvm::reverse(step.blocks))
      pending.append(list_.blocks_[body].rbegin(), list_.blocks_[body].rend());
    while (!pending.empty()) {
      Step &inner = list_.steps_[pending.pop_back_val()];
      if (inner.kind == &phase && inner.wires.empty() && inner.keepOuterControls) {
        inner.wires = {last.wires};
        inner.condition = Condition{.tests = {last}};
      }
      for (const BlockId nested : llvm::reverse(inner.blocks))
        pending.append(list_.blocks_[nested].rbegin(), list_.blocks_[nested].rend());
    }
  }
  const auto index = static_cast<BlockId>(list_.steps_.size());
  list_.steps_.push_back(std::move(step));
  list_.blocks_[open_.back()].push_back(index);
}

Wires StepBuilder::open(Value width, std::source_location source) {
  auto wires = openSlot(width, source);
  list_.fresh_.back().closedByScope = true;
  return wires;
}

Wires StepBuilder::openSlot(Value width, std::source_location source) {
  const Slot slot = Slot::fresh(static_cast<std::uint16_t>(list_.fresh_.size()));
  list_.fresh_.push_back({.width = width, .postselected = false});
  emit(Step{.kind = &allocate, .values = {width}, .slot = slot, .source = source});
  return Wires{.spans = {Span{.slot = slot, .start = number(exact_, 0), .width = width}}};
}

void StepBuilder::close(Slot slot, std::source_location source) {
  // The scratch an enclosing scope's steps share is postselected just before the first of its registers.
  for (auto &scope : scopes_)
    if (scope.scratch && !scope.scratchClosed && slot != *scope.scratch &&
        static_cast<std::size_t>(slot.id) - 2 >= scope.freshBefore) {
      scope.scratchClosed = true;
      closed_.push_back(*scope.scratch);
      emit(Step{.kind = &postselectZero, .slot = scope.scratch, .source = source});
    }
  closed_.push_back(slot);
  list_.fresh_[slot.id - 2].postselected = true;
  emit(Step{.kind = &postselectZero, .slot = slot, .source = source});
}

// The scope's scratch: its slot now (numbered as it is asked for), its allocate inserted at the scope's
// start when the scope ends (the widest width known then; positions an enclosing form keeps stay before it).
std::optional<Wires> StepBuilder::scopeScratch(Value width, std::source_location source) {
  if (scopes_.empty())
    return std::nullopt;
  auto &scope = scopes_.back();
  if (!scope.scratch) {
    scope.scratch = Slot::fresh(static_cast<std::uint16_t>(list_.fresh_.size()));
    list_.fresh_.push_back({.width = width, .postselected = true});
    scope.source = source;
  }
  scope.widths.push_back(width);
  const Value widest = scope.widths.size() == 1 ? width : exact_.max(scope.widths);
  list_.fresh_[scope.scratch->id - 2].width = widest;
  return Wires{.spans = {Span{.slot = *scope.scratch, .start = number(exact_, 0), .width = widest}}};
}

void StepBuilder::beginFreshScope() {
  scopes_.push_back(
      {.block = open_.back(), .position = list_.blocks_[open_.back()].size(), .freshBefore = list_.fresh_.size()});
}

void StepBuilder::endFreshScope(std::source_location source) {
  auto scope = scopes_.pop_back_val();
  if (!scope.scratch)
    return;
  const Value width = list_.fresh_[scope.scratch->id - 2].width;
  const auto index = static_cast<BlockId>(list_.steps_.size());
  list_.steps_.push_back(Step{.kind = &allocate, .values = {width}, .slot = scope.scratch, .source = scope.source});
  auto &steps = list_.blocks_[scope.block];
  steps.insert(steps.begin() + static_cast<std::ptrdiff_t>(scope.position), index);
  for (auto &outer : scopes_)
    if (outer.block == scope.block && outer.position > scope.position)
      ++outer.position;
  if (!scope.scratchClosed) {
    closed_.push_back(*scope.scratch);
    emit(Step{.kind = &postselectZero, .slot = scope.scratch, .source = source});
  }
}

mlir::FailureOr<BlockId> StepBuilder::block(llvm::function_ref<mlir::LogicalResult()> fill) {
  const auto id = static_cast<BlockId>(list_.blocks_.size());
  list_.blocks_.emplace_back();
  open_.push_back(id);
  const auto result = fill();
  open_.pop_back();
  MARBLE_CHECK_OK(result);
  return id;
}

mlir::LogicalResult StepBuilder::stop(Term verb, std::string_view construct) {
  const auto *node = terms_.find(verb);
  DeclarationBuild::reportIssue(kept(std::format("circuit steps: {}: no step form takes {} (verb {})", list_.header_,
                                                 construct, node ? static_cast<int>(node->operation) : -1)),
                                node ? node->source : std::source_location::current());
  return mlir::failure();
}

mlir::LogicalResult StepBuilder::interpret(Term circuit) {
  // The specific forms first, then the general ones; in each tier exactly one may accept.
  const Verb verb = verbOf(circuit);
  for (const bool general : {false, true}) {
    const VerbForm *taken = nullptr;
    for (const auto &form : verbForms()) {
      if (form.verb != verb || form.general != general || !form.accepts(*this, circuit))
        continue;
      if (taken)
        return stop(circuit, std::format("this term: two forms take it ({}, {})", taken->name, form.name));
      taken = &form;
    }
    if (taken) {
      MARBLE_CHECK_OK(taken->emit(*this, circuit));
      if (std::exchange(actsOnClosed_, false))
        return stop(circuit, "a step on a fresh register after its postselect_zero");
      return mlir::success();
    }
  }
  return stop(circuit, "this term");
}

mlir::FailureOr<BlockId> StepBuilder::interpretBlock(Term circuit) {
  const auto id = static_cast<BlockId>(list_.blocks_.size());
  list_.blocks_.emplace_back();
  open_.push_back(id);
  const auto result = interpret(circuit);
  open_.pop_back();
  MARBLE_CHECK_OK(result);
  return id;
}

// Rule 5: the inverse writes a step after every step that depends on it, and keeps the forward order among steps that
// do not depend on each other (a step depends on an earlier one when it reads or writes a qubit the earlier one
// writes, or writes one it reads; an overlap not decided disjoint counts). A step with blocks touches what its blocks'
// steps touch.
llvm::SmallVector<std::size_t, 4> StepBuilder::dependencyOrder(llvm::ArrayRef<Touched> steps) {
  const auto end = [&](const Span &span) { return exact_.add(span.start, span.width); };
  const auto atMost = [&](Value a, Value b) {
    return a == b || exact_.less(a, b) == math::Truth::yes || exact_.equals(a, b) == math::Truth::yes;
  };
  const Value zero = number(exact_, 0);
  // A span that is its whole register overlaps every span of it, with no exact work.
  const auto whole = [&](const Span &span) {
    if (span.start != zero)
      return false;
    if (span.slot == Slot::input())
      return span.width == list_.inputWidth_;
    if (span.slot == Slot::output())
      return span.width == list_.outputWidth_;
    const auto opened = static_cast<std::size_t>(span.slot.id) - 2;
    return !span.slot.isFamily() && opened < list_.fresh_.size() && span.width == list_.fresh_[opened].width;
  };
  const auto overlap = [&](const Wires &a, const Wires &b) {
    for (const auto &x : a.spans)
      for (const auto &y : b.spans) {
        if (x.slot != y.slot)
          continue;
        if (x == y || whole(x) || whole(y) || (!atMost(end(x), y.start) && !atMost(end(y), x.start)))
          return true;
      }
    return false;
  };
  const auto meets = [&](llvm::ArrayRef<const Wires *> a, llvm::ArrayRef<const Wires *> b) {
    for (const auto *x : a)
      for (const auto *y : b)
        if (overlap(*x, *y))
          return true;
    return false;
  };
  std::vector<unsigned> depth(steps.size(), 1);
  for (std::size_t later = 0; later < steps.size(); ++later)
    for (std::size_t earlier = 0; earlier < later; ++earlier)
      if (meets(steps[later].writes, steps[earlier].writes) || meets(steps[later].reads, steps[earlier].writes) ||
          meets(steps[later].writes, steps[earlier].reads))
        depth[later] = std::max(depth[later], depth[earlier] + 1);
  llvm::SmallVector<std::size_t, 4> order(steps.size());
  std::ranges::iota(order, std::size_t{0});
  marble::sort(order, [&](std::size_t a, std::size_t b) { return depth[a] > depth[b]; });
  return order;
}

namespace {

void touch(const Step &step, StepBuilder::Touched &into) {
  for (const auto &[index, wires] : llvm::enumerate(step.wires))
    (step.kind->writtenWires & (1U << index) ? into.writes : into.reads).push_back(&wires);
  if (step.condition)
    for (const auto &test : step.condition->tests) {
      into.reads.push_back(&test.wires);
      if (test.other)
        into.reads.push_back(&*test.other);
    }
}

// How far a span's start moves from one value of the binder to the next, where the start is affine in it (its slope,
// free of the binder); nullopt where it is not, or not by its form.
Traversal<std::optional<Value>> slopeInStep(math::ExactExprs &exact, Value start, const Binder *binder) {
  if (!readsBinder(exact, start, *binder))
    co_return exact.number(math::Rational(0));
  if (start == binder->variable)
    co_return exact.number(math::Rational(1));
  const auto &node = exact.node(start);
  if (node.op == math::XOp::size && exact.node(binder->variable).op == math::XOp::size) {
    math::Context &ctx = exact.context();
    const auto variable = math::PolyId(exact.node(binder->variable).leaf);
    const auto terms = ctx.terms(variable);
    if (terms.size() != 1 || terms.front().coefficient != math::Rational(1))
      co_return std::nullopt;
    const auto factors = ctx.factors(terms.front().monomial);
    if (factors.size() != 1 || factors.front().exponent != 1)
      co_return std::nullopt;
    const math::SymbolId symbol = factors.front().symbol;
    const auto line = linear(ctx, math::PolyId(node.leaf), symbol);
    if (!line || !*line)
      co_return std::nullopt;
    const Value slope = exact.size((*line)->a);
    co_return readsBinder(exact, slope, *binder) ? std::nullopt : std::optional(slope);
  }
  if (node.op == math::XOp::add) {
    const std::vector<Value> terms = node.args; // a copy: building makes nodes
    llvm::SmallVector<Value, 4> slopes;
    for (const Value term : terms) {
      const auto slope = co_await visit(slopeInStep, exact, term, binder);
      if (!slope)
        co_return std::nullopt;
      slopes.push_back(*slope);
    }
    co_return exact.add(slopes);
  }
  if (node.op == math::XOp::mul && node.args.size() == 2 && !readsBinder(exact, node.args[0], *binder)) {
    const Value factor = node.args[0];
    const Value rest = node.args[1];
    const auto slope = co_await visit(slopeInStep, exact, rest, binder);
    co_return slope ? std::optional(exact.mul(factor, *slope)) : std::nullopt;
  }
  co_return std::nullopt;
}

// NOLINTNEXTLINE(misc-const-correctness): visit() hands `exact` by reference to slopeInStep, which builds in it
std::optional<Value> slopeIn(math::ExactExprs &exact, Value start, const Binder &binder) {
  return Traversal<std::optional<Value>>::run(visit(slopeInStep, exact, start, &binder));
}

// Whether a repeat's iterations commute (arithmetic-maps 7): every span its body writes moves from one value to the
// next by at least its width (s·j + c, |s| >= the width, the width free of the binder), no two written spans share a
// register, and the body reads no register it writes. Then each iteration writes qubits no other iteration touches
// (it may read shared ones: the gather's x_k), and its inverse keeps the forward order.
bool iterationsCommute(math::ExactExprs &exact, const StepBuilder::Touched &body, const Binder &binder) {
  llvm::SmallVector<Slot, 4> written;
  for (const Wires *wires : body.writes)
    for (const Span &span : wires->spans) {
      if (llvm::is_contained(written, span.slot) || readsBinder(exact, span.width, binder))
        return false;
      written.push_back(span.slot);
      const auto slope = slopeIn(exact, span.start, binder);
      if (!slope)
        return false;
      const Value size = exact.abs(*slope);
      if (exact.is_zero(*slope) == math::Truth::yes || exact.less(size, span.width) != math::Truth::no)
        return false;
    }
  for (const Wires *wires : body.reads)
    for (const Span &span : wires->spans)
      if (llvm::is_contained(written, span.slot))
        return false;
  return true;
}

} // namespace

// A copy of a block's steps and of every block under them, flat, so that it is made, copied and destroyed without
// recursion at any depth: `blocks[0]` is the block itself, each block lists the positions of its steps in `steps`, and
// a copied step's `blocks` name blocks of this copy. Example: a controlled step whose body holds two steps is
// steps = {controlled, a, b} with the controlled step's blocks = {1}, and blocks = {{0}, {1, 2}}.
struct StepBuilder::Forward {
  std::vector<Step> steps;
  std::vector<std::vector<std::size_t>> blocks;
};

StepBuilder::Forward StepBuilder::snapshot(BlockId block) const {
  Forward out;
  out.blocks.emplace_back();
  std::vector<std::pair<BlockId, BlockId>> pending{{block, 0}}; // a block of the list, and its place in the copy
  while (!pending.empty()) {
    const auto [from, to] = pending.back();
    pending.pop_back();
    for (const BlockId index : list_.blocks_[from]) {
      Step step = list_.steps_[index];
      for (BlockId &inner : step.blocks) {
        const auto place = static_cast<BlockId>(out.blocks.size());
        out.blocks.emplace_back();
        pending.emplace_back(inner, place);
        inner = place;
      }
      out.blocks[to].push_back(out.steps.size());
      out.steps.push_back(std::move(step));
    }
  }
  return out;
}

// The forward steps backwards into the current block: in the order of rule 5, each by its kind's inverse; a step with
// blocks (controlled, repeat) keeps its condition and range, its blocks inverted the same way and a repeat's values
// running downwards. The halves of a compute pair are marked on the outermost steps only (a nested step is priced as
// its own, so the pair's total holds whatever its parent's kind does).
mlir::LogicalResult StepBuilder::emitInverted(Term circuit, const Forward &forward, bool paired, bool nested) {
  return Traversal<mlir::LogicalResult>::run(
      visit(&StepBuilder::emitInvertedStep, this, circuit, &forward, BlockId{0}, paired, nested));
}

Traversal<mlir::LogicalResult> StepBuilder::emitInvertedStep(Term circuit, const Forward *forward, BlockId block,
                                                             bool paired, bool nested) {
  const std::vector<std::size_t> &steps = forward->blocks[block];
  std::vector<Touched> touched(steps.size());
  // What a step and the steps of its blocks write and read, the step first.
  const auto collect = [forward](std::size_t root, Touched &into) {
    llvm::SmallVector<std::size_t, 8> pending{root};
    while (!pending.empty()) {
      const Step &step = forward->steps[pending.pop_back_val()];
      touch(step, into);
      for (const BlockId inner : llvm::reverse(step.blocks))
        for (const std::size_t at : llvm::reverse(forward->blocks[inner]))
          pending.push_back(at);
    }
  };
  for (const auto &[index, at] : llvm::enumerate(steps))
    collect(at, touched[index]);
  for (const auto index : dependencyOrder(touched)) {
    const Step &step = forward->steps[steps[index]];
    if (step.kind == &allocate || step.kind == &postselectZero || step.kind == &part || step.kind == &scopeBegin ||
        step.kind == &scopeEnd)
      co_return stop(circuit, std::format("the inverse of a {} step", step.kind->name));
    Step inverted = step;
    if (!step.blocks.empty()) {
      if (step.kind->inverse)
        co_return stop(circuit, std::format("the inverse of a {} step", step.kind->name));
      // a repeat whose iterations commute keeps its values' order (the forward order, as the
      // writers replay it); any other block step runs its values the other way
      Touched body;
      for (const BlockId inner : step.blocks)
        for (const std::size_t at : forward->blocks[inner])
          collect(at, body);
      if (!(step.binder && iterationsCommute(exact_, body, *step.binder)))
        inverted.inverse = !step.inverse;
      inverted.blocks.clear();
      for (const BlockId inner : step.blocks) {
        const auto id = static_cast<BlockId>(list_.blocks_.size());
        list_.blocks_.emplace_back();
        open_.push_back(id);
        const auto result = co_await visit(&StepBuilder::emitInvertedStep, this, circuit, forward, inner, paired, true);
        open_.pop_back();
        MARBLE_CO_CHECK_OK(result);
        inverted.blocks.push_back(id);
      }
    } else if (step.kind->inverse) {
      auto made = step.kind->inverse(step);
      if (!made)
        co_return stop(circuit, std::format("the inverse of a {} step", step.kind->name));
      inverted = *std::move(made);
    } else {
      inverted.inverse = !step.inverse;
    }
    inverted.pairedWithEarlier = paired && !nested;
    inverted.pairedWithLater = false;
    emit(std::move(inverted));
  }
  co_return mlir::success();
}

mlir::LogicalResult StepBuilder::interpretInverse(Term circuit, bool paired) {
  const auto stepsBefore = list_.steps_.size();
  const auto blocksBefore = list_.blocks_.size();
  const bool touched = list_.touchesOutput_;
  const auto relabelled = relabelled_;
  MARBLE_CHECK(scratch, interpretBlock(circuit));
  const auto forward = snapshot(*scratch);
  list_.steps_.resize(stepsBefore);
  list_.blocks_.resize(blocksBefore);
  list_.touchesOutput_ = touched;
  relabelled_ = relabelled; // backwards, the block's relabellings are undone after it
  return emitInverted(circuit, forward, paired, false);
}

Binder StepBuilder::bind(Term binderTerm, std::uint32_t element) {
  const auto key = std::pair(binderTerm.position, element);
  if (const auto found = binders_.find(key); found != binders_.end())
    return found->second;
  // An exact parameter the program has none of: binder<k>, an underscore more while the program declares
  // one so named. A parameter's name is an identifier (math::is_identifier): `§k` is no name, and its formula failed,
  // which left every binder without a variable (StepListTest.ABinderIsAParameterTheProgramDoesNotName).
  const auto id = nextBinder_++;
  std::string name = std::format("binder{}", id);
  const auto minima = exact_.context().domain().minima();
  while (llvm::any_of(minima, [&](const math::Domain::Minimum &declared) { return declared.param == name; }))
    name += '_';
  auto formula = math::formula(exact_.formulas(), math::Formula{.op = math::FormulaOp::param, .name = name});
  if (!formula)
    DeclarationBuild::reportIssue(kept(std::format("circuit steps: {}: no exact parameter for a binder ({})",
                                                   list_.header_, formula.error().message)),
                                  sourceOf(binderTerm));
  const Binder binder{.id = id, .variable = formula ? exact_.scalar(*formula) : Value{}};
  list_.binderNames_.push_back(std::move(name));
  binders_.emplace(key, binder);
  if (element == 0)
    reader_.bind(binderTerm, binder.variable);
  return binder;
}

std::optional<Binder> StepBuilder::binderOf(Term binderTerm, std::uint32_t element) const {
  const auto found = binders_.find(std::pair(binderTerm.position, element));
  return found != binders_.end() ? std::optional(found->second) : std::nullopt;
}

void StepBuilder::noteFound(std::shared_ptr<const declaration::FoundValue> found) {
  if (llvm::find(list_.found_, found) == list_.found_.end())
    list_.found_.push_back(std::move(found));
}

Wires StepBuilder::familyRegister(std::string_view name, Value width) {
  auto found = llvm::find(list_.families_, name);
  if (found == list_.families_.end()) {
    list_.families_.emplace_back(name);
    found = std::prev(list_.families_.end());
  }
  const auto k = static_cast<std::uint16_t>(found - list_.families_.begin());
  return Wires{.spans = {Span{.slot = Slot::family(k), .start = number(exact_, 0), .width = width}}};
}

std::uint32_t StepBuilder::addPart(ChildCircuit circuit) {
  list_.parts_.push_back(std::move(circuit));
  return static_cast<std::uint32_t>(list_.parts_.size() - 1);
}

std::uint32_t StepBuilder::addParts(std::vector<ChildCircuit> circuits) {
  const auto index = addPart(circuits.front());
  if (circuits.size() > 1) {
    forkPart_ = index;
    forkCircuits_ = std::move(circuits);
  }
  return index;
}

mlir::FailureOr<std::vector<StepList>> StepBuilder::finish(Term circuit) && {
  MARBLE_CHECK_OK(interpret(circuit));
  return std::move(*this).finish(sourceOf(circuit));
}

mlir::FailureOr<std::vector<StepList>> StepBuilder::finish(std::source_location where) && {
  // Registers forms opened outside every with_fresh_qubits scope close at the list's end.
  if (llvm::any_of(llvm::seq(list_.fresh_.size()), [&](std::size_t opened) {
        const auto &info = list_.fresh_[opened];
        return info.closedByScope && !(info.onOutput && info.onOutput->whole) && //
               !llvm::is_contained(closed_, Slot::fresh(static_cast<std::uint16_t>(opened)));
      }))
    endScope(0, where);
  // The input moves onto the output after the last step that acts on qubits (before trailing global phases and scope
  // ends: the registers a scope closes are postselected after the transfer).
  const auto root = list_.blocks_[list_.root_];
  std::size_t at = root.size();
  while (at > 0 && (list_.steps_[root[at - 1]].kind == &phase || list_.steps_[root[at - 1]].kind == &scopeEnd ||
                    list_.steps_[root[at - 1]].kind == &scopeBegin))
    --at;
  list_.transferAt_ = at;
  std::vector<StepList> lists;
  if (!forkPart_) {
    lists.push_back(std::move(list_));
    return lists;
  }
  for (const auto &candidate : forkCircuits_) {
    StepList alternative = list_;
    alternative.parts_[*forkPart_] = candidate;
    lists.push_back(std::move(alternative));
  }
  return lists;
}

mlir::FailureOr<std::vector<Alternative>>
alternativesOf(Term circuit, const marble::declaration::detail::Arena &terms,
               llvm::function_ref<mlir::FailureOr<std::vector<StepList>>(Term)> build) {
  llvm::SmallVector<Term, 2> circuits{circuit};
  llvm::ArrayRef<Term> written;
  if (const auto *node = terms.find(circuit); node && node->operation == Verb::alternatives) {
    const auto operands = terms.operands(*node);
    // alternatives(choices, subnormalizations) lists both (literal 1), the choices first.
    const std::size_t count = node->literal.magnitude == 1 ? operands.size() / 2 : operands.size();
    circuits.assign(operands.begin(), operands.begin() + static_cast<std::ptrdiff_t>(count));
    written = operands.drop_front(count);
  }
  std::vector<Alternative> alternatives;
  for (const auto [at, choice] : llvm::enumerate(circuits)) {
    MARBLE_CHECK(lists, build(choice));
    alternatives.push_back(
        Alternative{.lists = *std::move(lists),
                    .subnormalization = at < written.size() ? std::optional(written[at]) : std::nullopt});
  }
  return alternatives;
}

// ---- the forms ----

namespace {

bool always(const StepBuilder &, Term) { return true; }

// alternatives(...) is read only as the whole circuit (steps::alternativesOf splits it before any builder sees it).
mlir::LogicalResult emitNestedAlternatives(StepBuilder &builder, Term node) {
  return builder.stop(node, "alternatives(...) except as the whole circuit");
}

mlir::LogicalResult emitSequence(StepBuilder &builder, Term node) {
  for (const Term part : builder.operands(node))
    MARBLE_CHECK_OK(builder.interpret(part));
  return mlir::success();
}

mlir::LogicalResult emitInverse(StepBuilder &builder, Term node) {
  return builder.interpretInverse(builder.operands(node).front(), false);
}

// compute, use, then the compute's steps backwards; each pair is priced once by its first half.
mlir::LogicalResult emitComputeUseUncompute(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return builder.interpretCompute(parts[0], parts[1]);
}

mlir::LogicalResult emitUncontrolled(StepBuilder &builder, Term node) {
  return builder.interpretWithoutOuterControls(builder.operands(node).front());
}

// with_fresh_qubits(width, body) declares its register even when empty; the list form
// with_fresh_qubits(sizes, body) opens its entries in the header's order and an entry of size 0 opens and declares
// nothing (StepBuilder::openListEntry, SlotInfo::listEntry).
mlir::LogicalResult emitFreshQubits(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const bool list = builder.literalOf(node) == static_cast<int>(marble::declaration::detail::FreshQubits::list);
  builder.beginFreshScope(); // the scope whose steps may share a scratch register
  const auto first = builder.beginScope(builder.sourceOf(node));
  for (const Term fresh : parts.drop_back()) {
    const auto width = builder.value(builder.operands(fresh).front());
    if (!width)
      return builder.stop(node, "a fresh register whose width has no exact value");
    if (list)
      builder.openListEntry(fresh, *width, builder.sourceOf(node));
    else
      builder.openFor(fresh, *width, builder.sourceOf(node));
  }
  MARBLE_CHECK_OK(builder.interpret(parts.back()));
  builder.endFreshScope(builder.sourceOf(node)); // the shared scratch is postselected before the scope's registers
  builder.endScope(first, builder.sourceOf(node));
  return mlir::success();
}

mlir::LogicalResult emitPostselectZero(StepBuilder &builder, Term node) {
  const auto wires = builder.wires(builder.operands(node).front());
  if (wires && wires->spans.empty()) // a list entry of size 0: nothing was opened
    return mlir::success();
  if (!wires || wires->spans.size() != 1 || !builder.isWholeFreshRegister(wires->spans.front()))
    return builder.stop(node, "postselect_zero of qubits other than a whole fresh register");
  builder.close(wires->spans.front().slot, builder.sourceOf(node));
  return mlir::success();
}

// postselect(q.in(range)) / postselect(coordinate.in(its range)): the padding flags of the register's shape.
bool acceptsPadding(const StepBuilder &builder, Term node) {
  const auto test = builder.operands(node).front();
  const auto verb = builder.verbOf(test);
  if (verb == Verb::registerIn) // a range read from a coordinate's shape (Range(0, K) is the below-bound form's)
    return builder.verbOf(builder.operands(test)[1]) == Verb::ofIndex;
  if (verb != Verb::in)
    return false;
  const auto parts = builder.operands(test);
  const auto coordinate = builder.verbOf(parts[0]);
  return (coordinate == Verb::row || coordinate == Verb::column) && builder.verbOf(parts[1]) == Verb::ofIndex &&
         builder.verbOf(builder.operands(parts[1]).front()) == coordinate;
}

// postselect(q.in(Range(0, K))) with K an exact value: all of q compared with K (transforms-bases' form, taken into the
// core; arithmetic-maps 29 writes it too).
bool acceptsBelowBound(const StepBuilder &builder, Term node) {
  const auto test = builder.operands(node).front();
  if (builder.verbOf(test) != Verb::registerIn)
    return false;
  const auto range = builder.operands(test)[1];
  if (builder.verbOf(range) != Verb::interval)
    return false;
  const auto start = builder.operands(range).front();
  return builder.verbOf(start) == Verb::integer && builder.literalOf(start) == 0;
}

// Whether the qubits q hold exactly codes 0 .. Π extents − 1 with no padding: every extent is exactly a power of 2
// (math::exponent_of_two, the form by which math spells the width of 2^e codes e) and q is as wide as their widths.
// A check that such qubits lie within their extents does nothing: no step (a
// padding step there would put always-zero terms into every count's text).
bool fillsWithoutPadding(StepBuilder &builder, const Wires &q, llvm::ArrayRef<Value> extents) {
  math::ExactExprs &x = builder.exact();
  llvm::SmallVector<Value, 4> widths;
  for (const Value extent : extents) {
    if (const std::optional<math::Rational> v = x.rational(extent)) {
      if (!v->is_integer() || v->sign() <= 0 || math::popcount(v->numerator()) != 1)
        return false;
    } else if (x.node(extent).op != math::XOp::size ||
               !math::exponent_of_two(x.context(), math::PolyId(x.node(extent).leaf))) {
      return false;
    }
    widths.push_back(x.width(extent));
  }
  llvm::SmallVector<Value, 4> spans;
  for (const auto &span : q.spans)
    spans.push_back(span.width);
  const Value wide = x.add(spans);
  const Value filled = x.add(widths);
  return wide == filled || x.equals(wide, filled) == math::Truth::yes;
}

// A whole component of a coordinate within its own extent is that component's padding (
// Both read by value, the extent as the reader gives it), and nothing where the extent is exactly a
// power of 2 (fillsWithoutPadding); any other qubits or bound, a cut below it.
mlir::LogicalResult emitBelowBound(StepBuilder &builder, Term node) {
  const auto test = builder.operands(node).front();
  const auto q = builder.wires(builder.operands(test)[0]);
  const auto bound = builder.value(builder.operands(builder.operands(test)[1])[1]);
  if (!q || !bound)
    return builder.stop(node, "a postselect below a bound on unresolved qubits or of an unread bound");
  if (const auto extent = builder.paddedComponent(builder.operands(test)[0], *q, *bound)) {
    if (fillsWithoutPadding(builder, *q, {*extent}))
      return mlir::success();
    builder.emit(Step{.kind = &padding, .wires = {*q}, .values = {*extent}, .source = builder.sourceOf(node)});
    return mlir::success();
  }
  builder.emit(Step{.kind = &belowBound, .wires = {*q}, .values = {*bound}, .source = builder.sourceOf(node)});
  return mlir::success();
}

mlir::LogicalResult emitPadding(StepBuilder &builder, Term node) {
  const auto test = builder.operands(node).front();
  const auto parts = builder.operands(test);
  std::optional<Wires> wires;
  if (builder.verbOf(test) == Verb::registerIn) {
    wires = builder.wires(parts[0]);
  } else {
    // The coordinate's register as the reader places it (a Pattern header whose
    // coordinates share one register reads row on the input).
    wires = builder.reader().coordinateWires(parts[0]);
  }
  const auto shape = builder.reader().shape(parts[1]);
  if (!wires || !shape)
    return builder.stop(node, "postselect of a range with no shape");
  // the shape's extents as the reader gives them (the range is read from this coordinate)
  if (const auto extents = builder.reader().coordinateExtents(builder.operands(parts[1]).front());
      extents && fillsWithoutPadding(builder, *wires, *extents))
    return mlir::success();
  builder.emit(Step{.kind = &padding,
                    .wires = {*wires},
                    .payload = std::make_shared<const ShapeType>(*shape),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

bool operandIsQubits(const StepBuilder &builder, Term node, std::size_t position) {
  const auto parts = builder.operands(node);
  return parts.size() > position && builder.sortOf(parts[position]) == Sort::qubits;
}

bool acceptsCopyRegister(const StepBuilder &builder, Term node) { return operandIsQubits(builder, node, 0); }

mlir::LogicalResult emitCopyRegister(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto from = builder.wires(parts[0]);
  const auto to = builder.wires(parts[1]);
  if (!from || !to)
    return builder.stop(node, "copy of qubits that are not resolved");
  builder.emit(Step{.kind = &copy, .wires = {*from, *to}, .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsAddConstant(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  return parts.size() == 2 && builder.sortOf(parts[1]) != Sort::qubits;
}

mlir::LogicalResult emitAddConstant(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto target = builder.wires(parts[0]);
  const auto constant = builder.value(parts[1]);
  if (!target || !constant)
    return builder.stop(node, "add of a constant with no exact value");
  builder.emit(Step{.kind = &addConstant,
                    .wires = {*target},
                    .values = {*constant},
                    .fault = CompilerFault::comparator_off_by_one,
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsCompareRegisters(const StepBuilder &builder, Term node) {
  const auto test = builder.operands(node).front();
  return builder.verbOf(test) == Verb::registerAtLeast && operandIsQubits(builder, test, 1);
}

mlir::LogicalResult emitCompareRegisters(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto sides = builder.operands(parts[0]);
  const auto left = builder.wires(sides[0]);
  const auto right = builder.wires(sides[1]);
  const auto flag = builder.wires(parts[1]);
  if (!left || !right || !flag)
    return builder.stop(node, "compute of a comparison of unresolved registers");
  builder.emit(
      Step{.kind = &compute,
           .wires = {*flag},
           .condition = Condition{.tests = {Test{.kind = Test::Kind::atLeastWires, .wires = *left, .other = right}}},
           .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsUniformCount(const StepBuilder &builder, Term node) {
  return builder.literalOf(node) == static_cast<int>(TableKind::uniformCount);
}

mlir::LogicalResult emitUniformCount(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto target = builder.wires(parts[0]);
  const auto count = builder.value(parts[1]);
  if (!target || !count)
    return builder.stop(node, "a uniform state whose count has no exact value");
  builder.emit(Step{.kind = &uniformState, .wires = {*target}, .values = {*count}, .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsStateTable(const StepBuilder &builder, Term node) {
  const auto kind = builder.literalOf(node);
  return kind == static_cast<int>(TableKind::uniformRange) || kind == static_cast<int>(TableKind::listed);
}

mlir::LogicalResult emitStateTable(StepBuilder &builder, Term node) {
  const auto target = builder.wires(builder.operands(node).front());
  if (!target)
    return builder.stop(node, "a state on unresolved qubits");
  auto state = builder.reader().state(node, *target);
  if (!state)
    return builder.stop(node, "a state the reader cannot read");
  builder.emit(Step{.kind = &steps::state,
                    .wires = {*target},
                    .payload = std::make_shared<const StatePreparation>(*std::move(state)),
                    .fault = CompilerFault::rank_one_column_not_adjoint,
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

mlir::LogicalResult emitSwap(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto first = builder.wires(parts[0]);
  const auto second = builder.wires(parts[1]);
  if (!first || !second)
    return builder.stop(node, "swap of unresolved qubits");
  if (first->spans.empty() || second->spans.empty()) // a list entry of size 0 (with_fresh_qubits): nothing to swap
    return mlir::success();
  builder.emit(Step{.kind = &swap, .wires = {*first, *second}, .source = builder.sourceOf(node)});
  return mlir::success();
}

// move(from, onto): the one form of the verb (several groups write it). A source narrower than the destination is
// extended by a fresh register opened here, as wide as what the destination has beyond it (opened last: closed, and
// postselected, after the registers before it); a wider one is cut to the destination's width where written.
mlir::LogicalResult emitMove(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto from = builder.wires(parts[0]);
  const auto onto = builder.wires(parts[1]);
  if (!from || !onto) {
    // Which operand, and the first term inside it that names no qubits (its verb, and whether its amount has a value).
    std::string which = from ? "onto" : "from";
    Term at = parts[from ? 1 : 0];
    for (int depth = 0; depth < 6; ++depth) {
      which += " > verb " + std::to_string(static_cast<int>(builder.verbOf(at)));
      const auto inner = builder.operands(at);
      bool descended = false;
      for (std::size_t k = 0; k < inner.size(); ++k) {
        if (builder.wires(inner[k]))
          continue;
        if (k > 0 && builder.wires(inner[0]) && builder.verbOf(at) != Verb::joined) { // the qubits resolve
          if (const auto amount = builder.value(inner[k])) {
            // the amount has a value: the cut is past the qubits (their spans' widths beside it)
            std::string widths;
            for (const Span &span : builder.wires(inner[0])->spans)
              widths += (widths.empty() ? "" : " + ") + builder.exact().text(span.width);
            which += " (amount " + builder.exact().text(*amount) + " of qubits " + widths + ")";
          } else {
            which += " (operand " + std::to_string(k) + " has no exact value)";
          }
          break;
        }
        at = inner[k];
        descended = true;
        break;
      }
      if (!descended)
        break;
    }
    static std::set<std::string> kept;
    return builder.stop(node, *kept.insert("a move of unresolved qubits: " + which).first);
  }
  math::ExactExprs &x = builder.exact();
  const auto widthOf = [&](const Wires &wires) {
    llvm::SmallVector<Value, 2> widths;
    for (const Span &span : wires.spans)
      widths.push_back(span.width);
    return widths.empty() ? number(x, 0) : x.add(widths);
  };
  Wires source = *from;
  const Value extra = x.max(number(x, 0), x.sub(widthOf(*onto), widthOf(*from)));
  if (const auto known = x.rational(extra); !known || !known->is_zero()) {
    const Wires fresh = builder.open(extra, builder.sourceOf(node));
    source.spans.append(fresh.spans.begin(), fresh.spans.end());
  }
  // what is already where it lands, decided once (StepBuilder::movedInPlace)
  auto inPlace = builder.movedInPlace(source, *onto);
  builder.emit(Step{.kind = &moveOnto,
                    .wires = {std::move(source), *onto},
                    .values = std::move(inPlace),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

// A global phase where written; nothing at an angle of zero (never merged).
mlir::LogicalResult emitPhase(StepBuilder &builder, Term node) {
  const auto angle = builder.value(builder.operands(node).front());
  if (!angle)
    return builder.stop(node, "a phase whose angle has no exact value");
  if (builder.exact().is_zero(*angle) == math::Truth::yes)
    return mlir::success();
  builder.emit(Step{.kind = &phase, .values = {*angle}, .source = builder.sourceOf(node)});
  return mlir::success();
}

mlir::LogicalResult emitCircuitOf(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  auto circuits = builder.reader().circuitsOf(parts[0]);
  const auto wires = builder.wires(parts[1]);
  if (circuits.empty() || !wires)
    return builder.stop(node, "circuit_of a matrix with no admitted circuit");
  const auto index = builder.addParts(std::move(circuits));
  Step step{.kind = &part, .wires = {*wires, *wires}, .part = index, .source = builder.sourceOf(node)};
  // entry_loader_axes_swapped: the joined registers handed over in the other order.
  if (builder.verbOf(parts[1]) == Verb::joined && wires->spans.size() == 2)
    step.fault = CompilerFault::entry_loader_axes_swapped;
  builder.emit(std::move(step));
  return mlir::success();
}

// circuit_of(matrix, q) of a matrix that is a part of the node selection composes (NodePart): the part step alone.
bool acceptsNodePart(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = parts.size() == 2 ? builder.found(parts[0]) : nullptr;
  return found && found->as<NodePart>();
}

mlir::LogicalResult emitNodePart(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = builder.found(parts[0]);
  const auto *held = found ? found->as<NodePart>() : nullptr;
  const auto wires = builder.wires(parts[1]);
  if (!held || !wires)
    return builder.stop(node, "circuit_of a node's part on qubits with no exact place");
  builder.emit(Step{.kind = &part, .wires = {*wires, *wires}, .part = held->index, .source = builder.sourceOf(node)});
  return mlir::success();
}

// rotate_y(qubit, angle): the qubit turned about Y by the exact angle.
mlir::LogicalResult emitRotateY(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto target = builder.wires(parts[0]);
  const auto angle = builder.value(parts[1]);
  if (!target || !angle)
    return builder.stop(node, "rotate_y of an unresolved qubit or an angle with no exact value");
  builder.emit(Step{.kind = &rotateY, .wires = {*target}, .values = {*angle}, .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsRotateY(const StepBuilder &builder, Term node) {
  return builder.literalOf(node) == static_cast<int>(marble::declaration::detail::Axis::y);
}

// controlled_by(literals of qubits, c): c under one control per literal (q == 1, q == 0, joined by &&).
bool qubitLiterals(const StepBuilder &builder, Term condition, llvm::SmallVectorImpl<std::pair<Term, bool>> &out) {
  // The conjuncts left to right: a conjunction is replaced by its parts, the first part next.
  llvm::SmallVector<Term, 8> pending{condition};
  while (!pending.empty()) {
    const Term next = pending.pop_back_val();
    const auto verb = builder.verbOf(next);
    const auto parts = builder.operands(next);
    if (verb == Verb::conjunction) {
      pending.append(parts.rbegin(), parts.rend());
      continue;
    }
    if (verb != Verb::wireIs || builder.verbOf(parts[1]) != Verb::integer)
      return false;
    out.emplace_back(parts[0], builder.literalOf(parts[1]) != 0);
  }
  return true;
}

bool acceptsQubitControls(const StepBuilder &builder, Term node) {
  llvm::SmallVector<std::pair<Term, bool>, 2> literals;
  return builder.sortOf(builder.operands(node).front()) == Sort::condition &&
         qubitLiterals(builder, builder.operands(node).front(), literals);
}

mlir::LogicalResult emitQubitControls(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  llvm::SmallVector<std::pair<Term, bool>, 2> literals;
  (void)qubitLiterals(builder, parts[0], literals);
  Condition condition;
  for (const auto &[qubit, value] : literals) {
    const auto wires = builder.wires(qubit);
    if (!wires)
      return builder.stop(node, "a control on an unresolved qubit");
    condition.tests.push_back(Test{.kind = Test::Kind::one, .wires = *wires, .negated = !value});
  }
  MARBLE_CHECK(body, builder.interpretBlock(parts[1]));
  builder.emit(Step{
      .kind = &controlled, .condition = std::move(condition), .blocks = {*body}, .source = builder.sourceOf(node)});
  return mlir::success();
}

// controlled_by(q == v, body): the body where the qubits q (a register, a slice of one, joined registers) hold the
// exact value v (a number, an index, a repeat's binder). The one block form of every header that writes it
// (arithmetic-maps' constant copied where a register equals a value, the blocks family's code tests, WalshSum's
// choice among its groups): the core's controlled step with the test equals, written as circuit::whenEquals (the
// chain [q = v] under no control, the body under its last control and the controls in force).
bool acceptsUnderValue(const StepBuilder &builder, Term node) {
  return builder.verbOf(builder.operands(node).front()) == Verb::registerEquals;
}

mlir::LogicalResult emitUnderValue(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto test = builder.operands(parts[0]);
  const auto q = builder.wires(test[0]);
  const auto value = builder.value(test[1]);
  if (!q || !value)
    return builder.stop(node,
                        "controlled_by a register's value on unresolved qubits or of a value with no exact value");
  // Qubits decided empty hold the value 0 alone, at every size: the test is decided here, as
  // whenEquals writes it (no literal: the body under no control added for 0, nothing for another value), so the price
  // adds no control the chain could not put in force.
  auto &exact = builder.exact();
  llvm::SmallVector<Value, 2> widths;
  for (const auto &span : q->spans)
    widths.push_back(span.width);
  if (exact.is_zero(exact.add(widths)) == math::Truth::yes) {
    const math::Truth zero = exact.is_zero(*value);
    if (zero == math::Truth::yes)
      return builder.interpret(parts[1]);
    if (zero == math::Truth::no)
      return mlir::success();
    // Not decided for every size (a code that reads a repeat's binder): the value a header tests a register for is one
    // of the register's codes, and qubits decided empty have the one code 0.
    return builder.interpret(parts[1]);
  }
  MARBLE_CHECK(body, builder.interpretBlock(parts[1]));
  builder.emit(
      Step{.kind = &controlled,
           .condition = Condition{.tests = {Test{.kind = Test::Kind::equals, .wires = *q, .values = {*value}}}},
           .blocks = {*body},
           .source = builder.sourceOf(node)});
  return mlir::success();
}

// ---- the shared forms ----

// x, y, z, h, s on a qubit or on each qubit of q.
template <const StepKind *Kind> mlir::LogicalResult emitGate(StepBuilder &builder, Term node) {
  const auto target = builder.wires(builder.operands(node).front());
  if (!target)
    return builder.stop(node, "a gate on unresolved qubits");
  builder.emit(Step{.kind = Kind, .wires = {*target}, .source = builder.sourceOf(node)});
  return mlir::success();
}

bool acceptsRotateZ(const StepBuilder &builder, Term node) {
  return builder.literalOf(node) == static_cast<int>(marble::declaration::detail::Axis::z);
}

// rotate_z(qubit, angle): the qubit turned about Z by the exact angle.
mlir::LogicalResult emitRotateZ(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto target = builder.wires(parts[0]);
  const auto angle = builder.value(parts[1]);
  if (!target || !angle)
    return builder.stop(node, "rotate_z of an unresolved qubit or an angle with no exact value");
  builder.emit(Step{.kind = &rotateZ, .wires = {*target}, .values = {*angle}, .source = builder.sourceOf(node)});
  return mlir::success();
}

// compute(q >= value, flag): a register compared with an exact value into one flag qubit.
bool acceptsCompareConstant(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  if (parts.size() != 2 || builder.verbOf(parts[0]) != Verb::registerAtLeast)
    return false;
  const auto sides = builder.operands(parts[0]);
  if (sides.size() != 2)
    return false;
  const auto sort = builder.sortOf(sides[1]);
  return sort == Sort::index || sort == Sort::formula;
}

mlir::LogicalResult emitCompareConstant(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto sides = builder.operands(parts[0]);
  const auto target = builder.wires(sides[0]);
  const auto constant = builder.value(sides[1]);
  const auto flag = builder.wires(parts[1]);
  if (!target || !constant || !flag)
    return builder.stop(node, "compute of a comparison with a value whose operands are not resolved");
  builder.emit(Step{
      .kind = &compareConstant, .wires = {*target, *flag}, .values = {*constant}, .source = builder.sourceOf(node)});
  return mlir::success();
}

// unitary_completion(matrix, alpha, q) of a matrix held as its completion (a found value) at the bound alpha.
bool acceptsHeldCompletion(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = parts.size() == 3 ? builder.found(parts[0]) : nullptr;
  return found && found->as<UnitaryCompletion>();
}

mlir::LogicalResult emitHeldCompletion(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto *found = builder.found(parts[0]);
  const auto *held = found ? found->as<UnitaryCompletion>() : nullptr;
  const auto alpha = builder.value(parts[1]);
  const auto target = builder.wires(parts[2]);
  if (!held || !alpha || !target)
    return builder.stop(node, "unitary_completion of a matrix that holds no completion");
  if (held->core && *alpha != held->core->alpha &&
      builder.exact().is_zero(builder.exact().sub(held->core->alpha, *alpha)) != math::Truth::yes)
    return builder.stop(node, "unitary_completion at a bound other than the one its matrix was solved at");
  builder.noteFound(std::make_shared<const declaration::FoundValue>(*found));
  builder.emit(Step{.kind = &unitaryCompletion,
                    .wires = {*target},
                    .values = {*alpha},
                    .payload = std::make_shared<const UnitaryCompletion>(*held),
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

// repeat(items, j -> body) over a Range made of bounds: Range(a, b) (b - a values from a) or a coordinate's range
// (each of its values from 0). Any other range (a found list, a family) is another form's shape.
bool acceptsRepeatOverBounds(const StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  if (parts.size() != 3)
    return false;
  const auto range = builder.verbOf(parts[0]);
  return range == Verb::interval || range == Verb::ofIndex;
}

mlir::LogicalResult emitRepeatOverBounds(StepBuilder &builder, Term node) {
  const auto parts = builder.operands(node);
  const auto bounds = builder.operands(parts[0]);
  std::optional<Value> first;
  std::optional<Value> count;
  if (builder.verbOf(parts[0]) == Verb::interval) {
    first = builder.value(bounds[0]);
    const auto last = builder.value(bounds[1]);
    if (first && last)
      count = builder.exact().max(number(builder.exact(), 0), builder.exact().sub(*last, *first));
  } else {
    const auto extents = builder.reader().coordinateExtents(bounds[0]);
    if (extents && extents->size() == 1) {
      first = number(builder.exact(), 0);
      count = extents->front();
    }
  }
  if (!first || !count)
    return builder.stop(node, "repeat over a range whose bounds have no exact value");
  // A repeat over an empty range (its count the number 0) has no step: nothing it would open or price (loaded-values,
  // The per-value loader's padding where the weight reads the row, Range(unread_count(w, row)) = Range(0)). Read
  // as a number, not decided: no exact work for the repeats that run.
  if (const auto none = builder.exact().rational(*count); none && none->is_zero())
    return mlir::success();
  const Binder binder = builder.bind(parts[1]);
  MARBLE_CHECK(body, builder.interpretBlock(parts[2]));
  builder.emit(Step{.kind = &repeat,
                    .values = {*count, *first},
                    .blocks = {*body},
                    .binder = binder,
                    .source = builder.sourceOf(node)});
  return mlir::success();
}

const auto kForms = std::to_array<VerbForm>({
    // General (asked only where no specific form takes the node: a group's specific sequence or found-matrix form).
    {.name = "sequence", .accepts = always, .emit = emitSequence, .verb = Verb::sequence, .general = true},
    {.name = "alternatives below the root",
     .accepts = always,
     .emit = emitNestedAlternatives,
     .verb = Verb::alternatives},
    {.name = "inverse", .accepts = always, .emit = emitInverse, .verb = Verb::inverse},
    {.name = "compute_use_uncompute",
     .accepts = always,
     .emit = emitComputeUseUncompute,
     .verb = Verb::computeUseUncompute},
    {.name = "postselect of a register's range",
     .accepts = acceptsPadding,
     .emit = emitPadding,
     .verb = Verb::postselect},
    {.name = "with_fresh_qubits", .accepts = always, .emit = emitFreshQubits, .verb = Verb::freshQubits},
    {.name = "circuit_of a found matrix",
     .accepts = always,
     .emit = emitCircuitOf,
     .verb = Verb::circuitOf,
     .general = true},
    {.name = "postselect of qubits below an exact bound",
     .accepts = acceptsBelowBound,
     .emit = emitBelowBound,
     .verb = Verb::postselect},
    {.name = "prepare_state uniform(count)",
     .accepts = acceptsUniformCount,
     .emit = emitUniformCount,
     .verb = Verb::prepareState},
    {.name = "prepare_state of a range or a listed table",
     .accepts = acceptsStateTable,
     .emit = emitStateTable,
     .verb = Verb::prepareState},
    {.name = "postselect_zero of a fresh register",
     .accepts = always,
     .emit = emitPostselectZero,
     .verb = Verb::postselectZero},
    {.name = "add a constant", .accepts = acceptsAddConstant, .emit = emitAddConstant, .verb = Verb::addTo},
    {.name = "copy a register", .accepts = acceptsCopyRegister, .emit = emitCopyRegister, .verb = Verb::copyTo},
    {.name = "compute q >= p into a flag",
     .accepts = acceptsCompareRegisters,
     .emit = emitCompareRegisters,
     .verb = Verb::computeInto},
    {.name = "swap", .accepts = always, .emit = emitSwap, .verb = Verb::swapQubits},
    {.name = "move", .accepts = always, .emit = emitMove, .verb = Verb::moveOnto},
    {.name = "phase", .accepts = always, .emit = emitPhase, .verb = Verb::phaseBy},
    {.name = "uncontrolled", .accepts = always, .emit = emitUncontrolled, .verb = Verb::uncontrolled},
    {.name = "rotate_y", .accepts = acceptsRotateY, .emit = emitRotateY, .verb = Verb::rotate},
    {.name = "controlled_by qubit literals",
     .accepts = acceptsQubitControls,
     .emit = emitQubitControls,
     .verb = Verb::controlled,
     .general = true},
    {.name = "controlled_by a register's value",
     .accepts = acceptsUnderValue,
     .emit = emitUnderValue,
     .verb = Verb::controlled,
     .general = true},
    {.name = "repeat over a range of bounds",
     .accepts = acceptsRepeatOverBounds,
     .emit = emitRepeatOverBounds,
     .verb = Verb::repeat,
     .general = true},
    {.name = "h on qubits", .accepts = always, .emit = emitGate<&hGate>, .verb = Verb::h},
    {.name = "x on qubits", .accepts = always, .emit = emitGate<&xGate>, .verb = Verb::x},
    {.name = "z on qubits", .accepts = always, .emit = emitGate<&zGate>, .verb = Verb::z},
    {.name = "compute q >= a value into a flag",
     .accepts = acceptsCompareConstant,
     .emit = emitCompareConstant,
     .verb = Verb::computeInto},
    {.name = "unitary_completion of a matrix held as its completion",
     .accepts = acceptsHeldCompletion,
     .emit = emitHeldCompletion,
     .verb = Verb::unitaryCompletion},
    {.name = "s on qubits", .accepts = always, .emit = emitGate<&sGate>, .verb = Verb::s},
    {.name = "y on qubits", .accepts = always, .emit = emitGate<&yGate>, .verb = Verb::y},
    {.name = "rotate_z", .accepts = acceptsRotateZ, .emit = emitRotateZ, .verb = Verb::rotate},
    // Boolean tests of a coordinate into flags (StepPredicates.cpp).
    {.name = "compute a test of the coordinates into a flag",
     .accepts = acceptsCoordinateTest,
     .emit = emitCoordinateTest,
     .verb = Verb::computeInto},
    {.name = "repeat of computes of coordinate tests, unrolled",
     .accepts = acceptsComputesOfTests,
     .emit = emitComputesOfTests,
     .verb = Verb::repeat},
    // A residue (c x + b) mod M computed into a register (StepResidues.cpp).
    {.name = "add a constant modulo", .accepts = acceptsModularAdd, .emit = emitModularAdd, .verb = Verb::addTo},
    {.name = "repeat over a register's bits of controlled modular adds of c 2^j",
     .accepts = acceptsResidueRun,
     .emit = emitResidueRun,
     .verb = Verb::repeat},
    // ---- forms of phases-bits ----
    {.name = "controlled_by(a bit, phase by fraction_of_turn(c 2^k, m))",
     .accepts = phases_bits::acceptsBinaryWeight,
     .emit = phases_bits::emitBinaryWeight,
     .verb = Verb::controlled},
    {.name = "repeat over the bit monomials of a polynomial, a phase on each set of bits",
     .accepts = phases_bits::acceptsBitMonomials,
     .emit = phases_bits::emitBitMonomials,
     .verb = Verb::repeat},
    {.name = "for_each_value_of one qubit, a rotation about Y reading a power of two scaled exponent",
     .accepts = phases_bits::acceptsMultiplexed,
     .emit = phases_bits::emitMultiplexed,
     .verb = Verb::eachValue},
    {.name = "prepare_state(geometric(count, ratio), q)",
     .accepts = phases_bits::acceptsGeometric,
     .emit = phases_bits::emitGeometric,
     .verb = Verb::prepareState},
    {.name = "circuit_of a matrix of entries on one qubit",
     .accepts = phases_bits::acceptsOneQubit,
     .emit = phases_bits::emitOneQubit,
     .verb = Verb::circuitOf},
    // ---- forms of loaded-values ----
    {.name = "for_each_value_of with rotations of one outside qubit",
     .accepts = acceptsMultiplexedRotation,
     .emit = emitMultiplexedRotation,
     .verb = Verb::eachValue},
    {.name = "repeat over the changes of a step function, a rotation above each cut",
     .accepts = acceptsRotationAboveCuts,
     .emit = [](StepBuilder &builder, Term node) { return emitRotationAboveCuts(builder, node); },
     .verb = Verb::repeat},
    {.name = "a rotation, then its changes above cuts",
     .accepts = acceptsRotationThenChanges,
     .emit = emitRotationThenChanges,
     .verb = Verb::sequence},
    // ---- forms of arithmetic-maps ----
    // add(q, constant, M, padded) has one form: "add a constant modulo" (StepResidues.cpp).
    {.name = "register added modulo M, the padding stated",
     .accepts = steps::acceptsAddRegisterModulus,
     .emit = steps::emitAddRegisterModulus,
     .verb = Verb::addTo},
    {.name = "table of constants added by a register's value",
     .accepts = steps::acceptsAddTable,
     .emit = steps::emitAddTable,
     .verb = Verb::addTo},
    {.name = "register assigned a chain of steps of its value",
     .accepts = steps::acceptsAssign,
     .emit = steps::emitAssign,
     .verb = Verb::assignTo},
    {.name = "register subtracted",
     .accepts = steps::acceptsSubtract,
     .emit = steps::emitSubtract,
     .verb = Verb::subtractFrom},
    {.name = "multiplied by an odd constant",
     .accepts = steps::acceptsMultiplyOdd,
     .emit = steps::emitMultiplyOdd,
     .verb = Verb::multiplyBy},
    {.name = "multiplied by a unit modulo M",
     .accepts = steps::acceptsMultiplyUnit,
     .emit = steps::emitMultiplyUnit,
     .verb = Verb::multiplyBy},
    {.name = "constant copied (X on its one bits)",
     .accepts = steps::acceptsCopyConstant,
     .emit = steps::emitCopyConstant,
     .verb = Verb::copyTo},
    // ---- forms of transforms-bases ----
    {.name = "fourier_transform of a register, with or without a twist",
     .accepts = acceptsFourierTransform,
     .emit = emitFourierTransform,
     .verb = Verb::fourierTransform},
    {.name = "unitary_circuit_of a basis", .accepts = acceptsBasis, .emit = emitBasis, .verb = Verb::unitaryCircuitOf},
    {.name = "unitary_circuit_of a matrix that is no basis",
     .accepts = always,
     .emit = stopNotBasis,
     .verb = Verb::unitaryCircuitOf,
     .general = true},
    // ---- forms of many-body ----
    {.name = "a qubit control around for_each_value_of below a bound of z and a sign",
     .accepts = manybody::acceptsRootedIteration,
     .emit = manybody::emitRootedIteration,
     .verb = Verb::controlled},
    {.name = "prepare_state of the magnitudes of a diagonal in a basis",
     .accepts = manybody::acceptsDiagonalWeights,
     .emit = manybody::emitDiagonalWeights,
     .verb = Verb::prepareState},
    {.name = "compute a conjunction of qubit literals into qubits",
     .accepts = manybody::acceptsAndChain,
     .emit = manybody::emitAndChain,
     .verb = Verb::computeInto},
    {.name = "change_mode_basis by a torus's Fourier basis with a workspace",
     .accepts = manybody::acceptsModeFourier,
     .emit = manybody::emitModeFourier,
     .verb = Verb::changeModeBasis},
    {.name = "unitary_completion of a matrix held as its completion, listed with its blocks",
     .accepts = manybody::acceptsListedCompletion,
     .emit = manybody::emitListedCompletion,
     .verb = Verb::unitaryCompletion},
    {.name = "gather on a torus: positions stride * mod(pointer + offset, extent)",
     .accepts = manybody::acceptsTorusGather,
     .emit = manybody::emitTorusGather,
     .verb = Verb::gather},
    {.name = "rotate_about a Pauli word of a star's window",
     .accepts = manybody::acceptsTorusRotation,
     .emit = manybody::emitTorusRotation,
     .verb = Verb::rotateAbout},
    {.name = "pauli_word of a star's window",
     .accepts = manybody::acceptsTorusPauli,
     .emit = manybody::emitTorusPauli,
     .verb = Verb::pauliWord},
    // ---- forms of the block constructions ----
    {.name = "permute whole pieces of one register",
     .accepts = steps::acceptsPermute,
     .emit = steps::emitPermute,
     .verb = Verb::permuteQubits},
    // ---- forms of coupling and assembly ----
    {.name = "circuit_of a basis", .accepts = acceptsBasis, .emit = emitBasis, .verb = Verb::circuitOf},
    {.name = "circuit_of a node's part", .accepts = acceptsNodePart, .emit = emitNodePart, .verb = Verb::circuitOf},
    // ---- forms of an indexed family's window (StepFormsIndexed.h) ----
    {.name = "gather of an indexed window by its anchors",
     .accepts = indexed::acceptsWindowGather,
     .emit = indexed::emitWindowGather,
     .verb = Verb::gather},
    {.name = "words of an indexed family under the root",
     .accepts = indexed::acceptsWordsIteration,
     .emit = indexed::emitWordsIteration,
     .verb = Verb::controlled},
    {.name = "state of an indexed family's weight",
     .accepts = indexed::acceptsWeightedIndexState,
     .emit = indexed::emitWeightedIndexState,
     .verb = Verb::prepareState},
    {.name = "sign of an indexed family's weight under the root",
     .accepts = indexed::acceptsWeightSign,
     .emit = indexed::emitWeightSign,
     .verb = Verb::controlled},
    {.name = "unitary_completion of an indexed window",
     .accepts = indexed::acceptsWindowCompletion,
     .emit = indexed::emitWindowCompletion,
     .verb = Verb::unitaryCompletion},
});

} // namespace

llvm::ArrayRef<VerbForm> verbForms() { return kForms; }

} // namespace marble::construct::steps
