// Reading the nodes of a header's terms as the matcher's formulas, matrices and lists (HeaderReading.h).

#include "Normalize/Declarations/HeaderReadingSupport.h"
#include "marble/math/Sorting.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/SaveAndRestore.h"

#include <functional>

namespace marble::normalize::declaration {

using namespace header_reading;

// A header's terms are read by descending through them: as deep as the terms of one case nest, a depth fixed by the
// header's own text when it is compiled, never by the program being compiled.
// NOLINTBEGIN(misc-no-recursion)
HeaderReading::Value HeaderReading::read(NodeId id, Mode mode) {
  if (oneTerm_ && oneTerm_->list == id.position) {
    return {.formula = oneTerm_->term};
  }
  const Node &current = node(id);
  if (isSlot(current.operation)) {
    return readSlot(id, current);
  }
  if (indexVariables_ && mode == Mode::written) {
    if (current.operation == Operation::indexOfRange) {
      const Value declared = [&] {
        const llvm::SaveAndRestore plain(indexVariables_, false);
        return read(id, mode);
      }();
      return declared.index ? Value{.formula = &keep(declared.index->value())} : declared;
    }
    // A part that reads such an index is read anew, and kept apart from the parts read the usual way.
    return readCharged(id, current, mode);
  }
  // What no attempt changes is read once for the piece, by the reading the attempts share where there is one. A right
  // side is written from what its own match bound, each part read anew.
  if (mode == Mode::written && !writingRight_ && FrameworkAccess::currentScope() != nullptr &&
      terms_.constants.contains(id.position)) {
    return constantsReader().readConstant(id, current);
  }
  auto &known = mode == Mode::pattern ? pattern_ : written_;
  if (const auto found = known.find(id.position); found != known.end()) {
    return found->second;
  }
  const Value value = readCharged(id, current, mode);
  (mode == Mode::pattern ? pattern_ : written_).try_emplace(id.position, value);
  return value;
}

HeaderReading &HeaderReading::constantsReader() {
  const auto *scope = FrameworkAccess::currentScope();
  if (scope != nullptr && scope->sharedReading != nullptr) {
    HeaderReading *reader = scope->sharedReading->reader;
    if (reader != nullptr && &reader->terms_ == &terms_) {
      // What this reading holds of the other's stands while this one does (a redex keeps its attempt).
      if (reader != this) {
        sharedAttempt_ = scope->sharedReading->attempt;
      }
      return *reader;
    }
  }
  return *this;
}

// The value is kept only where the attempt that read it was decided, unfailed and had noted no operand, before the
// read and after: an attempt that is none of these has no answer of its own, and what it read is that attempt's. Nor
// is it kept while memos are not (a dev check's scope, whose work no meter counts: math::development_check_running).
HeaderReading::Value HeaderReading::readConstant(NodeId id, const Node &current) {
  auto *scope = FrameworkAccess::currentScope();
  // What was kept was read under one scope, whose expressions it holds: a read under another starts anew.
  if (scope->serial != constantScope_) {
    constant_.clear();
    constantScope_ = scope->serial;
  }
  if (const auto found = constant_.find(id.position); found != constant_.end()) {
    return found->second;
  }
  const auto hasAnAnswer = [&] {
    return !scope->failed && !scope->attemptUndecided && !scope->attemptNotedAnOperand &&
           !math::development_check_running();
  };
  const bool hadAnAnswer = hasAnAnswer();
  const std::size_t attachedBefore = scope->bindings.size();
  const Value value = readCharged(id, current, Mode::written);
  if (!hadAnAnswer || !hasAnAnswer()) {
    return value;
  }
  constant_.try_emplace(id.position, value);
  // What the shared reading read and keeps stays attached to the scope while the candidates are tried
  // (SharedReading), at every kept read: an inner node kept while the node around it is not is still served from
  // here. What a nested read moved first is no longer among the scope's bindings.
  if (SharedReading *shared = scope->sharedReading;
      shared != nullptr && shared->reader == this && attachedBefore <= scope->bindings.size()) {
    const auto first = scope->bindings.begin() + static_cast<std::ptrdiff_t>(attachedBefore);
    shared->attached.insert(shared->attached.end(), first, scope->bindings.end());
    scope->bindings.erase(first, scope->bindings.end());
  }
  return value;
}

HeaderReading::Value HeaderReading::readCharged(NodeId id, const Node &current, Mode mode) {
  auto *scope = FrameworkAccess::currentScope();
  if (scope != nullptr) {
    (void)charge(*scope, 1);
  }
  const Value value = readUncached(id, current, mode);
  if (scope != nullptr) {
    const std::size_t terms =
        (value.terms ? value.terms->size() : 0) + (value.matrixParts ? value.matrixParts->size() : 0);
    if (terms != 0) {
      (void)charge(*scope, terms);
    }
  }
  return value;
}

HeaderReading::Value HeaderReading::readSlot(NodeId id, const Node &slot) {
  const auto found = pattern_.find(id.position);
  if (found == pattern_.end()) {
    if (slot.operation == Operation::anySlot && slot.sort == Sort::matrix) {
      const auto requirements = operands(slot);
      Matrix &capture = keep(Matrix());
      Matrix shape = capture;
      if (!requirements.empty()) {
        const Node &requirement = node(requirements.front());
        const auto shapes = operands(requirement);
        if (requirements.size() != 1 || requirement.operation != Operation::matches || shapes.size() != 1 ||
            node(shapes.front()).sort != Sort::matrix) {
          unsupported(slot);
        } else {
          shape = matrix(shapes.front(), Mode::pattern);
        }
      }
      Matrix &part = keep(First(shape));
      auto &pattern = *FrameworkAccess::expression(part);
      if (inGroupPattern_) {
        if (!requirements.empty()) {
          fault("use an unrestricted Any<Matrix> for the end factor of a grouped Kronecker product", slot.source);
        }
      } else {
        pattern.oneOccurrence = true;
        pattern.operands.push_back(FrameworkAccess::expression(capture));
      }
      const Value value{.matrix = &part, .capturedMatrix = &capture};
      pattern_.try_emplace(id.position, value);
      return value;
    }
    const Value value = makeSlot(slot, id);
    pattern_.try_emplace(id.position, value);
    addRequirements(slot, value);
    return value;
  }
  // A later use, on the left side, of a placeholder that matches one value: a placeholder of its own. The matcher
  // gives each use only a value the other took (Expression::sameValueAs), and holds() compares them. A bound index's
  // later uses are the bound index itself.
  if (readingLeft_ && slot.operation == Operation::slot && !boundIndices_.contains(id.position)) {
    const Value later = makeSlot(slot, id);
    addRequirements(slot, later);
    sameValues_.push_back({found->second, later});
    if (found->second.formula && later.formula) {
      const ExpressionRef &first = FrameworkAccess::expression(*found->second.formula);
      const ExpressionRef &again = FrameworkAccess::expression(*later.formula);
      first->sameValueAs.push_back(again);
      again->sameValueAs.push_back(first);
    }
    return later;
  }
  if (!readingLeft_ && found->second.capturedMatrix) {
    return {.matrix = found->second.capturedMatrix};
  }
  return found->second;
}

HeaderReading::Value HeaderReading::makeSlot(const Node &slot, NodeId id) {
  Value value;
  if (listSlots_.contains(id.position) && slot.sort == Sort::formula) {
    Each<Formula> &terms = lists_.emplace_front();
    value = {.formula = &terms, .terms = &terms};
  } else if (const auto choices = literalChoicesOf(slot); slot.sort == Sort::index && choices) {
    // one_of(...): the rule is tried once with each value (Matching.h, literalChoices).
    Any<LiteralChoices> literals;
    literals.values = *choices;
    value.formula = &keep(Number(std::move(literals)));
  } else if (slot.sort == Sort::index && (boundIndices_.contains(id.position) || slot.operation != Operation::slot)) {
    Index &index = keep(Matched<Index>());
    value = {.formula = &index, .index = &index};
  } else if (slot.sort == Sort::index) {
    // A Matched<Index> that no sum or product binds matches an integer of the value.
    value.formula = &keep(Formula());
    FrameworkAccess::expression(*value.formula)->category = FormulaCategory::integral;
    takeATerm_.push_back(value.formula);
  } else if (slot.sort == Sort::formula || slot.sort == Sort::condition) {
    value.formula = slot.operation == Operation::anySlot ? &keep(Any<Formula>()) : &keep(Formula());
    if (slot.operation == Operation::slot && slot.sort == Sort::formula) {
      takeATerm_.push_back(value.formula);
    }
  } else if (slot.sort == Sort::matrix) {
    if (slot.operation == Operation::eachSlot && !matrixSumTerms_.contains(id.position)) {
      // An Each<Matrix> a sum, product, Kronecker product or matrix word runs over: one matrix for each term.
      auto &parts = matrixLists_.emplace_front();
      value = {.matrix = &parts, .matrixParts = &parts};
    } else {
      // Matched<Matrix>, Any<Matrix>, or an Each<Matrix> that takes the remaining terms of a sum of matrices
      // (each_group(...) + others).
      value.matrix = &keep(Matrix());
    }
  } else {
    unsupported(slot);
    value.formula = &keep(Formula());
  }
  // A Matched placeholder takes one or more terms of a sum or product it stands in.
  if (slot.operation == Operation::slot && value.formula) {
    FrameworkAccess::expression(*value.formula)->takesAPart = true;
  }
  return value;
}

void HeaderReading::addRequirements(const Node &slot, const Value &value) {
  const llvm::SmallVector<NodeId, 4> requirements(operands(slot));
  if (requirements.empty()) {
    return;
  }
  if (value.matrix && !value.formula) {
    addMatrixRequirements(slot, *value.matrix);
    return;
  }
  if (!value.formula) {
    unsupported(slot);
    return;
  }
  auto &expression = *FrameworkAccess::expression(*value.formula);
  // The type a requirement asks for comes first: what the placeholder matches is read as a value of that type.
  for (const NodeId required : requirements) {
    if (node(required).operation == Operation::typedAsValue) {
      expression.category = FormulaCategory::scalar;
    }
  }
  // A formula placeholder's first matches(pattern) is the pattern its value must match: the matcher reads the value's
  // shape, the other requirements first. A requirement that reads what the pattern binds would be asked before it is
  // bound, so it is a fault of the header (it belongs in when()).
  std::optional<NodeId> shape;
  if (!value.index && !value.terms) {
    for (const NodeId required : requirements) {
      const Node &requirementNode = node(required);
      if (requirementNode.operation == Operation::matches && requirementNode.operandCount == 1 &&
          node(operands(requirementNode).front()).sort != Sort::matrix) {
        shape = required;
        break;
      }
    }
  }
  if (shape) {
    const NodeId pattern = operands(node(*shape)).front();
    expression.operands.push_back(FrameworkAccess::expression(formula(pattern, Mode::pattern)));
    const auto bound = slotsIn(pattern);
    for (const NodeId required : requirements) {
      if (required == *shape) {
        continue;
      }
      if (llvm::any_of(slotsIn(required), [&](std::size_t used) { return bound.contains(used); })) {
        fault("a requirement reads what its placeholder's matches(...) binds, before it is bound: write it in when()",
              node(required).source);
      }
    }
  }
  for (const NodeId required : requirements) {
    if (node(required).operation == Operation::typedAsValue || node(required).operation == Operation::oneOf ||
        (shape && required == *shape)) {
      continue;
    }
    FormulaCondition condition = requirement(required, *value.formula);
    // An index a sum or product binds asks its requirements as conditions, as an index placeholder did
    // (Matched<Index>(conditions)).
    if (const auto &reading = condition.reading(); reading && !value.index) {
      expression.readings.push_back(*reading);
    } else {
      expression.conditions.push_back(std::move(condition));
    }
  }
}

// The placeholders a node's terms use, by position.
llvm::DenseSet<std::size_t> HeaderReading::slotsIn(NodeId id) const {
  llvm::DenseSet<std::size_t> found;
  llvm::DenseSet<std::size_t> seen;
  llvm::SmallVector<NodeId, 8> pending{id};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    const Node &part = node(next);
    if (isSlot(part.operation)) {
      found.insert(next.position);
      continue;
    }
    llvm::append_range(pending, operands(part));
  }
  return found;
}

Formula &HeaderReading::formula(NodeId id, Mode mode) {
  const Value value = read(id, mode);
  if (value.formula) {
    return *value.formula;
  }
  unsupported(node(id));
  return keep(Formula());
}

Matrix &HeaderReading::matrix(NodeId id, Mode mode) {
  const Value value = read(id, mode);
  if (value.matrix) {
    return *value.matrix;
  }
  unsupported(node(id));
  return keep(Matrix());
}

Range &HeaderReading::range(NodeId id, Mode mode) {
  const Value value = read(id, mode);
  if (value.range) {
    return *value.range;
  }
  unsupported(node(id));
  return ranges_.emplace_front(Formula(0));
}

// The terms of a list, or of a placeholder that took several terms of a sum or product, as they were matched; none
// outside a match (the checks read a side once).
Each<Formula> HeaderReading::termsOf(NodeId id, Mode mode) {
  const Value value = read(id, mode);
  if (value.terms) {
    return *value.terms;
  }
  auto *scope = FrameworkAccess::currentScope();
  if (!isSlot(node(id).operation) || value.formula == nullptr) {
    unsupported(node(id));
    return Each<Formula>(llvm::SmallVector<Formula>{});
  }
  llvm::SmallVector<Formula> terms;
  if (scope != nullptr) {
    for (const FormulaPart &part : FrameworkAccess::expression(*value.formula)->boundFormulas()) {
      terms.push_back(readFormula(*scope, part.value));
    }
  }
  return Each<Formula>(std::move(terms));
}

Each<Formula> &HeaderReading::terms(NodeId id, Mode mode) {
  const Value value = read(id, mode);
  if (value.terms) {
    return *value.terms;
  }
  unsupported(node(id));
  return lists_.emplace_front(llvm::SmallVector<Formula>{});
}

const Index &HeaderReading::index(NodeId id, Mode mode) {
  const Value value = read(id, mode);
  if (value.index) {
    return *value.index;
  }
  unsupported(node(id));
  return keep(Index());
}

// A sum or product of formulas: its terms, flattened; in a left side, an Any first, then the terms that are patterns,
// then the placeholders with requirements, then the one without (HeaderReading.h).
Formula HeaderReading::readTerms(const Node &grouping, Mode mode, bool sum) {
  llvm::SmallVector<NodeId, 4> parts;
  llvm::SmallVector<NodeId, 4> pending(llvm::reverse(operands(grouping)));
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    const Node &part = node(next);
    if (part.operation == grouping.operation && part.sort != Sort::matrix) {
      llvm::append_range(pending, llvm::reverse(operands(part)));
    } else {
      parts.push_back(next);
    }
  }
  // An Any inside first_in_fixed_order(...) goes where the Any goes.
  const auto received = [&](NodeId part) -> const Node & {
    const Node &shape = node(part);
    return shape.operation == Operation::firstInFixedOrder && shape.operandCount == 1 ? node(operands(shape).front())
                                                                                      : shape;
  };
  if (mode == Mode::pattern) {
    marble::sort(parts, std::less<>{}, [&](NodeId part) { return receiverRank(received(part)); });
  }
  Receivers receivers{.sum = sum};
  std::optional<Formula> result;
  for (const NodeId part : parts) {
    const Formula &term = formula(part, mode);
    const Node &shape = received(part);
    if (mode == Mode::pattern && receiverRank(shape) == 2 && shape.operation != Operation::anySlot) {
      receivers.placeholders.push_back(&term);
    }
    result = !result ? term : (sum ? *result + term : *result * term);
  }
  if (receivers.placeholders.size() >= 2) {
    receivers_.push_back(std::move(receivers));
  }
  return result.value_or(Formula(sum ? 0 : 1));
}

HeaderReading::Value HeaderReading::readUncached(NodeId id, const Node &current, Mode mode) {
  const llvm::SmallVector<NodeId, 3> parts(operands(current));
  const auto first = [&]() -> Formula & { return formula(parts.front(), mode); };
  const auto second = [&]() -> Formula & { return formula(parts[1], mode); };
  const auto keepFormula = [&](Formula value) { return Value{.formula = &keep(std::move(value))}; };
  const auto keepMatrix = [&](Matrix value) { return Value{.matrix = &keep(std::move(value))}; };
  const bool matrixSort = current.sort == Sort::matrix;
  const Operation operation = current.operation;
  if (operation == Operation::pattern) {
    return read(parts.front(), mode);
  }
  if (auto word = readRuleWord(current, mode)) {
    return *word;
  }
  if (operation == Operation::integer) {
    if (const auto small = smallInteger(current.literal)) {
      return keepFormula(Formula(*small));
    }
    // A literal past 64-bit signed integers: its exact value, where a scope can make it (any match or right side).
    auto *scope = FrameworkAccess::currentScope();
    if (!scope) {
      return keepFormula(Formula());
    }
    math::Integer exact = math::Integer::from_natural(current.literal.magnitude);
    if (current.literal.negative) {
      exact = -exact;
    }
    const auto value = scope->answer(Build(scope->queries).integer(exact));
    return value ? keepFormula(readFormula(*scope, *value)) : keepFormula(Formula());
  }
  if (operation == Operation::wildcard) {
    return matrixSort ? keepMatrix(Matrix()) : keepFormula(Formula());
  }
  if (operation == Operation::piConstant || operation == Operation::imaginaryUnit) {
    return keepFormula(operation == Operation::piConstant ? pi() : im());
  }
  if (operation == Operation::row || operation == Operation::column) {
    return keepFormula(static_cast<Formula>(operation == Operation::row ? row : column));
  }
  if (operation == Operation::add || operation == Operation::multiply) {
    const bool sum = operation == Operation::add;
    if (matrixSort) {
      if (sum) {
        return keepMatrix(matrix(parts.front(), mode) + matrix(parts[1], mode));
      }
      return readMatrixWord(id, current, mode);
    }
    return keepFormula(readTerms(current, mode, sum));
  }
  if (operation == Operation::scaleMatrix) {
    return keepMatrix(first() * matrix(parts[1], mode));
  }
  if (operation == Operation::subtract) {
    return keepFormula(first() - second());
  }
  if (operation == Operation::divide) {
    if (current.sort == Sort::index) {
      // Index division rounds down: the math library's integer division.
      auto quotient = std::make_shared<Expression>(Expression{.form = Form::formulaOperation});
      quotient->operands = {FrameworkAccess::expression(first()), FrameworkAccess::expression(second())};
      quotient->operation = math::FormulaOp::div;
      return keepFormula(Formula(std::move(quotient)));
    }
    return keepFormula(first() / second());
  }
  if (operation == Operation::modulo) {
    return keepFormula(mod(first(), second()));
  }
  if (operation == Operation::shiftRight) {
    return keepFormula(first() >> second());
  }
  if (operation == Operation::bitXor) {
    return keepFormula(first() ^ second());
  }
  if (operation == Operation::bitAnd) {
    return keepFormula(first() & second());
  }
  if (operation == Operation::power) {
    return keepFormula(power(first(), second()));
  }
  if (operation == Operation::phase) {
    return keepFormula(phase(first(), second()));
  }
  if (operation == Operation::exponential) {
    return keepFormula(exp(first()));
  }
  if (operation == Operation::parity) {
    return keepFormula(parity(first()));
  }
  if (operation == Operation::bracket) {
    if (const Node &inside = node(parts.front()); inside.operation == Operation::in) {
      const auto bounds = operands(inside);
      return keepFormula(bracket(formula(bounds.front(), mode).in(range(bounds.back(), mode))));
    }
    if (node(parts.front()).sort == Sort::condition) {
      return keepFormula(bracket(insideOfBracket(parts.front(), mode)));
    }
    return keepFormula(bracket(first()));
  }
  if (operation == Operation::eachTerm) {
    fault(eachTermPlace, current.source);
    return keepFormula(Formula());
  }
  if (operation == Operation::firstInFixedOrder) {
    if (mode != Mode::pattern) {
      fault(firstInFixedOrderPlace, current.source);
      return keepFormula(Formula());
    }
    if (const Node &chosen = node(parts.front());
        chosen.operation == Operation::anySlot && chosen.sort == Sort::formula) {
      // The Any itself: of the terms it can take, only the match at the first by value is kept (LegacyRule.h,
      // fillChoices).
      Formula &any = first();
      FrameworkAccess::expression(any)->byValue = true;
      return {.formula = &any};
    }
    // The sum, taken as a First that chooses by value (BinderMatching.cpp's entryBinder, LegacyRule.h's fill).
    auto chosen = std::make_shared<Expression>(
        Expression{.form = Form::first, .operands = {FrameworkAccess::expression(first())}});
    chosen->byValue = true;
    return keepFormula(Formula(std::move(chosen)));
  }
  if (operation == Operation::multipliedOut) {
    const Node &listNode = node(parts.front());
    auto *scope = FrameworkAccess::currentScope();
    if (listNode.operation != Operation::eachSlot || listNode.sort != Sort::formula) {
      fault("multiplied_out(...) takes a list of sums: declare their placeholder an Each<Formula>", current.source);
      Each<Formula> &none = lists_.emplace_front(llvm::SmallVector<Formula>{});
      return {.formula = &none, .terms = &none};
    }
    // The sums' values, in the order they were matched.
    const Value list = read(parts.front(), mode);
    llvm::SmallVector<FormulaPart, 4> bound;
    if (scope != nullptr && list.formula != nullptr) {
      llvm::append_range(bound, FrameworkAccess::expression(*list.formula)->boundFormulas());
    }
    marble::sort(bound, std::less<>{}, &FormulaPart::position);
    llvm::SmallVector<math::ExprId, 4> sums;
    for (const FormulaPart &part : bound) {
      sums.push_back(part.value);
    }
    Each<Formula> &products = lists_.emplace_front(scope != nullptr ? multipliedOut(*scope, sums)
                                                                    : Each<Formula>(llvm::SmallVector<Formula>{}));
    return {.formula = &products, .terms = &products};
  }
  if (operation == Operation::baseTwoLogarithm && mode == Mode::written) {
    return keepFormula(baseTwoLogarithm(first()).value_or(Formula()));
  }
  if (operation == Operation::substitute) {
    if (parts.size() == 3 && mode == Mode::written) {
      if (auto replaced = productInMatchedOrder(parts.front(), std::pair{parts[1], parts[2]})) {
        return keepFormula(*std::move(replaced));
      }
    }
    if (const Value source = read(parts.front(), mode); parts.size() == 3 && source.terms) {
      Each<Formula> &list = lists_.emplace_front(substitute(*source.terms, second(), formula(parts[2], mode)));
      return {.formula = &list, .terms = &list};
    }
    if (parts.size() == 5) {
      const auto coordinate = [&](NodeId index) { return node(index).operation == Operation::row ? row : column; };
      return keepFormula(substitute(first(), {{.axis = coordinate(parts[1]), .value = formula(parts[2], mode)},
                                              {.axis = coordinate(parts[3]), .value = formula(parts[4], mode)}}));
    }
    // The part replaced: the row or the column, an index (its uses in its own scope), or a formula.
    const Operation part = node(parts[1]).operation;
    // The value is written into the matched formula at once, before a sum the right side runs over it is written: an
    // index the right side declares (as e in e + 1) is read as its variable, which that sum then binds.
    const auto value = [&]() -> Formula & {
      const llvm::SaveAndRestore variables(indexVariables_, mode == Mode::written);
      return formula(parts[2], mode);
    };
    const Value whole = read(parts[2], mode);
    if (part == Operation::row || part == Operation::column) {
      const Coordinate side = part == Operation::row ? row : column;
      return keepFormula(whole.index ? substitute(first(), side, *whole.index) : substitute(first(), side, value()));
    }
    if (const Value replaced = read(parts[1], mode); replaced.index) {
      return keepFormula(substitute(first(), *replaced.index, value()));
    }
    // A part replaced by an index (such as one a right side's sum runs over) is replaced by that index's variable.
    if (whole.index) {
      return keepFormula(substitute(first(), second(), *whole.index));
    }
    return keepFormula(substitute(first(), second(), value()));
  }
  if (operation == Operation::asWritten) {
    if (!matrixSort && mode == Mode::written) {
      if (auto ordered = productInMatchedOrder(parts.front())) {
        return keepFormula(as_written(*ordered));
      }
    }
    return matrixSort ? keepMatrix(as_written(matrix(parts.front(), mode))) : keepFormula(as_written(first()));
  }
  if (operation == Operation::powerBase || operation == Operation::integerExponent) {
    return keepFormula(powerOperand(first(), operation == Operation::integerExponent).value_or(Formula()));
  }
  if (operation == Operation::enclosingMatrix && mode == Mode::written) {
    const auto left = operands(node(terms_.left));
    if (left.size() != 1 || node(left.front()).sort == Sort::matrix) {
      fault("use enclosing_matrix() in a formula case", current.source);
      return keepMatrix(Matrix());
    }
    auto *scope = FrameworkAccess::currentScope();
    return keepMatrix(scope ? readMatrix(*scope, scope->term) : Matrix());
  }
  if (operation == Operation::degreeIn && mode == Mode::written) {
    const Formula &value = first();
    auto *scope = scopeOf(FrameworkAccess::expression(value));
    const auto coordinate = node(parts[1]).operation == Operation::row ? row : column;
    const auto exact = scope ? degree(value, coordinate).exact : std::nullopt;
    const auto written = exact ? scope->answer(Build(scope->queries).integer(*exact)) : std::nullopt;
    return keepFormula(written ? readFormula(*scope, *written) : Formula());
  }
  if (operation == Operation::partsBySidesRead && mode == Mode::written) {
    Each<Formula> &list = lists_.emplace_front(partsBySidesRead(first()));
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::firstOf) {
    const Each<Formula> &list = terms(parts.front(), mode);
    return keepFormula(list.size() == 0 ? Formula() : list.front());
  }
  if (operation == Operation::diagonalWeightFactors) {
    Each<Formula> &list = lists_.emplace_front(diagonalWeightFactors(first()));
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::thoseWhere) {
    const Each<Formula> &input = terms(parts.front(), mode);
    const llvm::SaveAndRestore listCondition(readingListCondition_, true);
    const FormulaCondition condition = test(parts.back());
    Each<Formula> &list = lists_.emplace_front(where(input, condition));
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::withoutFactors) {
    const auto &input = terms(parts.front(), mode);
    Each<Formula> &list = lists_.emplace_front(input - terms(parts.back(), mode));
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::factorsOfTerms && mode == Mode::written) {
    Each<Formula> &list = lists_.emplace_front(factors_of(terms(parts.front(), mode)));
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::factors) {
    Each<Formula> &list = lists_.emplace_front(factors_of(first(), current.literal.magnitude != 0));
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::summands) {
    if (parts.size() == 1) {
      const Formula &value = first();
      Each<Formula> &list = node(parts.front()).operation == Operation::asWritten
                                ? lists_.emplace_front(summands_of(value, SummandView::written))
                                : lists_.emplace_front(summands_of(value, Formula{}));
      return {.formula = &list, .terms = &list};
    }
    const Value groups = read(parts[1], mode);
    if (groups.groups) {
      Each<Formula> &list = lists_.emplace_front(summands_of(first(), *groups.groups));
      return {.formula = &list, .terms = &list};
    }
  }
  if (operation == Operation::groupedBySharedIndex) {
    Each<Formula> &list = lists_.emplace_front(groups_of_axes_sharing_a_term(termsOf(parts.front(), mode)).sums);
    return {.formula = &list, .terms = &list};
  }
  if (operation == Operation::axisGroups) {
    return {.groups = &groups_.emplace_front(groups_of_axes_sharing_a_term(terms(parts.front(), mode)))};
  }
  if (operation == Operation::size) {
    if (node(parts.front()).sort == Sort::range) {
      return keepFormula(range(parts.front(), mode).size());
    }
    if (const auto counted = count(id)) {
      return keepFormula(Formula(*counted));
    }
  }
  if (operation == Operation::sum || operation == Operation::product) {
    const bool overIndex = node(parts.front()).sort == Sort::index;
    const bool summing = operation == Operation::sum;
    if (matrixSort) {
      if (overIndex) {
        (void)index(parts.front(), mode);
      }
      const Matrix &body = matrix(parts[1], mode);
      // The sum over a list of the comprehension of its term is that comprehension of the list: one comprehension
      // for each term, in the order the terms were matched.
      if (const Node &over = node(parts[1]); summing && !overIndex && over.operation == Operation::comprehension &&
                                             over.operandCount == 1 && operands(over).front() == parts.front() &&
                                             read(parts.front(), mode).terms != nullptr) {
        return keepMatrix(body);
      }
      if (node(parts.front()).sort == Sort::matrix) {
        const auto &list = matrixParts(parts.front(), mode);
        if (summing) {
          return keepMatrix(sum_over(list, body));
        }
        if (mode == Mode::written && parts.front() == parts[1]) {
          return keepMatrix(product(list));
        }
        return keepMatrix(product_over(list, body));
      }
      if (summing) {
        if (node(parts.front()).sort == Sort::matrix) {
          return keepMatrix(sum_over(matrix(parts.front(), mode), body));
        }
        return keepMatrix(overIndex ? sum_over(index(parts.front(), mode), body) : sum_over(first(), body));
      }
      if (!overIndex) {
        return keepMatrix(product_over(terms(parts.front(), mode), body));
      }
    } else {
      const Formula &body = second();
      if (summing) {
        return keepFormula(overIndex ? sum_over(index(parts.front(), mode), body) : sum_over(first(), body));
      }
      if (overIndex) {
        return keepFormula(product_over(index(parts.front(), mode), body));
      }
      if (mode == Mode::pattern) {
        (void)terms(parts.front(), mode);
        if (node(parts.front()).operation != Operation::eachSlot ||
            !slotsIn(parts.back()).contains(parts.front().position)) {
          fault("name an Each<Formula> in the pattern that product_over repeats", current.source);
        }
        return keepFormula(Each(body));
      }
      const Each<Formula> &list = terms(parts.front(), mode);
      if (parts.front() == parts.back() && !isSlot(node(parts.front()).operation)) {
        return keepFormula(product(list));
      }
      return keepFormula(product_over(list, body));
    }
  }
  if (operation == Operation::comprehension) {
    if (parts.size() == 3) {
      // entry_comprehension(entry, rows, columns): each of rows and columns the row, the column or a bound index.
      const auto coordinates = [&](NodeId side) -> std::optional<ComprehensionCoordinates> {
        const Operation axis = node(side).operation;
        if (axis == Operation::row || axis == Operation::column) {
          return ComprehensionCoordinates(axis == Operation::row ? row : column);
        }
        if (const Value bound = read(side, mode); bound.index) {
          return ComprehensionCoordinates(*bound.index);
        }
        return std::nullopt;
      };
      const auto rows = coordinates(parts[1]);
      const auto columns = coordinates(parts[2]);
      if (!rows || !columns) {
        unsupported(current);
        return keepMatrix(Matrix());
      }
      return keepMatrix(entry_comprehension(first(), *rows, *columns));
    }
    return keepMatrix(entry_comprehension(first()));
  }
  if (operation == Operation::kroneckerByAxisGroups && mode == Mode::written) {
    const Formula &entry = first();
    return keepMatrix(kron(entry, groups_of_axes_sharing_a_term(entry)));
  }
  if (operation == Operation::diagonal) {
    return keepMatrix(diagonal_with_entry(first(), range(parts[1], mode)));
  }
  if (operation == Operation::ofIndex) {
    const Operation subject = node(parts.front()).operation;
    if (subject == Operation::row || subject == Operation::column) {
      return {.range = &ranges_.emplace_front(subject == Operation::row ? row.range() : column.range())};
    }
    // A Matched<Index> that no sum or product runs over matches an integer, which has no range.
    if (subject == Operation::slot && read(parts.front(), mode).index == nullptr) {
      fault("this placeholder matches an integer, not an index that a sum_over or product_over runs over, so it has "
            "no range(): run a sum_over or product_over over it in lhs(), or state its bounds in when()",
            current.source);
      return {.range = &ranges_.emplace_front(Formula(0))};
    }
    return {.range = &ranges_.emplace_front(index(parts.front(), mode).range())};
  }
  if (operation == Operation::interval) {
    const Node &start = node(parts.front());
    if (start.operation == Operation::integer && start.literal.magnitude == 0) {
      return {.range = &ranges_.emplace_front(second())};
    }
    return {.range = &ranges_.emplace_front(first(), second())};
  }
  if (operation == Operation::indexOfRange) {
    Index &bound = keep(Index(range(parts.front(), mode)));
    return {.formula = &bound, .index = &bound};
  }
  if (operation == Operation::rewrittenBy && matrixSort) {
    return keepMatrix(rewrittenBy(namedRule(current), matrix(parts.front(), mode), current.literal.magnitude == 0));
  }
  if (matrixSort || operation == Operation::matrixScales) {
    return readMatrixWord(id, current, mode);
  }
  unsupported(current);
  return keepFormula(Formula());
}
// A product of matched placeholders in matched order. A substitution replaces its selected occurrence
// or run and keeps the positions of the remaining factors.
std::optional<Formula> HeaderReading::productInMatchedOrder(NodeId productNode,
                                                            std::optional<std::pair<NodeId, NodeId>> substitution) {
  const Node &whole = node(productNode);
  auto *scope = FrameworkAccess::currentScope();
  if (whole.operation != Operation::multiply || whole.sort == Sort::matrix || scope == nullptr) {
    return std::nullopt;
  }
  if (!substitution && isTheEntryProduct(header_.arena(), terms_, productNode)) {
    return entry_formula();
  }
  if (substitution) {
    const Node &selected = node(substitution->first);
    if ((selected.operation != Operation::anySlot && selected.operation != Operation::eachSlot) ||
        selected.sort != Sort::formula) {
      return std::nullopt;
    }
  }
  llvm::SmallVector<NodeId, 4> slots;
  llvm::SmallVector<NodeId, 4> pending(llvm::reverse(operands(whole)));
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    const Node &part = node(next);
    if (part.operation == Operation::multiply && part.sort != Sort::matrix) {
      llvm::append_range(pending, llvm::reverse(operands(part)));
    } else if (isSlot(part.operation) && part.sort == Sort::formula) {
      slots.push_back(next);
    } else {
      return std::nullopt;
    }
  }
  if (substitution && !llvm::is_contained(slots, substitution->first)) {
    return std::nullopt;
  }
  struct Placed {
    std::size_t position;
    std::optional<math::ExprId> value; // none: the Any's term
  };
  llvm::SmallVector<Placed, 8> placed;
  for (const NodeId slot : slots) {
    const auto bound = FrameworkAccess::expression(formula(slot, Mode::written))->boundFormulas();
    if (substitution && slot == substitution->first) {
      if (!bound.empty()) {
        placed.push_back({.position = llvm::min_element(bound,
                                                        [](const FormulaPart &first, const FormulaPart &second) {
                                                          return first.position < second.position;
                                                        })
                                          ->position,
                          .value = std::nullopt});
      }
      continue;
    }
    for (const FormulaPart &part : bound) {
      placed.push_back({.position = part.position, .value = part.value});
    }
  }
  if (substitution && llvm::none_of(placed, [](const Placed &term) { return !term.value; })) {
    return std::nullopt;
  }
  marble::sort(placed, std::less<>{}, &Placed::position);
  llvm::SmallVector<Formula, 8> factors;
  for (const Placed &term : placed) {
    if (const auto value = term.value) {
      factors.push_back(readFormula(*scope, *value));
    } else if (substitution) {
      factors.push_back(formula(substitution->second, Mode::written));
    }
  }
  return product(factors);
}
// NOLINTEND(misc-no-recursion)

} // namespace marble::normalize::declaration
