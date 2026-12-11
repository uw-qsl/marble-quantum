#include "Normalize/Declarations/HeaderReadingSupport.h"
#include "Normalize/Declarations/IndexImages.h"

#include "llvm/Support/SaveAndRestore.h"

namespace marble::normalize::declaration {

using namespace header_reading;

std::optional<Axis> HeaderReading::coordinate(NodeId id) {
  if (node(id).operation == Operation::row) {
    return row;
  }
  if (node(id).operation == Operation::column) {
    return column;
  }
  unsupported(node(id));
  return std::nullopt;
}

void HeaderReading::addMatrixRequirements(const Node &slot, Matrix &value) {
  auto &expression = *FrameworkAccess::expression(value);
  for (const NodeId id : operands(slot)) {
    const Node &requirement = node(id);
    const bool required = requirement.operation != Operation::negation;
    const Node &reading = required ? requirement : node(operands(requirement).front());
    const auto arguments = operands(reading);
    // reads(i) or !reads(i) of an index a sum or product binds: asked of each matrix the placeholder takes.
    if (reading.operation == Operation::reads && arguments.size() == 1 &&
        boundIndices_.contains(arguments.front().position)) {
      const llvm::SaveAndRestore named(readingLeft_, false);
      auto constraint = does_not_read(index(arguments.front(), Mode::pattern));
      constraint.required = required;
      expression.readings.push_back(std::move(constraint));
      continue;
    }
    // contains(pattern) and matches(pattern): asked once the left side has matched, binding the pattern's placeholders.
    const auto parts = operands(requirement);
    const bool containsPart = requirement.operation == Operation::containsPart && parts.size() == 1;
    const bool shape =
        requirement.operation == Operation::matches && parts.size() == 1 && node(parts.front()).sort == Sort::matrix;
    if (containsPart || shape) {
      const Matrix *pattern = &matrix(parts.front(), Mode::pattern);
      afterMatching_.push_back(FormulaCondition([subject = &value, pattern, containsPart] {
        return containsPart ? contains(*subject, *pattern) : matches(*subject, *pattern);
      }));
      continue;
    }
    // reads, does_not_read and has_fixed_size of the matrix it takes (of each matrix, for a list).
    FormulaCondition condition = this->requirement(id, keep(Formula()));
    if (const auto &known = condition.reading()) {
      expression.readings.push_back(*known);
    } else {
      expression.conditions.push_back(std::move(condition));
    }
  }
}

Each<Matrix> &HeaderReading::matrixParts(NodeId id, Mode mode) {
  if (const Value value = read(id, mode); value.matrixParts) {
    return *value.matrixParts;
  }
  unsupported(node(id));
  return matrixLists_.emplace_front();
}

HeaderReading::ScaledParts &HeaderReading::scaledParts(NodeId id) {
  if (const auto known = scaledParts_.find(id.position); known != scaledParts_.end()) {
    return *known->second;
  }
  auto &parts = readScales_.emplace_front();
  scaledParts_.try_emplace(id.position, &parts);
  const auto &factors = matrixParts(id, Mode::written);
  parts.hasScales = matches(factors, parts.scales * parts.bodies) && parts.scales.captured_any_factor() &&
                    !some(matches(factors, Matrix{} + Matrix{}));
  return parts;
}

HeaderReading::MatchedPadding &HeaderReading::paddingOf(NodeId id) {
  if (const auto known = matchedPaddings_.find(id.position); known != matchedPaddings_.end()) {
    return *known->second;
  }
  auto &padding = readPaddings_.emplace_front();
  matchedPaddings_.try_emplace(id.position, &padding);
  const llvm::SmallVector<NodeId, 2> parts(operands(node(id)));
  const auto &factors = matrixParts(parts.front(), Mode::written);
  const Matrix &selected = matrix(parts.back(), Mode::written);
  const Matrix pattern = kron(padding.before, selected, padding.after);
  padding.exists = bindKroneckerSides(factors, *FrameworkAccess::expression(pattern));
  return padding;
}

HeaderReading::AlignedGroups &HeaderReading::alignedGroupsOf(NodeId id) {
  if (const auto known = alignedGroups_.find(id.position); known != alignedGroups_.end()) {
    return *known->second;
  }
  auto &groups = readAlignedGroups_.emplace_front();
  alignedGroups_.try_emplace(id.position, &groups);
  const llvm::SmallVector<NodeId, 2> parts(operands(node(id)));
  const auto &left = matrixParts(parts.front(), Mode::written);
  const auto &right = matrixParts(parts.back(), Mode::written);
  (void)matches(kron(left) * kron(right), kron(groups.left) * kron(groups.right));
  return groups;
}

// The header has a fixed number of nodes. Recursive readings follow only those nodes.
// NOLINTBEGIN(misc-no-recursion)
HeaderReading::Value HeaderReading::readMatrixWord(NodeId id, const Node &current, Mode mode) {
  const llvm::SmallVector<NodeId, 4> parts(operands(current));
  const auto matrixAt = [&](std::size_t position) -> Matrix & { return matrix(parts[position], mode); };
  const auto keepMatrix = [&](Matrix value) { return Value{.matrix = &keep(std::move(value))}; };
  if (current.operation == Operation::multiply) {
    return keepMatrix(matrixAt(0) * matrixAt(1));
  }
  if (current.operation == Operation::kronecker) {
    const auto isAny = [&](NodeId part) { return node(part).operation == Operation::anySlot; };
    if (mode == Mode::pattern && inGroupPattern_ && isAny(parts.front()) && isAny(parts.back())) {
      fault("write a single Any<Matrix> at one end of a grouped Kronecker product", current.source);
    }
    return keepMatrix(kron(matrixAt(0), matrixAt(1)));
  }
  if (current.operation == Operation::orderedWindow) {
    Matrix window = First(matrixAt(0));
    FrameworkAccess::expression(window)->firstOnly = true;
    return keepMatrix(std::move(window));
  }
  if (current.operation == Operation::productBoundary) {
    return keepMatrix(product(matrixAt(0), matrixAt(1)));
  }
  if (current.operation == Operation::directSum) {
    const Index &bound = index(parts.front(), mode);
    return keepMatrix(direct_sum_over(bound, matrixAt(1)));
  }
  if (current.operation == Operation::kroneckerOver) {
    return keepMatrix(kron_over(matrixParts(parts.front(), mode), matrixAt(1)));
  }
  if (current.operation == Operation::matrixFactors) {
    return keepMatrix(kron(matrixParts(parts.front(), mode)));
  }
  if (current.operation == Operation::identity) {
    if (parts.size() == 1) {
      return keepMatrix(identity(range(parts.front(), mode)));
    }
  }
  if (current.operation == Operation::indexMap) {
    if (const auto side = coordinate(parts[1])) {
      const Formula &entry = formula(parts.front(), mode);
      return keepMatrix(index_map(entry, *side, index_images(entry, *side)));
    }
  }
  if (current.operation == Operation::filterMatrices) {
    if (const auto known = matchedMatrixLists_.find(id.position); known != matchedMatrixLists_.end()) {
      return known->second;
    }
    const auto &list = matrixParts(parts.front(), mode);
    const auto testPart = test(parts[1]);
    auto &filtered = matrixLists_.emplace_front(where(list, testPart));
    const Value selection{.matrix = &filtered, .matrixParts = &filtered};
    if (!writingRight_) {
      matchedMatrixLists_.try_emplace(id.position, selection);
    }
    return selection;
  }
  if (current.operation == Operation::firstMatrix) {
    return keepMatrix(First(matrixParts(parts.front(), mode)));
  }
  if (current.operation == Operation::matrixScales) {
    Each<Formula> &scales = scaledParts(parts.front()).scales;
    return {.formula = &scales, .terms = &scales};
  }
  if (current.operation == Operation::withoutScales) {
    Each<Matrix> &bodies = scaledParts(parts.front()).bodies;
    return {.matrix = &bodies, .matrixParts = &bodies};
  }
  if (current.operation == Operation::asOneEntry) {
    return keepMatrix(entry_comprehension(index(parts.front(), mode), matrixAt(1)));
  }
  if (current.operation == Operation::paddingSide) {
    const auto &padding = paddingOf(parts.front());
    return keepMatrix(current.literal.magnitude == 0 ? identity(columns_of(padding.before))
                                                     : identity(rows_of(padding.after)));
  }
  if (current.operation == Operation::alignedSide) {
    auto &groups = alignedGroupsOf(parts.front());
    auto &side = current.literal.magnitude == 0 ? groups.left : groups.right;
    return {.matrix = &side, .matrixParts = &side};
  }
  if (current.operation == Operation::productFactors) {
    if (const auto known = matchedMatrixLists_.find(id.position); known != matchedMatrixLists_.end()) {
      return known->second;
    }
    const Matrix &product = matrixAt(0);
    auto &factors = matrixLists_.emplace_front();
    const bool found = matches(product, product_over(factors, factors));
    auto &value = found ? factors : matrixLists_.emplace_front();
    const Value result{.matrix = &value, .matrixParts = &value};
    matchedMatrixLists_.try_emplace(id.position, result);
    return result;
  }
  if (current.operation == Operation::productOrFallback) {
    const auto &factors = matrixParts(parts.front(), mode);
    const Matrix &fallback = matrixAt(1);
    return keepMatrix(factors.size() == 0 ? product({fallback}) : product(factors));
  }
  unsupported(current);
  return keepMatrix(Matrix());
}

std::optional<FormulaCondition> HeaderReading::testMatrixWord(NodeId id) {
  const Node &current = node(id);
  const llvm::SmallVector<NodeId, 4> parts(operands(current));
  if (current.operation == Operation::fixedSize && parts.size() == 1) {
    return parameter_free(matrix(parts.front(), Mode::written));
  }
  if (current.operation == Operation::isIdentity) {
    const Value subject = read(parts.front(), Mode::written);
    if (subject.matrixParts) {
      return is_identity(*subject.matrixParts);
    }
    return FormulaCondition([value = subject.matrix] { return value && is_identity(*value); });
  }
  if (current.operation == Operation::isMatrixOfAFunction) {
    const Node &matrix = node(parts.front());
    if (matrix.operation != Operation::comprehension || matrix.operandCount != 1) {
      unsupported(current);
      return constant(false);
    }
    const Formula &entry = formula(operands(matrix).front(), Mode::written);
    return FormulaCondition(
        [&entry, imagesMustReadInput = current.literal.magnitude != 0] { return is_map(entry, imagesMustReadInput); });
  }
  if (current.operation == Operation::matches) {
    if (parts.size() == 2 && node(parts.front()).sort == Sort::matrix) {
      const Value subject = read(parts.front(), Mode::written);
      const Matrix &pattern = matrix(parts.back(), Mode::pattern);
      if (subject.matrixParts) {
        return FormulaCondition(
            [list = subject.matrixParts, &pattern] { return static_cast<bool>(matches(*list, pattern)); });
      }
      return FormulaCondition([value = subject.matrix, &pattern] { return value && matches(*value, pattern); });
    }
  }
  if (current.operation == Operation::matchesAndNotes) {
    const Matrix &subject = matrix(parts.front(), Mode::written);
    const Matrix &pattern = matrix(parts.back(), Mode::pattern);
    return FormulaCondition([&subject, &pattern, note = static_cast<const std::string_view *>(current.rule)] {
      const bool found = matches(subject, pattern);
      if (auto *scope = FrameworkAccess::currentScope(); found && scope && scope->inspect) {
        scope->patternRefusal = *note;
      }
      return found;
    });
  }
  if (current.operation == Operation::isSumThroughScales) {
    const Matrix &value = matrix(parts.front(), Mode::written);
    return FormulaCondition([&value] {
      Matched<Matrix> scaledSum;
      scaledSum = Any(Matrix{} + Matrix{}, Formula{} * scaledSum);
      return matches(value, scaledSum);
    });
  }
  if (current.operation == Operation::hasScalesAndNoSumFactors) {
    (void)matrixParts(parts.front(), Mode::written);
    return FormulaCondition([this, subject = parts.front()] { return scaledParts(subject).hasScales; });
  }
  if (current.operation == Operation::paddingExists) {
    if (!FrameworkAccess::currentScope()) {
      (void)paddingOf(parts.front());
    }
    return FormulaCondition([this, padding = parts.front()] { return paddingOf(padding).exists; });
  }
  return std::nullopt;
}
// NOLINTEND(misc-no-recursion)

} // namespace marble::normalize::declaration
