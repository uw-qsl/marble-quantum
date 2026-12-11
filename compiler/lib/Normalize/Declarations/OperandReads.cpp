// What a rule reads of the operands of the term it is tried at: the one function every read goes
// through, and the rules about what a rule may leave as written.

#include "Normalize/Declarations/Matching.h"

#include <algorithm>

namespace marble::normalize::declaration {
namespace {

// Whether the operand at `position` of `scope.term` is known to be in normal form under its families.
bool knownNormal(Scope &scope, std::uint32_t position) {
  Queries &queries = scope.queries;
  const normalize::Term &matched = queries.terms().at(scope.term);
  if (!scope.operandEnvs) {
    scope.operandEnvs.emplace(queries.terms(), matched, scope.env);
  }
  const IrreducibleKey key = queries.irreducibleKey(matched.operands[position], scope.operandEnvs->at(position));
  return queries.knownIrreducible(key).value_or(false);
}

// The operands of `scope.term` equal to `value`, or null where none is.
EqualOperands *operandsEqualTo(Scope &scope, TermId value) {
  if (!scope.equalOperands) {
    auto &positions = scope.equalOperands.emplace();
    const auto &operands = scope.queries.terms().at(scope.term).operands;
    for (std::uint32_t operand = 0; operand < operands.size(); ++operand) {
      positions[operands[operand].value].positions.push_back(operand);
    }
  }
  const auto found = scope.equalOperands->find(value.value);
  return found == scope.equalOperands->end() ? nullptr : &found->second;
}

void noteNotYetNormal(Scope &scope, std::uint32_t position) {
  scope.attemptNotedAnOperand = true;
  scope.notedAnOperand = true;
  if (scope.foundRedexWithoutNotes) {
    return; // the answer is the redex found before: this attempt only loses its own
  }
  auto &noted = scope.operandReads.notYetNormal;
  const auto at = std::ranges::lower_bound(noted, position);
  if (at == noted.end() || *at != position) {
    noted.insert(at, position);
  }
}

void sizeUses(OperandUses &uses, std::size_t operands) {
  if (uses.size() < operands) {
    uses.resize(operands, OperandUse::carried);
  }
}

void record(Scope &scope, std::uint32_t position, OperandUse use) {
  sizeUses(scope.operandReads.uses, position + 1);
  scope.operandReads.uses[position] = std::max(scope.operandReads.uses[position], use);
  if (!scope.readsInOrder) {
    scope.readsInOrder = std::make_shared<std::vector<OperandRead>>();
  }
  scope.readsInOrder->push_back({.position = position, .use = use});
}

} // namespace

bool readOperand(Scope &scope, TermId value, ReadFor wanted, std::optional<std::uint32_t> position) {
  const Terms &terms = scope.queries.terms();
  const normalize::Term &matched = terms.at(scope.term); // Terms keeps a deque: the reference stays valid
  const auto useAt = [&](std::uint32_t operand) {
    const TermId term = matched.operands[operand];
    const bool summandsOfAWrittenSum =
        wanted == ReadFor::itsSummands && value == term && terms.at(term).kind == Kind::add;
    return scope.leftSideWritten   ? OperandUse::readAsWritten
           : summandsOfAWrittenSum ? OperandUse::readForItsSummands
                                   : OperandUse::read;
  };
  const auto mayRead = [&](OperandUse use) {
    return scope.operands == Operands::readAsTheyStand || use != OperandUse::read;
  };
  if (position) {
    sizeUses(scope.operandReads.uses, matched.operands.size());
    const OperandUse use = useAt(*position);
    record(scope, *position, use);
    if (mayRead(use) || knownNormal(scope, *position)) {
      return true;
    }
    noteNotYetNormal(scope, *position);
    return false;
  }
  EqualOperands *equal = operandsEqualTo(scope, value);
  if (equal == nullptr) {
    return true; // the matched term itself, a part of an operand a pattern read, or a term the rule built
  }
  // Every operand equal to `value` is read alike: the term at each is `value`. Read again, what was recorded at all
  // of them stands, and only this attempt notes again that one is not yet normal.
  const OperandUse use = useAt(equal->positions.front());
  if (!equal->recorded || *equal->recorded < use) {
    sizeUses(scope.operandReads.uses, matched.operands.size());
    for (const std::uint32_t operand : equal->positions) {
      record(scope, operand, use);
    }
    equal->recorded = use;
  }
  if (mayRead(use)) {
    return true;
  }
  if (equal->notNormal) {
    if (!equal->notNormal->empty()) {
      scope.attemptNotedAnOperand = true;
      scope.notedAnOperand = true;
    }
    return equal->notNormal->empty();
  }
  equal->notNormal.emplace();
  for (const std::uint32_t operand : equal->positions) {
    if (!knownNormal(scope, operand)) {
      noteNotYetNormal(scope, operand);
      equal->notNormal->push_back(operand);
    }
  }
  return equal->notNormal->empty();
}

std::optional<std::uint32_t> firstOperandEqualTo(Scope &scope, TermId term) {
  const EqualOperands *equal = operandsEqualTo(scope, term);
  return equal == nullptr ? std::nullopt : std::optional(equal->positions.front());
}

void addNestedReads(Scope &scope, const OperandReads &nested) {
  for (const auto [position, use] : llvm::enumerate(nested.uses)) {
    if (use != OperandUse::carried) {
      record(scope, static_cast<std::uint32_t>(position), use);
    }
  }
  for (const std::uint32_t operand : nested.notYetNormal) {
    noteNotYetNormal(scope, operand);
  }
}

void requireNormalWhereCarriedAsWritten(Scope &scope, OperandReads &reads) {
  Terms &terms = scope.queries.terms();
  const normalize::Term &matched = terms.at(scope.term);
  sizeUses(reads.uses, matched.operands.size());
  const bool keptFlat = matched.kind == Kind::kron;
  for (std::uint32_t operand = 0; operand < matched.operands.size(); ++operand) {
    const bool dependsOnItsPlace = !terms.indices(matched.operands[operand]).empty(); // it reads a family's index
    if ((keptFlat || dependsOnItsPlace) && !knownNormal(scope, operand) &&
        !llvm::is_contained(reads.notYetNormal, operand)) {
      reads.notYetNormal.insert(std::ranges::lower_bound(reads.notYetNormal, operand), operand);
    }
  }
}

bool isSumPattern(const Matrix &left) {
  const Expression &pattern = *FrameworkAccess::expression(left);
  return pattern.matrixOperation == Kind::add &&
         (pattern.form == Form::matrixSum || pattern.form == Form::eachMatrix || pattern.form == Form::matrixJoin);
}

bool isMarkedWritten(const Matrix &left) { return FrameworkAccess::expression(left)->written; }

} // namespace marble::normalize::declaration
