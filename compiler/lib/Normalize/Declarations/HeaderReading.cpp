// Reading a rule header's terms as the matcher's patterns, conditions and right sides (HeaderReading.h): one attempt's
// life, the checks that a case is read, the condition and the right sides.

#include "Normalize/Declarations/HeaderReadingSupport.h"

#include "Normalize/Declarations/PatternRequirements.h"
#include "marble/Support/Check.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SaveAndRestore.h"

#include <cassert>
#include <format>

namespace marble::normalize::declaration {

using namespace header_reading;

namespace {

// Read where a term made outside the header's declaration is met, so that reading never stops at it.
const ::marble::declaration::detail::Node missingNode{.operation = Operation::wildcard,
                                                      .sort = Sort::formula,
                                                      .firstOperand = 0,
                                                      .operandCount = 0,
                                                      .literal = {},
                                                      .source = {},
                                                      .rule = nullptr};

} // namespace

HeaderReading::HeaderReading(const HeaderTerms &header, const CaseTerms &terms) : header_(header), terms_(terms) {
  findBoundIndicesAndLists();
  const Node &pattern = node(terms.left);
  const auto sides = operands(pattern);
  if (pattern.operation != Operation::pattern || sides.size() != 1) {
    unsupported(pattern);
    left_ = {.formula = &keep(Formula()), .matrix = &keep(Matrix())};
    return;
  }
  readingLeft_ = true;
  // A case written with each_term(p) matches p against each term of the entry (HeaderRule.h, rewriteParts).
  left_ = read(terms.eachTermLeft && terms.eachTermRight ? *terms.eachTermLeft : sides.front(), Mode::pattern);
  readingLeft_ = false;
  readChoiceSlots();
  findRightSideChoices();
  askConditionOfEachGroup();
  // The Any whose part decides the case (CaseTerms::decidingAny) tells the matcher so, where holds() reads nothing
  // else of the match: no second use to agree with, no requirement asked after matching, no choice of the right side.
  if (terms.decidingAny && !unsupported_ && sameValues_.empty() && afterMatching_.empty() && !conditionPerGroup_ &&
      rightSideChoices_.empty()) {
    if (const Value any = pattern_.lookup(terms.decidingAny->position); any.formula != nullptr) {
      FrameworkAccess::expression(*any.formula)->decidesWhen = true;
    }
  }
  if (!left_.formula && !left_.matrix) {
    left_ = {.formula = &keep(Formula()), .matrix = &keep(Matrix())};
  }
  if (!left_.formula) {
    left_.formula = &keep(Formula());
  }
  // A case written with each_term(p) reads, as a matrix pattern, the entry that is one term: entry_comprehension(p).
  if (terms.eachTermLeft && terms.eachTermRight) {
    left_.matrix = &keep(entry_comprehension(*left_.formula));
  }
  if (!left_.matrix) {
    left_.matrix = &keep(Matrix());
  }
}

const Node &HeaderReading::node(NodeId id) const {
  if (const Node *found = header_.arena().find(id)) {
    return *found;
  }
  // The arena recorded where the term came from (HeaderTerms::issue); unreadConstruct reports it.
  return missingNode;
}

llvm::ArrayRef<NodeId> HeaderReading::operands(const Node &node) const {
  if (&node == &missingNode) {
    return {};
  }
  return header_.arena().operands(node);
}

void HeaderReading::unsupported(const Node &node) { unread(constructName(node), node.source); }

void HeaderReading::unread(std::string_view construct, std::source_location source) {
  unsupported_ = true;
  if (!unread_) {
    unread_ = Unread{.text = construct, .source = source};
  }
}

void HeaderReading::fault(std::string_view sentence, std::source_location source) {
  unsupported_ = true;
  if (!unread_) {
    unread_ = Unread{.text = sentence, .source = source, .sentence = true};
  }
}

void HeaderReading::findBoundIndicesAndLists() {
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<NodeId, 16> pending{terms_.right, terms_.condition, terms_.left};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    const Node &part = node(next);
    const auto parts = operands(part);
    if ((part.operation == Operation::sum || part.operation == Operation::product ||
         part.operation == Operation::directSum || part.operation == Operation::kroneckerOver) &&
        !parts.empty()) {
      const Node &over = node(parts.front());
      if (over.sort == Sort::index && isSlot(over.operation)) {
        boundIndices_.insert(parts.front().position);
      } else if (over.operation == Operation::eachSlot && over.sort == Sort::formula) {
        listSlots_.insert(parts.front().position);
      } else if (over.operation == Operation::eachSlot && over.sort == Sort::matrix) {
        matrixListSlots_.insert(parts.front().position);
      }
      // An Each<Formula> in the body of a sum or product over a list takes one term with each term of the list, as
      // sum_over(shift, coefficient * ...) pairs each shift with its coefficient.
      if (over.operation == Operation::eachSlot && parts.size() == 2) {
        llvm::SmallVector<NodeId, 8> body{parts[1]};
        llvm::SmallDenseSet<std::size_t, 8> visited;
        while (!body.empty()) {
          const NodeId inner = body.pop_back_val();
          if (!visited.insert(inner.position).second) {
            continue;
          }
          if (const Node &term = node(inner); term.operation == Operation::eachSlot && term.sort == Sort::formula) {
            listSlots_.insert(inner.position);
          }
          llvm::append_range(body, operands(node(inner)));
        }
      }
    }
    if (part.operation == Operation::add && part.sort == Sort::matrix) {
      for (const NodeId term : parts) {
        if (const Node &placeholder = node(term);
            placeholder.operation == Operation::eachSlot && placeholder.sort == Sort::matrix) {
          matrixSumTerms_.insert(term.position);
        }
      }
    }
    llvm::append_range(pending, parts);
  }
}

// Whether the node, or a node under it, stands for anything (Formula{}, Condition{}).
bool HeaderReading::holdsAWildcard(NodeId id) const {
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<NodeId, 16> pending{id};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    const Node &part = node(next);
    if (part.operation == Operation::wildcard) {
      return true;
    }
    llvm::append_range(pending, operands(part));
  }
  return false;
}

// Whether the node, or a node under it, is an Any placeholder.
bool HeaderReading::holdsAnAny(NodeId id) const {
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<NodeId, 16> pending{id};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    const Node &part = node(next);
    if (part.operation == Operation::anySlot) {
      return true;
    }
    llvm::append_range(pending, operands(part));
  }
  return false;
}

// Whether the node is a number written out: integers joined by + - * / and powers, with no placeholder or index.
bool HeaderReading::isNumberLiteral(NodeId id) const {
  llvm::SmallVector<NodeId, 8> pending{id};
  while (!pending.empty()) {
    const Node &part = node(pending.pop_back_val());
    if (part.operation == Operation::integer) {
      continue;
    }
    if (part.operation != Operation::add && part.operation != Operation::subtract &&
        part.operation != Operation::multiply && part.operation != Operation::divide &&
        part.operation != Operation::power) {
      return false;
    }
    llvm::append_range(pending, operands(part));
  }
  return true;
}

// first_in_fixed_order(s) stands in the left side entry_comprehension(entry), as the entry or as a factor of it, around
// a sum over an index (sum_over(x, body), x an index), where it chooses among the entry's sum factors
// (BinderMatching.cpp, entryBinder), or around an Any<Formula>, where it chooses among the factors the Any can take
// (LegacyRule.h, fillChoices).
void HeaderReading::checkFirstInFixedOrderPlacement(NodeId left) {
  llvm::SmallDenseSet<std::size_t, 4> placed;
  const Node &pattern = node(left);
  if (pattern.operation == Operation::pattern && pattern.operandCount == 1) {
    const Node &side = node(operands(pattern).front());
    if (side.operation == Operation::comprehension && side.operandCount == 1) {
      // The entry's factors, through its chain of products.
      llvm::SmallVector<NodeId, 4> factors;
      llvm::SmallVector<NodeId, 4> products{operands(side).front()};
      while (!products.empty()) {
        const NodeId next = products.pop_back_val();
        if (node(next).operation == Operation::multiply) {
          llvm::append_range(products, operands(node(next)));
        } else {
          factors.push_back(next);
        }
      }
      for (const NodeId factor : factors) {
        const Node &chosen = node(factor);
        if (chosen.operation != Operation::firstInFixedOrder || chosen.operandCount != 1) {
          continue;
        }
        const Node &sum = node(operands(chosen).front());
        if ((sum.operation == Operation::sum && sum.operandCount == 2 &&
             node(operands(sum).front()).sort == Sort::index) ||
            (sum.operation == Operation::anySlot && sum.sort == Sort::formula)) {
          placed.insert(factor.position);
        }
      }
    }
  }
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<NodeId, 16> pending{left};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    const Node &part = node(next);
    if (part.operation == Operation::firstInFixedOrder && !placed.contains(next.position)) {
      fault(firstInFixedOrderPlace, part.source);
      return;
    }
    llvm::append_range(pending, operands(part));
  }
}

// An Any takes one term of the entry's own sum or product (Matching.cpp, formulaOccurrences): the left side is
// entry_comprehension(entry), and each use of an Any is a term of entry, itself or inside first_in_fixed_order(...),
// one use there at most.
void HeaderReading::checkAnyPlacement() {
  llvm::SmallDenseSet<std::size_t, 4> entryGroupings;
  const Node &pattern = node(terms_.left);
  const auto sides = operands(pattern);
  const Node *top = sides.size() == 1 ? &node(sides.front()) : nullptr;
  if (pattern.operation == Operation::pattern && top && top->operation == Operation::comprehension) {
    const NodeId entryId = operands(*top).front();
    const Node &entry = node(entryId);
    if ((entry.operation == Operation::add || entry.operation == Operation::multiply) && entry.sort != Sort::matrix) {
      llvm::SmallVector<NodeId, 4> pending{entryId};
      while (!pending.empty()) {
        const NodeId next = pending.pop_back_val();
        const Node &term = node(next);
        if ((term.operation == entry.operation || term.operation == Operation::firstInFixedOrder) &&
            entryGroupings.insert(next.position).second) {
          llvm::append_range(pending, operands(term));
        }
      }
    }
  }
  std::size_t placed = 0;
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<NodeId, 16> pending{terms_.left};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    for (const NodeId use : operands(node(next))) {
      const Node &operand = node(use);
      if (operand.operation != Operation::anySlot || operand.sort != Sort::formula) {
        pending.push_back(use);
        continue;
      }
      if (!entryGroupings.contains(next.position)) {
        fault("the matcher does not read an Any<Formula> outside the entry's own sum or product: write the entry as "
              "entry_comprehension(factor * rest), with an Each<Formula> rest for its other factors",
              operand.source);
        return;
      }
      if (++placed == 2) {
        fault("the matcher does not read a second Any<Formula> in one sum or product: keep one Any<Formula> and take "
              "the other terms with an Each<Formula>, whose requirement says which terms it takes",
              operand.source);
        return;
      }
      pending.push_back(use);
    }
  }
}

void HeaderReading::checkMatrixWindows() {
  const auto outer = operands(node(terms_.left));
  if (outer.size() != 1) {
    return;
  }
  const NodeId root = outer.front();
  // A list a sum, product or Kronecker product runs over stands for one matrix in its body (each_group(sum_over(rest,
  // scale * (rest * common)))), no run.
  const auto isRun = [&](NodeId id) {
    const Node &part = node(id);
    return part.operation == Operation::eachSlot && part.sort == Sort::matrix &&
           !matrixListSlots_.contains(id.position);
  };
  const auto isWindow = [&](NodeId id) {
    const Node &part = node(id);
    return part.operation == Operation::orderedWindow ||
           (part.operation == Operation::anySlot && part.sort == Sort::matrix);
  };
  llvm::SmallVector<NodeId, 4> pending{root};
  while (!pending.empty()) {
    const NodeId id = pending.pop_back_val();
    const Node &part = node(id);
    if (part.operation == Operation::eachGroup) {
      continue; // Its grouped product is validated when the group pattern is read.
    }
    if (isWindow(id)) {
      fault("write a matrix window between two Each<Matrix> runs in the left side's product", part.source);
      return;
    }
    if (part.sort != Sort::matrix ||
        (part.operation != Operation::multiply && part.operation != Operation::kronecker)) {
      llvm::append_range(pending, operands(part));
      continue;
    }
    llvm::SmallVector<NodeId, 4> factors;
    llvm::SmallVector<NodeId, 4> nested{id};
    while (!nested.empty()) {
      const NodeId next = nested.pop_back_val();
      const Node &factor = node(next);
      if (factor.sort == Sort::matrix && factor.operation == part.operation) {
        llvm::append_range(nested, llvm::reverse(operands(factor)));
      } else {
        factors.push_back(next);
      }
    }
    const auto runs = llvm::count_if(factors, isRun);
    if (id == root && factors.size() == 3 && isRun(factors.front()) && isWindow(factors[1]) && isRun(factors.back()) &&
        node(factors.front()).operandCount == 0 && node(factors.back()).operandCount == 0) {
      llvm::append_range(pending, operands(node(factors[1])));
      continue;
    }
    const Node &family = node(root);
    const bool isFamily = family.operation == Operation::sum || family.operation == Operation::directSum;
    const bool isFamilyBody = isFamily && operands(family).back() == id;
    if (isFamilyBody && factors.size() == 3 && runs == 3 && node(factors.front()).operandCount != 0 &&
        node(factors[1]).operandCount == 0 && node(factors.back()).operandCount != 0) {
      continue;
    }
    if (isFamilyBody && factors.size() == 2 && runs == 2 && node(factors.front()).operandCount == 0 &&
        node(factors.back()).operandCount != 0) {
      continue;
    }
    if (const auto run = llvm::find_if(factors, isRun); run != factors.end()) {
      unread("Each<Matrix>", node(*run).source);
      return;
    }
    llvm::append_range(pending, factors);
  }
}

void HeaderReading::checkGroupPlacement() {
  const auto left = operands(node(terms_.left));
  if (left.size() != 1) {
    return;
  }
  const auto groupOf = [&](NodeId side) -> std::optional<NodeId> {
    const Node &sum = node(side);
    const auto parts = operands(sum);
    if (sum.operation == Operation::add && sum.sort == Sort::matrix && parts.size() == 2 &&
        node(parts.front()).operation == Operation::eachGroup) {
      return parts.front();
    }
    return std::nullopt;
  };
  const auto checkSide = [&](NodeId side, std::optional<NodeId> allowed, bool paired) {
    llvm::SmallDenseSet<std::size_t, 16> seen;
    llvm::SmallVector<NodeId, 16> pending{side};
    while (!pending.empty()) {
      const auto next = pending.pop_back_val();
      if (!seen.insert(next.position).second) {
        continue;
      }
      const Node &part = node(next);
      if (part.operation == Operation::eachGroup && (next != allowed || !paired)) {
        fault("write each_group(...) + others on both sides of the same case", part.source);
        return;
      }
      llvm::append_range(pending, operands(part));
    }
  };
  const auto leftGroup = groupOf(left.front());
  const auto rightGroup = groupOf(terms_.right);
  checkSide(left.front(), leftGroup, rightGroup.has_value());
  checkSide(terms_.right, rightGroup, leftGroup.has_value());
}

std::optional<std::string> HeaderReading::unreadConstruct(std::string_view rule, std::string_view caseName,
                                                          const HeaderTerms &header, const CaseTerms &terms) {
  HeaderReading reading(header, terms);
  if (const auto &issue = header.issue()) {
    reading.unread_.reset();
    reading.fault(issue->message, issue->source);
  }
  // The sides are of one sort: a matrix rewrites to a matrix, a formula to a formula.
  const Node &pattern = reading.node(terms.left);
  const auto sides = reading.operands(pattern);
  const Sort right = reading.node(terms.right).sort;
  if (sides.size() == 1) {
    const Sort left = reading.node(sides.front()).sort;
    if (left == Sort::matrix && right == Sort::formula) {
      reading.fault("the left side is a matrix and the right side is a formula", reading.node(terms.right).source);
    } else if (left != Sort::matrix && right == Sort::matrix) {
      reading.fault("the left side is a formula and the right side is a matrix", reading.node(terms.right).source);
    }
  }
  // A formula case that rewrites every factor of an entry in one step goes with cases of its own kind only.
  if (right == Sort::formula && !terms.rewritesOneSumFactor &&
      llvm::any_of(header.cases(), [&](const CaseTerms &other) {
        return other.rewritesOneSumFactor || reading.node(other.right).sort == Sort::matrix;
      })) {
    reading.fault("this formula case cannot share a rule with a matrix case or a case on a sum over an index: give it "
                  "a rule of its own, or make its left side a sum or product over an index",
                  pattern.source);
  }
  // each_term(p) stands directly inside entry_comprehension in both sides, every case of the rule written so; an Any
  // inside it would take a term of a term.
  const bool eachTerm = terms.eachTermLeft && terms.eachTermRight;
  if (terms.eachTermLeft.has_value() != terms.eachTermRight.has_value()) {
    reading.fault(eachTermPlace, pattern.source);
  } else if (llvm::any_of(header.cases(), [&](const CaseTerms &other) {
               return other.eachTermLeft.has_value() != terms.eachTermLeft.has_value();
             })) {
    reading.fault("a case written with each_term goes with cases written with each_term only: give the others a rule "
                  "of their own",
                  pattern.source);
  } else if (eachTerm && reading.holdsAnAny(*terms.eachTermLeft)) {
    reading.fault("an Any<Formula> cannot stand inside each_term(...), which matches each term on its own: take the "
                  "factors with an Each<Formula> and its requirements",
                  reading.node(*terms.eachTermLeft).source);
  }
  if (!eachTerm) {
    reading.checkAnyPlacement();
  }
  reading.checkMatrixWindows();
  reading.checkFirstInFixedOrderPlacement(terms.left);
  reading.checkGroupPlacement();
  reading.written_.clear();
  (void)reading.test(terms.condition);
  reading.written_.clear();
  (void)reading.read(eachTerm ? *terms.eachTermRight : terms.right, Mode::written);
  if (!reading.unread_) {
    return std::nullopt;
  }
  const auto &[text, source, sentence] = *reading.unread_;
  std::string message =
      sentence ? std::format("rule \"{}\", case {}: {}", rule, caseName, text)
               : std::format("rule \"{}\", case {}: the matcher does not read {} yet", rule, caseName, text);
  if (source.line() != 0) {
    message += std::format(" ({}:{})", llvm::sys::path::filename(source.file_name()).str(), source.line());
  }
  return message;
}

Formula &HeaderReading::keep(Formula value) { return formulas_.emplace_front(std::move(value)); }
Index &HeaderReading::keep(Index value) { return indices_.emplace_front(std::move(value)); }
Matrix &HeaderReading::keep(Matrix value) { return matrices_.emplace_front(std::move(value)); }

bool HeaderReading::sameValue(const Value &first, const Value &later) {
  if (first.matrix && later.matrix) {
    const auto matched = FrameworkAccess::expression(*first.matrix)->boundMatrices();
    return !matched.empty() && llvm::equal(matched, FrameworkAccess::expression(*later.matrix)->boundMatrices());
  }
  if (!first.formula || !later.formula) {
    return false;
  }
  const auto matched = FrameworkAccess::expression(*first.formula)->boundFormulas();
  const auto again = FrameworkAccess::expression(*later.formula)->boundFormulas();
  if (matched.empty() || matched.size() != again.size()) {
    return false;
  }
  if (llvm::equal(matched, again,
                  [](const FormulaPart &one, const FormulaPart &other) { return one.value == other.value; })) {
    return true;
  }
  auto *scope = FrameworkAccess::currentScope();
  return scope && matched.size() == 1 && scope->equal(matched.front().value, again.front().value) == true;
}

// "make the requirements disjoint" where a term one several-term placeholder with requirements took in this match is
// also accepted by another of the same sum or product: what each took and what each accepts are the matcher's.
void HeaderReading::checkOverlap() {
  auto *scope = FrameworkAccess::currentScope();
  if (!scope || !scope->requirementOverlap || *scope->requirementOverlap) {
    return;
  }
  for (const Receivers &group : receivers_) {
    for (const Formula *placeholder : group.placeholders) {
      for (const FormulaPart &part : FrameworkAccess::expression(*placeholder)->boundFormulas()) {
        llvm::SmallVector<bool, 4> answers;
        for (const Formula *other : group.placeholders) {
          answers.push_back(other == placeholder || acceptsTerm(*scope, *other, part.value));
        }
        if (const auto overlap = ::marble::declaration::detail::requirementOverlap(answers)) {
          *scope->requirementOverlap = overlap;
          return;
        }
      }
    }
  }
}

bool HeaderReading::holds() {
  if (unsupported_) {
    return false;
  }
  // A scope the meter refused has no answer: nothing more is read for it.
  if (const auto *scope = FrameworkAccess::currentScope(); scope != nullptr && scope->failed) {
    return false;
  }
  if (llvm::any_of(takeATerm_, [](const Formula *placeholder) { return placeholder->empty(); })) {
    return false;
  }
  if (!llvm::all_of(sameValues_, [](const auto &uses) { return sameValue(uses.first, uses.second); })) {
    return false;
  }
  checkOverlap();
  // The readings of the previous match's matrix words are forgotten: each match reads its own.
  scaledParts_.clear();
  readScales_.clear();
  matchedPaddings_.clear();
  readPaddings_.clear();
  alignedGroups_.clear();
  readAlignedGroups_.clear();
  matchedMatrixLists_.clear();
  if (!llvm::all_of(afterMatching_,
                    [](const FormulaCondition &requirement) { return static_cast<bool>(requirement); })) {
    return false;
  }
  if (!conditionPerGroup_) {
    written_.clear();
    const FormulaCondition condition = test(terms_.condition);
    // A planted fault of the rule's condition (Faults.def, RuleFaultCheck::condition) makes it hold.
    const auto *scope = FrameworkAccess::currentScope();
    if (unsupported_ ||
        !ruleConditionHolds(scope != nullptr ? scope->workReason : std::string_view(), static_cast<bool>(condition))) {
      return false;
    }
  }
  return !unsupported_ && choicesDecided();
}

Formula HeaderReading::rightFormula() {
  const llvm::SaveAndRestore writing(writingRight_, true);
  written_.clear();
  constant_.clear();
  return formula(terms_.eachTermLeft && terms_.eachTermRight ? *terms_.eachTermRight : terms_.right, Mode::written);
}

Matrix HeaderReading::rightMatrix() {
  const llvm::SaveAndRestore writing(writingRight_, true);
  written_.clear();
  constant_.clear();
  return matrix(terms_.right, Mode::written);
}

} // namespace marble::normalize::declaration
