// What the terms of one case of a rule header read of a match (HeaderTerms.h, findSources): the sources of each node
// are worked out once, when the header's terms are built, so that a reading keeps what no attempt changes and the
// matcher asks a condition as soon as what it reads is bound.

#include "Normalize/Declarations/HeaderReadingSupport.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <array>

namespace marble::normalize::declaration {

using namespace header_reading;

namespace {

using ::marble::declaration::detail::Arena;

// The words that read values and nothing else: no placeholder, no index a sum or product binds, no matrix (reading an
// operand is noted for the attempt), no other rule. A word that is not listed is read anew for each attempt, as before.
constexpr std::array kValueWords = {Operation::integer,
                                    Operation::truth,
                                    Operation::row,
                                    Operation::column,
                                    Operation::noIndex,
                                    Operation::anyIndex,
                                    Operation::anyParameter,
                                    Operation::reads,
                                    Operation::add,
                                    Operation::subtract,
                                    Operation::multiply,
                                    Operation::divide,
                                    Operation::modulo,
                                    Operation::shiftRight,
                                    Operation::bitXor,
                                    Operation::bitAnd,
                                    Operation::isZero,
                                    Operation::equal,
                                    Operation::unequal,
                                    Operation::less,
                                    Operation::atMost,
                                    Operation::greater,
                                    Operation::atLeast,
                                    Operation::conjunction,
                                    Operation::disjunction,
                                    Operation::negation,
                                    Operation::power,
                                    Operation::matches,
                                    Operation::bracket,
                                    Operation::factors,
                                    Operation::summands,
                                    Operation::factorsOfTerms,
                                    Operation::isSum,
                                    Operation::scaledBracketSum,
                                    Operation::fewProductTerms,
                                    Operation::size,
                                    Operation::asWritten,
                                    Operation::thoseWhere,
                                    Operation::firstOf,
                                    Operation::withoutFactors,
                                    Operation::branch};

bool isValueSort(Sort sort) { return sort == Sort::formula || sort == Sort::condition || sort == Sort::index; }

// The entry of the left side entry_comprehension(entry); none for another left side.
std::optional<NodeId> entryOf(const Arena &arena, const CaseTerms &terms) {
  const Node *pattern = arena.find(terms.left);
  if (pattern == nullptr || pattern->operandCount != 1) {
    return std::nullopt;
  }
  const Node *left = arena.find(arena.operands(*pattern).front());
  if (left == nullptr || left->operation != Operation::comprehension || left->operandCount != 1) {
    return std::nullopt;
  }
  return arena.operands(*left).front();
}

// The nodes under `roots`, operands before the nodes that hold them.
llvm::SmallVector<NodeId, 64> operandsFirst(const Arena &arena, llvm::ArrayRef<NodeId> roots) {
  llvm::SmallVector<NodeId, 64> ordered;
  llvm::DenseSet<std::size_t> seen;
  struct Visit {
    NodeId id;
    std::size_t next = 0;
  };
  llvm::SmallVector<Visit, 32> pending;
  for (const NodeId root : roots) {
    pending.push_back({.id = root});
    while (!pending.empty()) {
      Visit &visit = pending.back();
      const Node *node = arena.find(visit.id);
      if (node == nullptr || (visit.next == 0 && !seen.insert(visit.id.position).second)) {
        pending.pop_back();
        continue;
      }
      if (visit.next < node->operandCount) {
        pending.push_back({.id = arena.operands(*node)[visit.next++]});
        continue;
      }
      ordered.push_back(visit.id);
      pending.pop_back();
    }
  }
  return ordered;
}

// Whether the node is as_written of the entry's own product: it reads the entry, not what its placeholders took.
bool readsTheWrittenEntry(const Arena &arena, const CaseTerms &terms, const Node &node) {
  return node.operation == Operation::asWritten && node.sort != Sort::matrix && node.operandCount == 1 &&
         isTheEntryProduct(arena, terms, arena.operands(node).front());
}

// The placeholders the node reads, by position: every slot under it, but none under as_written of the entry.
llvm::DenseSet<std::size_t> slotsRead(const Arena &arena, const CaseTerms &terms, NodeId root, bool &readsAMatrix) {
  llvm::DenseSet<std::size_t> slots;
  llvm::DenseSet<std::size_t> seen;
  llvm::SmallVector<NodeId, 16> pending{root};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    const Node *node = arena.find(next);
    if (node == nullptr || !seen.insert(next.position).second) {
      continue;
    }
    readsAMatrix = readsAMatrix || node->sort == Sort::matrix;
    if (readsTheWrittenEntry(arena, terms, *node)) {
      continue;
    }
    if (isSlot(node->operation)) {
      slots.insert(next.position);
    }
    llvm::append_range(pending, arena.operands(*node));
  }
  return slots;
}

void findConstants(const Arena &arena, CaseTerms &terms) {
  const std::array roots{terms.left, terms.right, terms.condition};
  const auto nodes = operandsFirst(arena, roots);
  // The lists a sum or product runs over: inside it the list reads as one of its terms, so a node that holds such a
  // list reads what the sum or product is at.
  llvm::DenseSet<std::size_t> runOver;
  for (const NodeId id : nodes) {
    const Node &node = *arena.find(id);
    if ((node.operation == Operation::sum || node.operation == Operation::product) && node.operandCount != 0) {
      const NodeId over = arena.operands(node).front();
      if (const Node *list = arena.find(over); list != nullptr && list->sort != Sort::index) {
        runOver.insert(over.position);
      }
    }
  }
  struct Reads {
    bool valuesOnly = false;
    bool holdsAListRunOver = false;
  };
  llvm::DenseMap<std::size_t, Reads> reads;
  for (const NodeId id : nodes) {
    const Node &node = *arena.find(id);
    Reads read;
    if (readsTheWrittenEntry(arena, terms, node)) {
      read.valuesOnly = true;
    } else {
      read.valuesOnly = isValueSort(node.sort) && llvm::is_contained(kValueWords, node.operation);
      for (const NodeId operand : arena.operands(node)) {
        const Reads below = reads.lookup(operand.position);
        read.valuesOnly = read.valuesOnly && below.valuesOnly;
        read.holdsAListRunOver =
            read.holdsAListRunOver || below.holdsAListRunOver || runOver.contains(operand.position);
      }
    }
    reads[id.position] = read;
    if (read.valuesOnly && !read.holdsAListRunOver) {
      terms.constants.insert(id.position);
    }
  }
}

void findDecidingAny(const Arena &arena, CaseTerms &terms) {
  const auto entryId = entryOf(arena, terms);
  const Node *entry = entryId ? arena.find(*entryId) : nullptr;
  if (entry == nullptr || entry->sort != Sort::formula ||
      (entry->operation != Operation::multiply && entry->operation != Operation::add)) {
    return;
  }
  // The terms of the entry's sum or product.
  llvm::SmallVector<NodeId, 4> parts;
  llvm::SmallVector<NodeId, 4> pending(llvm::reverse(arena.operands(*entry)));
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    const Node *part = arena.find(next);
    if (part == nullptr) {
      return;
    }
    if (part->operation == entry->operation && part->sort == Sort::formula) {
      llvm::append_range(pending, llvm::reverse(arena.operands(*part)));
    } else {
      parts.push_back(next);
    }
  }
  std::optional<NodeId> any;
  bool matrix = false;
  for (const NodeId part : parts) {
    const Node &node = *arena.find(part);
    if (node.sort != Sort::formula) {
      return;
    }
    if (node.operation == Operation::anySlot) {
      if (any) {
        return;
      }
      any = part;
    } else if (node.operation != Operation::eachSlot || slotsRead(arena, terms, part, matrix).size() != 1) {
      // A pattern, a Matched placeholder, or an Each whose requirements bind a placeholder: bound only by the parts
      // the Any does not take.
      return;
    }
  }
  if (!any) {
    return;
  }
  const auto bound = slotsRead(arena, terms, *any, matrix);
  const auto asked = slotsRead(arena, terms, terms.condition, matrix);
  if (matrix || !llvm::all_of(asked, [&](std::size_t slot) { return bound.contains(slot); })) {
    return;
  }
  terms.decidingAny = any;
}

} // namespace

bool isTheEntryProduct(const Arena &arena, const CaseTerms &terms, NodeId product) {
  const Node *whole = arena.find(product);
  const auto entryId = entryOf(arena, terms);
  const Node *entry = entryId ? arena.find(*entryId) : nullptr;
  return whole != nullptr && entry != nullptr && whole->operation == Operation::multiply &&
         whole->sort != Sort::matrix && entry->operation == whole->operation &&
         arena.operands(*entry) == arena.operands(*whole);
}

void findSources(const Arena &arena, CaseTerms &terms) {
  findConstants(arena, terms);
  findDecidingAny(arena, terms);
}

} // namespace marble::normalize::declaration
