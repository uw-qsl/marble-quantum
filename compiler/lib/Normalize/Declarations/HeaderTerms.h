#pragma once

// The terms of a rule header (Rule.h), built once: each case's left side, right side and condition as nodes of one
// arena, which HeaderReading.h reads for each attempt of the rule.

#include "Normalize/Declarations/Rule.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <concepts>
#include <optional>
#include <type_traits>

namespace marble::normalize::declaration {

// One case of a header, or the header itself where it lists no cases.
struct CaseTerms {
  ::marble::declaration::detail::NodeId left;
  ::marble::declaration::detail::NodeId right;
  ::marble::declaration::detail::NodeId condition;
  // The case rewrites one sum or product over an index that is a factor of an entry: its left side is that sum or
  // product and its right side a formula. Any other formula case rewrites every factor of an entry in one step.
  bool rewritesOneSumFactor = false;
  // A case whose sides are entry_comprehension(each_term(p)) and entry_comprehension(each_term(q)): p and q, which
  // are matched and written once for each term of an entry; none for any other case.
  std::optional<::marble::declaration::detail::NodeId> eachTermLeft;
  std::optional<::marble::declaration::detail::NodeId> eachTermRight;
  // What the case's terms read of a match, worked out once from the terms (findSources).
  // The nodes, by position, that read nothing a match binds: values of the entry as the program wrote it, of the row
  // and the column and of numbers, through words that only read values. What one of them reads as stands for every
  // attempt of the case at one piece.
  llvm::DenseSet<std::size_t> constants;
  // The Any<Formula> whose part decides the case: the left side is entry_comprehension of a sum or product of that
  // Any and of Each<Formula> placeholders, and when() reads no placeholder but the Any and what its requirements
  // bind. The condition can be asked as soon as the Any has its part.
  std::optional<::marble::declaration::detail::NodeId> decidingAny;
};

// Whether `product` is the product that the case's left side entry_comprehension(...) matches, written with the same
// terms: as_written of it is the entry as the program wrote it, whichever term each placeholder took.
[[nodiscard]] bool isTheEntryProduct(const ::marble::declaration::detail::Arena &arena, const CaseTerms &terms,
                                     ::marble::declaration::detail::NodeId product);
// Fills `terms.constants` and `terms.decidingAny`.
void findSources(const ::marble::declaration::detail::Arena &arena, CaseTerms &terms);

// A header names its rule with Rule<"name", Options...>, and lists its cases in Cases<...> or writes its own sides.
template <class Header>
concept RuleHeader = ::marble::declaration::detail::NamedRule<Header> && requires { typename Header::OptionsInUse; };

namespace detail {

template <class Header> struct ListedCases {
  using type = typename Header::OptionsInUse::ListedCases;
};
template <class Header>
  requires std::same_as<typename Header::OptionsInUse::ListedCases, void>
struct ListedCases<Header> {
  using type = ::marble::declaration::Cases<Header>;
};

} // namespace detail

// The cases a header's rule matches with: its Cases<...>, or the header itself.
template <RuleHeader Header> using CasesOf = typename detail::ListedCases<Header>::type;

class HeaderTerms {
public:
  template <class... Alternatives> explicit HeaderTerms(::marble::declaration::Cases<Alternatives...>) {
    const ::marble::declaration::detail::DeclarationBuild build(arena_);
    (cases_.push_back(termsOf<Alternatives>()), ...);
    issue_ = arena_.issue();
    for (CaseTerms &terms : cases_) {
      terms.rewritesOneSumFactor = isSumFactorCase(terms);
      terms.eachTermLeft = termOfEachTerm(terms.left);
      terms.eachTermRight = termOfEachTerm(terms.right);
      findSources(arena_, terms);
    }
  }
  HeaderTerms(const HeaderTerms &) = delete;
  HeaderTerms &operator=(const HeaderTerms &) = delete;

  [[nodiscard]] const ::marble::declaration::detail::Arena &arena() const { return arena_; }
  [[nodiscard]] llvm::ArrayRef<CaseTerms> cases() const { return cases_; }
  // The first fault the header's terms were built with (a term made outside the header's declaration), where it is.
  [[nodiscard]] const std::optional<::marble::declaration::detail::DeclarationIssue> &issue() const { return issue_; }

private:
  template <class Alternative> static CaseTerms termsOf() {
    using ::marble::declaration::detail::Access;
    // Default-initialized, not `{}`: a placeholder's source location is then the header's own definition, where
    // aggregate initialization would give this line.
    const Alternative header;
    return {
        .left = Access::id(header.lhs()), .right = Access::id(header.rhs()), .condition = Access::id(header.when())};
  }

  // Whether the case's right side is a formula and its left side a sum or a product over an index.
  [[nodiscard]] bool isSumFactorCase(const CaseTerms &terms) const {
    using ::marble::declaration::detail::Operation;
    using ::marble::declaration::detail::Sort;
    const auto *right = arena_.find(terms.right);
    const auto *pattern = arena_.find(terms.left);
    if (!right || right->sort != Sort::formula || !pattern || pattern->operandCount != 1) {
      return false;
    }
    const auto *side = arena_.find(arena_.operands(*pattern).front());
    if (!side || side->sort == Sort::matrix ||
        (side->operation != Operation::sum && side->operation != Operation::product) || side->operandCount == 0) {
      return false;
    }
    const auto *over = arena_.find(arena_.operands(*side).front());
    return over && over->sort == Sort::index;
  }

  // The term p of a side entry_comprehension(each_term(p)) (a left side is the pattern of it); none for another side.
  [[nodiscard]] std::optional<::marble::declaration::detail::NodeId>
  termOfEachTerm(::marble::declaration::detail::NodeId sideId) const {
    using ::marble::declaration::detail::Operation;
    const auto *side = arena_.find(sideId);
    if (side && side->operation == Operation::pattern && side->operandCount == 1) {
      side = arena_.find(arena_.operands(*side).front());
    }
    if (!side || side->operation != Operation::comprehension || side->operandCount != 1) {
      return std::nullopt;
    }
    const auto *entry = arena_.find(arena_.operands(*side).front());
    if (!entry || entry->operation != Operation::eachTerm || entry->operandCount != 1) {
      return std::nullopt;
    }
    return arena_.operands(*entry).front();
  }

  ::marble::declaration::detail::Arena arena_;
  llvm::SmallVector<CaseTerms, 2> cases_;
  std::optional<::marble::declaration::detail::DeclarationIssue> issue_;
};

// The header's terms, built on first use.
template <RuleHeader Header> const HeaderTerms &headerTerms() {
  static const HeaderTerms terms(CasesOf<Header>{});
  return terms;
}

} // namespace marble::normalize::declaration
