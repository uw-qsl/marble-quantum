#pragma once

// A rule written as a header (Rule.h) on the matcher: every case that matches applies. A rule whose cases are written
// with each_term(p) rewrites every term of an entry in one step; a rule whose cases all rewrite a formula (their right
// side is a Formula), none of them a sum or product over an index, rewrites every factor of an entry in one step; in
// any other rule each case is matched on its own: a matrix case's pattern, an Any once for each term it can take, and
// a formula case whose left side is a sum or product over an index at each sum factor of the entry.

#include "Normalize/Declarations/HeaderReading.h"
#include "Normalize/Declarations/LegacyRule.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"

#include "llvm/Support/TypeName.h"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace marble::normalize::declaration {

// One attempt of the case at `Position` of a header: its placeholders are this object's. With `EachTerm`, the case of a
// header written with each_term(p): its sides are p and the right side's term, matched and written for one term.
template <RuleHeader Header, class Alternative, std::size_t Position, bool EachTerm = false>
class HeaderCase : public Case {
public:
  static constexpr bool rewritesFactor =
      EachTerm || std::same_as<decltype(std::declval<const Alternative &>().rhs()), ::marble::declaration::Formula>;
  using Side = std::conditional_t<rewritesFactor, Formula, Matrix>;

  HeaderCase() : reading_(headerTerms<Header>(), headerTerms<Header>().cases()[Position]) {}

  [[nodiscard]] Side lhs() const {
    if constexpr (rewritesFactor) {
      return reading_.leftFormula();
    } else {
      return reading_.leftMatrix();
    }
  }
  [[nodiscard]] Side rhs() const {
    if constexpr (rewritesFactor) {
      return reading_.rightFormula();
    } else {
      return reading_.rightMatrix();
    }
  }
  [[nodiscard]] bool when() const { return reading_.holds(); }
  // The reading, for the attempts at one piece to share what no candidate changes (LegacyRule.h, fillChoices).
  [[nodiscard]] HeaderReading &reading() const { return reading_; }

private:
  mutable HeaderReading reading_;
};

namespace detail {

template <class Header, class Listed, class Positions> struct HeaderCaseList;
template <class Header, class... Alternatives, std::size_t... Positions>
struct HeaderCaseList<Header, ::marble::declaration::Cases<Alternatives...>, std::index_sequence<Positions...>> {
  using type = Cases<HeaderCase<Header, Alternatives, Positions>...>;
  using EachTermType = Cases<HeaderCase<Header, Alternatives, Positions, true>...>;
  static constexpr std::size_t count = sizeof...(Alternatives);
  static constexpr bool rewritesFormulas = (HeaderCase<Header, Alternatives, Positions>::rewritesFactor && ...);
};

template <class... Alternatives> constexpr std::size_t countOf(::marble::declaration::Cases<Alternatives...>) {
  return sizeof...(Alternatives);
}

template <RuleHeader Header>
using HeaderCasesOf = HeaderCaseList<Header, CasesOf<Header>, std::make_index_sequence<countOf(CasesOf<Header>{})>>;

// The parts of the entry, each with the right side of every case that matches it.
struct PartRewrites {
  std::optional<Formula> written;
  llvm::SmallVector<ReadFormula, 1> replacements;
};

// The parts a rule rewrites in one step: the factors of the entry's product, or the terms of its sum.
enum class Parts : std::uint8_t { factors, terms };

// The entry whose terms are `written`, each replaced by its formula in `replaced` where there is one.
inline Matrix entryWithTermsReplaced(llvm::ArrayRef<Formula> written, llvm::ArrayRef<std::optional<Formula>> replaced) {
  llvm::SmallVector<Formula> terms;
  for (const auto &[term, replacement] : llvm::zip_equal(written, replaced)) {
    terms.push_back(replacement ? *replacement : term);
  }
  return entry_comprehension(sum(terms));
}

// Every part of the entry rewritten in one step: one redex with each part's first matching case, and one more for each
// other case that matches a part (that part rewritten by it, the others as in the first). Each part is read once.
template <FormulaCase... Alternatives> Matches rewriteParts(Scope &scope, Cases<Alternatives...>, Parts over) {
  const auto &term = scope.queries.terms().at(scope.term);
  if (term.kind != Kind::comp) {
    return std::vector<Redex>{};
  }
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  std::vector<math::ExprId> parts;
  if (over == Parts::terms) {
    MARBLE_CHECK(terms, scope.queries.summands(term.formula));
    parts = *std::move(terms);
  } else {
    MARBLE_CHECK(factors, scope.queries.writtenFactors(term.formula));
    parts.assign(factors->begin(), factors->end());
  }
  auto right = std::make_shared<std::vector<PartRewrites>>();
  bool changed = false;
  for (const auto factor : parts) {
    PartRewrites rewrites;
    for (auto fillCase : std::array{&fillFactorCase<Alternatives>...}) {
      ReadFormula replacement = fillCase(scope, factor);
      if (scope.failed) {
        return mlir::failure();
      }
      if (replacement) {
        rewrites.replacements.push_back(std::move(replacement));
      }
    }
    changed = changed || !rewrites.replacements.empty();
    if (!scope.inspect) {
      rewrites.written = readFormula(scope, factor);
    }
    right->push_back(std::move(rewrites));
  }
  if (!changed) {
    return std::vector<Redex>{};
  }
  std::vector<Redex> redexes;
  const auto bindings = scope.releaseBindings();
  const auto save = [&](std::optional<std::pair<std::size_t, std::size_t>> other) {
    for (const auto &binding : bindings) {
      scope.attach(binding);
    }
    redexes.push_back(savedRight(scope, [right, other, over] {
      llvm::SmallVector<Formula> written;
      llvm::SmallVector<std::optional<Formula>> replaced;
      for (const auto &[position, rewrites] : llvm::enumerate(*right)) {
        written.push_back(*rewrites.written);
        const std::size_t choice = other && other->first == position ? other->second : 0;
        replaced.push_back(rewrites.replacements.empty() ? std::nullopt
                                                         : std::optional(as_value(rewrites.replacements[choice]())));
      }
      return over == Parts::terms ? entryWithTermsReplaced(written, replaced)
                                  : entryWithFactorsReplaced(written, replaced);
    }));
  };
  save(std::nullopt);
  for (const auto &[position, rewrites] : llvm::enumerate(*right)) {
    for (std::size_t choice = 1; choice < rewrites.replacements.size(); ++choice) {
      save(std::pair{position, choice});
    }
  }
  return redexes;
}

} // namespace detail

// The message that names the header's rule, its first case that uses a construct the matcher does not read, and that
// construct (HeaderReading::unreadConstruct); worked out once. A case is named by its type, the header's own where it
// lists no cases.
template <RuleHeader Header> const std::optional<std::string> &unreadConstruct() {
  static const std::optional<std::string> message = []<class... Alternatives, std::size_t... Positions>(
                                                        ::marble::declaration::Cases<Alternatives...>,
                                                        std::index_sequence<Positions...>) {
    std::optional<std::string> found;
    ((found = found ? found
                    : HeaderReading::unreadConstruct(Header::name, llvm::getTypeName<Alternatives>(),
                                                     headerTerms<Header>(), headerTerms<Header>().cases()[Positions])),
     ...);
    return found;
  }(CasesOf<Header>{}, std::make_index_sequence<detail::countOf(CasesOf<Header>{})>{});
  return message;
}

// The matcher's side of a header: what ruleFor<Header> finds (RuleAdapter.h) and exploration schedules
// (ExplorationDeclaration.h).
template <RuleHeader Header> class HeaderRule {
  using Listed = detail::HeaderCasesOf<Header>;

public:
  static constexpr std::string_view name = Header::name;
  static constexpr std::size_t caseCount = Listed::count;

  // Whether the rule's cases are written with each_term(p) (each rewrites every term of an entry in one step).
  [[nodiscard]] static bool rewritesTerms() {
    return llvm::all_of(headerTerms<Header>().cases(),
                        [](const CaseTerms &terms) { return terms.eachTermLeft && terms.eachTermRight; });
  }

  // Whether the rule rewrites every factor of an entry in one step (above), or matches each case on its own.
  [[nodiscard]] static bool rewritesFactors() {
    return Listed::rewritesFormulas && llvm::none_of(headerTerms<Header>().cases(),
                                                     [](const CaseTerms &terms) { return terms.rewritesOneSumFactor; });
  }

  [[nodiscard]] bool when() const { return true; }

  static Matches find(Scope &scope) {
    if constexpr (!::marble::declaration::detail::checkRule<Header>()) {
      return mlir::failure();
    } else {
      // A case the matcher cannot read fails the match, loudly, as the header's fault: it never silently does not
      // apply, and no attempt keeps it as its decline (Queries.h, OptionalWorkScope).
      if (const auto &unread = unreadConstruct<Header>()) {
        (void)reportHeaderFault(scope.queries.terms().origin(scope.term), *unread);
        return mlir::failure();
      }
      Matches filled = [&]() -> Matches {
        if (rewritesTerms()) {
          return detail::rewriteParts(scope, typename Listed::EachTermType{}, detail::Parts::terms);
        }
        if constexpr (Listed::rewritesFormulas) {
          if (rewritesFactors()) {
            return detail::rewriteParts(scope, typename Listed::type{}, detail::Parts::factors);
          }
        }
        return detail::fillCasesInOrder<false>(scope, HeaderRule{}, typename Listed::type{});
      }();
      if (mlir::succeeded(filled) && filled->empty() && scope.patternRefusal) {
        filled->push_back({.term = scope.term, .patternRefusal = scope.patternRefusal});
      }
      return filled;
    }
  }

  // Calls `visit` with each case's left side, read with fresh placeholders.
  template <class Visit> static void forEachLeftSide(Visit &&visit) {
    [&]<class... Alternatives>(Cases<Alternatives...>) {
      const auto read = [&]<class Alternative>(std::type_identity<Alternative>) {
        const Alternative alternative;
        visit(alternative.lhs());
      };
      (read(std::type_identity<Alternatives>{}), ...);
    }(typename Listed::type{});
  }
};

// Whether a left side of the header, of any of its cases, is a sum (no reduction rule's may be: LegacyRule.h).
template <RuleHeader Header> bool someLeftSideIsASum() {
  bool sum = false;
  HeaderRule<Header>::forEachLeftSide([&](const auto &left) { sum = sum || isSumPattern(left); });
  return sum;
}

// "make the requirements disjoint" where, in a match of the header at `term`, a term one several-term placeholder with
// requirements took is also accepted by another of the same sum or product (Scope::requirementOverlap).
template <RuleHeader Header> std::optional<std::string_view> requirementOverlapAt(Queries &queries, TermId term) {
  std::optional<std::string_view> overlap;
  Scope scope{.queries = queries, .term = term, .inspect = true};
  scope.requirementOverlap = &overlap;
  (void)HeaderRule<Header>::find(scope);
  return overlap;
}

} // namespace marble::normalize::declaration
