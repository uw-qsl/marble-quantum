#pragma once

// Only the tutorial test executable links these declarations. The fault campaign
// substitutes one list before Google Test and the ordinary scheduler enroll it.
#include "Normalize/Declarations/LegacyRule.h"
#include "Normalize/Declarations/Matching.h"
#include "Normalize/Declarations/Rule.h"
#include "TutorialRules.h"

#include "llvm/Support/Process.h"

namespace marble::saturate::exploration {

using namespace normalize::declaration;

// Or split asked of how the entry is written: it applies only where the entry itself is an or, so an equal entry
// written otherwise is left alone.
struct WrittenOr : Rule<"or split"> {
  Formula entry;
  Formula first;
  Formula second;

  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(substitute(entry, bracket(disjunction(first, second)),
                                          bracket(first) + bracket(second) - bracket(first) * bracket(second)));
  }
  [[nodiscard]] bool when() const {
    const auto &scope = *FrameworkAccess::currentScope();
    return math::node(scope.queries.formulas(), scope.entry().formula).op == math::FormulaOp::logical_or &&
           contains_exactly_one(entry, bracket(disjunction(first, second))) && !has_or(first) && !has_or(second);
  }

  static bool has_or(const Formula &condition) {
    for (const Formula &part : subformulas_of(condition)) {
      if (matches(part, disjunction(Formula{}, Formula{}))) {
        return true;
      }
    }
    return false;
  }
};

// A condition that answers from how often it was asked: of two matchings of one term, one finds the match and the next
// does not (the check of repeatable matches, RuleMatchesJoin.cpp).
struct AlternatingCondition : Rule<"alternating condition"> {
  Formula entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(entry * 2); }
  [[nodiscard]] bool when() const {
    static unsigned asked = 0;
    return ++asked % 2 == 1;
  }
};

// The added bracket is always zero. Exact evaluation alone cannot reject its Value operand.
struct FractionalEquality : Rule<"fractional equality"> {
  Matched<Formula> entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(entry + bracket(row == Formula(1) / 2)); }
};

struct RepeatedHalves : Rule<"repeated halves"> {
  Formula value{reads(any_index)};
  [[nodiscard]] auto lhs() const { return entry_comprehension(value); }
  [[nodiscard]] auto rhs() const {
    const auto half = entry_comprehension(value / 2);
    return half + half;
  }
};

// As a later stage this rule can see the scalar sum published by OrSplit. Running
// it first on the historical stage-once driver leaves that form unprocessed.
struct HalveASum : Rule<"halve a sum"> {
  Formula entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] bool when() const {
    const auto &scope = *FrameworkAccess::currentScope();
    return math::node(scope.queries.formulas(), scope.entry().formula).op == math::FormulaOp::add;
  }
  [[nodiscard]] auto rhs() const {
    const auto half = (Formula(1) / 2) * entry_comprehension(entry);
    return half + half;
  }
};

// [c]·rest = rest − [not c]·rest for an equality c, which bracket complement leaves alone. Each application copies
// every other factor of the entry into two comprehensions: the rest takes factors that read only the row, only the
// column or neither, which extraction would take out first.
struct CopiedContext : Rule<"copied context"> {
  Matched<Formula> condition{matches(bracket(Formula{} == Formula{}))};
  Each<Formula> rest{!matches(bracket(Formula{}))};

  [[nodiscard]] auto lhs() const { return entry_comprehension(condition * rest); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] bool when() const { return factors_of(condition, false).size() == 1; }
};

// The same rule on its smallest match: the rest takes only terms that read both the row and the column.
struct SmallestMatch : Rule<"smallest match"> {
  Matched<Formula> condition{matches(bracket(Formula{} == Formula{}))};
  Each<Formula> rest{depends_on(row), depends_on(column), !matches(bracket(Formula{}))};

  [[nodiscard]] auto lhs() const { return entry_comprehension(condition * rest); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] bool when() const { return factors_of(condition, false).size() == 1; }
};

// Copied context beside a fixed term: the same copies, and a constant comprehension and two more that cancel it, so one
// comprehension it writes holds none of the rest. The copies in the others are still a cost to measure.
struct CopiedContextBesideAFixedTerm : Rule<"copied context beside a fixed term"> {
  Matched<Formula> condition{matches(bracket(Formula{} == Formula{}))};
  Each<Formula> rest{!matches(bracket(Formula{}))};

  [[nodiscard]] auto lhs() const { return entry_comprehension(condition * rest); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(rest) + entry_comprehension(Formula(1)) +
           Formula(-1) * entry_comprehension(bracket(!condition) * rest) +
           Formula(-1) * entry_comprehension(condition) + Formula(-1) * entry_comprehension(bracket(!condition));
  }
  [[nodiscard]] bool when() const { return factors_of(condition, false).size() == 1; }
};

// Copied context in a larger match only: a lone equality is written as its complement, which copies nothing (and is
// its smallest match), and an equality beside another bracket copies the rest into two comprehensions.
struct CopiedContextInALargerMatch : Rule<"copied context in a larger match"> {
  struct LoneEquality : Case {
    Matched<Formula> condition{matches(bracket(Formula{} == Formula{}))};

    [[nodiscard]] auto lhs() const { return entry_comprehension(condition); }
    [[nodiscard]] auto rhs() const {
      return entry_comprehension(Formula(1)) + Formula(-1) * entry_comprehension(bracket(!condition));
    }
  };
  struct BesideABracket : Case {
    Matched<Formula> condition{matches(bracket(Formula{} == Formula{}))};
    Matched<Formula> other{matches(bracket(Formula{})) && !matches(bracket(Formula{} == Formula{}))};
    Each<Formula> rest{!matches(bracket(Formula{}))};

    [[nodiscard]] auto lhs() const { return entry_comprehension(condition * other * rest); }
    [[nodiscard]] auto rhs() const {
      return entry_comprehension(other * rest) + Formula(-1) * entry_comprehension(bracket(!condition) * other * rest);
    }
    [[nodiscard]] bool when() const {
      return factors_of(condition, false).size() == 1 && factors_of(other, false).size() == 1;
    }
  };
  using cases = Cases<LoneEquality, BesideABracket>;
};

} // namespace marble::saturate::exploration

namespace marble::planted_headers {
using namespace marble::declaration;

// Or split without its guard: an or inside either condition is split too, 2^k terms for k conditions.
struct MissingOrGuard : OrSplit {
  [[nodiscard]] Condition when() const { return true; }
};

// Copied context written as a header: the placeholder that takes the rest is named in the failure.
struct CopiedContextAsAHeader : Rule<"copied context as a header"> {
  Matched<Condition> condition;
  Any<Formula> factor{matches(bracket(condition))};
  Each<Formula> rest{!matches(bracket(Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(factor * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] Condition when() const {
    return matches(factor, bracket(Formula{} == Formula{})) && factors_of(factor).size() == 1;
  }
};

// Bracket complement whose complemented branch drops the rest: ⟦rest⟧ − ⟦[not c]⟧ is not rest·[c] wherever the rest is
// not 1, so the generated soundness check fails it.
struct ComplementWithoutTheRest : Rule<"complement without the rest"> {
  Matched<Condition> condition;
  Any<Formula> factor{matches(bracket(condition))};
  Each<Formula> rest{!matches(bracket(Formula{})) || matches(bracket(Formula{} == Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(factor * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition));
  }
  [[nodiscard]] Condition when() const {
    return !matches(factor, bracket(Formula{} == Formula{})) && factors_of(factor).size() == 1;
  }
};

// Sum lifting taking its sum wherever it stands in the entry: of two sums, either may be lifted first, and the two
// orders nest them in two orders.
struct SumLiftingByPosition : Rule<"sum lifting by position"> {
  Matched<Index> x;
  Matched<Formula> summed{reads(row), reads(column)};
  Each<Formula> rest;
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(rest * sum_over(x, summed)); }
  [[nodiscard]] Matrix rhs() const { return sum_over(x, entry_comprehension(as_written(rest * summed))); }
  [[nodiscard]] Condition when() const { return true; }
};

} // namespace marble::planted_headers

namespace marble::saturate::exploration {

inline std::string plantedFault() { return llvm::sys::Process::GetEnv("MARBLE_TEST_RULE_FAULT").value_or(""); }

template <typename Visit> auto withTestRules(Visit &&visit) {
  const auto selected = plantedFault();
  if (selected == "fractional equality")
    return std::forward<Visit>(visit)(RuleList<FractionalEquality>{});
  if (selected == "missing guard")
    return std::forward<Visit>(visit)(RuleList<planted_headers::MissingOrGuard>{});
  if (selected == "written disjunction")
    return std::forward<Visit>(visit)(RuleList<WrittenOr>{});
  if (selected == "repeated halves")
    return std::forward<Visit>(visit)(RuleList<RepeatedHalves>{});
  if (selected == "copied context")
    return std::forward<Visit>(visit)(RuleList<CopiedContext>{});
  if (selected == "smallest match")
    return std::forward<Visit>(visit)(RuleList<SmallestMatch>{});
  if (selected == "copied context beside a fixed term")
    return std::forward<Visit>(visit)(RuleList<CopiedContextBesideAFixedTerm>{});
  if (selected == "copied context in a larger match")
    return std::forward<Visit>(visit)(RuleList<CopiedContextInALargerMatch>{});
  if (selected == "copied context as a header")
    return std::forward<Visit>(visit)(RuleList<planted_headers::CopiedContextAsAHeader>{});
  if (selected == "complement without the rest")
    return std::forward<Visit>(visit)(RuleList<planted_headers::ComplementWithoutTheRest>{});
  if (selected == "one pass" || selected == "fixpoint control")
    return std::forward<Visit>(visit)(RuleList<OrSplit, HalveASum>{});
  return std::forward<Visit>(visit)(TutorialRules{});
}

} // namespace marble::saturate::exploration
