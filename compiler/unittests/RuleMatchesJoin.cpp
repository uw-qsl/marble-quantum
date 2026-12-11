// Two matches of a reduction rule in one entry reach one normal form, whatever order the entry is written in: the
// generated check of every registered reduction rule (RulePropertiesTest.cpp, TwoMatchesJoin). And matching a term
// twice finds the same matches, for every registered rule (RepeatableMatches).
#include "Normalize/Equivalence.h"
#include "RuleExamples.h"
#include "Saturate/Stencil.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Formula.h"
#include "marble/math/Sorting.h"

#include <format>
#include <optional>
#include <string>
#include <utility>

namespace marble::normalize::testing {
namespace {

// `first` and `second` in one term: the comprehension whose entry multiplies their entries, or else their matrix
// product where their sizes meet, or else their Kronecker product.
mlir::FailureOr<TermId> together(Build &build, TermId first, TermId second) {
  const Term &left = build.terms().at(first);
  const Term &right = build.terms().at(second);
  if (left.kind == Kind::comp && right.kind == Kind::comp && left.type == right.type && left.row == right.row &&
      left.col == right.col) {
    const mlir::FailureOr<math::ExprId> entry = build.product({left.formula, right.formula});
    if (mlir::failed(entry)) {
      return mlir::failure();
    }
    Term joined = left;
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): failed(entry) is checked just above
    joined.formula = *entry;
    return build.terms().make(std::move(joined));
  }
  if (left.type.getCols() == right.type.getRows()) {
    return build.joined(Kind::matmul, {first, second});
  }
  return build.joined(Kind::kron, {first, second});
}

} // namespace

std::optional<std::string> matchesThatFork(const RegisteredRule &rule, llvm::ArrayRef<std::string_view> entries) {
  std::optional<std::string> fork;
  withRuleExamples(rule, [&](Build &build, Driver &, ProgramOp, math::ExactExprs &, const Subjects &subjects) {
    auto &terms = build.terms();
    Driver checked(build, Options{.forkCheck = true});
    Equivalence equivalence(build.queries());
    const auto reduce = [&](TermId term, const Env &env) {
      return checked.normal(term, env, ReductionOf::alternative);
    };
    const auto matches = [&](TermId term) -> mlir::FailureOr<std::vector<Redex>> {
      declaration::Scope scope{
          .queries = build.queries(), .term = term, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
      MARBLE_CHECK(found, rule.find(scope));
      std::erase_if(*found, [](const Redex &redex) { return static_cast<bool>(redex.patternRefusal); });
      return *std::move(found);
    };
    // The rule's three smallest matched examples, each written once.
    llvm::SmallVector<std::pair<std::size_t, TermId>> matched;
    for (const TermId subject : subjects) {
      const auto found = matches(subject);
      if (mlir::failed(found)) {
        fork = std::format("Matching {} failed on its example {}.", rule.name, text(terms, subject));
        return;
      }
      if (!found->empty()) {
        matched.emplace_back(text(terms, subject).size(), subject);
      }
    }
    marble::sort(matched, {}, &std::pair<std::size_t, TermId>::first);
    llvm::SmallVector<TermId, 3> examples;
    for (const auto &[length, subject] : matched) {
      if (examples.size() < 3) {
        examples.push_back(subject);
      }
    }
    // Entries given beside the generated examples, where the rule matches them.
    for (const std::string_view input : entries) {
      const auto body = build.queries().answered(math::parse_formula(build.queries().formulas(), input));
      const auto entry = mlir::succeeded(body) && !subjects.empty()
                             ? build.comp(terms.at(subjects.front()).type, "row", "column", *body)
                             : mlir::FailureOr<TermId>(mlir::failure());
      const auto found =
          mlir::succeeded(entry) ? matches(*entry) : mlir::FailureOr<std::vector<Redex>>(mlir::failure());
      if (mlir::failed(found) || found->empty()) {
        fork = std::format("{} does not match the given entry {}.", rule.name, input);
        return;
      }
      examples.push_back(*entry);
    }
    const std::string remedy = "Make every two of its matches join, or let it take one of them in a fixed order: "
                               "first_in_fixed_order(sum_over(x, body)) for a sum that is a factor of the entry, "
                               "first_in_fixed_order(factor) for an Any<Formula> factor.";
    const auto differ = [&](TermId entry, TermId one, TermId other, std::string_view what) {
      fork = std::format("{} of {} in one entry reach two normal forms. {}\n{}\n{}\n{}", what, rule.name, remedy,
                         text(terms, entry), text(terms, one), text(terms, other));
    };
    for (std::size_t first = 0; first < examples.size() && !fork; ++first) {
      for (std::size_t second = first + 1; second < examples.size() && !fork; ++second) {
        llvm::SmallVector<TermId, 2> written;
        llvm::SmallVector<TermId, 2> normals;
        for (const auto &[left, right] : {std::pair(first, second), std::pair(second, first)}) {
          const auto entry = together(build, examples[left], examples[right]);
          if (mlir::failed(entry)) {
            fork = std::format("Two examples of {} could not be written in one term.", rule.name);
            return;
          }
          const auto normalOfEntry = checked.normal(*entry, {}, ReductionOf::alternative);
          if (mlir::failed(normalOfEntry)) {
            fork = std::format("Two examples of {} in one entry fail the fork check (two normal forms of one term). "
                               "{}\n{}",
                               rule.name, remedy, text(terms, *entry));
            return;
          }
          written.push_back(*entry);
          normals.push_back(*normalOfEntry);
          const auto found = matches(*entry);
          if (mlir::failed(found)) {
            fork = std::format("Matching {} failed on {}.", rule.name, text(terms, *entry));
            return;
          }
          std::optional<TermId> firstNormal;
          for (const Redex &redex : *found) {
            const auto applied = declaration::writeRightSide(build, redex, {});
            if (mlir::failed(applied) || !applied->term) {
              fork = std::format("{} could not write its right side on {}.", rule.name, text(terms, *entry));
              return;
            }
            const auto normal = checked.normal(*applied->term, {}, ReductionOf::alternative);
            if (mlir::failed(normal)) {
              fork = std::format("A match of {} in an entry of two of its examples fails the fork check. {}\n{}",
                                 rule.name, remedy, text(terms, *entry));
              return;
            }
            if (!firstNormal) {
              firstNormal = *normal;
              continue;
            }
            const auto same = equivalence.equivalent(*firstNormal, *normal, {});
            if (mlir::failed(same) || !*same) {
              differ(*entry, *firstNormal, *normal, "Two matches");
              return;
            }
          }
        }
        // The two orders are one value only where the examples multiply as entries; @ and ⊗ do not commute.
        const bool multiplied = terms.at(written[0]).kind == Kind::comp;
        const auto same = multiplied ? equivalence.equivalent(normals[0], normals[1], {}) : mlir::FailureOr<bool>(true);
        if (mlir::failed(same) || !*same) {
          fork = std::format("The two written orders of two matches of {} reach two normal forms. {}\n{}\n{}\n{}\n{}",
                             rule.name, remedy, text(terms, written[0]), text(terms, written[1]),
                             text(terms, normals[0]), text(terms, normals[1]));
        }
      }
    }
  });
  return fork;
}

std::optional<std::string> matchesThatDoNotRepeat(const RegisteredRule &rule) {
  std::optional<std::string> fault;
  withRuleExamples(rule, [&](Build &build, Driver &driver, ProgramOp, math::ExactExprs &, const Subjects &subjects) {
    auto &terms = build.terms();
    Equivalence equivalence(build.queries());
    const auto reduce = [&](TermId term, const Env &env) { return driver.normal(term, env, ReductionOf::alternative); };
    // What one matching found: each redex's place and parts, and the right side it writes (compared by value: a right
    // side may name a binder afresh each time it is written).
    struct Found {
      std::uint32_t term;
      std::vector<std::uint32_t> positions;
      std::vector<math::ExprId> formulas;
      bool refusal;
      bool oneOccurrence;
      std::optional<TermId> right;
    };
    const auto matched = [&](TermId subject) -> std::optional<std::vector<Found>> {
      declaration::Scope scope{
          .queries = build.queries(), .term = subject, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
      const auto found = rule.find(scope);
      if (mlir::failed(found)) {
        return std::nullopt;
      }
      std::vector<Found> out;
      for (const Redex &redex : *found) {
        std::optional<TermId> right;
        if (!redex.patternRefusal && redex.readRight) {
          const auto written = declaration::writeRightSide(build, redex, {});
          if (mlir::succeeded(written)) {
            right = written->term;
          }
        }
        out.push_back({.term = redex.term.value,
                       .positions = {redex.positions.begin(), redex.positions.end()},
                       .formulas = {redex.formulas.begin(), redex.formulas.end()},
                       .refusal = redex.patternRefusal.has_value(),
                       .oneOccurrence = redex.oneOccurrence,
                       .right = right});
      }
      return out;
    };
    // How the second matching's redexes differ from the first's, or none where they do not.
    const auto difference = [&](const std::vector<Found> &first,
                                const std::vector<Found> &second) -> std::optional<std::string> {
      if (first.size() != second.size()) {
        return std::format("{} redexes and then {}", first.size(), second.size());
      }
      for (const auto &[one, other] : llvm::zip_equal(first, second)) {
        if (one.term != other.term || one.positions != other.positions || one.formulas != other.formulas ||
            one.refusal != other.refusal || one.oneOccurrence != other.oneOccurrence) {
          return std::string("a redex at another place or with other parts");
        }
        if (one.right.has_value() != other.right.has_value()) {
          return std::string("a right side written once and not the other time");
        }
        if (one.right && *one.right != *other.right) {
          const auto same = equivalence.equivalent(*one.right, *other.right, {});
          if (mlir::failed(same) || !*same) {
            return std::format("two right sides: {} and {}", text(terms, *one.right), text(terms, *other.right));
          }
        }
      }
      return std::nullopt;
    };
    for (const TermId subject : subjects) {
      const auto first = matched(subject);
      const auto second = matched(subject);
      const std::optional<std::string> differs =
          first.has_value() != second.has_value() ? std::optional<std::string>("a failure once and not the other time")
          : first                                 ? difference(*first, *second)
                                                  : std::nullopt;
      if (differs) {
        fault = std::format("{} matched {} twice and found different matches ({}). A rule's matching may read only the "
                            "term it matches and what the queries answer of it, never anything kept from an earlier "
                            "matching (a count of calls, a static, a cache of its own): an answer that found matches "
                            "is found afresh each time it is asked.",
                            rule.name, text(terms, subject), *differs);
        return;
      }
    }
  });
  return fault;
}

} // namespace marble::normalize::testing
