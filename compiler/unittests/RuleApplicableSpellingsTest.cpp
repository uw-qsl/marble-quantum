#include "RulePriceFixture.h"

#include "RuleValues.h"
#include "Saturate/Stencil.h"
#include "marble/math/Sorting.h"

namespace marble::normalize::testing {

TEST_P(ApplicableSpellings, EveryApplicableViewPreservesTheFrontier) {
  const auto &rule = GetParam();
  withRuleExamples(rule, [&](Build &build, Driver &driver, ProgramOp program, math::ExactExprs &exact,
                             const Subjects &subjects) {
    auto &terms = build.terms();
    const auto reduce = [&](TermId t, const Env &env) { return driver.normal(t, env, ReductionOf::alternative); };
    std::vector<std::pair<std::size_t, std::size_t>> accepted;
    for (const auto [index, subject] : llvm::enumerate(subjects)) {
      declaration::Scope scope{
          .queries = build.queries(), .term = subject, .reduce = reduce, .projectFormula = saturate::matchPeriodicSum};
      const auto found = rule.find(scope);
      ASSERT_TRUE(mlir::succeeded(found));
      if (llvm::any_of(*found, [](const auto &match) { return !match.patternRefusal; }))
        accepted.emplace_back(text(terms, subject).size(), index);
    }
    ASSERT_FALSE(accepted.empty())
        << "No generated instance matched. Check the left side and when() against the rule's proof.";
    marble::sort(accepted);
    RulePriceChecks findings(rule.name, "spelling");
    // Each view gets its shortest accepted instance with two distinct spellings.
    std::set<std::pair<std::uint32_t, std::uint32_t>> compared;
    for (const auto spelling : spellings) {
      for (const auto &[length, index] : accepted) {
        const auto subject = subjects[index];
        const auto variant = spell(build, subject, spelling);
        ASSERT_TRUE(mlir::succeeded(variant));
        if (*variant == subject)
          continue;
        if (!compared.emplace(subject.value, variant->value).second)
          break;
        SCOPED_TRACE(text(terms, subject));
        SCOPED_TRACE(text(terms, *variant));
        ASSERT_TRUE(sameRuleValue(terms, subject, *variant, exact, {.params = {{"n", math::Integer(1)}}}));
        Prices before, after;
        prices(terms, subject, program, before);
        prices(terms, *variant, program, after);
        EXPECT_TRUE(findings.compare(text(terms, subject), text(terms, *variant), before, after))
            << "Spelling invariance failed. Preserve the same priced alternatives for both spellings of the condition.";
        break;
      }
    }
    findings.finish();
  });
}

} // namespace marble::normalize::testing
