"""The unmodified generated properties reject faulty registrations or schedules.

Each fault runs in a separate tutorial process. The healthy control uses the same
property and node allowance. The pre-fixpoint witness puts or split after a reader
of its expanded sum. Its missing point at n=1 has alpha 1+2 sqrt(2) and T=28. The copied-context witness copies every
other factor of its entry into two comprehensions; its control is the same rule on its smallest match. The same copies
must be found beside a comprehension that holds none of them, in a match larger than the smallest, and in a rule
written as a header, whose placeholder the failure names. A bracket complement whose complemented branch drops the rest
fails the exact soundness check.
"""
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(("fault", "control", "prop", "bad_rule", "good_rule", "nodes", "diagnostic"), [
    ("fractional equality", "", "ExactSoundness", "fractionalequality", "shiftinterval", 4096,
     "Right-side equality failed. Compare Index operands in rhs()."),
    ("missing guard", "", "LinearWork", "orsplit", "orsplit", 4096,
     "Generate one alternative per occurrence"),
    ("written disjunction", "", "SpellingInvariance", "orsplit", "orsplit", 4096,
     "Read both conditions through the Boolean view in when()"),
    ("repeated halves", "", "SelfApplication", "repeatedhalves", "orsplit", 32,
     "Stop producing new alternatives on the rule's own output"),
    ("one pass", "fixpoint control", "OrderIndependence", "orsplit", "orsplit", 4096,
     "Revisit the affected classes after another rule publishes a form"),
    ("copied context", "smallest match", "ContextCost", "copiedcontext", "smallestmatch", 4096,
     "Write the smallest match: context the rule does not change is not part of it."),
    ("copied context beside a fixed term", "smallest match", "ContextCost", "copiedcontextbesideafixedterm",
     "smallestmatch", 4096, "Write the smallest match: context the rule does not change is not part of it."),
    ("copied context in a larger match", "smallest match", "ContextCost", "copiedcontextinalargermatch",
     "smallestmatch", 4096, "Write the smallest match: context the rule does not change is not part of it."),
    ("copied context as a header", "smallest match", "ContextCost", "copiedcontextasaheader", "smallestmatch", 4096,
     "Its placeholder Each<Formula>"),
    ("complement without the rest", "", "ExactSoundness", "complementwithouttherest", "shiftinterval", 4096,
     "Exact soundness failed at entry"),
])
def test_generated_property_rejects_the_fault(fault, control, prop, bad_rule, good_rule, nodes, diagnostic):
    default = Path(__file__).resolve().parents[1] / "build" / "release" / "compiler" / "marble-opt"
    binary = Path(os.environ.get("MARBLE_OPT", default)).with_name("unittests") / "marble_tutorial_tests"

    def check(selected, name):
        return subprocess.run(
            [binary, f"--gtest_filter=Registered/RuleProperties.{prop}/Tutorial{name}", "--gtest_brief=1"],
            env=dict(os.environ, MARBLE_TEST_RULE_FAULT=selected, MARBLE_TEST_RULE_NODES=str(nodes)),
            capture_output=True, text=True, timeout=60, check=False,
        )

    healthy = check(control, good_rule)
    assert healthy.returncode == 0 and "[  PASSED  ] 1 test." in healthy.stdout, healthy.stdout + healthy.stderr
    bad = check(fault, bad_rule)
    assert bad.returncode == 1 and "[  FAILED  ] Registered/RuleProperties." in bad.stdout, bad.stdout + bad.stderr
    assert diagnostic in bad.stdout, bad.stdout
    if fault == "one pass":
        assert "true 1 + 2 * sqrt(2) 28 6 6 12 false" in bad.stdout, bad.stdout
