"""Run the build's check that the matcher reads every registered rule header (CheckRuleHeaderReading.cmake) on
stand-in test binaries: it passes only where that one test ran exactly once and passed, and nothing was skipped."""
import os
from pathlib import Path
import stat
import subprocess
import sys

CMAKE, CHECK, SCRATCH = sys.argv[1], sys.argv[2], Path(sys.argv[3])
TEST = "HeaderRules.EveryRegisteredHeaderIsRead"
RUN = f"[ RUN      ] {TEST}"
OK = f"[       OK ] {TEST} (0 ms)"
PASSED = "[  PASSED  ] 1 test."

# What each stand-in prints and its exit status, the environment it runs in, and whether the check passes.
OUTCOMES = [
    ("one pass", [RUN, OK, PASSED], 0, {}, True),
    ("no test selected", ["[  PASSED  ] 0 tests."], 0, {}, False),
    ("a skip", [RUN, f"[  SKIPPED ] {TEST} (0 ms)", "[  PASSED  ] 0 tests.", "[  SKIPPED ] 1 test"], 0, {}, False),
    ("a pass and a skip", [RUN, OK, "[ RUN      ] Other.Skipped", "[  SKIPPED ] Other.Skipped (0 ms)",
                           "[  PASSED  ] 1 test.", "[  SKIPPED ] 1 test"], 0, {}, False),
    ("two runs", [RUN, OK, RUN, OK, PASSED], 0, {}, False),
    ("a failure", [RUN, f"[  FAILED  ] {TEST} (0 ms)"], 1, {}, False),
    # The check's own flags override the environment's: a run repeated or made brief by it still counts once.
    ("repeated by the environment", None, 0, {"GTEST_REPEAT": "2"}, True),
    ("brief by the environment", None, 0, {"GTEST_BRIEF": "1"}, True),
]

# Without fixed lines, the stand-in behaves as googletest does under GTEST_REPEAT and GTEST_BRIEF unless its
# arguments override them.
STAND_IN = """#!{python}
import os, sys
lines = {lines!r}
if lines is None:
    repeat = 1 if "--gtest_repeat=1" in sys.argv else int(os.environ.get("GTEST_REPEAT", "1"))
    brief = "--gtest_brief=0" not in sys.argv and os.environ.get("GTEST_BRIEF") == "1"
    lines = [{run!r}] + ([] if brief else [{ok!r}])
    lines = lines * repeat + [{passed!r}]
print("\\n".join(lines))
sys.exit({status})
"""

SCRATCH.mkdir(parents=True, exist_ok=True)
mismatches = []
for number, (name, lines, status, environment, passes) in enumerate(OUTCOMES):
    binary = SCRATCH / f"stand-in-{number}"
    binary.write_text(STAND_IN.format(python=sys.executable, lines=lines, run=RUN, ok=OK, passed=PASSED,
                                      status=status))
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    result = subprocess.run([CMAKE, f"-DTESTS={binary}", "-P", CHECK], env={**os.environ, **environment},
                            capture_output=True, text=True, check=False)
    passed = result.returncode == 0
    print(f"{name}: {'passes' if passed else 'fails'}")
    if passed != passes:
        mismatches.append(f"{name}: expected the check to {'pass' if passes else 'fail'}\n{result.stderr}")
if mismatches:
    raise SystemExit("\n".join(mismatches))
print(f"rule header reading check: {len(OUTCOMES)} outcomes as expected")
