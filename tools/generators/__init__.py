"""The generator suite: random and enumerated programs that test the front end, the normalizer and the compiler end to
end against independent judgments.

Each module here is one generator of random or enumerated programs: it checks the programs with the front end,
normalizes them with `marble-opt` of a build of this checkout, and judges the outcome (a refusal by rule, a crash, a
normal form that evaluates differently from its program, one that verify-normal or the pieces check rejects, one that
is not idempotent). `tools/run_generators.py` runs them all, under a time limit; see its docstring. A module runs alone
too:

    .venv/bin/python -m generators.enumerated --builds dev,release --kind flat --count 600 --sound   (from tools/)

`harness.py` holds what they share: the builds, the watchdog, the judging and the report.
"""
