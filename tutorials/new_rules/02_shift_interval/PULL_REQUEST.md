# Add the exploration rule "shift interval"

*A sample pull request: the change of [this walk-through](README.md) as it is sent. It is opened against `main` as a
real pull request once `main` holds this tree; this file is its description.*

## What it adds

An exploration rule: for whole numbers e and c and a shift k ≥ 0, the bracket `[e >> k == c]` is also tried as the
interval test `[c·2^k ≤ e]·[e < (c + 1)·2^k]`, wherever the bracket stands in an entry.

## Why

A test of an index's top bits, such as `[i >> (n - 2) == 1]`, selects a block of the register. MARBLE loaded such a
diagonal one value at a time; as an interval it is a comparison or two. On `ring_with_well.mb` at v = 2:

| Size | Before | After |
|---|---|---|
| n = 3 | α 4, T 56, 22 rotations, 9 qubits, not efficient | α 4, T 56, 6 rotations, 13 qubits, efficient |
| n = 100 | α 4, about 5·10^30 T gates and 2.5·10^30 rotations, not efficient | α 4, T 832, 6 rotations, 204 qubits, efficient |

"Before" is the same build with `--without-rule 'shift interval'`.

## Files

| File | Change |
|---|---|
| `proofs/Marble/Rules/Exploration/ShiftInterval.lean` | new: the rule's statement, with its side condition k ≥ 0, and its soundness proof |
| `proofs/Marble/Rules/All.lean`, `proofs/Marble/Axioms.lean` | the rule listed; one more case; its axioms audited |
| `compiler/lib/Saturate/Rules/ShiftInterval.h` | new: the rule |
| `compiler/lib/Saturate/ExplorationRules.h` | one include, one name, after `BracketComplement` |
| `frontend/marble_quantum/trace.py` | its one-sentence description and example, at the same place in the list |
| `compiler/unittests/ShiftIntervalTest.cpp` | new: its right side in context, what it leaves alone, the ring with a well end to end |
| `compiler/unittests/CMakeLists.txt` | the test file listed |
| `compiler/unittests/ExplorationClosureTest.cpp` | its family of growing programs (a sum of k wells) |

The edits to the compiler's existing files are in [`edits.diff`](edits.diff).

## For the reviewer

- It is an exploration rule: it only adds alternatives, so no existing result can get worse.
- The side condition `shift >= 0` is proved, not assumed: the rule applies only where MARBLE proves it at every size
  the program allows. A shift such as `1 - N` is left alone, and tested.
- The quotient and the shift are whole numbers by their type (`Matched<Index>`). A fractional quotient would make the
  interval wrong (`[i >> 1 == 1/2]` is never true, but 1 ≤ i < 3 is); the test gives the matcher such quotients
  directly and checks nothing is added.
- The shifted value must read an index; the shift and the quotient must not. Each requirement has a case in the test
  that the rule leaves alone.

## Checks run

- [ ] `scripts/check.sh --final` in `proofs/` (no `sorry`, only Lean's three standard axioms)
- [ ] `ninja -C build/dev`
- [ ] `marble_compile_tests --gtest_filter='ShiftInterval*:*ExplorationClosure*'` (26 tests)
- [ ] `.venv/bin/python tools/check_rule_declarations.py --header`
- [ ] `.venv/bin/python -m pytest -q tests/test_trace.py tests/test_without_rule.py tests/test_rule_declarations_lint.py`
- [ ] `tools/check.sh --quick`
