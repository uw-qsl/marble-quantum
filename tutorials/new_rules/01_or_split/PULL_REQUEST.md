# Add the exploration rule "or split"

*A sample pull request: the change of [this walk-through](README.md) as it is sent. It is opened against `main` as a
real pull request once `main` holds this tree; this file is its description.*

## What it adds

An exploration rule: the bracket of "P or Q" is also tried as `[P] + [Q] − [P]·[Q]`, wherever the bracket stands in an
entry. A program that writes a union of conditions with `or` is then also seen as the sum of its parts.

## Why

MARBLE read `[j == i + 1 or j == i - 1]` as two families of shifts with range tests, and had only the entry-by-entry
fallback for the same neighbours on a ring. With the rule:

| Program | Size | Before | After |
|---|---|---|---|
| `path_neighbours.mb` | n = 3 | α 2, T 168, 25 qubits | α 2, T 64, 13 qubits |
| `path_neighbours.mb` | n = 100 | α 2, T 6,764, 607 qubits | α 2, T 2,392, 304 qubits |
| `ring_neighbours.mb` | n = 3 | α 8, not efficient (per-value loader) | α 2, T 16, 6 qubits, efficient |
| `ring_neighbours.mb` | n = 100 | α 2^100, no circuit written | α 2, T 792, 200 qubits, efficient |

"Before" is the same build with `--without-rule 'or split'`.

## Files

| File | Change |
|---|---|
| `proofs/Marble/Rules/Exploration/OrSplit.lean` | new: the rule's statement and its soundness proof |
| `proofs/Marble/Rules/All.lean`, `proofs/Marble/Axioms.lean` | the rule listed; one more case; its axioms audited |
| `compiler/lib/Saturate/Rules/OrSplit.h` | new: the rule |
| `compiler/lib/Saturate/ExplorationRules.h` | one include, one name, after `BracketComplement` |
| `frontend/marble_quantum/trace.py` | its one-sentence description and example, at the same place in the list |
| `compiler/unittests/OrSplitTest.cpp` | new: its right side in context, what it leaves alone, the path and the ring end to end |
| `compiler/unittests/CMakeLists.txt` | the test file listed |
| `compiler/unittests/ExplorationClosureTest.cpp` | its family of growing programs (k brackets of `or`) |

The edits to the compiler's existing files are in [`edits.diff`](edits.diff).

## For the reviewer

- It is an exploration rule: it only adds alternatives, so no existing result can get worse.
- Its side condition leaves an `or` with an `or` inside alone. Splitting k conditions by inclusion–exclusion writes
  2^k terms; the growth family in `ExplorationClosureTest.cpp` is the test that holds the rule to linear growth.
- The pattern matches a value however it is written: the De Morgan spelling `not (not a and not b)` and the complement
  `1 - [not a and not b]` are tested too.

## Checks run

- [ ] `scripts/check.sh --final` in `proofs/` (no `sorry`, only Lean's three standard axioms)
- [ ] `ninja -C build/dev`
- [ ] `marble_compile_tests --gtest_filter='OrSplit*:*ExplorationClosure*'` (27 tests)
- [ ] `.venv/bin/python tools/check_rule_declarations.py --header`
- [ ] `.venv/bin/python -m pytest -q tests/test_trace.py tests/test_without_rule.py tests/test_rule_declarations_lint.py`
- [ ] `tools/check.sh --quick`
