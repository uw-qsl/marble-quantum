# Add the construction "shifted xor"

*A sample pull request: the change of [this walk-through](README.md) as it is sent. It is opened against `main` as a
real pull request once `main` holds this tree; this file is its description.*

## What it adds

A construction for the permutation y ↦ y xor (y >> k), k ≥ 1, on a register of n qubits (the Gray code at k = 1),
and for its transpose: n − k CNOT gates, in place, at α = 1.

## Why

MARBLE had only the entry-by-entry fallback for `[i == j xor (j >> 1)]`: α = 2^n and no efficient circuit. On
`gray_code.mb`:

| Size | Before | After |
|---|---|---|
| n = 3 | α 8, 8 rotations, 7 qubits, not efficient (entry by entry) | α 1, 2 CNOT gates, 3 qubits |
| n = 100 | α 2^100, too large to write | α 1, 99 CNOT gates, 100 qubits |

"Before" is the same compiler without the construction.

## Files

| File | Change |
|---|---|
| `compiler/lib/Construct/ShiftedXor.h` | new: the construction |
| `compiler/lib/Construct/Catalogue.cpp` | one include, one name at the end of the list |
| `frontend/marble_quantum/trace.py` | the family's one-sentence description and example |
| `compiler/unittests/ShiftedXorTest.cpp` | new: both orientations simulated at several sizes and shifts; the headline at 2^40 rows; the shift read by value |
| `compiler/unittests/CMakeLists.txt` | the test file listed |

The build's check of every registered construction needs a sample entry that this one accepts; the list in
`compiler/unittests/RuleSubjects.cpp` already has the Gray code, so this change adds none.

The edits to the compiler's existing files are in [`edits.diff`](edits.diff).

## For the reviewer

- The pattern is exact: only `[row == column xor (column >> shift)]`, with either order of the xor's operands, on one
  full register of a power-of-two size. Everything else is left to the other constructions.
- The condition `shift >= 1` is proved, not assumed, and read by value: `1`, `3 - 2` and `6 div 6` give the same
  circuit (tested).
- A shift at least as large as the register gives an empty circuit, the identity, which is the matrix then.
- No count is written by hand: T, rotations and qubits come from the circuit, and every compile checks the written
  circuit against them.

## Checks run

- [ ] `ninja -C build/dev`
- [ ] `marble_compile_tests --gtest_filter='ShiftedXor*'` (4 tests)
- [ ] `.venv/bin/python -m pytest -q tests/test_trace.py tests/test_generated_variants.py`
- [ ] `tools/check.sh --quick`
