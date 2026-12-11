# Add the construction "reflection"

*A sample pull request: the change of [this walk-through](README.md) as it is sent. It is opened against `main` as a
real pull request once `main` holds this tree; this file is its description.*

## What it adds

A construction for c·(I − 2·u·uᵀ), any nonzero multiple of the reflection about the uniform vector u on n qubits:
Hadamard and X gates around one Z gate under n − 1 controls, and a phase, at α = |c|.

## Why

MARBLE built `2 / 2^n - [i == j]` as a sum of a rank-one matrix and the identity, at α = 3. The matrix is unitary:

| Size | Before | After |
|---|---|---|
| n = 3 | α 3, T 24, 2 rotations, 8 qubits | α 1, T 4, no rotation, 4 qubits |
| n = 100 | α 3, T 800, 2 rotations, 202 qubits | α 1, T 392, no rotation, 198 qubits |

"Before" is the same compiler without the construction.

## Files

| File | Change |
|---|---|
| `compiler/lib/Construct/Reflection.h` | new: the construction |
| `compiler/lib/Construct/Catalogue.cpp` | one include, one name at the end of the list |
| `frontend/marble_quantum/trace.py` | the family's one-sentence description and example |
| `compiler/unittests/ReflectionTest.cpp` | new: four spellings and scales simulated at N = 2 to 16; the identity comparison inside `or`, `not`, `if` and `and`; the headline at 2^40 rows, and a near miss that is not a reflection |
| `compiler/unittests/CMakeLists.txt` | the test file listed |
| `compiler/unittests/RuleSubjects.cpp` | one sample entry, the reflection on 4 points, for the build's check of every registered construction |

The edits to the compiler's existing files are in [`edits.diff`](edits.diff).

## For the reviewer

- The pattern takes any entry; the condition decides. Each part of it is proved at every size the program allows:
  the two values read no index, the coefficient is not 0, and the off-diagonal value is −2/N times the coefficient.
  `[i == j] - 1 / 2^n` fails the last part and is left alone (tested).
- The entry is read by value, by substituting for the bracket `[row == column]`. So `2 / 2^n - [i == j]`,
  `3 * [i == j] - 6 / 2^n` and `im * ([i == j] - 2 / 2^n)` are all taken, each with its own α and phase.
- No count is written by hand: the cost of the Z gate under n − 1 controls, and its temporary qubit, come from the
  circuit, and every compile checks the written circuit against them.

## Checks run

- [ ] `ninja -C build/dev`
- [ ] `marble_compile_tests --gtest_filter='Reflection*'` (3 tests)
- [ ] `.venv/bin/python -m pytest -q tests/test_trace.py tests/test_generated_variants.py`
- [ ] `tools/check.sh --quick`
