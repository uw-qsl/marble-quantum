# Adding an exploration rule, 2: shift interval

This second rule has what [or split](../01_or_split/README.md) did not need: placeholders that must, or must not, read
an index, and a side condition that MARBLE has to prove. Read or split first; the steps are the same.

This folder is the finished example (`ShiftInterval.lean`, `ShiftInterval.h`, `ShiftIntervalTest.cpp`, one program).
MARBLE's build compiles and tests it where it is (`marble_tutorial_tests`). [`edits.diff`](edits.diff) holds every
edit to the compiler's existing files, and [`PULL_REQUEST.md`](PULL_REQUEST.md) is the same change as a pull request.

## The problem

A particle hops around a ring, with a square well on a quarter of it ([`ring_with_well.mb`](ring_with_well.mb)):

```text
# A particle hopping on a ring of N = 2^n points, with a square well of depth v on the second quarter of the ring:
# the points whose top two bits are 01, that is, whose value shifted right by n - 2 bits is 1.
param n >= 2
const v
[| [j == (i + 1) mod 2^n] + [i == (j + 1) mod 2^n] - v * [i == j] * [i >> (n - 2) == 1] | i, j : Qubits n |]
```

`i >> k` is i shifted right by k bits, so `[i >> (n - 2) == 1]` holds where the top two bits of i are 01. MARBLE
builds the hopping efficiently, but it loads the well's diagonal one value at a time: its rotations grow with N.

## The idea

For whole numbers e and c, and k ≥ 0:

[e >> k = c] = [c·2^k ≤ e]·[e < (c + 1)·2^k]

For example, `[i >> 2 == 1]` holds for i = 4, 5, 6, 7: the interval 4 ≤ i < 8. A diagonal that tests an interval is
one MARBLE builds with a comparison or two. The rule's name in the trace: **shift interval**.

## 1. Prove it

[`ShiftInterval.lean`](ShiftInterval.lean), with the theorem `Marble.Rules.ShiftInterval.sound`. Its side condition is
k ≥ 0 at every entry (a negative shift moves the bits the other way). Listed and checked as for or split.

## 2. Write it

One header in `compiler/lib/Saturate/Rules/` ([`ShiftInterval.h`](ShiftInterval.h)):

```cpp
#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

struct ShiftInterval : Rule<"shift interval"> {
  Matched<Index> value{reads(any_index)};
  Matched<Index> shift{does_not_read(any_index)};
  Matched<Index> quotient{does_not_read(any_index)};

  const Formula selected = bracket((value >> shift) == quotient);
  Matched<Formula> entry{contains_exactly_one(selected)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Formula scale = power(2, shift);
    return entry_comprehension(
        substitute(entry, selected, bracket(quotient * scale <= value) * bracket(value < (quotient + 1) * scale)));
  }
  [[nodiscard]] Condition when() const { return shift >= 0; }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::ShiftInterval;
} // namespace marble::saturate::exploration
```

- `value{reads(any_index)}`: the shifted value must read a row, column or sum index. A bracket that reads none is a
  constant, and there is nothing to gain.
- `shift` and `quotient` are `Matched<Index>`: whole numbers only, which the identity needs (at i = 1, `i >> 1` is 0,
  but the interval for c = 1/2 would hold). They may read a parameter, as `n - 2` does, but no index.
- `when()` returns the side condition, `shift >= 0`. MARBLE applies the rule only where it can prove the condition at
  every size the program allows: `n - 2` is at least 0 because the program says `param n >= 2`.
- `rhs()` is plain C++: it names 2^shift once, and comparisons of formulas are C++ comparisons.

## 3. Register and describe it

As for or split: one include and one name, and its description at the same place.

```diff
--- a/compiler/lib/Saturate/ExplorationRules.h
+++ b/compiler/lib/Saturate/ExplorationRules.h
@@ -19,4 +19,5 @@
 #include "Saturate/Rules/OrderSplit.h"
 #include "Saturate/Rules/PhaseExtraction.h"
+#include "Saturate/Rules/ShiftInterval.h"
 #include "Saturate/Rules/Windows.h"
 
@@ -34,5 +35,5 @@ using ComprehensionExplorationRules =
 
 using ExplorationRules =
-    RuleList<exploration::BracketComplement,
+    RuleList<exploration::BracketComplement, exploration::ShiftInterval,
              WithReading<exploration::BracketSigns, &normalize::Queries::enableComparisonSigns>, exploration::Windows,
              exploration::EarlySplit, ComprehensionExplorationRules, exploration::OrderSplit,
```

```diff
--- a/frontend/marble_quantum/trace.py
+++ b/frontend/marble_quantum/trace.py
@@ -62,4 +62,6 @@ EXPLORATION_RULES = {
     'bracket complement': ('An entry with one bracket factor [c] other than an equality is also tried as the rest minus [not c] times the rest.',
                            '[i != j] is also tried as 1 - [i == j], the all-ones matrix minus the identity.'),
+    'shift interval': ('Equality of e >> k to a whole number is also tried as a test that e lies in an interval.',
+                       '[i >> 2 = 1] is also tried as [4 ≤ i]·[i < 8], the values 4 to 7.'),
     'bracket signs': ('A comparison of two values that are each 0 or 1 is also tried written with signs.',
                       '[parity(i) = parity(j)] is also tried as (1 + (−1)^parity(i)·(−1)^parity(j))/2.'),
```

## 4. Test it

As for or split: its unit test [`ShiftIntervalTest.cpp`](ShiftIntervalTest.cpp), listed in
`compiler/unittests/CMakeLists.txt`, and its family of growing programs (a sum of k wells) in
`compiler/unittests/ExplorationClosureTest.cpp`.

```bash
ninja -C build/dev
build/dev/compiler/unittests/marble_compile_tests --gtest_filter='ShiftInterval*:*ExplorationClosure*'
tools/check.sh --quick
```

## What it changes

At v = 2; `--without-rule 'shift interval'` gives the "before" from the same build.

| Size | Before | After |
|---|---|---|
| n = 3 | α 4, T 56, 22 rotations, 9 qubits, not efficient | α 4, T 56, 6 rotations, 13 qubits |
| n = 100 | α 4, about 5·10^30 T gates and 2.5·10^30 rotations, not efficient | α 4, T 832, 6 rotations, 204 qubits |

The well is now `diagonal⟨interval⟩`, a comparison of i with the quarter's two ends, and the whole circuit is
efficient: its size grows with n, not with N = 2^n.
