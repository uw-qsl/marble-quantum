# Adding an exploration rule: or split

An *exploration rule* tells MARBLE another way to write a matrix. It only adds alternatives, so it can never make a
result worse; MARBLE then picks the cheapest circuit among all the forms. This walk-through adds one, from the idea to
the tests.

This folder is the finished example (`OrSplit.lean`, `OrSplit.h`, `OrSplitTest.cpp`, two programs). MARBLE's build
compiles and tests it where it is (`marble_tutorial_tests`). [`edits.diff`](edits.diff) holds every edit to the
compiler's existing files, and [`PULL_REQUEST.md`](PULL_REQUEST.md) is the same change as a pull request.

## The problem

The neighbours on a path, written with `or` ([`path_neighbours.mb`](path_neighbours.mb)):

```text
# The neighbours on a path of N = 2^n points: the entry is 1 where i and j are next to each other, 0 elsewhere.
param n
[| [j == i + 1 or j == i - 1] | i, j : Qubits n |]
```

MARBLE reads the `or` as two families of shifts, each with a range test: at n = 3, 168 T gates on 25 qubits. But the
matrix is just one shift up plus one shift down.

## The idea

[P or Q] = [P] + [Q] − [P]·[Q]

Here at most one of the two conditions holds at any entry, so the product is 0 and the bracket is the sum of two
shifts. The rule's name is what users read in the trace: **or split**.

## 1. Prove it

Every rule is proved in Lean first. One file a rule, named after it, in `proofs/Marble/Rules/Exploration/`: here
[`OrSplit.lean`](OrSplit.lean), with the theorem `Marble.Rules.OrSplit.sound`. List it in
`proofs/Marble/Rules/All.lean` and `proofs/Marble/Axioms.lean`, then run `scripts/check.sh --final` in `proofs/`.

## 2. Write it

One header in `compiler/lib/Saturate/Rules/` ([`OrSplit.h`](OrSplit.h)):

```cpp
#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

struct OrSplit : Rule<"or split"> {
  Matched<Condition> first;
  Matched<Condition> second;

  const Formula selected = bracket(first || second);
  Matched<Formula> entry{contains_exactly_one(selected)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(
        substitute(entry, selected, bracket(first) + bracket(second) - bracket(first) * bracket(second)));
  }
  // An or inside either condition is left as it is: splitting k conditions this way writes 2^k terms.
  [[nodiscard]] Condition when() const {
    const Formula anOr = bracket(Condition{} || Condition{});
    return !contains(bracket(first), anOr) && !contains(bracket(second), anOr);
  }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::OrSplit;
} // namespace marble::saturate::exploration
```

- `Matched<...>` members are placeholders; matching the left side gives them their values.
- `entry` must hold exactly one bracket of an `or`; `lhs()` matches the matrix with that entry.
- `rhs()` puts `[first] + [second] - [first]·[second]` where the bracket stood.
- `when()` leaves an `or` inside an `or` alone: splitting k conditions this way writes 2^k terms.

## 3. Register it

One include and one name in `compiler/lib/Saturate/ExplorationRules.h`, in the order exploration runs the rules:

```diff
--- a/compiler/lib/Saturate/ExplorationRules.h
+++ b/compiler/lib/Saturate/ExplorationRules.h
@@ -17,4 +17,5 @@
 #include "Saturate/Rules/Merging.h"
 #include "Saturate/Rules/Offsets.h"
+#include "Saturate/Rules/OrSplit.h"
 #include "Saturate/Rules/OrderSplit.h"
 #include "Saturate/Rules/PhaseExtraction.h"
@@ -34,5 +35,5 @@ using ComprehensionExplorationRules =
 
 using ExplorationRules =
-    RuleList<exploration::BracketComplement,
+    RuleList<exploration::BracketComplement, exploration::OrSplit,
              WithReading<exploration::BracketSigns, &normalize::Queries::enableComparisonSigns>, exploration::Windows,
              exploration::EarlySplit, ComprehensionExplorationRules, exploration::OrderSplit,
```

## 4. Describe it

One sentence and a tiny example for the trace, at the same place in `frontend/marble_quantum/trace.py`:

```diff
--- a/frontend/marble_quantum/trace.py
+++ b/frontend/marble_quantum/trace.py
@@ -62,4 +62,7 @@ EXPLORATION_RULES = {
     'bracket complement': ('An entry with one bracket factor [c] other than an equality is also tried as the rest minus [not c] times the rest.',
                            '[i != j] is also tried as 1 - [i == j], the all-ones matrix minus the identity.'),
+    'or split': ('A bracket of "c or d" is also tried as [c] + [d] − [c]·[d], one term for each condition.',
+                 '[j = i + 1 or j = i − 1] is also tried as [j = i + 1] + [j = i − 1], two shifts (their product '
+                 'is 0).'),
     'bracket signs': ('A comparison of two values that are each 0 or 1 is also tried written with signs.',
                       '[parity(i) = parity(j)] is also tried as (1 + (−1)^parity(i)·(−1)^parity(j))/2.'),
```

## 5. Test it

- Naming the rule in the list already enrolls it in the property tests every rule gets.
- Its own unit test is one file, [`OrSplitTest.cpp`](OrSplitTest.cpp), listed in `compiler/unittests/CMakeLists.txt`.
- Its family of growing programs goes in `compiler/unittests/ExplorationClosureTest.cpp`, which holds every
  exploration rule to linear growth.

```bash
ninja -C build/dev
build/dev/compiler/unittests/marble_compile_tests --gtest_filter='OrSplit*:*ExplorationClosure*'
tools/check.sh --quick
```

## What it changes

`--without-rule 'or split'` gives the "before" from the same build.

| Program | Size | Before | After |
|---|---|---|---|
| path | n = 3 | α 2, T 168, 25 qubits | α 2, T 64, 13 qubits |
| path | n = 100 | α 2, T 6,764, 607 qubits | α 2, T 2,392, 304 qubits |
| ring | n = 3 | α 8, not efficient (entry by entry) | α 2, T 16, 6 qubits |
| ring | n = 100 | α 2^100, too large to write | α 2, T 792, 200 qubits |

The ring ([`ring_neighbours.mb`](ring_neighbours.mb)) had no efficient circuit at all; with the rule it is two cyclic
shifts at α = 2, the best possible.
