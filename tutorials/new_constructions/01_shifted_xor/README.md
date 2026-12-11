# Adding a construction: shifted xor

A *construction* is a circuit for one kind of matrix: the pattern the matrix must match, a condition, the
subnormalization α, and the circuit. MARBLE counts the circuit's gates and qubits, writes it, and offers it beside
every other way it has to build the same matrix; the cheapest wins. This walk-through adds one, from the idea to
the tests.

This folder is the finished example (`ShiftedXor.h`, `ShiftedXorTest.cpp`, one program). MARBLE's build compiles and
tests it where it is (`marble_tutorial_tests`). [`edits.diff`](edits.diff) holds every edit to the compiler's existing
files, and [`PULL_REQUEST.md`](PULL_REQUEST.md) is the same change as a pull request.

## The problem

The Gray code lists the n-bit values so that neighbours differ in one bit: it sends y to y xor (y >> 1)
([`gray_code.mb`](gray_code.mb)):

```text
# The permutation matrix of the Gray code on n bits: it sends the basis vector of each value j to that of
# j xor (j >> 1), the code in which consecutive values differ in one bit.
param n >= 1
[| [i == j xor (j >> 1)] | i, j : Qubits n |]
```

It is a permutation that n − 1 CNOT gates write. MARBLE does not see that: it loads the matrix entry by entry, at
α = 2^n, and has no efficient circuit for it.

## The idea

Bit b of y xor (y >> k) is y_b xor y_(b+k). Going up from bit 0, bit b + k still holds its input value when bit b is
written, so one CNOT gate a bit does it in place: no T gate, no extra qubit, and α = 1, as for any permutation.

## 1. Write it

One header in `compiler/lib/Construct/` ([`ShiftedXor.h`](ShiftedXor.h)):

```cpp
#pragma once

#include "Construct/Declaration.h"

namespace marble::declaration {

// Bit k is XORed with the still unchanged bit k + shift. The transpose runs those CNOTs in reverse.
struct ShiftedXor : Construction<{.family = "shifted xor", .name = "shifted xor"}> {
  Matched<Index> shift{does_not_read(any_index)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(bracket(row == (column ^ (column >> shift)))); }
  struct Prepared {
    Index distance;
  };

  [[nodiscard]] Accepted<Prepared> when() const {
    return accept_if(row.axes().size() == 1 && row.range() == column.range() && is_power_of_two(row.range().size()) &&
                         shift >= 1,
                     Prepared{.distance = shift});
  }
  [[nodiscard]] RealizationDescription realization(const Prepared &prepared) const {
    return {.before = "y ⊕ (y >> ", .value = prepared.distance, .after = ")"};
  }
  [[nodiscard]] Formula subnormalization(const Prepared &) const { return 1; }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = column.qubits();
    return repeat(Range(data.width() - prepared.distance),
                  [&](Index bit) { return controlled_by(data[bit + prepared.distance], x(data[bit])); });
  }
};

} // namespace marble::declaration
```

- `Construction<{.family = ..., .name = ...}>` gives the names the report prints.
- `lhs()` is the matrix it builds, as its entry: `[row == column xor (column >> shift)]`. `row` and `column` are the
  matrix's two indices; `shift` is a placeholder that matching fills in.
- `when()` says what must hold: one register on each side, of the same power-of-two size, and a shift of at least 1.
  `accept_if` hands on the values in `Prepared` only where MARBLE proves the condition.
- `realization()` is how the report words this use of it: `y ⊕ (y >> 1)`.
- `subnormalization()` is α.
- `circuit()` is the circuit, written once. From it MARBLE counts T gates, rotations and qubits, writes the OpenQASM
  files, and derives the inverse, which builds the transposed matrix.

## 2. Register and describe it

One include and one name in the catalogue, `compiler/lib/Construct/Catalogue.cpp`:

```diff
--- a/compiler/lib/Construct/Catalogue.cpp
+++ b/compiler/lib/Construct/Catalogue.cpp
@@ -26,4 +26,5 @@
 #include "Construct/RegisterDiagonal.h"
 #include "Construct/SelectedMonomialConstructions.h"
+#include "Construct/ShiftedXor.h"
 #include "Construct/SymbolConstruction.h"
 #include "Construct/TableDiagonal.h"
@@ -79,5 +80,6 @@ std::vector<const Construction *> catalogue() {
       walshHadamard,
       &declaration::constructionFor<marble::declaration::BitProduct>(),
-      &declaration::constructionFor<marble::declaration::Dense>()};
+      &declaration::constructionFor<marble::declaration::Dense>(),
+      &declaration::constructionFor<marble::declaration::ShiftedXor>()};
   llvm::append_range(ordered, additionalConstructions());
   return ordered;
```

A new family also gets one sentence and a tiny example for the trace, in `frontend/marble_quantum/trace.py`:

```diff
--- a/frontend/marble_quantum/trace.py
+++ b/frontend/marble_quantum/trace.py
@@ -98,4 +98,6 @@ CONSTRUCTIONS = {
                     'value.', '[[1, 1], [1, 1]] is 2 times the projector onto (1, 1)/√2.'),
     'rank one': ('A matrix u·vᵀ, built from a state for u and a state for v.', '[[1, 1], [1, 1]] is (1, 1)·(1, 1)ᵀ.'),
+    'shifted xor': ('The permutation that xors each value with itself shifted right, built from CNOT gates.',
+                    'y ↦ y xor (y >> 1) on 4 points is the Gray code: 0→0, 1→1, 2→3, 3→2.'),
     'fused sum': ('A sum of tensor products sharing structure, built together instead of term by term.',
                   'X ⊗ X + Y ⊗ Y as one block instead of two.'),
```

## 3. Test it

By simulation: [`ShiftedXorTest.cpp`](ShiftedXorTest.cpp), listed in `compiler/unittests/CMakeLists.txt`, compiles
the program at several sizes and shifts, simulates each circuit and compares it with the permutation written by hand
(`expectEncodesAt`). You do not test that the costs match the circuit: every compile checks the written circuit
against its counts.

The build has a check of its own for every registered construction: it tries each on a list of sample entries and
simulates every circuit it accepts. It needs one sample that yours accepts, in `adversarialEntryTerms`
(`compiler/unittests/RuleSubjects.cpp`), and fails saying so until there is one. MARBLE's list already has the Gray
code, `[$row == ($column xor ($column >> 1))]`; [reflection](../02_reflection/README.md) adds its own.

```bash
ninja -C build/dev
build/dev/compiler/unittests/marble_compile_tests --gtest_filter='ShiftedXor*'
tools/check.sh --quick
```

## What it changes

| Size | Before | After |
|---|---|---|
| n = 3 | α 8, 8 rotations, 7 qubits, not efficient (entry by entry) | α 1, 2 CNOT gates, 3 qubits |
| n = 100 | α 2^100, too large to write | α 1, 99 CNOT gates, 100 qubits |

The circuit MARBLE writes at n = 3:

```text
qubit[3] data;
ctrl @ x data[1], data[0];
ctrl @ x data[2], data[1];
```
