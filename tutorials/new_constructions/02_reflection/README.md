# Adding a construction, 2: reflection

This second construction has what [shifted xor](../01_shifted_xor/README.md) did not need: a pattern that takes any
entry and decides in its condition, a gate under many controls, and a phase. Read shifted xor first; the steps are
the same.

This folder is the finished example (`Reflection.h`, `ReflectionTest.cpp`, one program). MARBLE's build compiles and
tests it where it is (`marble_tutorial_tests`). [`edits.diff`](edits.diff) holds every edit to the compiler's existing
files, and [`PULL_REQUEST.md`](PULL_REQUEST.md) is the same change as a pull request.

## The problem

The reflection about the uniform vector u, the step at the heart of Grover's search
([`uniform_reflection.mb`](uniform_reflection.mb)):

```text
# The reflection about the uniform vector u = (1, ..., 1)/sqrt(N), N = 2^n: 2·u·uᵀ − I, whose entry is 2/N − 1 on
# the diagonal and 2/N everywhere else.
param n >= 1
[| 2 / 2^n - [i == j] | i, j : Qubits n |]
```

It is unitary, so α = 1 is possible. MARBLE builds it as a sum of two pieces, 2·u·uᵀ and −I, at α = 2 + 1 = 3.

## The idea

2·u·uᵀ − I = H^⊗n · (2·|0⟩⟨0| − I) · H^⊗n

Hadamard gates turn u into the all-zero state, and the middle factor changes the sign of every state but that one:
X gates around one Z gate controlled by all the other qubits, and a global phase of π. The same circuit with another
phase gives any multiple c·(I − 2·u·uᵀ), at α = |c|.

## 1. Write it

One header in `compiler/lib/Construct/` ([`Reflection.h`](Reflection.h)):

```cpp
#pragma once

#include "Construct/Declaration.h"

namespace marble::declaration {

// A reflection about the uniform vector, scaled by the difference between diagonal and off-diagonal entries.
struct Reflection : Construction<{.family = "reflection", .name = "uniform"}> {
  Matched<Formula> entry;
  const Formula diagonal = bracket(row == column);

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  struct Prepared {
    Formula coefficient;
  };

  [[nodiscard]] Accepted<Prepared> when() const {
    const Formula offDiagonal = substitute(entry, diagonal, bracket(Condition(false)));
    const Formula onDiagonal = substitute(entry, diagonal, bracket(Condition(true)));
    const Formula coefficient = onDiagonal - offDiagonal;
    return accept_if(row.axes().size() == 1 && row.range() == column.range() && is_power_of_two(row.range().size()) &&
                         row.range().size() > 1 && does_not_read(offDiagonal, any_index) &&
                         does_not_read(onDiagonal, any_index) && coefficient != 0 &&
                         offDiagonal * row.range().size() == -2 * coefficient,
                     Prepared{.coefficient = coefficient});
  }
  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.coefficient); }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits data = column.qubits();
    const Index highest = data.width() - 1;
    return sequence(h(data), x(data), controlled_by(data.lowest(highest), z(data[highest])), x(data), h(data),
                    phase(arg(prepared.coefficient)));
  }
};

} // namespace marble::declaration
```

- `lhs()` matches any entry: what makes a matrix a reflection is a relation between its values, which `when()` checks.
- `substitute(entry, diagonal, ...)` reads the entry off the diagonal and on it, by putting 0 and then 1 for the
  bracket `[row == column]`.
- The condition: both values read no index, they differ (by the `coefficient`), and the off-diagonal value times N is
  −2 times the coefficient. MARBLE proves each part, at every size the program allows, or the construction does not
  apply.
- `subnormalization()` is |coefficient|.
- `controlled_by(data.lowest(highest), z(data[highest]))` is a Z gate under n − 1 controls. MARBLE chooses how to
  build it and counts its T gates and any temporary qubit.
- `phase(arg(coefficient))` is the sign, or the complex phase, of the coefficient.

## 2. Register and describe it

As for shifted xor: one include and one name in the catalogue, and the family's description.

```diff
--- a/compiler/lib/Construct/Catalogue.cpp
+++ b/compiler/lib/Construct/Catalogue.cpp
@@ -24,4 +24,5 @@
 #include "Construct/PhasesConstruction.h"
 #include "Construct/PredicateDiagonal.h"
+#include "Construct/Reflection.h"
 #include "Construct/RegisterDiagonal.h"
 #include "Construct/SelectedMonomialConstructions.h"
@@ -79,5 +80,6 @@ std::vector<const Construction *> catalogue() {
       walshHadamard,
       &declaration::constructionFor<marble::declaration::BitProduct>(),
-      &declaration::constructionFor<marble::declaration::Dense>()};
+      &declaration::constructionFor<marble::declaration::Dense>(),
+      &declaration::constructionFor<marble::declaration::Reflection>()};
   llvm::append_range(ordered, additionalConstructions());
   return ordered;
```

```diff
--- a/frontend/marble_quantum/trace.py
+++ b/frontend/marble_quantum/trace.py
@@ -98,4 +98,6 @@ CONSTRUCTIONS = {
                     'value.', '[[1, 1], [1, 1]] is 2 times the projector onto (1, 1)/√2.'),
     'rank one': ('A matrix u·vᵀ, built from a state for u and a state for v.', '[[1, 1], [1, 1]] is (1, 1)·(1, 1)ᵀ.'),
+    'reflection': ('A multiple of the reflection about the uniform vector, 2·u·uᵀ − I, built from Hadamard gates '
+                   'around one sign flip.', 'on 2 points it is [[0, 1], [1, 0]], the X gate.'),
     'fused sum': ('A sum of tensor products sharing structure, built together instead of term by term.',
                   'X ⊗ X + Y ⊗ Y as one block instead of two.'),
```

## 3. Test it

By simulation, as for shifted xor: [`ReflectionTest.cpp`](ReflectionTest.cpp), listed in
`compiler/unittests/CMakeLists.txt`, checks four spellings and scales (a complex one too) at N = 2 to 16, and that
the same entry with another constant is not taken for a reflection.

And the sample entry for the build's own check of every registered construction: the reflection on 4 points.

```diff
--- a/compiler/unittests/RuleSubjects.cpp
+++ b/compiler/unittests/RuleSubjects.cpp
@@ -423,4 +423,5 @@ std::optional<std::vector<TermId>> adversarialEntryTerms(Build &build, MatrixTyp
            "[$column == 3 - $row]",
            "[$row == ($column xor ($column >> 1))]",
+           "[$row == $column] - 2 / 4",
            "(-1)^parity($row & $column)",
            "(-1)^parity($column & $row)",
```

```bash
ninja -C build/dev
build/dev/compiler/unittests/marble_compile_tests --gtest_filter='Reflection*'
tools/check.sh --quick
```

## What it changes

| Size | Before | After |
|---|---|---|
| n = 3 | α 3, T 24, 2 rotations, 8 qubits | α 1, T 4, no rotation, 4 qubits |
| n = 100 | α 3, T 800, 2 rotations, 202 qubits | α 1, T 392, no rotation, 198 qubits |

α = 1 is the best possible: the matrix is unitary.
