// --marble-unfold: every case of † and ᵀ, pushed down to the comprehensions.
// RUN: marble-opt %s --marble-unfold --split-input-file --mlir-print-local-scope | FileCheck %s

// A comprehension's adjoint: its binders swapped, its body conjugated (conj pushed to the leaves), its type the
// transpose's.
// CHECK-LABEL: marble.program "N >= 1, M >= 1"
// CHECK-NEXT: %[[C:.*]] = marble.comp "y", "x" (<"$x + -im * $y">) : <["M"], ["N"]>
// CHECK-NEXT: marble.return %[[C]]
marble.program "N >= 1, M >= 1" {
  %0 = marble.comp "x", "y" (#marble.scalar<"$x + im * $y">) : !marble.matrix<["N"], ["M"]>
  %1 = marble.adjoint %0 : !marble.matrix<["N"], ["M"]> -> !marble.matrix<["M"], ["N"]>
  marble.return %1 : !marble.matrix<["M"], ["N"]>
}

// -----

// A comprehension's transpose: its binders swapped, its body as it is.
// CHECK-LABEL: marble.program "N >= 2"
// CHECK-NEXT: %[[C:.*]] = marble.comp "y", "x" (<"$x + 2 * $y">) : <["3"], ["N"]>
// CHECK-NEXT: marble.return %[[C]]
marble.program "N >= 2" {
  %0 = marble.comp "x", "y" (#marble.scalar<"$x + 2 * $y">) : !marble.matrix<["N"], ["3"]>
  %1 = marble.transpose %0 : !marble.matrix<["N"], ["3"]> -> !marble.matrix<["3"], ["N"]>
  marble.return %1 : !marble.matrix<["3"], ["N"]>
}

// -----

// + term by term, and an operand used twice swapped once.
// CHECK-LABEL: marble.program "N >= 3"
// CHECK-DAG: %[[A:.*]] = marble.comp "j", "i" (<"$i">)
// CHECK-DAG: %[[B:.*]] = marble.comp "j", "i" (<"$j">)
// CHECK: marble.add %[[A]], %[[B]], %[[A]] :
// CHECK-NOT: marble.transpose
marble.program "N >= 3" {
  %0 = marble.comp "i", "j" (#marble.scalar<"$i">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.comp "i", "j" (#marble.scalar<"$j">) : !marble.matrix<["N"], ["N"]>
  %2 = marble.add %0, %1, %0 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  %3 = marble.transpose %2 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  marble.return %3 : !marble.matrix<["N"], ["N"]>
}

// -----

// @ in reverse order: (A @ B)† = B† @ A†.
// CHECK-LABEL: marble.program "N >= 4"
// CHECK-DAG: %[[A:.*]] = marble.comp "y", "x" ({{.*}}) : <["2"], ["N"]>
// CHECK-DAG: %[[B:.*]] = marble.comp "y", "x" ({{.*}}) : <["3"], ["2"]>
// CHECK: marble.matmul %[[B]], %[[A]] : (!marble.matrix<["3"], ["2"]>, !marble.matrix<["2"], ["N"]>) -> !marble.matrix<["3"], ["N"]>
marble.program "N >= 4" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["2"]>
  %1 = marble.comp "x", "y" (#marble.scalar<"2">) : !marble.matrix<["2"], ["3"]>
  %2 = marble.matmul %0, %1 : (!marble.matrix<["N"], ["2"]>, !marble.matrix<["2"], ["3"]>) -> !marble.matrix<["N"], ["3"]>
  %3 = marble.adjoint %2 : !marble.matrix<["N"], ["3"]> -> !marble.matrix<["3"], ["N"]>
  marble.return %3 : !marble.matrix<["3"], ["N"]>
}

// -----

// ⊗ factor by factor, in order.
// CHECK-LABEL: marble.program "N >= 5"
// CHECK-DAG: %[[A:.*]] = marble.comp "y", "x" ({{.*}}) : <["2"], ["N"]>
// CHECK-DAG: %[[B:.*]] = marble.comp "y", "x" ({{.*}}) : <["3"], ["4"]>
// CHECK: marble.kron %[[A]], %[[B]] : {{.*}} -> !marble.matrix<["2", "3"], ["N", "4"]>
marble.program "N >= 5" {
  %0 = marble.comp "x", "y" (#marble.scalar<"$x">) : !marble.matrix<["N"], ["2"]>
  %1 = marble.comp "x", "y" (#marble.scalar<"$y">) : !marble.matrix<["4"], ["3"]>
  %2 = marble.kron %0, %1 : (!marble.matrix<["N"], ["2"]>, !marble.matrix<["4"], ["3"]>) -> !marble.matrix<["N", "4"], ["2", "3"]>
  %3 = marble.transpose %2 : !marble.matrix<["N", "4"], ["2", "3"]> -> !marble.matrix<["2", "3"], ["N", "4"]>
  marble.return %3 : !marble.matrix<["2", "3"], ["N", "4"]>
}

// -----

// Σ into its body, kept a sum.
// CHECK-LABEL: marble.program "N >= 6"
// CHECK: marble.sum "k" : !marble.shape<["N"]> {
// CHECK-NEXT: %[[C:.*]] = marble.comp "y", "x" ({{.*}}) : <["2"], ["N"]>
// CHECK-NEXT: marble.yield %[[C]]
// CHECK-NEXT: } : <["2"], ["N"]>
// CHECK-NOT: marble.adjoint
marble.program "N >= 6" {
  %0 = marble.sum "k" : !marble.shape<["N"]> {
    %1 = marble.comp "x", "y" (#marble.scalar<"[$x == $k] * im">) : !marble.matrix<["N"], ["2"]>
    marble.yield %1 : !marble.matrix<["N"], ["2"]>
  } : !marble.matrix<["N"], ["2"]>
  %2 = marble.adjoint %0 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
  marble.return %2 : !marble.matrix<["2"], ["N"]>
}

// -----

// ⊕ into its body, kept by name: the block diagonal of the bodies' adjoints.
// CHECK-LABEL: marble.program "N >= 7"
// CHECK: marble.dsum "t" : !marble.shape<["3"]> {
// CHECK-NEXT: %[[C:.*]] = marble.comp "y", "x" ({{.*}}) : <["2"], ["N"]>
// CHECK-NEXT: marble.yield %[[C]]
// CHECK-NEXT: } : <["3", "2"], ["3", "N"]>
marble.program "N >= 7" {
  %0 = marble.dsum "t" : !marble.shape<["3"]> {
    %1 = marble.comp "x", "y" (#marble.scalar<"$t">) : !marble.matrix<["N"], ["2"]>
    marble.yield %1 : !marble.matrix<["N"], ["2"]>
  } : !marble.matrix<["3", "N"], ["3", "2"]>
  %2 = marble.adjoint %0 : !marble.matrix<["3", "N"], ["3", "2"]> -> !marble.matrix<["3", "2"], ["3", "N"]>
  marble.return %2 : !marble.matrix<["3", "2"], ["3", "N"]>
}

// -----

// Scale kept by name: (s · M)† = conj s · M†, and (s · M)ᵀ = s · Mᵀ.
// CHECK-LABEL: marble.program "N >= 8"
// CHECK-DAG: marble.scale (<"-im">) %{{.*}} : <["2"], ["N"]>
// CHECK-DAG: marble.scale (<"im">) %{{.*}} : <["2"], ["N"]>
marble.program "N >= 8" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["2"]>
  %1 = marble.scale (#marble.scalar<"im">) %0 : !marble.matrix<["N"], ["2"]>
  %2 = marble.adjoint %1 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
  %3 = marble.transpose %1 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
  %4 = marble.add %2, %3 : (!marble.matrix<["2"], ["N"]>, !marble.matrix<["2"], ["N"]>) -> !marble.matrix<["2"], ["N"]>
  marble.return %4 : !marble.matrix<["2"], ["N"]>
}

// -----

// M†† and Mᵀᵀ are M; Mᵀ† pushes the transpose first: ⟦s | x, y⟧ᵀ† = ⟦conj s | x, y⟧.
// CHECK-LABEL: marble.program "N >= 9"
// CHECK-NEXT: %[[S:.*]] = marble.sum
// CHECK: %[[C:.*]] = marble.comp "x", "y" (<"$x * -im">) : <["N"], ["N"]>
// CHECK: marble.add %[[S]], %[[S]], %[[C]]
// CHECK-NOT: marble.adjoint
// CHECK-NOT: marble.transpose
marble.program "N >= 9" {
  %0 = marble.sum "k" : !marble.shape<["2"]> {
    %1 = marble.comp "x", "y" (#marble.scalar<"$k">) : !marble.matrix<["N"], ["N"]>
    marble.yield %1 : !marble.matrix<["N"], ["N"]>
  } : !marble.matrix<["N"], ["N"]>
  %2 = marble.adjoint %0 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %3 = marble.adjoint %2 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %4 = marble.transpose %0 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %5 = marble.transpose %4 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %6 = marble.comp "x", "y" (#marble.scalar<"$x * im">) : !marble.matrix<["N"], ["N"]>
  %7 = marble.transpose %6 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %8 = marble.adjoint %7 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %9 = marble.add %3, %5, %8 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %9 : !marble.matrix<["N"], ["N"]>
}

// -----

// Flattened after pushing: an add pushed into is merged into the add that uses it only; a shared one is not.
// CHECK-LABEL: marble.program "N >= 10"
// CHECK: %[[P:.*]] = marble.add %{{.*}}, %{{.*}} :
// CHECK: marble.add %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} :
marble.program "N >= 10" {
  %0 = marble.comp "x", "y" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.comp "x", "y" (#marble.scalar<"2">) : !marble.matrix<["N"], ["N"]>
  %2 = marble.comp "x", "y" (#marble.scalar<"3">) : !marble.matrix<["N"], ["N"]>
  %3 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  %4 = marble.add %3, %2 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  %5 = marble.matmul %3, %4 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  %6 = marble.adjoint %4 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  %7 = marble.add %6, %5 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  marble.return %7 : !marble.matrix<["N"], ["N"]>
}

// -----

// A value used twice keeps one swap: X1 = X0 + 2 X0, so X1ᵀ = X0ᵀ + 2 X0ᵀ with one transposed comprehension
// (pushing each swap where it stood built a swap of X0 for each user, 2^k for k such levels).
// CHECK-LABEL: marble.program "N >= 4"
// CHECK: %[[T:.*]] = marble.comp "j", "i" (<"$i + $j">)
// CHECK-NOT: marble.comp
// CHECK: %[[S:.*]] = marble.scale (<"2">) %[[T]]
// CHECK-NOT: marble.comp
// CHECK: marble.add %[[T]], %[[S]]
marble.program "N >= 4" {
  %0 = marble.comp "i", "j" (#marble.scalar<"$i + $j">) : !marble.matrix<["N"], ["N"]>
  %1 = marble.scale (#marble.scalar<"2">) %0 : !marble.matrix<["N"], ["N"]>
  %2 = marble.add %0, %1 : (!marble.matrix<["N"], ["N"]>, !marble.matrix<["N"], ["N"]>) -> !marble.matrix<["N"], ["N"]>
  %3 = marble.transpose %2 : !marble.matrix<["N"], ["N"]> -> !marble.matrix<["N"], ["N"]>
  marble.return %3 : !marble.matrix<["N"], ["N"]>
}

// -----

// Swaps that cancel along a chain, Aᵀ†† and the sum's (Σ (Σ A†)ᵀ)ᵀ, leave no swap and no use of an erased one
// (the chain stopped where its kind cancelled, at a swap then erased while used; and a
// sum cloned whole into a swapped sum's body took the swap of a value it did not copy).
// CHECK-LABEL: marble.program "N >= 2"
// CHECK-NOT: marble.adjoint
// CHECK-NOT: marble.transpose
// CHECK: marble.return
marble.program "N >= 2" {
  %0 = marble.comp "i", "j" (#marble.scalar<"$i + im * $j">) : !marble.matrix<["N"], ["2"]>
  %1 = marble.transpose %0 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
  %2 = marble.adjoint %1 : !marble.matrix<["2"], ["N"]> -> !marble.matrix<["N"], ["2"]>
  %3 = marble.adjoint %2 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
  %4 = marble.sum "k" : !marble.shape<["2"]> {
    %5 = marble.comp "i", "j" (#marble.scalar<"$k + $i + im * $j">) : !marble.matrix<["N"], ["2"]>
    %6 = marble.sum "l" : !marble.shape<["2"]> {
      %7 = marble.adjoint %5 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
      marble.yield %7 : !marble.matrix<["2"], ["N"]>
    } : !marble.matrix<["2"], ["N"]>
    %8 = marble.transpose %6 : !marble.matrix<["2"], ["N"]> -> !marble.matrix<["N"], ["2"]>
    marble.yield %8 : !marble.matrix<["N"], ["2"]>
  } : !marble.matrix<["N"], ["2"]>
  %9 = marble.transpose %4 : !marble.matrix<["N"], ["2"]> -> !marble.matrix<["2"], ["N"]>
  %10 = marble.add %3, %9 : (!marble.matrix<["2"], ["N"]>, !marble.matrix<["2"], ["N"]>) -> !marble.matrix<["2"], ["N"]>
  marble.return %10 : !marble.matrix<["2"], ["N"]>
}
