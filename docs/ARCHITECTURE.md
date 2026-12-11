# Architecture

MARBLE has three parts:

- a Python front end that reads a program;
- a C++ compiler on MLIR that finds and writes the circuits;
- `marble_math`, the exact math library both use.

This page follows a program through them. It then shows the two places to extend MARBLE, and the two principles
every stage keeps.

## The pipeline

```
program text
 │  front end              parse, expand, type-check              frontend/marble_quantum/
 ▼
marble dialect (MLIR)                                             compiler/lib/Dialect/
 │  obligations, unfold    conventions checked; † and ᵀ removed   compiler/lib/Transforms/
 │  reduction              reduction rules → reduced form         compiler/lib/Normalize/
 │  exploration            exploration rules → e-graph            compiler/lib/Saturate/
 │  selection              constructions priced → frontier        compiler/lib/Select/, Construct/
 │ ─ ─ ─ ─ ─ ─ ─ ─ ─ at each target size ─ ─ ─ ─ ─ ─ ─ ─ ─
 │  lowering               a headline → circuit dialect           compiler/lib/Lower/
 │  circuit passes         identities that save gates             compiler/lib/Circuit/
 │  writer                 OpenQASM 3                             compiler/lib/Circuit/Qasm*.cpp
 ▼
certification              bounds on σ₁, verdicts                 compiler/lib/Certify/
 ▼
report.json and the .qasm files
```

Everything up to selection works on formulas in the size parameters, once for every size. Lowering, the passes and
the writer run once for each target size. Certification comes last, after the files are written.
`compiler/lib/Compile/Pipeline.cpp` runs the stages in this order. `marble compile --trace` shows a program at each
stage.

### Each stage

**Front end.** It parses the program, expands its definitions, libraries and notation, and type-checks it. Type
checking also finds the program's domain: the sizes it is defined for. The front end also computes the denotation,
the matrix a program means at one size, which the tests use as an independent answer.
In: program text. Out: the typed core term, as marble-dialect text (`marble core` prints it).
Where: `frontend/marble_quantum/` (`syntax/`, `expand/`, `types/`, `semantics/`).
`bindings/` passes the term to C++ through the extension `marble_quantum._native`.

**The IR.** Two MLIR dialects. `marble` holds matrix programs: entry comprehensions, sums, products, Kronecker
products, indexed sums, direct sums, scales, adjoints and transposes. `circuit` holds circuits.
Where: `compiler/include/marble/Dialect/` and `compiler/lib/Dialect/`. In `compiler/tools/`, `marble-opt` runs any
pass alone, and `marblec` compiles marble-dialect text to the same files as `marble compile`.

**Obligations, cut and unfold.** On the program as written, it checks every convention the program can reach, such
as 1/0 = 0. Each one is proved never reached, or it is reported, with the point that reaches it or as undecided. Then,
on a copy, it does two things. It raises each parameter's least value to the least size requested. And it pushes
every adjoint and transpose down to the entry comprehensions.
In and out: marble IR. Where: `compiler/lib/Transforms/` (`Obligations*.cpp`, `Cut.cpp`, `Unfold*.cpp`).

**Reduction** (normalization in the code). It applies the reduction rules in a fixed order until none applies.
In: marble IR. Out: the reduced form (the code's normal form), a combination of pieces, each an entry comprehension a
construction can read (`marble reduce` prints it).
Where: `compiler/lib/Normalize/`. The rules are in `Normalize/Rules/`, their order in `Normalize/ReductionRules.h`.

**Exploration.** It puts the program and its reduced form in one class of an e-graph. Then the exploration rules add
forms equal to those already there, until no rule adds one or a budget stops them.
In: the reduced form. Out: an e-graph of equal forms.
Where: `compiler/lib/Saturate/`. The rules are in `Saturate/Rules/`, with a few shared with reduction in
`Normalize/Rules/`. They are listed in `Saturate/ExplorationRules.h`.

**Selection.** For each class of the e-graph, it keeps the candidates that no other beats in α, T, R and qubits at
every target size. A candidate is one of two things:

- a construction's leaf for a piece;
- a combinator (a product, a Kronecker product, a sum or an indexed sum) over its parts' candidates, its α and costs
  given by a block-encoding identity.

Selection marks a candidate efficient where its gates are proved polylog in the size, and it picks the two headlines.
In: the e-graph. Out: the frontier. Where: `compiler/lib/Select/` (the combinators are in `Combinators.h`).

**Constructions.** Each matches one kind of piece and gives its α, gates and qubits as formulas in the parameters. It
prices the piece at every size at once, never looking at its values one by one. Selection asks every construction
about every piece. Where none matches, a fallback builds the piece entry by entry.
Where: `compiler/lib/Construct/`. They are listed in `Construct/Catalogue.cpp`, with the two fallbacks
(`PerValueDiagonal.h`, `EntryLoader.h`).

**Lowering.** It writes each headline as a circuit at one target size. A leaf is written by its construction's
circuit, a combinator by its own rule, and every size and angle is evaluated exactly. It is the only stage whose work
grows with the size, in proportion to the gates it writes. A circuit past the `circuit_gates` budget gives way to the
next candidate that fits, or to none.
In: a candidate and a size. Out: circuit IR. Where: `compiler/lib/Lower/`, `compiler/lib/Compile/LowerAll.cpp`.

**Circuit passes.** These are identities of the circuit's unitary that never add a gate or raise T + R. A control is
dropped from a gate and its inverse where the circuit is the same without it. A set of controls that several gates
share is computed once.
In and out: circuit IR (the report's `afterPasses`). Where: `compiler/lib/Circuit/PassesUncontrol.cpp`,
`PassesShare.cpp`.

**Writer.** It writes the OpenQASM 3 file and its unitary twin. An angle that is a rational multiple of π is written
exactly. Any other angle is written as the correctly rounded double of its exact value, and the writer bounds the error
that rounding adds. The same circuit always gives the same bytes.
In: circuit IR. Out: the `.qasm` files. Where: `compiler/lib/Circuit/Qasm*.cpp`, `compiler/lib/Compile/Emit.cpp`.

**Certification.** It proves lower bounds on σ₁ for every class. The bounds come from each construction's facts and
from one lemma for each way of combining parts (a sum, a product, a Kronecker product, and so on). From them it reports
how far each candidate's α is from σ₁: `lo`, `hi`, `ratio`, and the verdicts `tight` (α within a constant factor of
σ₁) and `bounded`.
In: the frontier. Out: the report's certificate fields. Where: `compiler/lib/Certify/`, `compiler/lib/Compile/Frontier.cpp`.

**marble_math.** Every stage computes with it. It holds:

- exact integers and rationals (on FLINT);
- exact expressions with certified enclosures;
- polynomials and formulas in the parameters;
- the decider that proves facts about sizes;
- the meter that counts work, and the budgets.

Where: `math/`.

### Paper terms and code terms

These documents and the trace (`marble compile --trace`) use the paper's names. The code, the tools and
`report.json` use these:

| The paper | The code, the tools and the report |
|---|---|
| reduction; the reduced form (`marble reduce`) | normalization; the normal form (`compiler/lib/Normalize/`, `marble-opt --marble-normalize`) |
| exploration; exploration rules | exploration, on an e-graph (`compiler/lib/Saturate/`); `--without-rule NAME` and `trace.explorationRules` |
| a candidate block encoding | a realization (the report's `frontier`) |
| the two block encodings MARBLE reports | the headlines (the report's `headline`: least α, least α·(T + R), or both) |
| the entry loader | the per-value loader (printed `entry loader⟨per-value loader⟩`) |
| the size domain | the domain |

## The two extension points

Each addition is one C++ struct in one header, written against the framework's types. The header says only what is
particular to the rule or construction. The framework does the shared work: matching, ordering, the transposed form,
pricing, writing the circuit, and the tests of the properties every rule or construction must have.
`../tutorials/EXTENDING.md` is the guide to both.

### Rewrite rules

A rewrite rule gives a pattern (`lhs()`), an equal expression (`rhs()`) and a condition (`when()`). This one
(`compiler/lib/Normalize/Rules/ConstantExtraction.h`) takes the factors of an entry that read no index out of the
matrix, as a scale:

```cpp
struct ConstantExtraction
    : Rule<"constant extraction",
           WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting, EntrySum, Distribution, ExponentialSplit>> {
  Each<Formula> constant{does_not_read(any_index)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(constant * rest); }
  [[nodiscard]] Matrix rhs() const { return constant * entry_comprehension(rest); }
  [[nodiscard]] Condition when() const { return constant.size() >= 1; }
};
```

`entry_comprehension(e)` is the matrix whose entry at (row, column) is `e`.

Placeholders such as `constant` and `rest` take their values by matching. One used twice must match the same value
both times. `Matched<T>` matches one value, `Any<Formula>` exactly one term of a sum or product, and `Each<Formula>`
any number of terms. What a placeholder must look like goes in its declaration, as `does_not_read(any_index)` does
here. What must hold of the whole match goes in `when()`.

A pattern matches every spelling of the same formula: terms in any order, `x - 4*k` as `x + 4*(-k)`, `[i >= 3]` as
`[!(i < 3)]`. It solves no equation: `2 * half` does not match `6`.

`when()` holds only where its condition is proved for every value. Where it cannot be proved, the rule does not apply.

Options follow the name. `Cases<...>` lists a rule's cases, each a `struct ... : Case` written like a rule.
`WaitsFor<A, B>` puts a reduction rule after rules A and B, and holds it back on any value they would still rewrite.
Every rule is also offered on the transposed matrix, and the framework derives what that needs.

Reduction rules run in a fixed order to one reduced form. Exploration rules only add equal forms, and selection
chooses among them. A new rule goes to exploration, in four places:

- its proof, in `proofs/Marble/Rules/Exploration/`;
- its header, in `compiler/lib/Saturate/Rules/`;
- its name, in the list in `compiler/lib/Saturate/ExplorationRules.h`, which also enrolls it in the generated property
  suite;
- its plain-words description for the trace, in `frontend/marble_quantum/trace.py`.

`tutorials/new_rules/` adds two rules, from the proof to the tests.

### Constructions

A construction gives a matrix pattern, a condition, a subnormalization (its α) and a circuit. The Walsh–Hadamard
transform (`compiler/lib/Construct/WalshHadamard.h`):

```cpp
struct WalshHadamard : Construction<{.family = "Walsh–Hadamard", .name = "H"}> {
  [[nodiscard]] Pattern lhs() const { return entry_comprehension(power(-1, parity(row & column))); }
  [[nodiscard]] Condition when() const { return is_power_of_two(row.range().size()) && row.range() == column.range(); }
  [[nodiscard]] Formula subnormalization() const { return power(row.range().size(), Formula(1) / 2); }
  [[nodiscard]] Circuit circuit() const { return h(column.qubits()); }
};
```

`row` and `column` are the matrix's indices, and `column.qubits()` are the qubits that hold the column. Reports print a
construction as `family⟨name⟩`, here `Walsh–Hadamard⟨H⟩`.

The circuit is a value, not a list of commands. The compiler reads the one description twice: to count gates and
qubits, as formulas at every size, and to write the circuit at one size. Every compile checks that the written
circuit's counts equal the counted ones.

A circuit is written in one vocabulary, `compiler/lib/Construct/CircuitWords.h`:

- gates and rotations: `h`, `x`, `z`, `rotate_y`, `rotate_z`, `phase`;
- structure: `sequence`, `inverse`, `controlled_by`, `repeat`, `for_each_value_of`, `with_fresh_qubits`,
  `compute_use_uncompute`;
- states: `prepare_state`, `postselect`, `postselect_zero`;
- arithmetic on registers: `add`, `subtract`, `multiply`, `compute` (a comparison into a flag), `lookup`;
- transforms: `fourier_transform`, `unitary_completion`;
- `circuit_of(matrix, qubits)`, the circuit the compiler builds for another matrix, placed inside this one.

A construction whose match needs more than a condition returns what it found from `when()` in a plain
`struct Prepared`, and `subnormalization` and `circuit` take it. Some constructions are offered by selection, which
solves something first (a basis, the pieces of a sum) and hands the result to the header.

A construction is registered in the catalogue, `compiler/lib/Construct/Catalogue.cpp`. Selection then prices every
piece it matches, beside the other constructions. Simulation tests compare α times the circuit's block with the matrix
written by hand (`expectEncodes` in `compiler/unittests/CompileFixture.h`). `tutorials/new_constructions/` adds two
constructions.

The build rejects common mistakes with a message that says what to write. Three examples: a rule without `when()`;
`row == column ^ k`, which C++ reads as `(row == column) ^ k`; and a construction header that names something
outside the vocabulary (`tools/check_declaration_ast.py`).

## Two principles

### Exactness

Every number MARBLE computes is exact. A scalar in a program is an exact complex number, never a float (`NUMBERS.md`).
α, the costs and the bounds are exact expressions.

Where MARBLE cannot decide a question, such as whether a value can be 0, it takes the safe branch and says so in a
warning. It never guesses.

A decimal in the report is a reading of an exact value. It is computed from certified enclosures and rounded in a
stated direction: to nearest for α, down for lower bounds, up for upper bounds. Otherwise it is `unknown`.

The only rounding in a result is in the circuit file. There, an angle that is not a rational multiple of π is written
as a double, and the report bounds the error this adds (`normalizedError`, `delta`).

A result does not depend on the machine. Work is counted in steps, never seconds, so budgets refuse the same way
everywhere. Running out of memory stops a run as a fault, never as a different result.

The tests check MARBLE against independent oracles, SymPy and Qiskit, that no compile path uses. Every rewrite rule
is proved in Lean to preserve the matrix (`proofs/`).

### Work bounds

Every compile step does work polylogarithmic in the size parameters and at most linear in the program's own size.
MARBLE reasons about the formula, never about the matrix entry by entry: compiling `tutorials/circulant.mb` costs
about the same work at N = 2^10 as at N = 2^100 (the report's `work.steps`).

Lowering is the one stage whose work grows with the size, in proportion to the gates it writes. For an efficient
circuit, that is itself polylog in N.

A step that grows faster is a fault, removed with a better algorithm, not a cost capped with a budget. Budgets are
alarms.

`tests/test_growth_orders.py` checks the bound by the slope of steps against size over a ladder of sizes, and
`tools/sweep_2e100.py` compiles every corpus program at 2^100.

## The other directories

| Directory | What it is |
|---|---|
| `tests/` | tests across the front end and the compiler; `tests/programs/` holds the test programs |
| `eval/` | the paper's evaluation: its programs, expected results and recorded results |
| `tutorials/` | notebooks and walk-throughs: writing programs, the quickstart, the contributor guide, adding rules and constructions |
| `tools/` | setup, the checks, the fuzzers, the growth and comparison tools |
| `proofs/` | the Lean proofs of the rewrite rules |
| `fuzz/` | the C++ fuzzers' targets and seeds |
