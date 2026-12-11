# Extending MARBLE

MARBLE has two extension points, and each is one C++ header:

- a **rewrite rule** says that one way of writing a matrix equals another, so that the compiler can try both;
- a **construction** says how to build a circuit for one kind of matrix (a diagonal, a permutation, a rank-one
  matrix, ...), and what it costs.

The compiler rewrites a program into pieces, asks every construction which pieces it can build and at what cost, and
keeps the cheapest combinations. A header says only what is particular to its rule or construction; matching,
pricing, writing the circuit, the transposed form and the tests of the shared properties come from the framework.
Four worked examples, each with every file it adds and every edit it makes, are in `tutorials/new_rules/` and
`tutorials/new_constructions/`. Paths here are relative to the repository's root.

## A construction

A construction is a `struct` that derives from `Construction<{.family = "...", .name = "..."}>` (the two names it is
printed under), declares `struct Prepared`, and has four member functions. The smallest one in the tree, the identity:

```cpp
struct IdentityDiagonal : Construction<{.family = "diagonal", .name = "identity"}> {
  struct Prepared {};

  [[nodiscard]] Pattern lhs() const { return identity(); }
  [[nodiscard]] Accepted<Prepared> when() const { return Prepared{}; }
  [[nodiscard]] Formula subnormalization(const Prepared &) const { return 1; }
  [[nodiscard]] Circuit circuit(const Prepared &) const { return postselect(row.in(row.range())); }
};
```

- **`lhs()`** is the matrix the construction builds, as a pattern. Placeholders (`Matched<Formula>`, `Matched<Index>`,
  `Matched<Matrix>`, ...) get their values by matching it, as in a rule.
- **`when()`** says whether the match can be built, and returns what the other two members need in a plain
  `struct Prepared`: `return Prepared{...};` to accept, `return {};` to decline, or
  `return accept_if(condition, Prepared{...});` for a condition on the matched values, which the framework proves
  before it reads the prepared values. A condition that cannot be proved declines. A construction that needs no
  prepared values may return a plain `Condition` instead, with `subnormalization()` and `circuit()` taking no
  argument (`compiler/lib/Construct/WalshHadamard.h`).
- **`subnormalization(prepared)`** is α as an exact formula: the circuit builds the matrix divided by α.
- **`circuit(prepared)`** is the circuit, as a description. The compiler reads it twice: once to count gates and
  qubits as exact formulas in the program's sizes, and once per size to write the circuit. It must return the same
  circuit every time it is called with the same prepared value. Nothing in a header looks at a matrix's values one
  by one: the description is the same at every size.

### Adding a construction

1. Write `compiler/lib/Construct/YourConstruction.h`: the `struct`, in namespace `marble::declaration`.
   `tutorials/new_constructions/01_shifted_xor/ShiftedXor.h` (one gate family) and `02_reflection/Reflection.h`
   (a controlled phase) are complete small ones.
2. Register it, as the tutorials' `edits.diff` show: include the header in `compiler/lib/Construct/Catalogue.cpp`
   (the includes are in alphabetical order) and add
   `&declaration::constructionFor<marble::declaration::YourConstruction>()` to the list in `catalogue()`. From then
   on selection prices every piece it matches, beside the other constructions. A new family also gets its
   plain-words description for the trace, one sentence and a tiny example under the family's name in `CONSTRUCTIONS`
   (`frontend/marble_quantum/trace.py`); `tests/test_trace.py` fails, naming the family, until it has one.
   A construction in a family that already has one (`"diagonal"`, say) adds nothing there.
3. Test it by simulation: compile a program at a few sizes, simulate each circuit, and compare α times its block with
   the matrix written by hand. `expectEncodes(program, sizes, rows, cols, matrix)` in
   `compiler/unittests/CompileFixture.h` does this; `tutorials/new_constructions/01_shifted_xor/ShiftedXorTest.cpp`
   is a model; list your test's file in `marble_compile_tests` in `compiler/unittests/CMakeLists.txt` (the
   tutorials' own tests are built separately, as `marble_tutorial_tests`). Selection writes the best candidate,
   which on your test's program may be another construction's: `headline(program, {{"n", 3}})` gives the chosen
   candidate's name, printed `family⟨name⟩`, so a test can say that yours is the one chosen. A construction whose α
   and costs another one already beats on every program it matches is never chosen; your circuit is still checked
   by simulation in step 4, whichever wins. You do not write a test that the costs
   match the circuit: every compile checks that the written circuit's T, R and qubits equal the counted ones, and a
   mismatch is an internal error naming the construction.
4. Give the build's own check a sample. Every build runs each registered construction on a list of sample
   entries, simulates each circuit it accepts against the entry's matrix, and compares its counted costs with
   the written circuit (when `marble_compile_tests` links: the build prints "Checking the registered construction and
   rule headers"; by hand, `--gtest_filter='Registered/ConstructionRegistryTest.*'`). The check fails, naming your
   construction, while no sample is one it accepts: add one entry that it accepts to the list in
   `adversarialEntryTerms` (`compiler/unittests/RuleSubjects.cpp`), written so that your `lhs()` matches it as it
   stands (`$row` and `$column` are the indices), as the entries already there are:
   `addEntry("[$row == $column.1 + $column.2]")`. The other constructions are then tried on your entry too.
5. Run `tools/check.sh --quick`, then compare with your base (below).

### Writing its circuit

A construction with a rotation and a qubit that is measured away (`compiler/lib/Construct/BitExponential.h`, the
diagonal `scale · base^(step · row)`):

```cpp
  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.scale) * prepared.norm; }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    const Qubits bits = column.qubits();
    return sequence({
        postselect(column.qubits().in(row.range())),
        repeat(Range(bits.width()),
               [&](Index k) {
                 const Formula one = power(prepared.base, prepared.step * power(Formula(2), Formula(k)));
                 const Formula largest = maximum(1, abs(one));
                 return with_fresh_qubits(1, [&](Qubits scaling) {
                   return sequence({
                       for_each_value_of(bits.slice(k, 1),
                                         [&](Index value) {
                                           return rotate_y(scaling.bit(0),
                                                           2 * acos((Formula(1) - value + value * one) / largest));
                                         }),
                       postselect_zero(scaling),
                   });
                 });
               }),
        phase(arg(prepared.scale)),
    });
  }
```

Bit k of the row weighs 1 when it is 0 and `base^(step · 2^k)` when it is 1. Each bit's weight is a rotation of a
fresh qubit that is then postselected at 0, so the weights multiply; the coefficient's phase comes last.

### The words of a circuit

A circuit is written with the words of `compiler/lib/Construct/CircuitWords.h` and nothing else. The values it works
with are `Qubits` (an ordered list of qubits, the lowest bit first), `Index` (an integer), `Range`, `Formula` (an
exact number or expression) and `Matrix`, and `std::vector`s of them.

| | Words |
|---|---|
| qubits | `row.qubits()` (the output), `column.qubits()` (the input; the same qubits for a square matrix), `q.width()`, `q.bit(k)`, `q[k]`, `q.lowest(n)`, `q.highest(n)`, `q.from(k)`, `q.slice(start, count)`, `q.above(qubit)`, `q.below(qubit)`, `q.where(...)`, `joined({a, b})`, `width_of(range)` |
| conditions | `qubit == 1`, `q == value`, `q >= value`, `q >= p`, `q.in(range)`, `q.is_one_of(values)`, joined by `&&`, `\|\|`, `!` |
| structure | `sequence({a, b, ...})` a then b; `inverse(c)`; `controlled_by(condition, c)`; `uncontrolled(c)`; `repeat(range or list, item -> c)`; `for_each_value_of(q, value -> c)` the circuit for each value q holds; `with_fresh_qubits(n, fresh -> c)` n more qubits at 0; `compute_use_uncompute(compute, use)`; `alternatives({a, b})` several circuits for one matrix, each priced; `circuit_of(matrix, q)` the circuit the compiler builds for a matrix inside this one |
| states | `prepare_state(amplitudes, q)` the state on qubits q, which start at 0, with `uniform(count)`, `geometric(count, ratio)`, a list, or a function of the value; `postselect_zero(q)` keeps the part where q is 0; `postselect(condition)` keeps the part where it holds |
| arithmetic | `add(q, constant or register)` (also modulo M), `subtract`, `multiply`, `assign(q, image, steps)`, `copy(p, q)`, `move(from, onto)`, `swap(p, q)`, `permute(from, to)`, `compute(condition, flag)` flag ^= [condition], `lookup(q, table, target)`, `gather(q, pointers, positions, places)` |
| gates | `h`, `x`, `y`, `z`, `s` on a qubit or on each qubit of a list; `rotate_y(qubit, angle)`, `rotate_z(qubit, angle)`; `phase(angle)` (under `controlled_by`, a phase on the states the condition holds for); `rotate_about(pauli, q, angle)`, `pauli_word(pauli, q)` |
| transforms | `fourier_transform(q, modulus)`, `change_mode_basis(modes, matrix)`, `unitary_completion(matrix, alpha, q)`, `unitary_circuit_of(matrix, q)` |
| formulas | `abs`, `arg`, `acos`, `sign`, `power`, `maximum`, `mod`, `parity`, `pi()`, `fraction_of_turn(numerator, denominator)`, `bracket(condition)` (1 where it holds, 0 otherwise), `value_at(table, index)` |
| matrices and entries | `matrix_of_entries({entries}, columns)` a matrix given row by row; `diagonal_entry(diagonal, index)` the entry of a diagonal matrix; `diagonal_in_basis(matrix, basis, k)` the k-th diagonal entry of a matrix in a basis that diagonalizes it; `as_index(formula)` the whole number a `Formula` holds, as an `Index`; `qubits_holding(index)` the qubits that hold an index |

Numbers in a header are exact: a half is `Formula(1) / 2`. An angle is exact too; a rotation or phase by a whole
turn writes nothing. Fresh qubits are returned to 0 by the circuit or postselected. The transposed matrix is built by
the same header; nothing is written for it.

A few words serve one kind of construction: `bit_monomials`, `bits_of` and `coefficient_of` take a phase polynomial
apart by the bits of a register, and `anchor_positions` places a window that selection planned. Their comments in
`CircuitWords.h` say how.

If a circuit needs a step that these words cannot say, the missing thing is a general word to add to
`CircuitWords.h`, never a word for one construction.

### What `when()` and `Prepared` may hold

- `Prepared` holds `Qubits`, `Index`, `Range`, `Formula`, `Matrix`, lists of them and structs of them. It holds no
  description text: the name a circuit is printed under is derived from its steps.
- `when()` is short. It calls general readers (words that mean the same in any header: `row.range()`,
  `is_power_of_two(...)`, `has_fixed_size(...)`, `reads(value, row)`, ...) and at most one reader of the
  construction's own entry form. That one reader is declared in the family's `...Terms.h` header beside the
  construction, defined in its `.cpp`, named in plain words for what it reads, and returns the values `Prepared`
  holds.
- A header names nothing internal: no `math::`, `construct::`, `select::` or `detail::` name, no arithmetic on
  machine integers (write the value as an `Index` or a `Formula`), no casts.

The build checks all of this (`tools/check_declaration_ast.py`, run by the target `check-marble-rule-headers` in every
build) and fails with the header, the line and what to write.

### A construction that selection offers

Some constructions are not found by a pattern: selection solves something first (a basis, a dense core, the pieces
of a sum) and hands the result over. Such a header derives from `OfferedBySelection` too, has no `lhs()`, declares
`struct FromSelection` for what it is handed, and takes it in `when(EntryRegisters registers, const FromSelection
&piece)`. Where selection composes the construction around circuits it chose for other matrices, the header names
them with `part_chosen_by_selection(registers, index)` and places them with `circuit_of(part, qubits)`.
`CouplingConstruction.h` is a small example.

## A rewrite rule

A rule is a `struct` that derives from `Rule<"its printed name">` and gives a pattern on the left (`lhs()`), an equal
expression on the right (`rhs()`) and a condition (`when()`). One from the tree
(`compiler/lib/Saturate/Rules/BracketComplement.h`), which says rest·[c] = rest − rest·[not c]:

```cpp
struct BracketComplement : Rule<"bracket complement"> {
  Matched<Condition> condition;
  Any<Formula> factor{matches(bracket(condition))};
  Each<Formula> rest{!matches(bracket(Formula{})) || matches(bracket(Formula{} == Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(factor * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] Condition when() const {
    return !matches(factor, bracket(Formula{} == Formula{})) && factors_of(factor).size() == 1;
  }
};
```

`entry_comprehension(e)` is the matrix whose entry at (row, column) is `e`, and `[c]`, written `bracket(c)`, is 1
where the condition c holds and 0 elsewhere.

- **`lhs()`** is a matrix pattern or a formula pattern, and **`rhs()`** returns the same kind of value, a `Matrix` or
  a `Formula`.
- **`when()`** holds when its condition is proved for every value its names can take; where it cannot be proved, the
  rule does not apply. A rule with no condition writes `return true;`. A rule without `when()` does not compile.
- A rule's options are template arguments after its name. `Cases<A, B>` names its cases: each is a
  `struct ... : Case` written before the rule, with its own placeholders, `lhs()`, `rhs()` and `when()`; every case
  that matches applies, and logic the cases share is a free `inline` function. `WaitsFor<A, B>` (reduction rules)
  puts the rule after rules A and B in the order and holds it back on any value that A or B would still rewrite.
- Every rule is also offered on the transposed matrix; the framework derives what that needs, and you write nothing
  for it.

### Adding a rule

`tutorials/new_rules/01_or_split/README.md` and `02_shift_interval/README.md` go through these steps on two rules
MARBLE does not have, with every file and every edit.

1. Prove it: `proofs/Marble/Rules/Exploration/YourRule.lean` states the rule once, in general, and proves that both
   sides mean the same matrix wherever the side condition holds; list it in `proofs/Marble/Rules/All.lean` and
   `proofs/Marble/Axioms.lean`.
2. Write `compiler/lib/Saturate/Rules/YourRule.h`: the `struct`, in namespace `marble::declaration`.
3. Register it: one include, and one name in the list `ExplorationRules`, in
   `compiler/lib/Saturate/ExplorationRules.h`. The order of the list is the order exploration reaches the rules.
4. Describe it for the compile trace: one entry `'your rule': ('One sentence.', 'One tiny example.'),` in
   `EXPLORATION_RULES` in `frontend/marble_quantum/trace.py`, at the same place as in the list
   (`tests/test_trace.py` fails, naming the rule, until it has one).
5. Test it: a unit test of what the rule adds and what it leaves alone, such as `compiler/unittests/YourRuleTest.cpp`
   (`tutorials/new_rules/01_or_split/OrSplitTest.cpp` is a model; the file listed in `marble_compile_tests` in
   `compiler/unittests/CMakeLists.txt`), and a family of growing programs in
   `compiler/unittests/ExplorationClosureTest.cpp`, written as the entries already there are, each program holding a
   match of your rule (a family the rule never applies to fails, saying so). Every registered rule also runs a
   generated suite of properties, with no test of yours: both sides equal by exact evaluation on generated matches,
   the same result for every spelling and every order of the terms, the same on the transposed matrix, work that
   grows at most linearly with the entry, and no work that grows with factors the rule passes through unchanged.
6. Run `tools/check.sh --quick`, then compare with your base (below).

### Placeholders

The members are placeholders: they get their values by matching the pattern, and one used more
than once matches the same value each time. `Matched<Formula>`, `Matched<Index>`, `Matched<Condition>`,
`Matched<Matrix>` and `Matched<Range>` match one value of that kind (a `Matched<Index>` matches a whole number or an
index). What a placeholder must look like is written in its declaration, as requirements that must all hold:
`reads(x)` and `does_not_read(x)`, where x is `any_index`, `row`, `column` or an index; `matches(pattern)`;
`contains_exactly_one(pattern)`. What must hold of the whole match goes in `when()`.

### Sums and products

In a sum or product of formulas, or a sum of matrices, the terms match in any order: each term goes to the placeholder
whose requirements it meets, and a placeholder without requirements takes the terms that meet no other's. `Any<Formula>`
takes exactly one term. `Matched<Formula>` takes one or more terms as one formula. `Each<Formula>` takes any number of
terms as a list, possibly none: an empty product is 1 and an empty sum is 0. On an `Each`, the requirements must hold
for each term, and `.size()` counts the terms. In a matrix product or a Kronecker product the factors keep their order:
`Any<Matrix>` takes one factor and `Each<Matrix>` a run of consecutive factors. `sum_over(x, body)` adds `body` over
every value of an index `x` or every term of an `Each`, and `product_over` multiplies the same way.

### What a pattern matches

A pattern matches a value however it is written. The terms of a sum or product match in any order and grouping.
`x - 4*k` matches as `x + 4*(-k)`, `[b && c]` as `[b] * [c]`, and `1 - [i < j]` as `[i >= j]`.
`power(-1, mod(i + j, 4))` matches as `power(-1, i + j)`, because a sign depends only on the parity of its exponent. It
solves no equation: `2 * half` does not match `6`. A fact about a value goes in `when()` and is written by value:
`base != 0`, never `!matches(base, 0)`, which asks how the value is written (the build names such a line). `Formula{}`
in a pattern stands for any formula and `Condition{}` for any condition. When a pattern matches in several ways, the
rule applies to each.

### What a rule is tried on

An exploration rule is never tried on the text as written. It is tried on the reduced form of the program, which
`marble reduce FILE` prints, and on the forms the other exploration rules add. Reduction has already taken some
spellings apart: there, `[| (-1)^(i + j) | i, j : ... |]` is the diagonal `(-1)^i` times the all-ones matrix times the
diagonal `(-1)^j`, and `[c] · [c]` is `[c]`. A rule about an entry's formula is written on the entry, as
`BracketComplement` is: `entry_comprehension(factor * rest)`, with an `Each<Formula> rest` for the entry's other
factors. Such a rule reaches the factors of the entry's product and the terms of its sum, but not a factor inside one of
them. The forms other rules add are entries too, the summands of a rule's right side included, and your rule is tried on
each; `applies<R>(value)` asks about R on the value you give it. Where an entry can hold several factors the rule
rewrites, keep them out of `rest` (`Each<Formula> rest{!matches(power(-1, Formula{}))}`), so that k of them give k
forms, not 2^k.

### Words a left side cannot hold

The reduced form has no absolute value, maximum or `if`. The program language has no `abs` or `max`: |a − b| is written
`if a >= b then a - b else b - a`. And reduction writes an `if` as a sum of bracketed terms, which `marble reduce`
shows. So `abs` and `if_` cannot stand in a left side, and the build's reading check refuses them there ("the matcher
does not read abs yet"); they are words of a right side (`Windows.h` writes `if_`). There is no maximum among the rule
words (`maximum` is a circuit word). A rule about |a − b| or max(a, b) matches the bracketed terms reduction wrote.

### Values

`phase(e, m)` is exp(2πi·e/m), `mod(a, n)` is a mod n in `Range(n)`, `abs(c)` is |c|, `sign(c)` is
c / |c|, `parity(v)` is the number of 1 bits of v modulo 2, and `pi()` and `im()` are π and the imaginary unit (these
words are declared in `compiler/lib/Normalize/Declarations/DeclarationFormula.h`). A left side's `phase(e, m)` takes
every factor whose value is a phase of a rational turn, however the program wrote it: `exp(2 * pi * im * i / N)`
matches it with e = i and m = N. An `Index` is an integer and can stand wherever a
`Formula` is expected; comparing two values gives a `Condition`. Numbers in a header are exact: a half is
`Formula(1) / 2`. `x.range()` is the range of an index, `x.range().size()` its number of values (an `Index`), and
`value.in(range)` the condition that a value lies in it.
`diagonal_with_entry(f, range)` is the diagonal matrix on `range` whose diagonal entry is f.

### Parts of a value

- `contains(value, pattern)` is the condition that some part of `value` matches `pattern`, and
  `contains_exactly_one(pattern)`, as a placeholder's requirement, that the value has exactly one such part where a
  number is expected. `substitute(formula, part, replacement)` replaces that part; it replaces all its pairs at once
  and never captures a bound name. `tutorials/new_rules/` uses the three together.
- `factors_of(f)` and `summands_of(f)` are a formula's factors and summands as a list;
  `those_where(list, condition)` keeps the terms the condition holds for (inside it, `matches(pattern)` asks about
  the current term). `as_written(f)` writes f as it was matched; otherwise a right side narrows each product's sums
  and brackets by its bounds.
- `each_term(p)`, in `lhs()` and `rhs()` directly inside `entry_comprehension`: the entry is read as a sum of terms,
  every term that matches p with `when()` holding is rewritten in the same application, and every other term stays
  as it is. `multiplied_out(sums)` is the list of the terms of the product of the sums in a list:
  `multiplied_out` of [a + b, c + d] is a·c, a·d, b·c, b·d.
- `if_(condition, yes, no)` is `yes` where the condition is proved and `no` where its negation is proved; an
  undecided condition leaves no match.
- `applies<R>(value)` is the condition that rule R would rewrite `value` now, and `rewritten_by<R>(value)` is
  `value` as R rewrites it (`value` itself where R does not apply). `value` is a matrix, as in
  `!applies<BracketComplement>(entry_comprehension(entry))`, with R's header included.
- In an exploration rule on a sum of matrices, `each_group(sum_over(...)) + others` on the left and
  `each_group(...) + others` on the right rewrite every group of at least two summands that share the matched factor.

### Reduction and exploration

Reduction rules (`compiler/lib/Normalize/Rules/`) run in a fixed order until none applies, to one reduced form.
Exploration rules (`compiler/lib/Saturate/Rules/`) add equal forms beside the ones already found, and selection picks
among them. A new rule is an exploration rule: it only adds alternatives. Whether it later becomes a reduction rule is
decided with the maintainers, case by case, because two matches of a reduction rule in one entry must reach the same
reduced form. A generated check builds an entry that holds two of a reduction rule's own examples, and fails, naming the
rule, where the two matches reach different forms. Some rules cannot meet this as they stand: lifting either of two sums
first nests them in two orders. Such a rule writes `first_in_fixed_order(sum_over(x, body))` as the factor in `lhs()`,
and then applies only to the first of the sums in one fixed order of values.

## What runs on your pull request

Every pull request to `main` runs `.github/workflows/pull-request.yml` on GitHub-hosted Ubuntu 24.04 machines. Its
first job, **toolchain (FLINT and MLIR)**, takes the toolchain from the caches that `main` keeps
(`.github/workflows/toolchain-cache.yml`), MLIR with assertions among them, and the compiler cache of `main`'s builds,
so only what your change touches is compiled. Three checks follow:

1. **Quick check, part K of 4**, `tools/check.sh --quick`: the names, the format, the dev build (MLIR with assertions),
   its C++ unit tests and lit tests, and pytest. It runs as four shards on four machines (`--shard=K/4`), each building
   and running its share of the tests; the run passes when all four do.
2. **Comparison with the base**: your build compared by value with your base's, on the quick set
   (`tools/compare_builds.py`, the programs in `tools/compare_builds/quick.json`). Each program is compiled at each of
   its sizes by both builds, and every difference is listed as **worse**, **better**, or **changed, neither better nor
   worse** (text, bytes, counters, names), worse first, each with the program, the size, the field and both values.
   Worse means: a result lost; a headline's α or α·(T + R) up; an efficient point lost; a written circuit's counts up; a
   verdict or a claim weakened (a certificate lost, an exact count turned into a bound, a count turned unknown); a count
   formula up, or turned into an opaque call; a number the paper quotes changed; work (the meter's steps) grown by more
   than a quarter. Seconds and memory are never compared.
3. **Lean proofs**, `proofs/scripts/check.sh --final`: every proof builds, none holds `sorry`, `admit` or
   `native_decide`, and each registered rule's theorem rests only on the standard axioms (`propext`,
   `Classical.choice`, `Quot.sound`).

The comparison fails when something is worse, and when the report has a field the tool does not know (give it its rule
in `tools/compare_builds_rules.py`). A failed comparison is not a rejection: it tells the maintainer what to look at. A
difference you make on purpose, or an old value that your change shows to be wrong, goes in
`tools/compare_builds/explained.tsv` with its reason and your base's commit. It is then listed as explained. A row there
that no longer shows against that base fails the comparison. A row holds the base commit, then the program, the size,
the field and the old and new values as the comparison prints them, then the reason, separated by tabs (the file's
header says so). The run's summary lists the entries, and `coverage` there names any rule, exploration rule,
construction or refusal kind that the quick set does not exercise: a program that does belongs in `quick.json`.

To compare before you push, set up your base in a second checkout and compare (the extension of each checkout is its
`build/release` one, else the one `tools/setup.sh` installed):

```
git worktree add ../base main && (cd ../base && tools/setup.sh)
.venv/bin/python tools/compare_builds.py compare quick --old-tree ../base -o build/compare
```

`full` in place of `quick` compares the corpus, the evaluation, the paper's numbers, the 2^100 sweep and the growth
families; `run` and `diff` make and compare single runs (`tools/compare_builds.py --help`).

## Where the rest of the compiler is

| Directory | What it does |
|---|---|
| `frontend/marble_quantum/` | the language: parser, type checker, and the matrix a program means (Python) |
| `math/` | `marble_math`: exact numbers, polynomials, and the decider (C++, on FLINT) |
| `compiler/lib/Normalize/` | reduction: the rewrite rules that split a program into pieces, to the reduced form |
| `compiler/lib/Saturate/` | exploration rules that add equivalent forms for the search (merging, offsets, ...) |
| `compiler/lib/Construct/` | the constructions |
| `compiler/lib/Select/` | pricing and selection: which combinations to keep |
| `compiler/lib/Certify/` | the certificates: how close α is to σ₁, and whether the circuit is efficient |
| `proofs/` | the Lean proofs that each rewrite rule preserves the matrix |
| `compiler/lib/Lower/` | lowering: a chosen combination's circuit at one size |
| `compiler/lib/Circuit/` | the circuit IR, its gadgets and passes, the OpenQASM writer, the simulator |
| `compiler/lib/Compile/`, `compiler/lib/Entry/` | the pipeline from end to end, and the report |

`../docs/REFUSALS.md` lists the budgets a construction works within; a construction that would pass its share of the work is
declined, and the others still compete.
