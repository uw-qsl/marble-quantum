# When MARBLE says no

What to do when MARBLE refuses a program, a size or a step: what each kind of refusal means, the limits MARBLE works
within, and how to raise them. Run the examples from the repository's root.

## Three kinds of refusal

Every refusal is one of three kinds, and each kind calls for a different fix.

**Outside the domain**: the program has no meaning there, and no implementation could change that. Fix the program
or the sizes you asked for. For example, `tfim_ring.mb` declares `param n >= 3`:

```
$ marble compile eval/programs/tfim_ring.mb -p n=2 -c J=1 -c h=1/2 -o tfim
error[domain]: n = 2 is outside the program's domain: `param n >= 3` needs n >= 3
```

A program whose domain is empty is refused at `check`:

```
param n >= 3
[| [i == j] | i, j : Range (2 - n) |]
```

```
error[domain]: the program's domain is empty: no parameter value satisfies every constraint, `Range (2 - n)` needs
2 - n >= 1, `param n >= 3` needs n >= 3
```

Equality compares indices: for a fraction with a literal denominator, clear it on both sides (write `[2 * i == j]` for
`[i == j / 2]`).

**Undecided**: MARBLE could not answer a question about the program, so it made the safe choice and says so. This
is usually a warning. Here MARBLE cannot tell whether the division reaches 1/0, because that depends on the const `c`:

```
param n >= 1
const c
[| [i == j] * [i < c] / (i - 2) | i, j : Qubits n |]
```

```
warning[zero]: `[i == j] * [i < c] / (i - 2)` may reach the convention "s / 0 = 0": i - 2 != 0 is not proved (the
search cannot evaluate a value the site reads (a const's value, an irrational factor, or a value past a budget at a point))
```

Add a guard such as `[i != 2]` if 1/0 must not happen. The convention is `1/0 = 0` (`NUMBERS.md`). `--strict` turns an
undecided warning into an error. A const's value given at compile time (`-c c=...`) is an exact number, so each corner
case it reaches is decided by its value.

**Out of a resource**: the program is fine, but checking or compiling it needs more than a budget allows. The message
ends with the budget's name, what was needed and what is allowed, and says which `--budget NAME=VALUE` setting would
admit the input:

```
$ marble eval sum.mb                              # [| sum k : Range (2 ^ 17). 1 | i, j : Range 2 |]
error[too-large]: this `sum` ranges over 131072 values; the denotation is for testing at small sizes [out of a
resource: values: used 131072, allowed 65536]
```

The amount given is a lower bound: raise the budget well past it. Where the amount needed passes the largest value a
setting takes, the message says so ("beyond the maximum setting") instead of asking you to raise it. Budgets count work
in fixed units, never seconds, so a refusal happens the same way on every machine.

A diagnostic marked `error.internal` is a fault in the compiler, not in your program. It gives the source location
and the operation that failed. Please report the smallest program that reproduces it, with the diagnostic.

## No circuit at a size

A circuit has at most `circuit_gates` gate statements (2^20 by default). Where the headline's circuit would pass it,
MARBLE writes the next candidate on that headline's ladder that fits, and the report's circuit entry says so
(`writtenInstead`, and each candidate refused with why in `notWritten`). Where none fits, the report still gives the
realizations and their costs at that size; only the file is missing:

```
$ marble compile tests/programs/corpus/L20.mb -p n=100 -o l20
warning[compiler]: fallback: the piece ⟦[parity($i) == 0] * [parity($j) == 0] * [$i == $j] | i:[2 ^ n], j:[2 ^ n]⟧
is built by the per-value loader, with T + R at most 2^w(2^n), not polylog. No rewrite rule or construction covers this
piece yet: the result is correct, another way to write the piece may be covered, and one can be added
(tutorials/EXTENDING.md)
warning[compiler]: no circuit at n = 100: it would have at most 2535301200456458802993406410752
gates, past the limit circuit_gates (1048576); its realization and costs are reported, and no circuit is written at this
size. This input needs a circuit_gates setting of at least 2535301200456458802993406410752, beyond the maximum setting of
281474976710656.
```

The first warning names the piece responsible: where no rewrite rule or construction covers a piece, MARBLE builds it
with the per-value loader, whose gates grow with the matrix. A count that is only an upper bound is given as one ("at most").
At small sizes, such as `-p n=3`, the circuit is written. The matrix and the circuit are correct either way. Another
way to write the same piece often has an efficient construction: a phase as `phase(e, m)` (`marble.root_of_unity` in
Python), and a grid in several dimensions as a sum of Kronecker products, one factor an axis.

Several sizes in one request (`-p n=0,1,2`) are compiled as one family valid from the least size asked for, which the
report records in `leastRequestedSizes`. A size compiled alone can get a smaller α, because its family need only hold
from that size.

## The budgets

<!-- Generated by tools/write_budget_table.py. -->

| Knob | Default | Largest value | Unit | When reached |
|---|---:|---:|---|---|
| `compilation_steps` | 10,000,000 | 4,611,686,018,427,387,904 | steps | The compilation is refused. |
| `attempt_steps` | 5,000,000 | 4,611,686,018,427,387,904 | steps | The attempt is reported unfinished. |
| `decision_steps` | 5,000,000 | 4,611,686,018,427,387,904 | steps | The decision answers unknown. |
| `certificate_steps_per_size` | 10,000,000 | 4,611,686,018,427,387,904 | steps | The certificate is cut short. |
| `value_size` | 100,000 | 281,474,976,710,656 | nodes | The exact value is refused. |
| `number_bits` | 16,777,216 | 281,474,976,710,656 | bits | The number is refused or kept as an exact power. |
| `decider_degree` | 4,096 | 4,294,967,295 | degree | The question is refused. |
| `text_size` | 100,000 | 281,474,976,710,656 | nodes | The formula text is refused. |
| `unfolded_program_size` | 100,000 | 281,474,976,710,656 | operations | The program is refused before unfolding. |
| `exploration_nodes` | 1,000,000 | 281,474,976,710,656 | nodes | Exploration stops early. |
| `construction_plan_size` | 100,000 | 281,474,976,710,656 | entries | The construction plan is declined. |
| `largest_table` | 256 | 4,611,686,018,427,387,904 | values | The table construction is declined. |
| `candidates_per_class` | 64 | 281,474,976,710,656 | candidates | The class's set of candidates is thinned. |
| `certificate_bounds_per_class` | 64 | 281,474,976,710,656 | bounds | The weakest bounds are dropped. |
| `circuit_gates` | 1,048,576 | 281,474,976,710,656 | gates | The next result on the headline's ladder that fits is written; where none fits, no circuit is written at the size. |
| `stencil_span` | 4,096 | 4,294,967,295 | offsets | The stencil is declined. |
| `stencil_polynomial_terms` | 100,000 | 281,474,976,710,656 | terms | The class's symbol is declined. |
| `class_matrix_cache_entries` | 100,000 | 281,474,976,710,656 | entries | The cache is cleared. |
| `closed_sum_degree` | 4,096 | 4,294,967,295 | degree | The closed form of a sum is declined. |
| `phase_count_gates` | 1,048,576 | 281,474,976,710,656 | phase gates | The count uses an upper bound. |

Set a limit with `marble compile --budget NAME=VALUE` or `marble-opt --budget NAME=VALUE`, repeated for several
limits. A step is 1,024 operations of the compiler's cost model. For example:

```sh
marble compile tests/programs/corpus/L05.mb -p N=4 --budget compilation_steps=100000000 --budget candidates_per_class=128 -o l05
```

From Python, the names are the fields of `Budget`:

```python
import marble_quantum as marble
from marble_quantum._native import compiler, math
from marble_quantum.syntax import core_mlir

core = core_mlir.program(marble.check_file('tests/programs/corpus/L05.mb'))
report, files, diagnostics, failed = compiler.compile(
    core, {'N': ['4']}, budget=math.Budget(compilation_steps=10**8))
```

`report` is the JSON that `marble compile` writes to `report.json`, and `files` holds the circuits as (name, text)
pairs.

## Unfinished work

A budget that stops one attempt, one decision or one certificate does not stop the compilation. The report says what
stopped and which setting to raise, and every circuit and claim it gives is still correct; better alternatives or
stronger bounds may be missing:

```
warning[compiler]: selection: 18 attempts stopped (the first: ...)
warning[compiler]: selection: 3 exact decisions passed their limit in selection and were left undecided: some candidates may be missing
warning[compiler]: certificate: The σ₁ certificate at N = 8 was cut short. Its lower bounds or verdicts may be weaker. Raise certificate_steps_per_size to at least 4190 with --budget certificate_steps_per_size=4190.
warning[compiler]: lowering: 2 exact decisions passed their limit in lowering and were left undecided: their safe branches were taken
```

In `report.json`:

- `selectionNotFinished` lists the selection attempts that stopped, each with its `attempt`, `reason` and `advice`;
- `explorationStopped` appears when exploration reached `exploration_nodes`, and `explorationNotFinished` lists the
  exploration rules that reached their own limit;
- `verdicts.stoppedBy` lists the budgets that cut a size's certificate short;
- a decimal reads `unknown` where the work of certifying its rounding was refused; the exact value is still given.

A compilation is refused only when no result can be priced at all, and the message names the budget that stopped it.

## Very large sizes and deep programs

A size too large to write out is not a refusal. At `-p n=2^100`, MARBLE keeps a size's powers as exact values and
reads them by their exponents, so α, the costs and every comparison are the same work at n = 2^20 and at n = 2^100. A
cost that is itself astronomical (8^n gates) is a value too; only its circuit is not written (`circuit_gates`). Lowering
builds the numbers a circuit needs up to `number_bits`; past that, it declines the circuit at that size and names the
setting to raise.

MLIR reads, checks, prints and frees a program by calling itself once per level of nesting, so each compilation runs
on a thread whose stack fits the program's deepest nesting. No depth is refused by MARBLE. Where the system will not
give a thread that stack, the compilation does not start and the message names the deepest point: let the process
reserve more address space (`ulimit -v`), or nest the program less deeply.

## Ctrl-C and the memory net

While a compilation runs, MARBLE watches for an interrupt (Ctrl-C) and for memory running out. The memory net stops the
compilation when the memory in use reaches 90% of what the process may use (the least of the machine's memory, the
container's limit and `ulimit -v`). Either one ends the compilation with a message that says where it was, how much
memory was in use and what the limit was. It is a fault of the run, never a different result: compile again with more
memory free, or on a machine with more, and you get the same result. Under Python the interrupt arrives as
`KeyboardInterrupt` and the memory net as `CompilerError`, and the process lives on.

```
<program>:1:1: error: the compilation was interrupted (Ctrl-C) during pricing (`diagonal`) at target N = 67108864,
after 270 steps of compilation_steps. No result is given, and nothing of the compilation is kept: compile the program
again for its result. The process held 30032568 bytes when the compilation started and 31212264 bytes now; it may use
17179869184 bytes (the machine's memory), and the memory net stops a compilation where the memory in use reaches 90% of
that, 15461882265 bytes.
```

## Limits of `marble eval`

`marble eval` prints the matrix at concrete sizes, for checking a program by eye. Rational entries print exactly; other
entries print to six significant digits (`--digits N` for more), or as an exact expression where the digits cannot be
certified within the budget:

```
$ marble eval mixed.mb                            # [| sqrt(i + 1) * j | i, j : Range 2 |]
Range 2 <- Range 2: 2 x 2
Exact values; decimals rounded to 6 significant digits.
0        1
0  1.41421
```

Matrices have at most 256 rows and columns, and a binder at most 2^16 values. When evaluation runs out of work, the
command names the largest smaller size it verified. `--npy OUT` saves the displayed entries as a NumPy array. `check`
and `compile` have no such limits: they work with the sizes as formulas, at 2^100 as easily as at 8.

## Obligations

The check looks at each corner case a program can reach, such as a division by 0 (`NUMBERS.md` lists them), and
gives it one of four answers:

| Answer | Meaning | Reported as |
|---|---|---|
| proved | never reached | nothing |
| witnessed | reached at a point the message names | a warning on `eval`; otherwise an error except for a lookup outside its table, or a case reached only at the const values given to `compile`, which warn |
| undecided | neither proved nor witnessed | a warning |
| refused | a budget ran out while deciding | a warning, naming the budget |

`--strict` makes every warning an error. `--lenient` makes the errors warnings, to look at a program before
fixing it.

## For developers: adding a refusal

- Make every refusal through one of the helpers (`over_resource`, `Meter::over`, `refuse_undecided`,
  `math::refusal_text`, `diagnostics.refusal`). Its first argument is the refusal's **site**, a name such as
  `math.work` or `fe.values`.
- Add the site's row to `tests/ledger/refusal_sites.tsv`: its kind, resource, place and what it refuses.
  `tests/test_refusal_sites.py` compares the file with the code, and fails on a refusal made without a site.
- A new budget or a changed default updates the table above (`tools/write_budget_table.py` prints it); a refusal a
  user can meet gets an example here.
- The kind and amounts travel as fields, not only as text: marble_math's `Error` and Python's
  `marble_quantum._native.math.Error` have `kind`, `resource`, `used`, `allowed` and `site`, and so does the front end's
  `MarbleError`.
