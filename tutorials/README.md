# Tutorials

MARBLE turns a matrix, written by its entries, into a quantum circuit that block-encodes it. There are two ways to
write the matrix, and this folder teaches both:

| | Writing in MARBLE directly | Writing in Python (experimental) |
|---|---|---|
| You write | a `.mb` file, in MARBLE's own language | a Python function under `@marble.program` |
| You run | the `marble` command | `program.compile(...)`, in a script or a notebook |
| It covers | the whole language | a subset of Python and numpy, which MARBLE translates into its language |
| Start with | `QUICKSTART.md`, then `../docs/LANGUAGE.md` | `00_quickstart.ipynb`, then `01_circulant.ipynb` and the reference below |

Both are the same compiler. The Python interface is a convenience: it translates the function into a program in
MARBLE's language and compiles that. Whatever it does not translate, write in MARBLE directly.

The folder also holds four walk-throughs that extend the compiler ([Extending MARBLE](#extending-marble)).

## Writing in MARBLE directly

A program is a text file. This one is `circulant.mb`, in this folder, without its comment:

```
param n
const a, b, c
[| a * [i == j] + c * [j == (i + 1) mod 2^n] + b * [i == (j + 1) mod 2^n] | i, j : Qubits n |]
```

`param n` is a size, and `const a, b, c` are numbers that you give when you compile. The last line is the matrix: its
entry at row i and column j, where `[c]` is 1 where the condition c holds and 0 elsewhere. The `marble` command reads
the file:

```
$ marble eval circulant.mb -p n=2 -c a=2 -c b=1 -c c=3
Qubits n <- Qubits n, at n = 2: 4 x 4
Exact values.
2  3  0  1
1  2  3  0
0  1  2  3
3  0  1  2
$ marble compile circulant.mb -p n=3 -c a=2 -c b=1 -c c=3 -o out
n = 3: α = 6, T = 19, R = 15, qubits = 4, gates = 30 -> out/n=3.qasm
```

`eval` prints the matrix at a small size. `compile` writes the circuit, and says its α and its counts.

### Start with the quickstart

`QUICKSTART.md` is a tour of the command in fifteen minutes, on three programs: a stencil compiled at 2^100 points, a
Hamiltonian where MARBLE beats the textbook construction, and a fixed matrix at the best α possible. The three
programs of the notebooks below are in this folder too, written in MARBLE: `circulant.mb`, `toeplitz.mb` and
`qft.mb`.

### The language in brief

| You want | You write |
|---|---|
| a size, and numbers given when you compile | `param n`, `param n >= 2`, `const a, b` |
| rows and columns | `i, j : Range N`, `Qubits n` (the values of n qubits), pairs as `Range N * Range 3` |
| an entry | `[i == j]` (1 where the condition holds, else 0), exact arithmetic, `(i + 1) mod N`, `if c then x else y`, `sum k : Range n. e` |
| a table | `table w : Range 3 -> Value = (4/9, 1/9, 1/36)`, read as `w[a]` |
| a definition | `def N = 2^n`, `def hop(s) = ((s.1 + 1) mod L, s.2)` |
| a matrix from matrices | `A + B`, `c * A`, `A @ B`, `A kron B`, `A'`, `sum k : Range n. A(k)` |
| a library | `use pauli(Qubits n) as q`, then `q.Z(k)` |

`../docs/LANGUAGE.md` is the whole language on one page, with a section for each of these rows and the Python spelling
beside each form.

### What you get back

`compile` prints a line for each circuit and writes its files into the directory given with `-o`: for each size the
circuit (`n=3.qasm`), the same circuit with its measurements written as gates (`n=3.unitary.qasm`, which a simulator
loads as one unitary), and `report.json`, which holds every circuit MARBLE found with its α and its counts. With
`--trace` it prints the compilation stage by stage, which the quickstart reads through. `../docs/NUMBERS.md` says what
each arithmetic expression means, and `../docs/REFUSALS.md` what to do when MARBLE refuses.

## Writing in Python (experimental)

A program is a Python function under `@marble.program`. It returns its matrix as a list of rows, as an expression of
`marble.Matrix` values, or as a numpy array:

```python
import marble_quantum as marble

@marble.program
def circulant(n: marble.Size, a: marble.Number, b: marble.Number, c: marble.Number):
    N = 2 ** n
    return [[a * (i == j) + c * (j == (i + 1) % N) + b * (i == (j + 1) % N) for j in range(N)] for i in range(N)]

result = circulant.compile(n=3, a=2, b=1, c=3)
```

MARBLE reads the function's source and never runs it: it translates the function into a program in its own language.
So a program is written in the part of Python described below. Anything else is refused, with a message that says
what to write instead. A matrix whose Python spelling is refused can still be written directly in a `.mb` file
(`../docs/LANGUAGE.md`).

### Start with the notebooks

Read them in this order. Each is stored with the outputs of a real run, so you can read it without running it.

| Notebook | What it teaches |
|---|---|
| `00_quickstart.ipynb` | A program and its results, and nothing else: the matrix it means, the circuit's α and counts at each size, the circuit, and the program in MARBLE's own language. It is the notebook to change: the program and what it is run at are in one cell, and the other cells work for any program. |
| `01_circulant.ipynb` | The whole path on one program, the banded circulant matrix of Camps, Lin, Van Beeumen and Yang (2024): the program, its exact matrix, compiling, what comes back (α, T gates, rotations, qubits, how close α is to the best possible), the circuit checked against the matrix, and the same program at 2^100 rows. |
| `02_toeplitz.ipynb` | The same three bands without the wrap-around corners, and a certified bound on α. |
| `03_qft.ipynb` | The quantum Fourier transform: exact phases, a unitary at α = 1, the textbook circuit. |

Each of the three numbered notebooks also leaves files to read afterwards. The same matrix in MARBLE's own language
sits beside it
(`circulant.mb`, `toeplitz.mb`, `qft.mb`). In `out/` are the full report of the compilation (`report.json`, every
candidate circuit, not only the one selected), its trace stage by stage (`trace.txt`), and the circuit files.

### Inputs

| You write | It means |
|---|---|
| `n: marble.Size` | a size, a whole number from 0 up, given when you compile. |
| `k: marble.Integer` | a whole number of either sign, given when you compile. |
| `c: marble.Number` | an exact number given when you compile: an `int`, a `Fraction`, or a `marble` value such as `marble.sqrt(2)`. |
| `marble.require(n >= 2)` | the least value of a size, written at the top of the body. |

A Python program has the same inputs as the program in MARBLE's own language: a `param` there is a `Size` here, and a
`const` is a `Number`. A float given at compile time is refused, since it has already lost its exact value: write
`compile(c=Fraction("0.1"))`, not `compile(c=0.1)`.

### Rows and columns

A matrix's rows and columns run over an index set:

| You write | The index runs over |
|---|---|
| `range(N)`, `range(2 ** n)` | 0 to N − 1. A size need not be a power of two. |
| `itertools.product(range(N), range(3))` | pairs; read a pair `p` as `p[0]` and `p[1]`. Write every factor: `repeat=` is refused. |
| `W = [(s, d) for s in range(N) for d in range(3)]` | the same pairs, named, so that rows and columns can both loop over `W`. |
| `Q = range(9)` | a named range. |

A row's entries are `[entry for j in ...]`, and the matrix is `[[entry for j in ...] for i in ...]`. A single list
`[entry for i in ...]` is a column. Every row has every column: a filter on the rows or columns
(`for i in range(N) if i > 0`) is refused, since Python would drop those rows. Keep them, with zero entries:
`(i > 0) * entry`. (Written in MARBLE directly, this is a subset type, which means exactly the full matrix with zero
rows: the clamped beam's free degrees of freedom in `../eval/programs/fem_q4_elasticity_beam.mb` are one.)

`itertools.product(...)` is written where it is looped over. Python uses up an iterator in its first loop, so a name
for it is refused: name a list of tuples instead.

An index of `range(2 ** n)` is held by n qubits: bit k of the index, `(i >> k) & 1`, is qubit k, and qubit 0 is the
lowest bit. A numpy reference must use the same order. `marble.kron(A, B)`, like numpy's `kron`, puts A on the higher
bits.

### Entries

| You write | It means |
|---|---|
| `i == j`, `j == (i + 1) % N`, `i < j` | a comparison is 1 where it holds and 0 elsewhere, so `(i == j)` is the identity. |
| `and`, `or`, `not` | join conditions. |
| `x if i < j else y` | x where the condition holds, y elsewhere. |
| `+`, `-`, `*`, `/`, `**`, `abs` | exact arithmetic: `1/3` is a third, never a float. |
| `//`, `%`, `&`, `\|`, `^`, `>>`, `<<` | integer arithmetic and bit operations on indices. `(x >> k) & 1` is bit k of x. |
| `x.bit_count() % 2` | the parity of x. |
| `sum(f(k) for k in range(n))` | a sum over an index; an `if` after it keeps only some terms. `math.prod` is the product. |
| `marble.sqrt`, `marble.exp`, `marble.log`, `marble.conjugate`, `marble.pi`, `marble.i`, `2j` | exact numbers. |
| `marble.root_of_unity(e, m)` | the phase e^(2πi·e/m). `marble.exp(2 * marble.pi * marble.i * e / m)` is read as the same phase. |
| `math.pi`, `math.e`, `math.tau`, `cmath.sqrt`, `cmath.exp`, `cmath.log`, `cmath.cos`, `cmath.sin` | the exact numbers and functions (`math`'s functions raise on a negative number where MARBLE's do not, so write `cmath`'s or `marble`'s). |

A number written inside the program is exact as written: `0.31` is 31/100 and `2j` is 2i.

### Tables

A list of numbers read at an index, `w[a]`, is a table. It can be written in the body or above the function:

```python
from fractions import Fraction

cx = [0, 1, 0, -1, 0, 1, -1, -1, 1]                    # whole numbers: an index table
w = [Fraction(4, 9), Fraction(1, 9), Fraction(1, 36)]   # fractions: a value table
```

A table is one of two kinds, decided by its entries:

- A list of `int`s is a table of whole numbers. What is read from it can be used in index arithmetic, as in
  `(i + cx[a]) % N`.
- A list that holds fractions is a table of values, such as weights. What is read from it is a number, and cannot be
  used in index arithmetic.

The two compile differently, so write a table the way its numbers are used: a table of whole-number weights is
written with `Fraction(3)`, not `3`.

A list above the function is a Python object before MARBLE sees it, so a float there has already lost its exact value.
Write `Fraction("0.31")` there; MARBLE refuses a float. A nested list, read as `A[i][j]`, is a table over pairs.

A read outside a Python list is refused where its value reaches the matrix, since Python raises IndexError past a list's
end and counts a negative position from the end.

A table has a fixed length, so no table grows with a size. A list built over a size, as `[f(i) for i in range(N)]`,
is refused: write `f(i)` where it is read.

### Helpers and libraries

A Python function that the program calls is read as part of the program, as `dot(a, b)` here:

```python
def dot(a, b):
    return cx[a] * cx[b] + cy[a] * cy[b]
```

A function cannot take an index set as an argument. Matrices built over an index set belong in a library: a class
deriving from `marble.Library`, whose `__init__` keeps the index set and whose methods return matrices:

```python
class Pauli(marble.Library):
    def __init__(self, R):
        self.R = R

    def Z(self, p):
        return marble.Matrix([[(-1) ** ((j >> p) & 1) * (i == j) for j in self.R] for i in self.R])

    def X(self, p):
        return marble.Matrix([[(i == j ^ 1 << p) for j in self.R] for i in self.R])


@marble.program
def tfim_ring(n: marble.Size, J: marble.Number, h: marble.Number):
    marble.require(n >= 3)
    q = Pauli(range(2 ** n))
    return sum(-J * q.Z(k) @ q.Z((k + 1) % n) - h * q.X(k) for k in range(n))
```

### Matrices

| You write | It means |
|---|---|
| `marble.Matrix(rows)` | turns a list of rows into a matrix. A list of rows must be wrapped this way before `+`, `-`, `@`, or `*` and `/` by a number. |
| `A.T`, `A.conj()`, `A.dot(B)` | numpy's transpose, conjugate and product. |
| `marble.kron(A, B)`, `marble.kron(A, B, C)` | the Kronecker product, of two or more. |
| `marble.block_diag(M(k) for k in range(2))` | the direct sum of a family of `marble.Matrix` blocks. |
| `marble.transpose(A)`, `marble.conjugate_transpose(A)` | as named. |

### numpy

A program can also be written with numpy. MARBLE translates each numpy call below into the formula it stands for, so
`a*np.eye(N) + c*np.eye(N, k=1) + b*np.eye(N, k=-1)` is the Toeplitz program. MARBLE never runs numpy.

| You write | It means |
|---|---|
| `np.eye(N)`, `np.eye(N, M, k=1)`, `np.identity(N)`, `np.zeros(shape)`, `np.ones(shape)` | the identity, a band, and the constants 0 and 1. |
| `np.arange(N)`, `np.arange(a, b)`, `r[:, None]`, `r[None, :]` (or `np.newaxis`) | the index values themselves, as a column or a row for broadcasting. |
| `np.array(rows)` | an array from a list of rows or from a `marble.Matrix`. |
| an array or a list defined above the function | an array of whole numbers, or of exact ones (`dtype=object`, holding `Fraction`s). A list is read as an array where it meets one. |
| `np.diag(v)`, `np.diag(v, k=1)`, `np.diag(A)` | a vector along a diagonal; the diagonal of a square matrix. |
| `+ - * / **`, comparisons, `% // & ^ \| << >>` on whole numbers, `np.exp`, `np.sqrt`, `np.abs`, `np.cos`, `np.sin`, `np.pi`, `1j` | entry by entry, with broadcasting. A comparison gives a mask of conditions: `&`, `\|` and `~` are and, or and not, and a mask times a number keeps the number where the condition holds. |
| `@`, `np.matmul`, `np.dot`, `np.linalg.matrix_power(A, 3)` | the matrix product, and a power as repeated products. |
| `np.kron(A, B)`, `functools.reduce(np.kron, [A, B, C])` | the Kronecker product. Its rows are pairs of indices. It can be added to a Kronecker product with the same split, to an identity, to a zero or to a number, and to nothing else. |
| `np.outer(u, v)`, `np.roll(A, s, axis=1)`, `A.T` | the outer product; the entries shifted around an axis; the transpose. |
| `np.where(c, x, y)`, `x if c else y` | x where c holds and y elsewhere, for arrays of one shape. |
| `np.block([[A, B], [C, D]])` | the block matrix, for blocks of one shape. Its rows are pairs: the block, then the row within it. |
| `A[i, j]`, `A[i]`, `A[:, j]`, `A.sum()`, `A.sum(axis=1)`, `np.sum` | an entry, a row, a column; a sum over one axis or over all. |
| `sum(np.eye(N, k=d) for d in range(3))` | a sum of arrays over an index. |
| `marble.Matrix(A)`, `M + A`, `M @ A` | an array as a `marble.Matrix`, and the two together in `+`, `-` and `@`. |
| `scipy.linalg.toeplitz(c)` | scipy's Toeplitz matrix, from a vector. |

Where numpy's own result depends on how it stores numbers, MARBLE keeps the mathematical meaning:

- Numbers are exact. numpy's floats round and its integers wrap; here `v ** -1` is a fraction, and a `dtype=` of
  float or complex changes nothing.
- The rows of a Kronecker product or of a block matrix are pairs, where numpy numbers them in one flat range. The
  matrix is the same.

MARBLE refuses the few things that have a meaning only through numpy's flat numbering, or through its arithmetic on
masks. A mask is an array of conditions. A comparison gives one, and so do `np.where`, `np.kron`, `np.block` and a
list when they are built from comparisons.

- Rolling a matrix with no `axis`, or reading a Kronecker product's rows by their flat position.
- `+` or `@` of two masks, which numpy reads as "or" and arithmetic reads as a count.
- `-` of a mask, numpy's old "not".

Any other numpy call is refused with one message: this numpy translation is not available; write the program
directly in a `.mb` file, or file a bug asking for the spelling to be supported.

### What you get back

`program.matrix(n=3)` is the matrix itself, exactly, at that size, up to 256 rows. `float(entry)` and
`complex(entry)` give an entry as a Python number. `program.compile(n=3)` is the compilation at that size. Its α and
bounds are exact too, and can be long expressions: `float(result.alpha)` gives the number.

| Attribute | What it is |
|---|---|
| `alpha` | α, exactly: α times the circuit's block is the matrix. α is never below σ₁, the matrix's largest singular value. |
| `alpha_lower_bound` | a proved lower bound on σ₁, so on every α; `None` where MARBLE proved none at this size. |
| `t_count`, `rotation_count`, `qubits`, `gate_count` | the circuit's counts. |
| `cheapest` | the result of least α·(T + R), where it is another one. |
| `refusal` | why no circuit was written at this size, else `None`. A circuit past the gate limit is not written; `compile(..., circuit_gates=...)` raises the limit. |
| `circuit().qasm()` | the circuit as OpenQASM 3; it may measure and postselect. |
| `circuit().unitary_qasm()` | the same circuit with its measurements written as gates: load it with `qiskit.qasm3.loads` and compare α times its block with `program.matrix(...)`, as the notebooks do. |

A circuit has more qubits than its matrix's index, often many more (`qubits`). Simulating it, as that check does, takes
memory for 2^qubits amplitudes, so check circuits of about 20 qubits or fewer that way, and larger programs by their
matrix at a small size.

### From Python to a `.mb` file

A Python program gives its own text in MARBLE's language:

```python
print(circulant.mb_text())        # the program, as the text of its `.mb` file
circulant.write_mb_files('out')   # out/circulant.mb, and a file for each library class the program uses
```

The `marble` command reads the files written, so a program can start in Python and go on in MARBLE directly.

### When a piece falls back

MARBLE compiles the formula you write. Two ways of writing the same matrix can compile to different circuits. A warning
that a piece is built by a fallback means that piece is loaded value by value: the result is correct, but its gates
grow with the matrix. Another way to write the same piece often has an efficient circuit:

- Write a grid's sites as a tuple, `itertools.product(range(N), range(N))` read as `s[0]` and `s[1]`, not as one
  index taken apart with `s // N` and `s % N`. The 3-D Laplacian written the second way has α 768 instead of 12 at 64
  sites, and from 2^15 sites on its circuit is past the gate limit.
- Write two conditions that differ, such as `(i == 0) != (j == 0)`, as the sum of the two cases:
  `(i == 0) * (j > 0) + (i > 0) * (j == 0)`.
- Write a count of bits compared with a number, such as the hypercube's edges `(i ^ j).bit_count() == 1`, as a sum
  over the bits: a library method that flips bit k, summed as `sum(q.X(k) for k in range(n))`.
- Write a grid in two dimensions as a sum of Kronecker products, one factor for each axis, as in
  `kron(T, I) + kron(I, T)`.

`../docs/REFUSALS.md` lists every message.

### Running the notebooks

On Google Colab, nothing needs to be installed first: open a notebook from its badge in the table below. Its first
code cell installs MARBLE there. In the three numbered notebooks it also installs Qiskit and fetches the notebook's
`.mb` file. Anywhere else, that cell does nothing.

| Notebook | |
|---|---|
| `00_quickstart.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/uw-qsl/marble-quantum/blob/main/tutorials/00_quickstart.ipynb) |
| `01_circulant.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/uw-qsl/marble-quantum/blob/main/tutorials/01_circulant.ipynb) |
| `02_toeplitz.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/uw-qsl/marble-quantum/blob/main/tutorials/02_toeplitz.ipynb) |
| `03_qft.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/uw-qsl/marble-quantum/blob/main/tutorials/03_qft.ipynb) |

On your own machine, with `pip install marble-quantum qiskit qiskit-qasm3-import`, or from this folder with the
repository set up (`tools/setup.sh`, see `../README.md`):

- in Jupyter, with a kernel whose Python can import `marble_quantum` (for example,
  `../.venv/bin/python -m pip install notebook`, then `../.venv/bin/jupyter notebook`);
- or as a script: copy the code cells, in order, into a `.py` file in this folder and run it with `../.venv/bin/python`.

A program must be in a file or a notebook cell: MARBLE reads the function's source, which a plain interactive prompt
does not keep. The notebooks' cells are plain Python. The three numbered notebooks check circuits with numpy and
Qiskit, which setup installs, and one of their cells runs the `marble` command, without printing, to leave the
report, the trace and the circuit files in `out/`. `tests/test_tutorials.py` runs every code cell of the notebooks
against the build under test. It holds each numbered notebook's program to the `.mb` file beside it, and it runs the
quickstart's other cells unchanged on a second program.

## More programs

- The evaluation's programs in MARBLE's own language, in `../eval/programs/`, and the same programs in Python in
  `../eval/python/`. `../eval/python/check.py` checks that each pair has the same matrix and compiles the same.
- 83 more programs in MARBLE's own language, in `../tests/programs/corpus/`.
- `QUICKSTART.md`, a tour of the `marble` command on three of the evaluation's programs.

## Extending MARBLE

Each of these adds something MARBLE does not have. Its folder holds a short walk-through (`README.md`), the finished
files as they go into the tree, every edit to an existing file (`edits.diff`), and the change written up as a pull
request (`PULL_REQUEST.md`). `EXTENDING.md` is the guide they follow.

| Walk-through | What it adds |
|---|---|
| [`new_rules/01_or_split/`](new_rules/01_or_split/README.md) | An exploration rule, the simplest kind: `[c or d]` is `[c] + [d] − [c]·[d]`. Its Lean proof, its header, where it is registered, its description and its tests. |
| [`new_rules/02_shift_interval/`](new_rules/02_shift_interval/README.md) | A rule with a side condition and a whole-number quotient. For k ≥ 0 and integer c, `[e >> k == c]` tests an interval of e. |
| [`new_constructions/01_shifted_xor/`](new_constructions/01_shifted_xor/README.md) | A construction built from one gate family: the permutation y ↦ y xor (y >> k) (the Gray code for k = 1), by CNOTs. |
| [`new_constructions/02_reflection/`](new_constructions/02_reflection/README.md) | A construction with a temporary qubit and a phase: c·(I − 2·J/N), the reflection about the uniform vector. |

These four changes are not part of MARBLE's compiler. The build compiles each header and runs its tests where it is
(`marble_tutorial_tests`), and `tests/test_extension_examples.py` holds each `edits.diff` to the tree.

To run one tutorial rule's tests, build the tutorial executable and filter by the rule's name with its spaces removed,
from the repository's root:

```sh
ninja -C build/dev marble_tutorial_tests
build/dev/compiler/unittests/marble_tutorial_tests --gtest_filter='*/RuleProperties.*/Tutorialorsplit:*/TutorialPositionedRightSides.*/orsplit:Tutorial/ApplicableSpellings.*/orsplit'
```
