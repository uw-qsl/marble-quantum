# The MARBLE language

A MARBLE program is a text file, `NAME.mb`, that gives a matrix by a formula for its entries. This page is the whole
language. What you write in a `.mb` file is what MARBLE compiles.

The Python interface (`../tutorials/README.md`) is a convenience on top of this language: `@marble.program` translates a
subset of Python and numpy into it. The tables below give the Python spelling beside each form, as it reads after
`import marble_quantum as marble`. A Python spelling outside that subset is refused, and a few forms here have no
Python spelling. Write those programs in a `.mb` file.

## A program

```
# The banded circulant matrix: a on the diagonal, c just above it, b just below it, and the two corners that close
# the ring.
param n
const a, b, c
[| a * [i == j] + c * [j == (i + 1) mod 2^n] + b * [i == (j + 1) mod 2^n] | i, j : Qubits n |]
```

A program is its declarations, one to a line, and then one expression, the matrix.

- `param n` declares a size. The program gives the matrix at every n, and you choose the sizes when you compile.
- `const a, b, c` declares numbers that you give when you compile.
- `[| e | i, j : Qubits n |]` is the matrix whose entry at row i and column j is e, for i and j from 0 to 2^n − 1.
- `[c]` is 1 where the condition c holds and 0 elsewhere, so `[i == j]` is the identity.
- A comment runs from `#` to the end of its line. Names are case-sensitive.

The `marble` command reads the file:

```
$ marble check circulant.mb
type: Qubits n <- Qubits n
domain: no constraint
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

- `check` gives the matrix's type, its rows `<-` its columns, and its domain: the sizes the program is defined for.
- `eval` prints the matrix at a small size.
- `compile` writes its files into the directory given with `-o` (the current one without it), and prints a line
  for each circuit: its α, its T gates, rotations (R), qubits and gates, and its file. For each size it writes the
  circuit, `n=3.qasm`, and the same circuit with its measurements written as gates, `n=3.unitary.qasm`, which a
  simulator loads as one unitary. Where the circuit of least overall cost is another one, it is `n=3.cost.qasm`.
  `report.json` holds every circuit MARBLE found, with its α and its counts, and `--trace` prints the compilation
  stage by stage.

`../tutorials/QUICKSTART.md` is a tour of what the three commands print and write.

A warning that a piece is built by a fallback means that MARBLE has no efficient circuit for that piece as it is
written. The result is correct, but the piece is loaded value by value: its gates grow with the matrix, and past the
gate limit no circuit is written at that size. Another way to write the same piece often has an efficient circuit;
`../tutorials/README.md` lists the usual cases.

## Inputs

| You write | It means | In Python |
|---|---|---|
| `param n` | a size: a whole number from 0 up, chosen when you compile (`-p n=3`). | `n: marble.Size` |
| `param n >= 2` | a size with a least value. | `marble.require(n >= 2)` |
| `const a, b` | exact numbers given when you compile (`-c a=1/2`). | `a: marble.Number` |

`eval` and `compile` take one flag for each input, as in `-p n=2 -p m=1 -c J=1 -c h=1/2`. `compile` also takes
several sizes of one parameter at once, `-p n=3,100`.

## Rows and columns

A matrix's rows and columns each run over a type, a set of index values:

| You write | Its values | In Python |
|---|---|---|
| `Range N` | 0 to N − 1. N is a number, a `param`, a `def` of a size (`def N = 2^n`), or a size in parentheses, as `Range (n + 1)`. | `range(N)` |
| `Qubits n` | 0 to 2^n − 1, the values of n qubits. It is `Range (2^n)`, and takes a size in parentheses too, as `Qubits (2 * L)`. | `range(2 ** n)` |
| `Range N * Range 3` | pairs. A pair p has the parts `p.1` and `p.2`: parts count from 1. | `itertools.product(range(N), range(3))`, read as `p[0]` and `p[1]` |
| `type Site = Range L * Range L` | a name for a type. | `Site = [(x, y) for x in range(L) for y in range(L)]` |
| `{x : Range N \| x > 0}` | every value of `Range N`. The rows and columns where the condition fails stay in the matrix, as zeros. | none: write the factor, `(i > 0) * entry` |
| `Unit` | one value. A matrix with `Unit` columns is a column vector. | a list with one `for` |

A matrix has one row for each value of its row type, so a matrix over `Range 3` is 3 × 3. A product keeps its parts
apart: `Range 2 * Range 4` and `Range 8` both have eight values and are different types. A product's values are in
order with the first part slowest, (0, 0), (0, 1), (0, 2), (1, 0), and so on: `eval` prints rows and columns in that
order.

## Matrices

| You write | It means | In Python |
|---|---|---|
| `[\| e \| i : T, j : U \|]` | the matrix of entries e: the first variable is the row, over T, and the second the column, over U. `i, j : T` gives both the type T. | `[[e for j in U] for i in T]` |
| `[\| e \| i : T \|]` | a column vector. | `[e for i in T]` |
| `A + B`, `A - B`, `c * A` | sums, and a matrix times a number. To divide by c, write `(1 / c) * A`. | the same, on `marble.Matrix` values |
| `A @ B` | the matrix product. | `A @ B` |
| `A kron B`, `A kron B kron C` | the Kronecker product, of two or more. Its rows are tuples: A's row, then B's, then C's. | `marble.kron(A, B)`, `marble.kron(A, B, C)` |
| `A'` | the conjugate transpose. | `marble.conjugate_transpose(A)` |
| `transpose(A)`, `conj(A)` | the transpose, and the conjugate of every entry. | `A.T`, `A.conj()` |
| `sum k : Range n. A(k)` | a sum of matrices over an index, of any type. Several indices are written `sum k : Range n, s : Range 2. A(k, s)`. | `sum(A(k) for k in range(n))` |
| `dsum k : Range 3. A(k)` | the direct sum: the blocks A(0), A(1), A(2) along the diagonal. | `marble.block_diag(A(k) for k in range(3))` |

The two-dimensional Laplacian on an N × N grid, as a sum of Kronecker products:

```
param N
def T = [| [i == j + 1] + [j == i + 1] - 2 * [i == j] | i, j : Range N |]
def I = [| [i == j] | i, j : Range N |]
T kron I + I kron T
```

## Entries

| You write | It means | In Python |
|---|---|---|
| `[i == j]`, `[i != j]`, `[i < j]`, `[i <= j]` | a bracket: 1 where the condition holds, 0 elsewhere. | `(i == j)`, `(i != j)`, `(i < j)`, `(i <= j)` |
| `and`, `or`, `not` | join conditions inside a bracket. | the same |
| `if c then x else y` | x where c holds, y elsewhere. | `x if c else y` |
| `+`, `-`, `*`, `/`, `^` | exact arithmetic. `^` is the power. | `+`, `-`, `*`, `/`, `**` |
| `div`, `mod` | the whole-number quotient, rounded down, and the remainder. | `//`, `%` |
| `&`, `xor`, `<<`, `>>` | bit operations on whole numbers. | `&`, `^`, `<<`, `>>` |
| `bit(x, k)`, `parity(x)` | bit k of x, where bit 0 is the lowest; the parity of x's bits. | `(x >> k) & 1`, `x.bit_count() % 2` |
| `sum k : Range n. e`, `prod k : Range n. e` | a sum and a product over an index. | `sum(e for k in range(n))`, `math.prod(e for k in range(n))` |
| `im`, `pi`, `sqrt(x)`, `exp(x)`, `log(x)`, `conj(x)` | exact numbers and functions. | `1j`, `marble.pi`, `marble.sqrt(x)`, `marble.exp(x)`, `marble.log(x)`, `marble.conjugate(x)` |
| `phase(e, m)` | the phase e^(2πi·e/m). `exp(2 * pi * im * e / m)` is read as the same phase. | `marble.root_of_unity(e, m)` |

Every number is exact: `0.31` is 31/100, and `1/3` is a third, never a float. A number is one of two kinds:

- an **Index** is a whole number by its form: an index variable, a `param`, digits, a bracket, and their sums,
  products, `div`, `mod` and bit operations;
- a **Value** is any number: a division, a square root, a `const`.

An Index is used as a Value wherever a Value is needed. A Value never becomes an Index. So a comparison, as in
`[j == (i + 1) mod N]`, takes an Index on both sides, and so does the position at which a table is read. `NUMBERS.md`
gives every arithmetic expression's meaning, corner cases included.

The quantum Fourier transform on N values, for any N:

```
param N
[| phase(i * j, N) / sqrt(N) | i, j : Range N |]
```

## Tables

A table is a fixed list of numbers, read at an index:

```
param n
table vel : Range 3 -> Index = (1, -1, 0)
table w   : Range 3 -> Value = (4/9, 1/9, 1/36)
[| w[a.2] * [a.1 == (b.1 + vel[a.2]) mod 2^n] * [a.2 == b.2] | a, b : Qubits n * Range 3 |]
```

- `vel[a]` reads the table at a. A table's entries are fixed in the program: no flag sets them.
- A table over pairs lists its entries in the order of the pairs, the first part slowest, and is read as `t[i, j]`:
  `table t : Range 2 * Range 2 -> Value = (1, 2, 3, 1/2)` has `t[0, 1]` = 2 and `t[1, 0]` = 3.
- An `Index` table holds whole numbers, and what is read from it can be used in index arithmetic, as `vel` is here.
  A `Value` table holds any numbers, such as weights.
- In Python a table is a list, `vel = [1, -1, 0]` and `w = [Fraction(4, 9), Fraction(1, 9), Fraction(1, 36)]`: a list
  of `int`s is an `Index` table and a list with fractions is a `Value` table.

## Definitions

`def` names an expression of any kind, a number, a condition or a matrix. It can take arguments:

```
param L
type Site = Range L * Range L
def right(s) = ((s.1 + 1) mod L, s.2)
[| [t == right(s)] | t, s : Site |]
```

A use of a definition is replaced by its body before the program is checked, so a definition costs nothing and cannot
call itself. In Python a definition is an assignment in the function, `N = 2 ** n`, or a function that it calls.

## Libraries

A library is a file `NAME.mb` of declarations that begins with `library NAME(R)`, where R stands for a type. MARBLE's
own library `pauli` holds the Pauli matrices `Z(p)`, `X(p)` and `Y(p)` on bit p of an index, and the Jordan-Wigner
operators `Zbelow(p)`, `gamma0(p)` and `gamma1(p)` (`frontend/lib/pauli.mb`). It begins:

```
library pauli(R)
def Z(p) = [| (-1)^bit(j, p) * [i == j] | i, j : R |]
def X(p) = [| [i == j xor (1 << p)] | i, j : R |]
def Y(p) = [| im * (-1)^bit(j, p) * [i == j xor (1 << p)] | i, j : R |]
```

A program brings a library in with `use`, giving the type. With `as q`, the library's names are written `q.Z`. The
transverse-field Ising model on a ring of n spins:

```
param n >= 3
const J, h
use pauli(Qubits n) as q
sum k : Range n. -J * q.Z(k) @ q.Z((k + 1) mod n) - h * q.X(k)
```

A library is looked for beside the program, then in each directory given with `--lib`, then among MARBLE's own
(`frontend/lib/`). In Python a library is a class that derives from `marble.Library`.

## How expressions group

Operators group as Python's do: `^` before unary `-` (so `-1^2` is −1), then `*`, `/`, `div`, `mod`, `@` and `kron`,
then `+` and `-`, the shifts, `&`, `xor`, the comparisons, `not`, `and`, `or`. Three rules turn a likely mistake into
an error instead of a different matrix:

- `mod` or `div` beside `+` or `-` needs parentheses. `i + 1 mod N` is refused: write `(i + 1) mod N`.
- `sum`, `prod`, `dsum` and `if` take everything to their right, and are never an operand: write `1 + (sum k : T. e)`.
- `@` beside `kron` needs parentheses.

## From a Python program

A program written in Python gives its own text in this language, and writes it as files:

```python
print(circulant.mb_text())        # the program, as the text of its `.mb` file
circulant.write_mb_files('out')   # out/circulant.mb, and a file for each library class the program uses
```

So a program can start in Python and go on in its `.mb` file.

## More programs

- `tutorials/circulant.mb`, `toeplitz.mb` and `qft.mb`, the tutorials' three programs.
- The evaluation's 56 programs in `eval/programs/`. `eval/python/` has 53 of them in Python as well.
- 83 more in `tests/programs/corpus/`.
- `REFUSALS.md` lists every message the `marble` command gives, and what to write instead.
