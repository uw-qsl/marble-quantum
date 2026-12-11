# Numbers in MARBLE

What each arithmetic expression in a program means, including the corner cases (dividing by 0, a negative power, a
fraction where an integer is expected), and how to write what you mean. Every example below is a whole program; run
it with `marble eval FILE`.

## Every number is exact

A scalar expression is an exact complex number, never a float. Square roots and powers are the principal ones:

```
[| [i == j] * sqrt(i - 1) | i, j : Range 3 |]
```

gives the diagonal (√−1, √0, √1) = (i, 0, 1).

The type checker sorts numbers in two kinds:

- an **Index** is an integer by its form: a variable, a parameter, an integer literal, a bracket `[b]`, and their sums,
  products, `if`s, `div`, `mod`, bitwise operations and, where an Index is needed, powers;
- a **Value** is any number: a division, a square root, a const, a power where no Index is needed.

An Index is promoted to a Value wherever one is needed. A Value never becomes an Index or a Bool (the **promotion rule**):

```
[| [i == j] * (if i / 2 then 1 else 0) | i, j : Range 3 |]
```

```
error[type]: the condition of `if` must be a Bool, but it is a Value; a Value never becomes an Index or a Bool
(the promotion rule)
```

Write the comparison you mean, such as `if i div 2 == 0`.

## The operations

| Operation | Meaning | Corner case |
|---|---|---|
| a + b, a − b, a · b, −a | exact | |
| a / b | exact | a / 0 = 0 (`zero`) |
| a ^ e, e an integer | a^e; for e < 0, 1 / a^(−e) | 0^e = 0 for e < 0 (`zero`); 0^0 = 1 |
| a ^ t, t not an integer | the principal power, exp(t · log a) | 0^t = 0 for t ≠ 0 (`zero` where Re t < 0) |
| e div m, of Indices | ⌊e / m⌋ | e div 0 = 0 (`modulus`) |
| e mod m, of Indices | e − m · (e div m) | e mod 0 = e (`modulus`) |
| e < f, e ≤ f, e > f, e ≥ f, of Indices | compares them | |
| e == f, e != f, of Indices | equality (tuples by component) | |
| e xor f, e & f, e << k, e >> k, parity(e), of Indices | two's complement, ⌊e / 2^k⌋, the parity of \|e\| | a negative shift goes the other way (`shift`) |
| t[e], e an Index | the table's entry at e | 0 outside the table (`lookup`) |
| sqrt, exp, log, conj, phase(e, m) | principal, exact | log 0 = 0 (`zero`); phase(e, 0) = 1 (`modulus`) |
| [b], if b then x else y, sum, prod | 1 where b holds, else 0; the branch b picks; the sum; the product | |

Each corner case gives the program a value everywhere, so every program has a matrix. The name in parentheses is the
case's **obligation**: the check looks for a point of the program where it is reached.

## Corner cases are checked

Dividing by `i` reaches 1/0 at i = 0:

```
[| [i == j] / i | i, j : Range 3 |]
```

```
error[zero]: `[i == j] / i` reaches the convention "s / 0 = 0" at i = 0, j = 0, where [i == j] holds; the obligation is i != 0
```

A reached corner case is an error, because it is usually a mistake. If 0 is what you mean, say so with a guard,
`[i == j and i != 0] / i`, which checks cleanly and gives the diagonal (0, 1, 1/2). `--lenient` reports the
errors as warnings instead.

Two cases are only warnings. A lookup outside its table is one, since a table is often meant to be 0 past its end:

```
table t : Range 2 -> Value = (10, 20)
[| [i == j] * t[i] | i, j : Range 3 |]
```

```
warning[lookup]: `t[i]` reaches the convention "a lookup outside its table is 0" at i = 2, j = 2, where [i == j] holds;
the obligation is each index of t[...] is a value of the table's index type; write the band as a guard: `[i >= 0 and i < 2] * t[i]`
```

The other is a case reached only at the const values you give to `marble compile`. A case the check can neither
prove nor witness is a warning too. `--strict` makes every warning an error.

## Powers

`2^(i - 1)` at i = 0 is 2^(−1) = 1/2, a fraction:

```
[| [i == j] * 2^(i - 1) | i, j : Range 3 |]
```

gives the diagonal (1/2, 1, 2). Where no Index is needed, a power is an ordinary number, so it can be a fraction. Where
an Index is needed (an operand of an integer operation or of a comparison, a table's index, an item of a tuple), a power
of Indices is an Index, whatever its exponent. An Index cannot be a fraction, so a negative exponent there reaches a
convention: the value is 0, except that the bases 1 and -1 keep their values. Like s / 0 = 0, this is an obligation,
proved or witnessed under the guards around it:

```
[| [j == 2^(i - 1)] | i, j : Range 3 |]
```

```
error[power]: `2 ^ (i - 1)` reaches the convention "an Index power at a negative exponent is 0" at i = 0; the obligation
is i - 1 >= 0; guard it with `[i - 1 >= 0]`
```

`[i > 0] * [j == 2^(i - 1)]` is proved. So is every power whose exponent stays at 0 or more over the range of its
variable, the variable of a comprehension, a `sum` or a `prod`: bit reversal's
`sum k : Range n. bit(i, k) * 2^(n - 1 - k)` is one. A bound on a parameter is a guard too, and the error names the
bound where it can work one out: for `2^(n - 3)` under `param n`, it says that `param n >= 3` rules the case out. A
sum's pin can move a variable past its range (`[k == i - 1] * 2^k`), but only under the false guard it leaves, where the
power is read and multiplied by 0.

An entry of an Index table is an integer on the whole domain, in parameters and their powers. So its power has no
convention to fall back on (`2^(n - 1)` needs `param n >= 1`, and the error says so), and a bracket or an `if` in it cannot
read a parameter: write that where the table is read.

A size must be an Index, so a power in a size adds its condition to the domain:

```
param n
[| [i == j] | i, j : Range (2^(n - 1)) |]
```

```
type: Qubits (n - 1) <- Qubits (n - 1)
domain: n >= 1
```

## Floors

`div` and `mod` round down, toward −∞. With the column picking the operation:

```
[| [j == 0] * ((i - 7) div 2) + [j == 1] * ((i - 7) mod 2) | i, j : Range 3 |]
```

gives −7 div 2 = −4 and −7 mod 2 = 1, then −3 and 0, then −3 and 1. (Without the parentheses around `(i - 7) div 2`
the parser asks for them: `div` next to `+` is easy to misread.)

`/` is exact and gives a Value; `div` rounds down and gives an Index, and takes Indices: `i div 2`, never
`(i / 2) div 1`. A complex number has no order, so it has no floor and no `<`. A fraction is not a position either, so
`[j == i / 2]` is an error: write `[2 * j == i]`.

## For developers: who decides what

The front end and the compiler agree on each number's meaning because each choice is made in one place:

- **Integer or number power.** The front end decides whether a `^` is an integer power: by its form, its domain, or a position.
  The compiler sorts a formula by its form, where a bracket and an `if` are numbers, so the front end writes an operand with
  one as `(e) div 1`, an integer to both.
  It writes a number power of an integer base with the base as a number, `2.0 ^ (-k)`, so a Value position never reads
  an integer power's convention.
- **Integer operations read integers.** The type checker refuses a Value there (the promotion rule). Below it,
  marble_math's formula builder still writes a non-integer operand of `&`, `xor`, a shift or `parity` as its floor,
  `x div 1`. Rewrites keep each node's kind: the pieces of a number power are number powers.
- **Canonical forms.** marble_math keeps an integer operation on integers: X / L, a fraction over a constant, through
  the integer operation of X (`(A / L) div (M / K)` is `(A K) div (M L)`; a lookup at X / L is
  `[L divides X] · entry(X div L)`), and any other number through the atom `floor(x)`. A number exponent p/2 is a
  power of `sqrt`; any other is the atom `spow(s, t)`.
- **Range analysis** answers "unknown" for a number that is not an integer by its form.
- **Obligations** are decided once, by the compiler's obligations pass: a number power is a `zero` site, an integer
  power a `power` site.
- **Display.** The strict evaluator keeps closed expressions in marble_math. The command prints rational components
  exactly and rounds other components only when the requested digits can be certified.
- **Tests** compare circuits with the independent Python evaluator, `marble.evaluate_with_doubles`, which marks
  entries reached by approximate arithmetic, and with `tests/numbers_oracle.py`, which evaluates the program as
  written, exactly where it can.
