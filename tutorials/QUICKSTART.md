# MARBLE in fifteen minutes

Three programs from the evaluation, each showing one thing MARBLE does: a stencil compiled at 2^100 points, a
Hamiltonian where MARBLE beats the textbook construction, and a fixed matrix encoded at the best α possible. This tour
is for writing in MARBLE directly: it uses the `marble` command on `.mb` programs, whose language `../docs/LANGUAGE.md` gives
in full on one page. For writing in Python, start from `README.md` in this folder.

Run `tools/setup.sh` first (`../README.md`), and put the repository's `.venv/bin` on your PATH. Then, from the
repository's root, copy the three programs into a scratch directory and work there:

```
mkdir -p /tmp/tour && cp eval/programs/{laplacian_periodic_unit_interval,tfim_ring,lbm_bgk_collision_d2q9}.mb /tmp/tour
cd /tmp/tour
```

## 1. A stencil at every size: the periodic Laplacian

```
# The three-point Laplacian on the periodic unit interval, 2^n points, spacing h = 1/2^n.
param n
[| 4^n * ([j == (i + 1) mod 2^n] - 2 * [i == j] + [j == (i - 1) mod 2^n]) | i, j : Qubits n |]
```

This is the matrix with entry 4^n · ([j = i + 1] − 2[i = j] + [j = i − 1]) at row i, column j:

- `[| e | i, j : Qubits n |]` is the matrix whose entry at (i, j) is e, for i and j from 0 to 2^n − 1.
- `[c]` is 1 where the condition c holds and 0 elsewhere, so `[i == j]` is the identity.
- `param n` makes n a parameter: the program describes the matrix at every size, and you pick sizes when you compile.

Check what the program means before compiling it:

```
$ marble check laplacian_periodic_unit_interval.mb
type: Qubits n <- Qubits n
domain: no constraint
$ marble eval laplacian_periodic_unit_interval.mb -p n=2
Qubits n <- Qubits n, at n = 2: 4 x 4
Exact values.
-32   16    0   16
 16  -32   16    0
  0   16  -32   16
 16    0   16  -32
```

`check` gives the matrix's shape (2^n × 2^n) and the sizes it is defined for (here, every n). `eval` prints the matrix
itself at a small size. Now compile it at 8 and at 2^100 points:

```
marble compile laplacian_periodic_unit_interval.mb -p n=3,100 -o lap --trace
```

`lap/` gets a circuit for each size, `n=3.qasm` and `n=100.qasm` (each also as a `.unitary.qasm` file, used below), with
`report.json` and `trace.txt`. The trace walks through the compilation in eleven stages. Stage 8 lists the candidate
circuits MARBLE found and their costs at each size:

```
- (2^(2 * n) · (map⟨+ k mod M⟩ + map⟨+ k mod M⟩) + -2^(2 * n + 1) · diagonal⟨identity⟩)   [least α and least α·(T + R)]
    α = 2^(2 * n + 1) + 2 * (2^(2 * n))
    certified efficient: its gates polylog in the parameters
    at n = 3: α = 256.0000000, T = 28, R = 0, qubits = 8: counted from the written circuit
    at n = 100: α = 6.427752177e+60, T = 804, R = 0, qubits = 202: counted from the written circuit
...
- entry loader⟨per-value loader⟩
    ...
    at n = 100: α = 8.148143905e+90, T = 0, R = 1606938044...2835301376 (61 digits), qubits = 201: priced upper bounds
```

The first candidate is the one MARBLE chose: a shift forward, a shift back and a constant diagonal, which are exactly the
formula's three terms. At 2^100 points it needs 202 qubits and 804 T gates, counted from the written circuit. The last
candidate is the fallback, which loads the matrix entry by entry. Its rotation count grows with the matrix and is past
10^60 at the same size. MARBLE picks only among circuits it has proved efficient (gates polylog in the size), so the
fallback never wins here.

Stage 9 says how good the chosen α is:

```
    least α and least α·(T + R): α = σ₁, the least α any block encoding has, for n ≥ 1
```

σ₁ is the matrix's largest singular value, and no block encoding of a matrix has α below it. So this circuit is
provably optimal in α, at every size.

### Check a circuit yourself

The circuit's top-left block, times α, should be the matrix. Check it with Qiskit, which is independent of MARBLE and
which setup installs for the tests:

```
marble compile laplacian_periodic_unit_interval.mb -p n=3 -o lap3
python - <<'EOF'
import json
import numpy as np
from qiskit import qasm3
from qiskit.quantum_info import Operator

report = json.load(open('lap3/report.json'))
U = Operator(qasm3.load('lap3/' + report['circuits'][0]['unitaryFile'])).data
import marble_quantum as marble
M = marble.evaluate_with_doubles(marble.check_file('laplacian_periodic_unit_interval.mb'), {'n': 3}).matrix
alpha, N = float(report['frontier'][0]['alpha']['decimal'][0]), M.shape[0]
print('max |alpha * U[:N, :N] - M| =', np.abs(alpha * U[:N, :N] - M).max())
EOF
```

It prints a distance near 10^-14, against entries as large as 128. The script reads the `.unitary.qasm` form of the
circuit, which writes its mid-circuit measurements as gates so that the whole circuit is one unitary. The matrix's
register is declared first, so its qubits are the lowest bits, and the block with every other qubit at |0⟩ is
`U[:N, :N]`. The report's α in `"decimal"` has ten significant digits: for an α that is not a short decimal, expect a
relative distance near 10^-10 from that rounding. How the report rounds its decimals, and the error a circuit's angles
add, are in `../docs/ARCHITECTURE.md` (Exactness).

## 2. Beating the textbook: the transverse-field Ising ring

```
# The transverse-field Ising model on a ring of n spins: -J sum Z_k Z_(k+1) - h sum X_k.
param n >= 3
const J, h
use pauli(Qubits n)
sum k : Range n. -J * Z(k) @ Z((k + 1) mod n) - h * X(k)
```

`const J, h` are numbers you give at compile time, exactly (`-c h=1/2`). `use pauli(Qubits n)` brings in X, Y and Z on
each qubit, from the library `frontend/lib/pauli.mb`.

```
marble compile tfim_ring.mb -p n=4,100 -c J=1 -c h=1/2 -o tfim --trace
```

MARBLE writes two circuits per size, because two goals compete. The textbook construction, a weighted sum of Pauli
words, has α = n(|J| + |h|), which is 150 at n = 100. MARBLE finds a smaller α, (√5/2)·n ≈ 111.8, by encoding each
pair of neighbouring spins as one exact two-qubit block. That circuit costs more gates, so MARBLE also keeps the
Pauli-word circuit as the cheapest overall (least α·(T + R)). You get both: `n=100.qasm` (least α) and
`n=100.cost.qasm` (least overall cost). Stage 9 of the trace shows that the smaller α is within 1.052 × σ₁.

## 3. A fixed matrix at the best α possible: a lattice Boltzmann collision

```
const omega
type Q = Range 9
table cx : Q -> Index = (0, 1, 0, -1, 0, 1, -1, -1, 1)
table cy : Q -> Index = (0, 0, 1, 0, -1, 1, 1, -1, -1)
table w  : Q -> Value = (4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36)
def dot(a, b) = cx[a] * cx[b] + cy[a] * cy[b]
[| (1 - omega) * [a == b] + omega * w[a] * (1 + 3 * dot(a, b)) | a, b : Q |]
```

This is one 9 × 9 matrix: the collision step of the D2Q9 lattice Boltzmann method. A `table` is a fixed list of
values, indexed here by the 9 velocities: `cx` and `cy` hold each velocity's components, as whole numbers (`Index`),
and `w` its weight (`Value`). `def` names a formula for reuse.

```
marble compile lbm_bgk_collision_d2q9.mb -c omega=3/2 -o bgk --trace
```

With no parameter there is one size, so the circuits are `bgk/program.qasm` and `bgk/program.cost.qasm`. At ω = 3/2
the least α is 2, and stage 9 of the trace says `α = σ₁, the least α any block encoding has`: MARBLE reduced the
matrix to its essential part and encoded that exactly. The cheaper circuit has α = 9/4 + |1 − ω| = 2.75 and 452 T
gates, against 676 for the optimal one.

## Where to go next

- `../docs/LANGUAGE.md`: the whole language on one page.
- `README.md` in this folder: the same programs written in Python, and the notebooks.
- More programs: the evaluation's 56 in `eval/programs/` (in Python in `eval/python/`), and 83 in
  `tests/programs/corpus/`.
- `marble compile --help`: several sizes at once (`-p n=3,100`), cost models (`--cost`), costs without circuits
  (`--no-lower`). To see what an exploration rule adds, compare the traces with and without it:
  `--without-rule 'windows'` leaves out the rule that stage 7 of the first trace lists as `windows`. The option takes
  the exploration rule names the traces print, and can be repeated.
- A size can also be written in the program. With `def Lap(n) = [| ... | i, j : Qubits n |]`, the program `Lap(100)`
  compiles exactly like the first example with `-p n=100`, and `marble check` shows it as `given: n = 100`. Pass
  `--fixed-sizes` to compile it as one fixed matrix instead.
- `EXTENDING.md` in this folder: adding your own rewrite rules and ways of building circuits.
