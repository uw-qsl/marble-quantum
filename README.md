# MARBLE

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2611.17756-b31b1b.svg)](https://arxiv.org/abs/2611.17756) <!-- check_names: allow: the paper's link -->
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/uw-qsl/marble-quantum/blob/main/tutorials/00_quickstart.ipynb)

MARBLE is a programming language for quantum block encodings, the circuits that represent matrices in quantum linear
algebra. You write a matrix as a formula for its entries, and MARBLE compiles it into a quantum circuit that
block-encodes the matrix. It reports the circuit's exact costs and certifies how close the encoding is to the best
possible one.

Built and maintained by Daksh Shami and Charles Yuan at Quantum Software Lab, University of Wisconsin-Madison. <!-- check_names: allow: the README says who builds MARBLE -->
Paper: [*Compiling Matrix Formulas to Quantum Block Encodings*](https://arxiv.org/abs/2611.17756) ([how to cite](#citing-marble)).

A block encoding of a matrix M is a circuit whose top-left block is M/α. Smaller α is better, and no block encoding
has α below σ₁, the largest singular value of M. A MARBLE program gives M's entries for every size at once. There are
two ways to write one: in MARBLE's own language, or in Python.

## Writing in MARBLE directly

A MARBLE program has a `.mb` file:

```
# circulant.mb
param n
const a, b, c
[| a * [i == j] + c * [j == (i + 1) mod 2^n] + b * [i == (j + 1) mod 2^n] | i, j : Qubits n |]
```

To run this program, use the following command:

```
$ marble compile circulant.mb -p n=3 -c a=2 -c b=1 -c c=3 -o out
n = 3: α = 6, T = 19, R = 15, qubits = 4, gates = 30 -> out/n=3.qasm
```

MARBLE finds the block encoding from the formula, gives α and the circuit's T gates, rotations and qubits exactly,
proves how far α is from σ₁, and writes the circuit. Here α = 6, which is σ₁, on 4 qubits. The same program at
`n=100`, a matrix of 2^100 rows, compiles to 202 qubits at the same α = 6.

How a formula is written can change the result. MARBLE starts with a limited set of rewrite rules and constructions, so
two spellings of the same matrix can compile to circuits of different quality, and a piece that none of them covers
falls back to a circuit that loads it value by value. As MARBLE gains rewrite rules and constructions, the spelling
will matter less and fewer programs will fall back.

## Writing in Python (experimental)

The same program as a Python function:

```python
import marble_quantum as marble

@marble.program
def circulant(n: marble.Size, a: marble.Number, b: marble.Number, c: marble.Number):
    N = 2 ** n
    return [[a * (i == j) + c * (j == (i + 1) % N) + b * (i == (j + 1) % N) for j in range(N)] for i in range(N)]

result = circulant.compile(n=3, a=2, b=1, c=3)
print(result)                    # Result(alpha=6, t_count=19, rotation_count=15, qubits=4, gate_count=30)
print(result.alpha_lower_bound)  # 6: no block encoding of this matrix has a smaller alpha
print(result.circuit().qasm())   # the circuit, as OpenQASM 3
print(circulant.mb_text())       # the program in MARBLE's language
```

The Python interface is a convenience. `@marble.program` translates a subset of Python and numpy into MARBLE's
language, and refuses a spelling that it does not translate. Write such a program directly in a `.mb` file:
[`docs/LANGUAGE.md`](https://github.com/uw-qsl/marble-quantum/blob/main/docs/LANGUAGE.md) is the whole language on one page.

## Getting started

| To write | Start with |
|---|---|
| in MARBLE directly | [`tutorials/QUICKSTART.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/QUICKSTART.md), fifteen minutes with the `marble` command on three programs of the evaluation. Then [`docs/LANGUAGE.md`](https://github.com/uw-qsl/marble-quantum/blob/main/docs/LANGUAGE.md), the language on one page. |
| in Python | [`tutorials/00_quickstart.ipynb`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/00_quickstart.ipynb), one short notebook that holds a program and prints its results, to change and run again. Then [`tutorials/01_circulant.ipynb`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/01_circulant.ipynb), the first of three notebooks that explain the results (a circulant matrix, a Toeplitz matrix and the quantum Fourier transform, each circuit checked with Qiskit), and the reference of the Python that a program may write, in [`tutorials/README.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/README.md). |

[`tutorials/README.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/README.md) sets the two ways side by side.

## Install

```
pip install marble-quantum
```

This installs the `marble` command and the Python package `marble_quantum`. Nothing else needs to be installed. There
are wheels for Python 3.12 and later on macOS 14 or later on Apple silicon, and on Linux on x86-64 or arm64 with glibc
2.28 or later (most distributions since 2018). On Windows, use WSL.

### Building from source

To change MARBLE, or on a platform without a wheel, build it from the repository. It needs LLVM 23 with MLIR. On
Windows, use WSL and follow the Linux steps. Run the commands from the repository's folder.

**macOS**

```
brew install llvm cmake ninja ccache flint python@3.14
tools/setup.sh
```

**Linux or WSL** (Ubuntu 24.04)

```
# build tools, Python with its headers, GMP and MPFR
sudo apt-get update
sudo apt-get install -y make ninja-build ccache libgmp-dev libmpfr-dev m4 gnupg curl xz-utils \
  python3-venv python3-dev \
  libstdc++-14-dev zlib1g-dev libzstd-dev libxml2-dev libedit-dev libffi-dev libcurl4-openssl-dev

# LLVM 23 with MLIR, from apt.llvm.org; CMake 3.30 or later, from Kitware (Ubuntu 24.04 has 3.28)
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | sudo gpg --dearmor -o /usr/share/keyrings/llvm.gpg
echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/noble/ llvm-toolchain-noble-23 main" |
  sudo tee /etc/apt/sources.list.d/llvm.list
curl -fsSL https://apt.kitware.com/keys/kitware-archive-latest.asc |
  sudo gpg --dearmor -o /usr/share/keyrings/kitware.gpg
echo "deb [signed-by=/usr/share/keyrings/kitware.gpg] https://apt.kitware.com/ubuntu/ noble main" |
  sudo tee /etc/apt/sources.list.d/kitware.list
sudo apt-get update
sudo apt-get install -y cmake clang-23 clang-format-23 llvm-23-dev llvm-23-tools libmlir-23-dev mlir-23-tools \
  libclang-rt-23-dev

# FLINT 3.6.0 (Ubuntu 24.04 has 3.0; MARBLE needs 3.3 or later)
curl -fsSL -o flint.tar.gz https://github.com/flintlib/flint/releases/download/v3.6.0/flint-3.6.0.tar.gz
tar -xzf flint.tar.gz
(cd flint-3.6.0 && CC=/usr/lib/llvm-23/bin/clang ./configure --disable-static && make -j"$(nproc)" &&
  sudo make install && sudo ldconfig)

tools/setup.sh
```

On both, setup creates `.venv` with the `marble_quantum` package in it. The first run also builds MLIR with assertions
for the development builds (about 45 minutes, once, in `../toolchain`).

## Documentation

- [`tutorials/QUICKSTART.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/QUICKSTART.md): fifteen minutes with the `marble` command.
- [`docs/LANGUAGE.md`](https://github.com/uw-qsl/marble-quantum/blob/main/docs/LANGUAGE.md): the language on one page.
- [`tutorials/README.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/README.md): the tutorials in Python.
- [`tutorials/EXTENDING.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/EXTENDING.md): how to add a rewrite rule or a construction.

The rest is listed in [`docs/`](https://github.com/uw-qsl/marble-quantum/blob/main/docs/README.md): what a refusal means, what the arithmetic means, how the
compiler fits together, how to run the paper's evaluation again and how to check the Lean proofs.

## Contributing

Contributions are welcome. [`CONTRIBUTING.md`](https://github.com/uw-qsl/marble-quantum/blob/main/CONTRIBUTING.md) says when to open an issue first and how a pull request is made
and merged. [`tutorials/EXTENDING.md`](https://github.com/uw-qsl/marble-quantum/blob/main/tutorials/EXTENDING.md) is the guide to adding a rewrite rule or a construction, each one C++
header.

## Licence

Apache License 2.0: see `LICENSE` and `NOTICE`.

## Citing MARBLE

If you use MARBLE, please cite the paper:

```bibtex
@misc{shami2026compilingmatrixformulasquantum,
      title={Compiling Matrix Formulas to Quantum Block Encodings},
      author={Daksh Shami and Charles Yuan},
      year={2026},
      eprint={2611.17756},
      archivePrefix={arXiv},
      primaryClass={cs.PL},
      url={https://arxiv.org/abs/2611.17756},
}
```
