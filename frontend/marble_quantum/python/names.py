"""The names a program writes: the three kinds of input, `marble.Matrix`, `marble.Library`, `marble.require` and the
matrix functions, with the static types the type checkers read.

Inside a program these names are read from the source and never called; the translator knows each by identity, so
`import marble_quantum as mb`, `from marble_quantum import kron` and `S = marble.Size` all work. Outside a program the
matrix names and `require` have no meaning and refuse, saying how a program is run. The kinds are `typing.Annotated`
aliases: `Size` and `Integer` are `int` and `Number` is `int | float | complex | Fraction | Exact` to a type checker
(Python types `1/4` and `2j` as float and complex; inside a program they are exact), each with a marker the decorator
reads.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Annotated, Union

from marble_quantum.diagnostics import MarbleError
from marble_quantum.python.exact import Exact


class Kind:
    """The marker an input's annotation carries: which of the three kinds the input is."""

    __slots__ = ('name',)

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f'marble.{self.name}'


SIZE, INTEGER, NUMBER = Kind('Size'), Kind('Integer'), Kind('Number')
Size = Annotated[int, SIZE]
Integer = Annotated[int, INTEGER]
Number = Annotated[Union[int, float, complex, Fraction, Exact], NUMBER]

_Scalar = Union[int, float, complex, Fraction, Exact]


def kind_of(annotation) -> Kind | None:
    """The kind an annotation object names, or None."""
    return next((m for m in getattr(annotation, '__metadata__', ()) if isinstance(m, Kind)), None)


def outside(name: str) -> MarbleError:
    return MarbleError('usage', f'`{name}` is read inside a @marble.program and never called: compile a program with '
                                f'`.compile(...)`, or evaluate it with `.matrix(...)`')


class Matrix:
    """A matrix inside a program (numpy's pattern: what `np.array` is to a list): `marble.Matrix(rows)` makes matrix
    arithmetic of a list of rows. `+`, `-`, `@`, `*` and `/` by a number are defined, and numpy's transposes:
    `A.T`, `A.transpose()`, `A.conj()` (`A.conjugate()`) and `A.dot(B)`."""

    def __init__(self, rows: Sequence[Sequence[_Scalar]] | Sequence[_Scalar]) -> None:
        raise outside('marble.Matrix')

    def __add__(self, other: Matrix) -> Matrix:
        raise outside('marble.Matrix')

    def __sub__(self, other: Matrix) -> Matrix:
        raise outside('marble.Matrix')

    def __matmul__(self, other: Matrix) -> Matrix:
        raise outside('marble.Matrix')

    def __mul__(self, other: _Scalar) -> Matrix:
        raise outside('marble.Matrix')

    def __rmul__(self, other: _Scalar) -> Matrix:
        raise outside('marble.Matrix')

    def __truediv__(self, other: _Scalar) -> Matrix:
        raise outside('marble.Matrix')

    @property
    def T(self) -> Matrix:
        raise outside('marble.Matrix')

    def transpose(self) -> Matrix:
        raise outside('marble.Matrix')

    def conj(self) -> Matrix:
        raise outside('marble.Matrix')

    def conjugate(self) -> Matrix:
        raise outside('marble.Matrix')

    def dot(self, other: Matrix) -> Matrix:
        raise outside('marble.Matrix')


class Library:
    """The base of a library of matrices and numbers: `class Pauli(marble.Library)`, whose `__init__(self, R)` stores
    its index sets and whose methods return matrices or numbers; used inside a program as `q = Pauli(range(2**n))`."""

    def __new__(cls, *args, **kwargs):
        raise outside(f'{cls.__name__}(...)')


def require(condition: bool) -> None:
    """A literal minimum on a size, as `marble.require(n >= 2)`, at the top of a program's body."""
    raise outside('marble.require')


def kron(a: Matrix, b: Matrix, *more: Matrix) -> Matrix:
    """The Kronecker product (numpy's name), of two or more matrices: `kron(A, B, C)` is `kron(A, kron(B, C))`."""
    raise outside('marble.kron')


def block_diag(*blocks: Matrix | Iterable[Matrix]) -> Matrix:
    """The direct sum (scipy's name) of a family of blocks over an index, each a `marble.Matrix`:
    `marble.block_diag(M(a) for a in t)`."""
    raise outside('marble.block_diag')


def transpose(a: Matrix) -> Matrix:
    raise outside('marble.transpose')


def conjugate_transpose(a: Matrix) -> Matrix:
    raise outside('marble.conjugate_transpose')


def program(function):
    """The decorator: the function becomes a MARBLE program, read from its source (marble.python.program).

    It is a convenience over MARBLE's own language (docs/LANGUAGE.md): the function, written in a subset of Python and
    numpy, is translated into a program of that language. A spelling outside the subset is refused, and such a program
    is written directly in a `.mb` file."""
    from marble_quantum.python.program import Program
    return Program(function)
