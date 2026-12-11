"""The circuit a @marble.program compiles to, read back by simulation, against a matrix derived by hand: its alpha
times its block is the matrix, and its reported counts are those of the file written."""
import importlib.util
import itertools
import sys
import textwrap
import warnings

import numpy as np
import pytest

import qasm_sim

_count = itertools.count()


def load(directory, source: str, name: str | None = None):
    module = name or f'decorator_circuit_{next(_count)}'
    path = directory / f'{module}.py'
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(module, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[module] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def real(x) -> float:
    """An exact real value as a float, from its exact text to 17 digits."""
    from fractions import Fraction
    re, _ = x.parts()
    return float(Fraction(re.display(17)))


def realized(result) -> np.ndarray:
    """alpha times the circuit's block: the matrix the written circuit encodes (padding included)."""
    return real(result.alpha) * qasm_sim.block(result.circuit().qasm())


def assert_encodes(result, expected):
    got = realized(result)
    want = np.zeros(got.shape, dtype=complex)
    expected = np.array(expected, dtype=complex)
    want[:expected.shape[0], :expected.shape[1]] = expected
    assert np.allclose(got, want, rtol=0, atol=1e-9), (result.alpha, got, want)


# ---------------------------------------------------------------- names by binding

@pytest.mark.parametrize('kind', ['Integer', 'Number'])
def test_a_helper_parameter_named_like_an_input_compiles_as_the_helper_s(tmp_path, kind):
    # x = 1 and helper(2) = 3: diag(3, 1), whose norm is 3.
    p = load(tmp_path, f'''
        import marble_quantum as marble

        @marble.program
        def p(x: marble.{kind}):
            def helper(x):
                return x + 1
            return [[(i == j) * (helper(2) if i == 0 else x) for j in range(2)] for i in range(2)]
    ''').p
    result = p.compile(x=1)
    assert result.alpha >= 3
    assert_encodes(result, [[3, 0], [0, 1]])


@pytest.mark.parametrize('weights', [(2, 7), (7, 2)])
def test_two_library_classes_of_one_name_compile_as_two_libraries(tmp_path, monkeypatch, weights):
    # 10 * first + second on the diagonal of a 2 x 2 matrix.
    for name, number in zip(('circuit_weights_a', 'circuit_weights_b'), weights):
        monkeypatch.delitem(sys.modules, name, raising=False)
        load(tmp_path, f'''
            import marble_quantum as marble

            class Weights(marble.Library):
                def __init__(self, R):
                    self.R = R

                def weight(self):
                    return {number}
        ''', name)
    p = load(tmp_path, '''
        import marble_quantum as marble
        from circuit_weights_a import Weights as First
        from circuit_weights_b import Weights as Second

        @marble.program
        def p():
            a = First(range(2))
            b = Second(range(2))
            return [[(i == j) * (10 * a.weight() + b.weight()) for j in range(2)] for i in range(2)]
    ''').p
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = p.compile()
    expected = 10 * weights[0] + weights[1]
    assert_encodes(result, np.eye(2) * expected)


@pytest.mark.parametrize('order', [(0, 1, 2), (2, 1, 0)])
def test_a_class_named_like_another_class_s_fresh_name_compiles_as_its_own_library(tmp_path, monkeypatch, order):
    # Classes Weights (2), Weights_1 (7) and Weights (2) in three modules, used in `order`: 272 on the diagonal.
    names, values = ('Weights', 'Weights_1', 'Weights'), (2, 7, 2)
    for k, (name, number) in enumerate(zip(names, values)):
        monkeypatch.delitem(sys.modules, f'circuit_allocator_{k}', raising=False)
        load(tmp_path, f'''
            import marble_quantum as marble

            class {name}(marble.Library):
                def __init__(self, R):
                    self.R = R

                def weight(self):
                    return {number}
        ''', f'circuit_allocator_{k}')
    imports = '\n'.join(f'from circuit_allocator_{k} import {names[k]} as L{k}' for k in range(3))
    a, b, c = order
    p = load(tmp_path, f'''
import marble_quantum as marble
{imports}

@marble.program
def p():
    a = L{a}(range(2))
    b = L{b}(range(2))
    c = L{c}(range(2))
    return [[(i == j) * (100 * a.weight() + 10 * b.weight() + c.weight()) for j in range(2)] for i in range(2)]
''').p
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = p.compile()
    assert_encodes(result, np.eye(2) * 272)


@pytest.mark.parametrize('term, number', [('10 * self.W() + W', 27), ('10 * W + self.W()', 72)])
def test_a_method_parameter_named_like_a_method_compiles_as_the_parameter(tmp_path, term, number):
    # self.W() is 2 and the parameter W is 7.
    p = load(tmp_path, f'''
        import marble_quantum as marble

        class Weights(marble.Library):
            def __init__(self, R):
                self.R = R

            def W(self):
                return 2

            def evaluate(self, W):
                return {term}

        @marble.program
        def p():
            q = Weights(range(2))
            return [[(i == j) * q.evaluate(7) for j in range(2)] for i in range(2)]
    ''').p
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = p.compile()
    assert_encodes(result, np.eye(2) * number)


@pytest.mark.parametrize('weights', [(2, 7), (7, 2)])
def test_library_methods_compile_with_their_own_closures(tmp_path, weights):
    # Two classes from one factory capture 2 and 7 (the module's weight is 11): 10 * left + right on the diagonal.
    left, right = weights
    p = load(tmp_path, f'''
        import marble_quantum as marble
        weight = 11

        def make(weight):
            class Weights(marble.Library):
                def __init__(self, R):
                    self.R = R

                def value(self):
                    return weight
            return Weights
        Left, Right = make({left}), make({right})

        @marble.program
        def p():
            a = Left(range(2))
            b = Right(range(2))
            return [[(i == j) * (10 * a.value() + b.value()) for j in range(2)] for i in range(2)]
    ''').p
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = p.compile()
    assert_encodes(result, np.eye(2) * (10 * left + right))


@pytest.mark.parametrize('value', ['lambda k: 2 ** (k - 1)', 'lambda n: 2 ** (n - 1)', 'lambda n: 2 ** ((n - 4) ** 2)'])
def test_an_integer_given_an_int_power_compiles_to_its_value(tmp_path, value):
    # At n = 3, k = 3 the shift x is 4, 4 and 2: the cyclic shift by x mod 3 (1, 1 and 2).
    p = load(tmp_path, '''
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size, k: marble.Integer, x: marble.Integer):
            return [[(i == (j + x) % n) * 1 for j in range(n)] for i in range(n)]
    ''').p
    shift = eval(value)(**({'k': 3} if 'k' in value else {'n': 3}))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = p.compile(n=3, k=3, x=eval(value))
    assert_encodes(result, [[int(i == (j + shift) % 3) for j in range(3)] for i in range(3)])


# ---------------------------------------------------------------- the result reports the circuit it gives

def _translated(tmp_path, path):
    """The program of a .mb file, printed as Python and loaded: the decorator compiles it as its own."""
    import marble_quantum as marble
    from marble_quantum.python.printer_programs import program_text
    return load(tmp_path, program_text(marble.parse_file(path), 'p')).p


def _v05(n):  # 2 on the diagonal, -1 just above it
    return [[2 * (i == j) - (j == i + 1) for j in range(n)] for i in range(n)]


def _v08(n):  # i - j
    return [[i - j for j in range(n)] for i in range(n)]


def _d2q9():
    # velocity pairs (a0, a1), v = (1, -1, 0), w = (1/6, 1/6, 2/3): entry w[a0] w[a1] (1 + 3 v.v') - [a == b]; each
    # Range-3 digit takes two wires, so the 9 x 9 matrix sits in a 16 x 16 block (codes 3, 7, 11, 12-15 empty)
    from fractions import Fraction
    velocity, weights = (1, -1, 0), (Fraction(1, 6), Fraction(1, 6), Fraction(2, 3))
    out = np.zeros((16, 16))
    lattice = list(itertools.product(range(3), repeat=2))
    for a in lattice:
        for b in lattice:
            dot = sum(velocity[x] * velocity[y] for x, y in zip(a, b))
            out[4 * a[0] + a[1], 4 * b[0] + b[1]] = weights[a[0]] * weights[a[1]] * (1 + 3 * dot) - (a == b)
    return out


@pytest.mark.parametrize('path, sizes, expected', [
    ('tests/programs/normalize/V05.mb', {'N': 3}, _v05(3)),
    ('tests/programs/normalize/V05.mb', {'N': 4}, _v05(4)),
    ('tests/programs/normalize/V08.mb', {'N': 4}, _v08(4)),
    ('tests/programs/revision4/E01_d2q9_collision.mb', {}, _d2q9()),
], ids=['V05-3', 'V05-4', 'V08-4', 'D2Q9'])
def test_a_circuit_written_instead_comes_with_its_own_alpha(tmp_path, path, sizes, expected):
    # Under a gate budget below the headline's circuit the compiler writes the next result of its ladder: the alpha
    # given with it is that circuit's, so alpha times its block is still the matrix.
    import qasm_count
    from pathlib import Path
    p = _translated(tmp_path, Path(__file__).resolve().parent.parent / path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        free = p.compile(**sizes)
        gates = qasm_count.layout_counts(free.circuit().qasm())[0]
        written = [p.compile(**sizes, circuit_gates=budget) for budget in (gates - 1, 3 * gates // 4, gates // 2)]
    written = [result for result in written if result.refusal is None]
    assert any(result.circuit().qasm() != free.circuit().qasm() for result in written), 'no other result written'
    for result in written:
        assert_encodes(result, expected)


@pytest.mark.parametrize('n', [3, 4, 5])
def test_the_counts_are_those_of_the_file_written(tmp_path, n):
    # The cyclic shift j -> j - 1 mod n; its file's gates, wires, T and rotations, recounted from the text.
    import qasm_count
    p = load(tmp_path, '''
        import marble_quantum as marble

        @marble.program
        def p(n: marble.Size):
            return [[(i == (j - 1) % n) * 1 for j in range(n)] for i in range(n)]
    ''').p
    result = p.compile(n=n)
    text = result.circuit().qasm()
    gates, qubits, _ = qasm_count.layout_counts(text)
    assert (result.gate_count, result.qubits) == (gates, qubits)
    assert (result.t_count, result.rotation_count) == qasm_count.count(text)
    assert_encodes(result, [[int(i == (j - 1) % n) for j in range(n)] for i in range(n)])


# ---------------------------------------------------------------- declaration lists: a module object in two lists

_TWO_LISTS = '''
import marble_quantum as marble

w = [3, 4]


def g():
    return 3


def weight():
    return 5


class A(marble.Library):
    def __init__(self, R):
        self.R = R

    def total(self):
        return 10 * g()


class B(marble.Library):
    def __init__(self, R):
        self.R = R

    def g(self):
        return 7

    def weight(self):
        return 2

    def total(self):
        return 100 * g() + 10 * w[1] + self.weight() * weight()


@marble.program
def p():
    a = A(range(2))
    b = B(range(2))
    return [[(i == j) * (g() + w[0] + a.total() + b.total()) for j in range(2)] for i in range(2)]
'''


def test_a_module_object_read_in_two_declaration_lists_compiles_to_python_s_matrix(tmp_path):
    # Python: g() is the module's 3 everywhere (never B's member g, 7), w[0] = 3, A's total 30, B's total
    # 300 + 40 + 2 * 5 = 350: 3 + 3 + 30 + 350 = 386 on the diagonal
    p = load(tmp_path, _TWO_LISTS).p
    assert [[x.value.rational() for x in row] for row in p.matrix()] == [[386, 0], [0, 386]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert_encodes(p.compile(), [[386, 0], [0, 386]])
