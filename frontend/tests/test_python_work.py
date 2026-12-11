"""The decorator's work grows linearly with what it reads: source columns on one long line, programs in one module,
helpers that call helpers, and a name rebound again and again. Work is counted (calls, characters, set lookups), never
timed; each ladder's growth is judged by the slope of its upper half."""
import ast
from math import log2

import pytest

from marble_quantum.expand.scope import FreshNames
from python_programs import load


def upper_slope(counts):
    """The growth exponent over the upper half of a ladder that doubles at each rung."""
    return log2(counts[-1] / counts[-3]) / 2


def program(tmp_path, n, body):
    return load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef '
                          'p():\n' + body, f'work_{n}_{abs(hash(body))}').p


class _CountedSet(set):
    lookups = 0

    def __contains__(self, key):
        type(self).lookups += 1
        return super().__contains__(key)


def test_a_name_rebound_n_times_costs_linear_work(tmp_path, monkeypatch):
    # x = x + 1, n times: n fresh names of one base, x_1 ... x_n.
    made = FreshNames.__init__

    def counted(self, names, *shared):
        made(self, names, *shared)
        self.taken = _CountedSet(self.taken)
    monkeypatch.setattr(FreshNames, '__init__', counted)
    counts = []
    for n in (64, 128, 256, 512):
        p = program(tmp_path, n, '    x = 0\n' + '    x = x + 1\n' * n + '    return [x for i in range(1)]\n')
        _CountedSet.lookups = 0
        p._translation()
        counts.append(_CountedSet.lookups)
    assert upper_slope(counts) <= 1.1, counts


def test_fresh_names_are_the_smallest_free_suffix():
    fresh = FreshNames({'x_1', 'x_3', 'y'})
    assert [fresh.fresh('x') for _ in range(3)] == ['x_2', 'x_4', 'x_5']
    fresh.taken.add('x_6')
    assert fresh.fresh('x') == 'x_7' and fresh.fresh('y') == 'y_1'


class _CountedLine(str):
    encoded = 0

    def encode(self, *args, **kwargs):
        type(self).encoded += len(self)
        return super().encode(*args, **kwargs)


@pytest.mark.parametrize('name', ['k', 'β'])
def test_source_columns_on_one_long_line_cost_linear_work(tmp_path, name):
    # n terms on one line, ASCII or not: each column is read from one map of the line.
    counts = []
    for n in (64, 128, 256, 512):
        p = program(tmp_path, n, f'    {name} = 1\n    return [' + ' + '.join([name] * n) + ' for i in range(1)]\n')
        source = p._source
        source._lines = [_CountedLine(line) for line in source._lines]
        _CountedLine.encoded = 0
        p._translation()
        counts.append(_CountedLine.encoded + n)
        assert _CountedLine.encoded <= 2 * len(source.text)
    assert upper_slope(counts) <= 1.1, counts


def test_a_non_ascii_column_is_python_s_character_column(tmp_path):
    p = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(α: marble.Integer):\n'
                       '    return [α + undefined for i in range(1)]\n').p
    from python_programs import refusal
    err = refusal(lambda: p.matrix(α=1))
    line = '    return [α + undefined for i in range(1)]'
    assert err.span.line == 6 and err.span.col == line.index('undefined') + 1


@pytest.mark.parametrize('layers', [3, 5, 7, 9, 11])
def test_a_helper_reads_each_binding_once_however_its_callees_read_it(tmp_path, layers):
    # f0(i) = scale * i, f(k)(i) = f(k-1)(i) + f(k-1)(i): every version reads `scale` and its helpers' bindings,
    # each once, never 2 ** layers times.
    definitions = ''.join(f'    def f{k}(i):\n        return f{k - 1}(i) + f{k - 1}(i)\n' for k in range(1, layers + 1))
    p = program(tmp_path, layers, '    scale = 3\n    def f0(i):\n        return scale * i\n' + definitions
                + f'    return [f{layers}(i) for i in range(1)]\n')
    translator, _ = p._translation()
    reads = translator.version_log[-1].versions[0].reads
    assert len(reads) <= 2 * layers + 2, len(reads)
    assert [[x.value.rational() for x in row] for row in p.matrix()] == [[0]]


def test_programs_in_one_module_cost_linear_work_to_decorate(tmp_path, monkeypatch):
    # n small programs in one module: the module is walked once, not once a program.
    walk = ast.walk
    visits = [0]

    def counted(node):
        for child in walk(node):
            visits[0] += 1
            yield child
    monkeypatch.setattr(ast, 'walk', counted)
    counts = []
    for n in (16, 32, 64, 128):
        visits[0] = 0
        load(tmp_path, 'import marble_quantum as marble\n' + ''.join(f'\n\n@marble.program\ndef p{k}():\n    return [1 for i in range(1)]\n'
                                                   for k in range(n)))
        counts.append(visits[0])
    assert upper_slope(counts) <= 1.1, counts


# ---------------------------------------------------------------- before any budget can refuse: bounded by the program

def _zero_limits():
    from marble_quantum._native.math import budget_knobs
    return {name: 0 for name, *_ in budget_knobs()}


def test_many_inputs_are_written_with_work_linear_in_the_program(tmp_path, monkeypatch):
    # n Integer inputs summed: substituting their values asks each node's free names once, not once an input.
    from marble_quantum.diagnostics import MarbleError
    from marble_quantum.expand import substitute
    real, asked = substitute.free_set, [0]

    def counted(node):
        asked[0] += 1
        return real(node)
    monkeypatch.setattr(substitute, 'free_set', counted)
    counts = []
    for n in (16, 32, 64, 128):
        names = [f'x{k}' for k in range(n)]
        p = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(' + ', '.join(f'{x}: marble.Integer' for x in names)
                 + '):\n    return ' + ' + '.join(names) + '\n', f'inputs_{n}').p
        asked[0] = 0
        with pytest.raises(MarbleError):  # each one-bit, one-node value enters before the later refusal
            p.compile(**dict.fromkeys(names, 1), **{**_zero_limits(), 'number_bits': 1, 'value_size': 1})
        counts.append(asked[0])
    assert upper_slope(counts) <= 1.2, counts


class _CountedLines(list):
    """A module's lines as linecache keeps them (one list while the file is unchanged), counting the characters read
    through them."""
    read = 0

    def __iter__(self):
        for line in super().__iter__():
            type(self).read += len(line)
            yield line


@pytest.mark.parametrize('kept', [True, False])
def test_a_module_s_text_is_put_together_once_however_many_functions_are_read(tmp_path, monkeypatch, kept):
    # A chain of n helpers in a module of their own: its text is joined at most once a compile, not once a helper.
    # (kept: the helpers sit beside the program, whose module's text was kept as it ran.)
    import linecache

    from marble_quantum.diagnostics import MarbleError
    real, lists = linecache.getlines, {}

    def counted(file, *args):
        lines = real(file, *args)
        if file not in lists or list.__eq__(lists[file], lines) is False:
            lists[file] = _CountedLines(lines)
        return lists[file]
    monkeypatch.setattr(linecache, 'getlines', counted)
    counts = []
    for n in (16, 32, 64, 128):
        helpers = 'def h0(x):\n    return x + 1\n' + ''.join(f'def h{k}(x):\n    return h{k - 1}(x) + 1\n'
                                                            for k in range(1, n + 1))
        if kept:
            p = load(tmp_path, f'import marble_quantum as marble\n{helpers}\n@marble.program\ndef p():\n    return h{n}(0)\n', f'kept_{n}').p
        else:
            load(tmp_path, helpers, f'chain_{n}')
            p = load(tmp_path, f'import marble_quantum as marble\nfrom chain_{n} import h{n}\n\n\n@marble.program\ndef '
                               'p():\n'
                               f'    return h{n}(0)\n', f'entry_{n}').p
        _CountedLines.read = 0
        with pytest.raises(MarbleError):
            p.compile(**_zero_limits())
        counts.append(_CountedLines.read)
        assert _CountedLines.read <= len(helpers) + 64
    if not kept:
        assert all(counts) and upper_slope(counts) <= 1.2, counts


def test_programs_of_one_module_share_its_index_of_names(tmp_path, monkeypatch):
    # n programs decorated in one module: each allocator reads the module's names in place (the index's own set, never
    # a copy), and what an allocator takes of its own is its program's, so the names taken grow linearly in n.
    from marble_quantum.expand.scope import FreshNames
    from marble_quantum.python import source
    made, allocators = FreshNames.__init__, []

    def counted(self, taken, shared=frozenset()):
        made(self, taken, shared)
        allocators.append(self)
    monkeypatch.setattr(FreshNames, '__init__', counted)
    sizes = []
    for n in (16, 64):
        allocators.clear()
        module = load(tmp_path, 'import marble_quantum as '
                                'marble\n' + ''.join(f'@marble.program\ndef p{k}():\n    return {k}\n'
                                                            for k in range(n)), f'panel_{n}')
        names = source.module_source(module.__file__, open(module.__file__).read()).index().names
        allocators.clear()
        for k in range(n):
            getattr(module, f'p{k}')._translation()
        assert allocators and all(a.shared is names for a in allocators if a.shared)
        sizes.append(sum(len(a.taken) for a in allocators))
    assert sizes[-1] <= 4 * 1.25 * sizes[0], sizes


@pytest.mark.parametrize('depth', [4, 8, 12, 200])
@pytest.mark.parametrize('limits', [{'text_size': 0}, {'text_size': 8}, {}])
def test_a_shared_number_is_never_written_out_past_the_text_budget(tmp_path, monkeypatch, depth, limits):
    # c doubled `depth` times shares each step: its text, a tree of about 2^depth nodes, is counted on its graph and
    # refused past text_size before any of it is written; the graph is walked once.
    import marble_quantum as marble
    from marble_quantum.diagnostics import MarbleError
    from marble_quantum.python import inputs
    from marble_quantum.syntax import ast as A
    p = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(c: marble.Number):\n    return c\n', 'shared_number').p
    c = marble.sqrt(2)
    for _ in range(depth):
        c = c + c
    walked, read, map_children, children = [0], [0], A.map_children, A.children
    original = inputs.closed_text

    def counted(*args, **kwargs):
        walked[0] += 1
        return map_children.traversal_step(*args, **kwargs)
    counted.traversal_step = counted

    def read_children(node):
        read[0] += 1
        return children(node)

    def closed_text(*args):
        with monkeypatch.context() as patch:
            patch.setattr(A, 'children', read_children)
            patch.setattr(A, 'map_children', counted)
            return original(*args)
    monkeypatch.setattr(inputs, 'closed_text', closed_text)
    values = inputs.read_values(p, {'c': c, **limits})
    if limits or depth == 200:
        with pytest.raises(MarbleError, match='text_size'):
            values.const_values({}, p._signature)
    else:
        assert values.const_values({}, p._signature)['c'].count('sqrt') == 2 ** depth
    assert walked[0] <= 4 * (depth + 2)
    assert read[0] <= 4 * (depth + 2)


@pytest.mark.parametrize('value', ['doubled_number', 'doubled_symbol'])
def test_a_number_given_is_never_computed_before_the_budget_reads_it(tmp_path, monkeypatch, value):
    # 2^8192 (or k doubled 1024 times, k = 1): with every limit 0 nothing of it is computed before the compile refuses.
    import marble_quantum as marble
    from marble_quantum.diagnostics import MarbleError
    from marble_quantum.python import exact_expressions
    p = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(k: marble.Integer, c: '
                       'marble.Number):\n'
                       '    return c\n', 'never_computed').p
    if value == 'doubled_number':
        c = marble.Exact.of(1)
        for _ in range(8192):
            c = c + c
    else:
        def c(k):
            for _ in range(1024):
                k = k + k
            return k
    made, original = [0], exact_expressions._made

    def counted(*args):
        made[0] += 1
        return original(*args)
    monkeypatch.setattr(exact_expressions, '_made', counted)
    with pytest.raises(MarbleError):
        p.compile(k=1, c=c, **_zero_limits())
    assert made[0] <= 1


def test_helper_versions_keep_their_calls_not_their_callees_reads(tmp_path):
    # f(k) calls f(k-1) twice, down to f0 reading `scale`: the versions hold linearly many reads in all.
    counts = []
    for depth in (4, 8, 16, 32):
        body = '    scale = 3\n    def f0(x):\n        return scale * x\n' + ''.join(
            f'    def f{k}(x):\n        return f{k - 1}(x) + f{k - 1}(x)\n' for k in range(1, depth + 1))
        p = program(tmp_path, depth, body + f'    return [[f{depth}(1) for j in range(1)] for i in range(1)]\n')
        translator, _ = p._translation()
        helpers = {id(h): h for h in translator.version_log}.values()
        counts.append(sum(len(v.reads) + len(v.calls) for h in helpers for v in h.versions))
    assert upper_slope(counts) <= 1.2, counts


def test_renaming_a_definition_s_parameters_is_linear_in_them(monkeypatch):
    # x written into h(p0, ..., p(n-1)) with x = p0 + ... + p(n-1): every parameter is renamed, in one walk. The work
    # counted is the substitution's: one free-name question a node it visits.
    import marble_quantum.expand.substitute as substitute
    from marble_quantum.python.substitution import substituted
    from marble_quantum.syntax import ast as A
    real, asked, counts = substitute.free_set, [0], []

    def counted(node):
        asked[0] += 1
        return real(node)
    monkeypatch.setattr(substitute, 'free_set', counted)
    for width in (8, 16, 32, 64):
        names = [f'p{k}' for k in range(width)]
        value = A.Name(names[0])
        body = A.Name('x')
        for name in names[1:]:
            value = A.BinOp('+', value, A.Name(name))
        for name in names:  # the body reads every parameter: a walk per renamed parameter would read it each time
            body = A.BinOp('+', body, A.Name(name))
        asked[0] = 0
        made = substituted(A.DefDecl('h', tuple(names), body), {'x': value}, FreshNames(names))
        assert set(made.params).isdisjoint(names)
        counts.append(asked[0])
    assert upper_slope(counts) <= 1.2, counts


@pytest.mark.parametrize('limits', [{'text_size': 0}, {'text_size': 32}])
def test_numbers_given_from_one_another_are_never_written_out_past_the_text_budget(tmp_path, monkeypatch, limits):
    # a0 = n + i and each next input twice the one before (a(k) = a(k-1) + a(k-1)): the values share every step, so
    # their text, a tree that doubles with each input, is counted on the graph and refused past text_size before it
    # is written; what reaches the compiler stays within the budget.
    import marble_quantum as marble
    from marble_quantum._native import compiler
    from marble_quantum.diagnostics import MarbleError
    lengths = []

    class Reached(Exception):
        pass

    def record(core, targets, consts, *args, **kwargs):
        lengths.append(sum(map(len, consts.values())))
        raise Reached
    monkeypatch.setattr(compiler, 'compile', record)
    for inputs in (4, 8, 16):
        names = [f'a{k}' for k in range(inputs)]
        p = load(tmp_path, 'import marble_quantum as marble\n\n\n@marble.program\ndef p(n: marble.Size, '
                 + ', '.join(f'{x}: marble.Number' for x in names) + '):\n    return [[i == j for j in range(1)] for i in range(1)]\n',
                 f'chained_{inputs}').p
        values = {'a0': lambda n: n + marble.i,
                  **{b: eval(f'lambda {a}: {a} + {a}') for a, b in zip(names, names[1:])}}
        try:
            p.compile(n=2 ** 100, **values, **limits)
        except Reached:
            pass
        except MarbleError as err:
            assert 'text_size' in err.message, err
    assert all(length <= 32 * 64 for length in lengths), lengths
