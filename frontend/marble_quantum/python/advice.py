"""What to write instead: the refusal of Python that a program does not read, with the spelling it does read.

One refusal, `X is not part of the Python that a @marble.program reads`, serves the decorator's check of the syntax
(signature.py) and the translator (translate.py). Where the program can be written another way, the refusal ends with
that way: `instead(node, text)` knows it from the syntax alone (a `while`, `x += 1`, `i in (0, 1)`, `T[i, j]`), and a
caller that knows more (which function was called, with what) gives its own. A form with no other spelling (`with`,
`try`, a string) is refused with the way that is always open: the program written directly in a `.mb` file.
`called_instead(obj)` is the same for a Python function a program cannot call (`math.sqrt`, `int`). numpy's functions
are the numpy translation's (numpy_models.py).
"""
from __future__ import annotations

import ast

from marble_quantum.diagnostics import MarbleError, error_at

NOT_READ = 'is not part of the Python that a @marble.program reads'
# where Python has no other spelling to offer: the language itself has no translation to pass
LANGUAGE_PAGE = 'https://github.com/uw-qsl/marble-quantum/blob/main/docs/LANGUAGE.md'  # the language on one page
IN_THE_LANGUAGE = f'write the program directly in a `.mb` file ({LANGUAGE_PAGE})'

_AUGMENTED = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.FloorDiv: '//', ast.Mod: '%',
              ast.Pow: '**', ast.MatMult: '@', ast.BitAnd: '&', ast.BitOr: '|', ast.BitXor: '^', ast.LShift: '<<',
              ast.RShift: '>>'}
# what a loop `for k in t: total op= e` accumulates, as one expression of `total`, `e` and the loop
_ACCUMULATED = {ast.Add: '{total} + sum({e} {loop})', ast.Sub: '{total} - sum({e} {loop})',
                ast.Mult: '{total} * math.prod({e} {loop})', ast.Div: '{total} / math.prod({e} {loop})'}
_ONE_EXPRESSION = ('write what the loop accumulates as one expression: `total = sum(f(k) for k in range(n))`, or '
                   '`math.prod(...)` for a product')
_CHOICE = ('write the choice as an expression: `x = a if c else b` for numbers, `(c) * A + (not c) * B` for '
           'matrices')
# an attribute of a number or of a matrix that Python or numpy has, as a program writes it (`x` the value's text)
_ATTRIBUTES = {
    'T': 'write `marble.transpose{x}`',
    'H': 'write `marble.conjugate_transpose{x}`',
    'real': 'write `({x} + marble.conjugate{x}) / 2`',
    'imag': 'write `({x} - marble.conjugate{x}) / (2 * marble.i)`',
}
# a method of a number or of a matrix, likewise (`a` its first argument's text)
_METHODS = {
    'conjugate': 'write `marble.conjugate{x}`',
    'conj': 'write `marble.conjugate{x}`',
    'transpose': 'write `marble.transpose{x}`',
    'dot': 'write `{x} @ {a}`',
    'bit_count': 'write `{x}.bit_count()`, with no argument',
}
# a Python function that a program cannot call, by its module's first name and its own name
_FUNCTIONS = {
    ('math', 'sqrt'): 'write `marble.sqrt({a})`', ('cmath', 'sqrt'): 'write `marble.sqrt({a})`',
    ('math', 'exp'): 'write `marble.exp({a})`', ('cmath', 'exp'): 'write `marble.exp({a})`',
    ('math', 'log'): 'write `marble.log({a})`', ('cmath', 'log'): 'write `marble.log({a})`',
    ('math', 'cos'): 'write `(marble.exp(marble.i * ({a})) + marble.exp(-marble.i * ({a}))) / 2`',
    ('math', 'sin'): 'write `(marble.exp(marble.i * ({a})) - marble.exp(-marble.i * ({a}))) / (2 * marble.i)`',
    ('math', 'pow'): 'write `({a}) ** ({b})`', ('builtins', 'pow'): 'write `({a}) ** ({b})`',
    ('builtins', 'int'): 'a condition is 1 or 0 where a number is read, and an integer stays one: write `({a}) * 1`',
    ('builtins', 'bool'): 'write the comparison, `({a}) != 0`',
    ('builtins', 'float'): 'a number in a program is exact: write `{a}`',
    ('builtins', 'complex'): 'write `({a}) + ({b}) * marble.i`',
    ('builtins', 'range'): 'a `range(...)` is read where a loop runs over it, `for k in range(n)`',
    ('builtins', 'print'): 'a program is read, not run: print its matrix outside it, as `print(p.matrix(...))`',
    ('builtins', 'list'): 'write the list with brackets, `[... for k in range(n)]`',
    ('builtins', 'tuple'): 'write the tuple with parentheses, `(a, b)`',
}


def not_read(shown: str, write: str | None, span) -> MarbleError:
    """The refusal of `shown`, ending with what to write: the Python spelling where there is one, else the program in
    MARBLE's own language."""
    return error_at('parse', f'{shown} {NOT_READ}: {write or IN_THE_LANGUAGE}', span)


def _filled(template: str, x: str = 'x', arguments=()) -> str:
    a, b = (list(arguments) + ['a', 'b'])[:2]
    called = x if x.startswith('(') and x.endswith(')') else f'({x})'   # `f{x}`: x as a call's one argument
    return template.replace('transpose{x}', f'transpose{called}').replace('conjugate{x}', f'conjugate{called}') \
        .format(x=x, a=a, b=b)


def _operand(node, text) -> str:
    """A node's text as an operand: in parentheses unless it is a name, a literal, a call or a subscript."""
    simple = isinstance(node, (ast.Name, ast.Constant, ast.Call, ast.Subscript, ast.Attribute))
    return text(node) if simple else f'({text(node)})'


def known_function(obj) -> bool:
    """Whether `obj` is a function of another library that a program writes its own way (`math.sqrt`)."""
    module = (getattr(obj, '__module__', None) or type(obj).__module__ or '').partition('.')[0]
    return (module, getattr(obj, '__name__', '')) in _FUNCTIONS


def attribute_instead(node: ast.Attribute, text) -> str | None:
    """`x.real`, `A.T`: the program's spelling of an attribute of a number or of a matrix."""
    template = _ATTRIBUTES.get(node.attr)
    return _filled(template, _operand(node.value, text)) if template else None


def method_instead(node: ast.Call, text) -> str:
    """`x.conjugate()`, `A.dot(B)`: the program's spelling of a method of a number or of a matrix."""
    template = _METHODS.get(node.func.attr)
    if template is not None and (len(node.args) >= 1 or '{a}' not in template):
        return _filled(template, _operand(node.func.value, text), [_operand(a, text) for a in node.args])
    return ('of a number a program reads the method `.bit_count()`, and of a matrix none: write a function of it, as '
            '`marble.conjugate(x)`, `marble.transpose(A)` or `A @ B`')


def called_instead(obj, node: ast.Call, text) -> str | None:
    """What to write for a call of a Python function that a program cannot call, None where nothing is known."""
    module = (getattr(obj, '__module__', None) or type(obj).__module__ or '').partition('.')[0]
    template = _FUNCTIONS.get((module, getattr(obj, '__name__', '')))
    if template is None or node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
        return None
    if (module, getattr(obj, '__name__', '')) == ('builtins', 'int') and len(node.args) == 1 and \
            isinstance(node.args[0], ast.BinOp) and isinstance(node.args[0].op, ast.Div):
        # int() of a quotient rounds toward zero; // rounds down: they agree where the quotient is not negative
        a, b = text(node.args[0].left), text(node.args[0].right)
        return (f'write `({a}) // ({b})` where the quotient is not negative (`int` rounds toward zero, `//` down), '
                f'and `-((-({a})) // ({b}))` where it is')
    needed = 2 if '{b}' in template else 1 if '{a}' in template else 0
    return _filled(template, arguments=[text(a) for a in node.args]) if len(node.args) >= needed else None


def by_position(node: ast.Call, text, shape: str) -> str:
    """The advice for a call whose arguments are not the ones its function reads: `shape` is its call as read."""
    named = ' (an argument is read by its position, not by a name)' if node.keywords else ''
    return f'write `{text(node.func)}{shape}`{named}'


def _membership(node: ast.Compare, text) -> str | None:
    """`i in (0, 1)` as its comparisons, where the right side lists its members or is a `range(...)`."""
    op, right, x = node.ops[0], node.comparators[0], text(node.left)
    negated = isinstance(op, ast.NotIn)
    if isinstance(right, (ast.Tuple, ast.List, ast.Set)) and right.elts and \
            not any(isinstance(e, ast.Starred) for e in right.elts):
        comparisons = [f'{x} {"!=" if negated else "=="} {text(e)}' for e in right.elts]
        return f'write `{(" and " if negated else " or ").join(comparisons)}`'
    if isinstance(right, ast.Call) and isinstance(right.func, ast.Name) and right.func.id == 'range' and \
            1 <= len(right.args) <= 2 and not right.keywords:
        low, high = ('0', text(right.args[0])) if len(right.args) == 1 else (text(right.args[0]), text(right.args[1]))
        inside = f'{low} <= {x} < {high}'
        return f'write `not ({inside})`' if negated else f'write `{inside}`'
    return 'write the comparisons it stands for, as `i == a or i == b`'


def _loop_instead(node: ast.For, text) -> str:
    """A `for` statement: the one expression its body accumulates, where the body is `total op= e`."""
    body = node.body
    if len(body) == 1 and isinstance(body[0], ast.AugAssign) and isinstance(body[0].target, ast.Name) and \
            type(body[0].op) in _ACCUMULATED and not node.orelse:
        loop = f'for {text(node.target)} in {text(node.iter)}'
        e = text(body[0].value)
        if not isinstance(body[0].value, (ast.Name, ast.Constant, ast.Call, ast.Subscript, ast.Attribute)):
            e = f'({e})'
        total = body[0].target.id
        return f'write `{total} = {_ACCUMULATED[type(body[0].op)].format(total=total, e=e, loop=loop)}`'
    return _ONE_EXPRESSION


def _branch_instead(node: ast.If, text) -> str:
    """An `if` statement: the conditional expression it is, where each branch returns or binds one name."""
    def only(statements, kind):
        return statements[0] if len(statements) == 1 and isinstance(statements[0], kind) else None
    c = text(node.test)
    then, otherwise = only(node.body, ast.Return), only(node.orelse, ast.Return)
    if then is not None and then.value is not None and (otherwise is not None or not node.orelse):
        return (f'write one `return`: of matrices `A` and `B` (a list of rows is one as `marble.Matrix(...)`), '
                f'`return ({c}) * A + (not ({c})) * B`; of numbers, `return a if {c} else b`')
    then, otherwise = only(node.body, ast.Assign), only(node.orelse, ast.Assign)
    if then is not None and len(then.targets) == 1 and isinstance(then.targets[0], ast.Name) and \
            (not node.orelse or otherwise is not None and [text(t) for t in otherwise.targets] == [then.targets[0].id]):
        x = then.targets[0].id
        rest = text(otherwise.value) if otherwise is not None else x
        return (f'write `{x} = {text(then.value)} if {c} else {rest}` (of matrices `A` and `B`, '
                f'`{x} = ({c}) * A + (not ({c})) * B`)')
    if only(node.body, ast.Raise) is not None:
        return 'to leave sizes out, write `marble.require(n >= 2)` at the top of the body'
    return _CHOICE


def instead(node, text) -> str | None:
    """What to write instead of `node`, a Python form that a program does not read; None where there is no other
    spelling. `text(n)` is the source text of a syntax node."""
    match node:
        case ast.For():
            return _loop_instead(node, text)
        case ast.While():
            return ('a loop in a program runs over a range that is known before it starts: ' + _ONE_EXPRESSION)
        case ast.Break() | ast.Continue():
            return ('a sum or a product runs over its whole range: leave a value out with a condition, as '
                    '`sum((k != skipped) * f(k) for k in range(n))`')
        case ast.If():
            return _branch_instead(node, text)
        case ast.AugAssign(target=ast.Name(id=x)) if type(node.op) in _AUGMENTED:
            return f'write `{x} = {x} {_AUGMENTED[type(node.op)]} {text(node.value)}`' if isinstance(
                node.value, (ast.Name, ast.Constant, ast.Call, ast.Subscript, ast.Attribute)) else \
                f'write `{x} = {x} {_AUGMENTED[type(node.op)]} ({text(node.value)})`'
        case ast.Assign(targets=[ast.Tuple(elts=names)], value=ast.Tuple(elts=values)) if \
                len(names) == len(values) and all(isinstance(n, ast.Name) for n in names):
            lines = ', '.join(f'`{n.id} = {text(v)}`' for n, v in zip(names, values))
            return f'bind one name a line: {lines}'
        case ast.Assign(targets=[ast.Tuple() | ast.List()]):
            return 'bind one name a line, as `a = t[0]` and `b = t[1]`'
        case ast.Assign(targets=[_, _, *_]):
            return 'bind one name a line, as `a = e` and `b = a`'
        case ast.Assign(targets=[ast.Subscript() | ast.Attribute()]):
            return ('a program binds names and never changes a list or an object: write the whole list at once, as '
                    '`[f(k) for k in range(n)]` or `[[e for j in range(N)] for i in range(N)]`')
        case ast.AnnAssign(target=ast.Name(id=x), value=value) if value is not None:
            return f'write `{x} = {text(value)}`, without the annotation'
        case ast.Import() | ast.ImportFrom():
            return 'import it at the top of the module, outside the program'
        case ast.Expr(value=ast.Call(func=ast.Name(id='print'))):
            return 'a program is read, not run: print its matrix outside it, as `print(p.matrix(...))`'
        case ast.Expr():
            return 'a program is read, not run, so a statement that only calls or names something does nothing: ' \
                   'remove it'
        case ast.Return(value=None):
            return 'a program returns its matrix: write `return [[... for j in range(N)] for i in range(N)]`'
        case ast.Raise():
            return 'to leave sizes out, write `marble.require(n >= 2)` at the top of the body'
        case ast.NamedExpr(target=ast.Name(id=x)):
            return (f'name the value in a statement of its own, `{x} = {text(node.value)}`, before the line that '
                    f'reads it, or in a helper `def` where it depends on a loop variable')
        case ast.Global() | ast.Nonlocal():
            return ('a program reads the values of its module and of the function around it by their names, and '
                    'binds only its own: remove this line')
        case ast.Match():
            return _CHOICE
        case ast.Yield() | ast.YieldFrom():
            return 'a program returns its matrix: write `return [[... for j in range(N)] for i in range(N)]`'
        case ast.ClassDef():
            return ('define the class at the top of the module: a `marble.Library` subclass is used in a program as '
                    '`q = Name(range(...))`')
        case ast.FunctionDef(decorator_list=[_, *_]):
            return 'a helper is a plain `def`: remove its decorator'
        case ast.Starred():
            return 'write the items out, one by one'
        case ast.Set() | ast.SetComp():
            return 'write a list, `[...]`, or a tuple, `(...)`'
        case ast.Dict() | ast.DictComp():
            return 'write a list and read it by position, as `t[k]`'
        case ast.GeneratorExp():
            return ('a generator is read inside `sum(...)`, `math.prod(...)` and `marble.block_diag(...)`: for a '
                    'matrix write a list, `[[... for j in range(N)] for i in range(N)]`')
        case ast.Lambda():
            return 'name the function first, as `f = lambda i: ...`, and call it by its name'
        case ast.Constant(value=True) | ast.Constant(value=False):
            return f'write `{int(node.value)}`'
        case ast.UnaryOp(op=ast.Invert()):
            return f'write `-({text(node.operand)}) - 1`'
        case ast.Compare(ops=[ast.Is()]):
            return f'write `{text(node.left)} == {text(node.comparators[0])}`'
        case ast.Compare(ops=[ast.IsNot()]):
            return f'write `{text(node.left)} != {text(node.comparators[0])}`'
        case ast.Compare(ops=[ast.In() | ast.NotIn()]):
            return _membership(node, text)
        case ast.Compare():
            return 'write each comparison with `==`, `!=`, `<`, `<=`, `>` or `>=`, joined by `and`'
        case ast.Subscript(slice=ast.Tuple(elts=indices)):
            return f'write `{text(node.value)}{"".join(f"[{text(i)}]" for i in indices)}`'
        case ast.Subscript(slice=ast.Slice()):
            return ('a program reads one entry at a time, `t[k]`: name the shorter list itself, or read its '
                    'entries where they are used, as `sum(t[k] for k in range(2))`')
        case ast.Attribute():
            return attribute_instead(node, text)
    return None
