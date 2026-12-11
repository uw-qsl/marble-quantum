"""How to express a familiar call or constant after parsing or name resolution has rejected it."""
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import printer


# A constant of another language, used as a name that is not defined.
NAME_SPELLINGS = {
    'i': 'if you mean the imaginary unit, write `im`',
    'j': 'if you mean the imaginary unit, write `im`',
    'e': "for Euler's number write `exp(1)`",
}

# Example arguments also give the arity. A compound replacement is grouped because the original
# call could be an operand anywhere, including next to addition or underneath a power.
INFIX_CALLS = ('mod', 'div', 'xor', 'kron', 'and', 'or')
CALL_SPELLINGS = {
    **{op: (('a', 'b'), f'is written between its operands: write `({{0}} {op} {{1}})`') for op in INFIX_CALLS},
    'pow': (('a', 'b'), 'is not a builtin; write `({0} ^ {1})`'),
    'matmul': (('A', 'B'), 'is not a builtin; write `({0} @ {1})` for a matrix product'),
    'ln': (('x',), 'is not a builtin; write `log({0})`'),
    'conjugate': (('x',), 'is not a builtin; write `conj({0})`'),
    'adjoint': (('A',), "is not a builtin; for a matrix write `({0}')`"),
    'abs': (('x',), 'is not a builtin; for a scalar Index write `(if {0} < 0 then -{0} else {0})`; '
                    'for a Value write `sqrt(conj({0}) * {0})`'),
    'min': (('a', 'b'), 'is not a builtin; for scalar Index operands write `(if {0} < {1} then {0} else {1})`; '
                        'general Values cannot be ordered'),
    'max': (('a', 'b'), 'is not a builtin; for scalar Index operands write `(if {0} > {1} then {0} else {1})`; '
                        'general Values cannot be ordered'),
    'floor': (('a', 'b'), 'cannot round a general Value; for a quotient of scalar Indices write `({0} div {1})`'),
    'ceil': (('a', 'b'), 'cannot round a general Value; for a quotient of scalar Indices write `(-((-{0}) div {1}))`'),
    'sin': (('x',), 'is not a builtin; write `((exp(im * {0}) - exp(-im * {0})) / (2 * im))`'),
    'cos': (('x',), 'is not a builtin; write `((exp(im * {0}) + exp(-im * {0})) / 2)`'),
    'tan': (('x',), 'is not a builtin; where the tangent is defined write '
                   '`((exp(im * {0}) - exp(-im * {0})) / (im * (exp(im * {0}) + exp(-im * {0}))))`'),
}


def call_advice(name: str, args: tuple[A.Expr, ...] = ()) -> str | None:
    if name not in CALL_SPELLINGS:
        return None
    examples, advice = CALL_SPELLINGS[name]
    index_advice = ''
    if name in ('floor', 'ceil'):
        if len(args) == 1 and isinstance(args[0], A.BinOp) and args[0].op == '/':
            args = (args[0].left, args[0].right)
        else:
            if len(args) == 1:
                argument = printer.operand_at_any_precedence(args[0])
                index_advice = f'; if the argument is already a scalar Index write `{argument}`'
            args = ()
    operands = tuple(map(printer.operand_at_any_precedence, args)) if len(args) == len(examples) else examples
    return f'`{name}` ' + advice.format(*operands) + index_advice
