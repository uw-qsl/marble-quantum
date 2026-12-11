"""Advice for a rejected token in context. Read operands with the grammar and surface
printer, so an example keeps the grouping, lookup indices and binders of the user's text."""
from lark import Token, Tree
from lark.exceptions import UnexpectedInput, VisitError

from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import printer
from marble_quantum.syntax.lexer import CLOSES, KEYWORDS, OPENERS, PAIRS, SIMPLE
from marble_quantum.syntax.spellings import INFIX_CALLS, call_advice


# Only consulted at a parse error. In particular, two valid characters never acquire
# a new meaning during lexing (a dot can also terminate a binder).
INFIX_SPELLINGS = {'**': '^', '//': 'div', '&&': 'and', '||': 'or', '<>': '!=',
                   '.^': '^', '.*': '*', './': '/', '=': '=='}


def closing_index(tokens, opening):
    depth = 0
    for i in range(opening, len(tokens)):
        kind = tokens[i].type
        if kind in OPENERS:
            depth += 1
        elif kind in CLOSES:
            depth -= 1
            if not depth:
                return i
    raise AssertionError('the lexer returned an unclosed group')


def enclosing_group(tokens, index):
    depth = 0
    for i in range(index - 1, -1, -1):
        kind = tokens[i].type
        if kind in CLOSES:
            depth += 1
        elif kind in OPENERS:
            if not depth:
                return i
            depth -= 1
    return None


def operand_tree(tree, marker):
    """The operation containing this particular token. Comparisons wrap their operator
    in cmp_op; a left-associative chain can have more operations after this one."""
    for node in tree.iter_subtrees():
        for i, child in enumerate(node.children):
            if child is marker or (isinstance(child, Tree) and child.data == 'cmp_op'
                                   and child.children[0] is marker):
                if node.data == 'cmp_op':
                    continue
                if node.data in ('mul_e', 'and_e', 'or_e'):
                    return Tree(node.data, node.children[:i + 2])
                return node
    return None


def repaired_advice(tokens, start, marker, parser, builder, explain, fallback):
    """Try a spelling in the rejected source, solely to show its operands. Another
    error can prevent recovery; the operator's spelling is still known."""
    try:
        tree = parser.parse(tokens, start=start)
        node = operand_tree(tree, marker)
        if node is not None:
            return explain(node, builder)
    except (UnexpectedInput, MarbleError):
        pass
    except VisitError as error:
        if not isinstance(error.orig_exc, MarbleError):
            raise
    return fallback


def infix_advice(tokens, index, expected, start, parser, builder):
    for left in (index - 1, index):
        if left < 0 or left + 1 >= len(tokens) or tokens[left].end_pos != tokens[left + 1].start_pos:
            continue
        written = tokens[left].value + tokens[left + 1].value
        if written in INFIX_SPELLINGS:
            stop = left + 2
            break
    else:
        if tokens[index].type != 'EQUAL' or 'EQEQ' not in expected:
            return None
        written, left, stop = '=', index, index + 1
    op = INFIX_SPELLINGS[written]
    kind = KEYWORDS.get(op) or SIMPLE.get(op) or PAIRS[op]
    marker = tokens[left].update(type=kind, value=op)
    corrected = tokens[:left] + [marker] + tokens[stop:]
    qualification = 'for scalar operands ' if written in ('.^', '.*', './') else ''
    fallback = f'{qualification}write `{op}` in place of `{written}`'
    if op == 'div':
        fallback += '; enclose the quotient in parentheses next to addition or subtraction'

    def explain(node, builder):
        expr = printer.expr(builder.transform(node))
        return f'{qualification}write `({expr})` with `{op}` in place of `{written}`'

    return repaired_advice(corrected, start, marker, parser, builder, explain, fallback)


def call_spelling(tokens, index, parser, builder, arity=None):
    word = tokens[index].value
    closing = closing_index(tokens, index + 1)
    # Parse just this call so that unrelated errors elsewhere cannot hide its arguments.
    mark = tokens[index].update(type='NAME')
    call = [mark, tokens[index + 1].update(type='LPAR'), *tokens[index + 2:closing], tokens[closing].update(type='RPAR')]

    def explain(node, builder):
        parsed = builder.transform(node)
        if word in INFIX_CALLS:
            return call_advice(word, parsed.args)
        if len(parsed.args) != arity:
            return f'call `{word}` with {arity} argument{"s" if arity != 1 else ""} in parentheses'
        return f'call `{word}` with parentheses: write `{printer.expr(parsed)}`'

    fallback = call_advice(word) or f'call `{word}` with parentheses, as in `{word}(...)`'
    return repaired_advice(call, 'expr_only', mark, parser, builder, explain, fallback)


def generator_advice(tokens, opening, parser, builder):
    closing = closing_index(tokens, opening)
    call = tokens[opening].type == 'LPAR'
    first = opening - 1 if call else opening
    local = tokens[first:closing + 1]
    if call:
        marker = local[0] = local[0].update(type='GENERATOR')
        kind = marker.value
        fallback = f'write `({kind} k : Range N. body)` with the bound name, its type and the body'
    else:
        kind = None
        fallback = 'write a column as `[| body | k : Range N |]`, or bind both row and column after the bar'
    for i, token in enumerate(local):
        if token == 'for':
            local[i] = token.update(type='FOR_WORD')
            if not call:
                marker = local[i]
        elif token == 'in':
            local[i] = token.update(type='IN_WORD')
        elif token == 'range' and i and local[i - 1].type == 'IN_WORD':
            local[i] = token.update(type='RANGE')

    def explain(node, builder):
        parts = node.children
        if node.data == 'binder_call':
            name, t, body = parts[2], parts[4], parts[6]
        else:
            body, name, t = parts[-6], parts[-4], parts[-2]
        binding = f'{name} : {printer.type_(builder.transform(t))}'
        body = printer.expr(builder.transform(body))
        example = f'({kind} {binding}. {body})' if call else f'[| {body} | {binding} |]'
        return f'write `{example}` with the bound name and its type'

    return repaired_advice(local, 'expr_only', marker, parser, builder, explain, fallback)


def spelling_advice(tokens, index, expected, start, parser, builder, builtin_arity):
    tok = tokens[index]
    prev = tokens[index - 1] if index else None
    after = tokens[index + 1] if index + 1 < len(tokens) else None
    if tok.value in INFIX_CALLS and after is not None and after.type == 'LPAR' and 'NAME' in expected:
        return call_spelling(tokens, index, parser, builder)
    if tok.type == 'LSQB' and prev in builtin_arity and 'LPAR' in expected:
        return call_spelling(tokens, index - 1, parser, builder, builtin_arity[prev])
    if tok.type == 'LPAR' and prev is not None and prev.type in ('SUM', 'PROD', 'DSUM'):
        return generator_advice(tokens, index, parser, builder)
    if tok == 'for':
        opening = enclosing_group(tokens, index)
        if opening is not None and tokens[opening].type in ('LCOMP', 'LSQB'):
            return generator_advice(tokens, opening, parser, builder)
    if tok == 'in' and 'COLON' in expected:
        return 'in a binder, write `:` between the bound name and its type'
    if tok in ('i', 'j', 'I', 'J') and prev is not None and prev.type in ('DEC', 'INT') and prev.end_pos == tok.start_pos:
        example = 'im' if prev == '1' else f'({prev} * im)'
        return f'for this imaginary literal write `{example}`'

    if tok.type == 'LPAR' and prev == 'range':
        closing = closing_index(tokens, index)
        marker = prev.update(type='RANGE')

        def range_example(node, builder):
            return f'write `{printer.type_(builder.transform(node))}` for a zero-based range'

        return repaired_advice([marker, *tokens[index:closing + 1]], 'type_only', marker, parser, builder,
                               range_example, 'write `Range N` for the integers from 0 through N - 1')
    if tok == '0' and after == ':' and 'RANGE' in expected:
        marker = tok.update(type='ZERO_TO')
        corrected = tokens[:index] + [marker] + tokens[index + 2:]

        def inclusive_example(node, builder):
            last = builder.transform(node.children[1])
            size = A.BinOp('+', last, A.Num(1))
            return f'for an inclusive range starting at zero write `{printer.type_(A.TRange(size))}`'

        return repaired_advice(corrected, start, marker, parser, builder, inclusive_example,
                               'for the inclusive range from 0 through N write `Range (N + 1)`')
    if tok.type in ('IF', 'QUESTION'):
        marker = tok.update(type='PYTHON_IF' if tok.type == 'IF' else 'TERNARY')
        corrected = [*tokens[:index], marker, *tokens[index + 1:]]

        def conditional_example(node, builder):
            first, second, no = (builder.transform(node.children[i]) for i in (0, 2, 4))
            yes, cond = (first, second) if tok.type == 'IF' else (second, first)
            return f'write `({printer.expr(A.If(cond, yes, no))})` for a conditional expression'

        fallback = 'write `if condition then yes else no` for a conditional expression' if tok.type == 'QUESTION' else None
        return repaired_advice(corrected, start, marker, parser, builder, conditional_example, fallback)
    dotted_transpose = tok.type == 'DOT' and after in ('T', "'") and tok.end_pos == after.start_pos
    if dotted_transpose or tok.type == 'TRANSPOSE_SUFFIX':
        marker = tok.update(type='QUOTE', value="'")
        end = index + (2 if dotted_transpose else 1)
        corrected = tokens[:index] + [marker] + tokens[end:]
        prefix = '' if dotted_transpose else 'in ASCII source, '

        def transpose_example(node, builder):
            return f'{prefix}write `transpose({printer.expr(builder.transform(node).operand)})` for the transpose'

        return repaired_advice(corrected, start, marker, parser, builder, transpose_example,
                               prefix + 'write `transpose(A)` for the transpose of matrix A')
    return infix_advice(tokens, index, expected, start, parser, builder)
