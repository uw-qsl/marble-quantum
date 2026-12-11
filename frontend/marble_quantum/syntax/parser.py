"""The parser: MARBLE source text to the surface AST, with source spans.

The tokens of the hand-written lexer (lexer.py) go to lark's LALR parser (grammar.lark), and a transformer builds the
AST. Parse errors name the tokens that were expected, with notes for the common mistakes.
"""
from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path

from lark import Lark, Token, Transformer_NonRecursive
from lark.exceptions import UnexpectedInput, UnexpectedToken, VisitError
from lark.lexer import Lexer

from marble_quantum.diagnostics import MarbleError, Span
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.printer import exact_decimal
from marble_quantum.syntax.lexer import DISPLAY, token_span, tokenize
from marble_quantum.syntax.traversal import call, iterative

# ---------------------------------------------------------------- the lark parser

class _TokenStream(Lexer):
    """A lark lexer that replays the tokens of the hand-written lexer."""

    def __init__(self, lexer_conf):
        pass

    def lex(self, data):
        return iter(data)


@functools.lru_cache(maxsize=None)
def _lark(diagnostic_forms: bool = False) -> Lark:
    grammar = (Path(__file__).parent / 'grammar.lark').read_text()
    if diagnostic_forms:
        grammar += (Path(__file__).parent / 'diagnostic_forms.lark').read_text()
    return Lark(grammar, parser='lalr', lexer=_TokenStream, start=['program', 'library_file', 'type_only', 'expr_only'],
                maybe_placeholders=True)


OPS = {'PLUS': '+', 'MINUS': '-', 'STAR': '*', 'SLASH': '/', 'DIV': 'div', 'MOD': 'mod', 'AT': '@', 'KRON': 'kron', 'XOR': 'xor',
       'AMP': '&', 'SHL': '<<', 'SHR': '>>', 'EQEQ': '==', 'NE': '!=', 'LT': '<', 'LE': '<=', 'GT': '>', 'GE': '>='}
ARITY = {'phase': 2, 'bit': 2, 'parity': 1, 'sqrt': 1, 'exp': 1, 'log': 1, 'conj': 1, 'transpose': 1}


class _Builder(Transformer_NonRecursive):
    """Builds AST nodes from lark's parse tree; every node gets the span from its first to its last token."""

    def __init__(self, file: str):
        super().__init__(visit_tokens=False)
        self.file = file
        self.moddiv: dict[int, str] = {}  # id of an unparenthesized level-4 chain with `mod` or `div` -> that word

    def declared(self, tok: Token) -> str:
        """A name being declared or bound: it may not be qualified."""
        if '.' in tok.value:
            raise self.fail(f'`{tok.value}` is a qualified name; a name that is declared or bound is a plain name', tok)
        return tok.value

    def declared_all(self, toks) -> tuple[str, ...]:
        return tuple(self.declared(t) for t in toks)

    # spans
    @iterative
    def sp(self, x) -> Span | None:
        """A token's or node's span, or the extent of a group. Empty or absent syntax has no span."""
        match x:
            case Token():
                return token_span(x, self.file)
            case A.Node():
                return x.span
            case list() if x:
                return (yield call(self.sp, x[0])).to((yield call(self.sp, x[-1])))
            case _:
                return None

    def cover(self, first, last) -> Span:
        a, b = self.sp(first), self.sp(last)
        return a.to(b) if a is not None else b

    def fail(self, message: str, first, last=None, notes=()) -> MarbleError:
        return MarbleError('parse', message, self.cover(first, last if last is not None else first), notes)

    # files and declarations
    def program(self, c):
        decls = tuple(x for x in c[:-1] if isinstance(x, A.Node))
        return A.Program(decls, c[-1], span=self.cover(c[0], c[-1]))

    def library_file(self, c):
        name, params = c[1], c[3] or []
        decls = tuple(x for x in c[6:] if isinstance(x, A.Node))
        return A.Library(self.declared(name), self.declared_all(params), decls, span=self.cover(c[0], c[-1]))

    def _first(self, c):
        return c[0]

    type_only = expr_only = builtin = cmp_op = _first

    def names(self, c):
        return [t for t in c if t.type == 'NAME']

    def args(self, c):
        return [x for x in c if not (isinstance(x, Token) and x.type == 'COMMA')]

    types = args

    def table_kind(self, c):
        return c[0].value

    def param_decl(self, c):
        return A.ParamDecl(self.declared_all(c[1]), None, span=self.cover(c[0], c[1][-1]))

    def param_min_decl(self, c):
        return A.ParamDecl((self.declared(c[1]),), int(c[3].value), span=self.cover(c[0], c[3]))

    def const_decl(self, c):
        return A.ConstDecl(self.declared_all(c[1]), span=self.cover(c[0], c[1][-1]))

    def table_decl(self, c):
        return A.TableDecl(self.declared(c[1]), c[3], c[5], tuple(c[8]), span=self.cover(c[0], c[-1]))

    def type_decl(self, c):
        return A.TypeDecl(self.declared(c[1]), c[3], span=self.cover(c[0], c[3]))

    def def_decl(self, c):
        return A.DefDecl(self.declared(c[1]), None, c[3], span=self.cover(c[0], c[3]))

    def def_args_decl(self, c):
        return A.DefDecl(self.declared(c[1]), self.declared_all(c[3]), c[6], span=self.cover(c[0], c[6]))

    def use_decl(self, c):
        return A.UseDecl(self.declared(c[1]), tuple(c[3] or ()), span=self.cover(c[0], c[-1]))

    def use_as_decl(self, c):
        return A.UseDecl(self.declared(c[1]), tuple(c[3] or ()), self.declared(c[6]), span=self.cover(c[0], c[-1]))

    # types
    def product_type(self, c):
        comps = tuple(x for x in c if not (isinstance(x, Token) and x.type == 'STAR'))
        if len(comps) == 1:
            return comps[0]
        return A.TProduct(comps, span=self.cover(comps[0], comps[-1]))

    def t_range(self, c):
        return A.TRange(c[1], span=self.cover(c[0], c[1]))

    def t_qubits(self, c):
        return A.TQubits(c[1], span=self.cover(c[0], c[1]))

    def t_unit(self, c):
        return A.TUnit(span=self.sp(c[0]))

    def t_name(self, c):
        return A.TName(c[0].value, span=self.sp(c[0]))

    def t_subset(self, c):
        return A.TSubset(self.declared(c[1]), c[3], c[5], span=self.cover(c[0], c[-1]))

    def t_paren(self, c):
        # `(Unit * Unit)` keeps its parentheses in its span, so a product that starts or ends with it covers what was
        # written, as a size's parentheses do (size_paren)
        return replace(c[1], span=self.cover(c[0], c[2]))

    # binder forms
    def if_e(self, c):
        return A.If(c[1], c[3], c[5], span=self.cover(c[0], c[5]))

    def sum_e(self, c):
        return A.SumE(tuple(c[1]), c[3], span=self.cover(c[0], c[3]))

    def prod_e(self, c):
        return A.ProdE(tuple(c[1]), c[3], span=self.cover(c[0], c[3]))

    def dsum_e(self, c):
        binder = A.Binder(self.declared(c[1]), c[3], span=self.sp(c[1]))
        return A.DSumE(binder, c[5], span=self.cover(c[0], c[5]))

    def binders(self, c):
        out = []
        for x in c:
            if isinstance(x, list):
                out.extend(x)
        return out

    def group(self, c):
        names, type_ = c[0], c[2]
        return [A.Binder(self.declared(t), type_, span=self.sp(t)) for t in names]

    # operators
    def _fold(self, c, make):
        acc = c[0]
        for k in range(1, len(c), 2):
            acc = make(c[k], acc, c[k + 1])
        return acc

    def or_e(self, c):
        return self._fold(c, lambda op, a, b: A.Or(a, b, span=self.cover(a, b)))

    def and_e(self, c):
        return self._fold(c, lambda op, a, b: A.And(a, b, span=self.cover(a, b)))

    def not_op(self, c):
        return A.Not(c[1], span=self.cover(c[0], c[1]))

    def compare(self, c):
        return A.Compare(OPS[c[1].type], c[0], c[2], span=self.cover(c[0], c[2]))

    def _binops(self, c):
        return self._fold(c, lambda op, a, b: A.BinOp(OPS[op.type], a, b, span=self.cover(a, b)))

    xor_e = amp_e = shift_e = _binops

    def add_e(self, c):
        # `mod` and `div` next to `+` or `-` need parentheses: Python's precedence and the usual intent disagree there
        for k in range(1, len(c), 2):
            op = c[k]
            for side, operand in (('left', c[k - 1]), ('right', c[k + 1])):
                if id(operand) in self.moddiv:
                    raise self._moddiv_error(op, side, c[k - 1], c[k + 1])
        return self._binops(c)

    def _moddiv_error(self, op, side, left, right) -> MarbleError:
        from marble_quantum.syntax.printer import expr as show
        operand = left if side == 'left' else right
        word = self.moddiv[id(operand)]
        o = OPS[op.type]
        python = show(A.BinOp(o, left, right))
        # the misreading: `+` binding the nearest operand of the `mod` or `div`, as in (j + 1) mod N
        if isinstance(operand, A.Kron):
            fs = operand.factors
            board = show(A.Kron((A.BinOp(o, left, fs[0]),) + fs[1:] if side == 'right'
                                else fs[:-1] + (A.BinOp(o, fs[-1], right),)))
        elif side == 'right':
            board = show(A.BinOp(operand.op, A.BinOp(o, left, operand.left), operand.right))
        else:
            board = show(A.BinOp(operand.op, operand.left, A.BinOp(o, operand.right, right)))
        return self.fail(f'`{word}` next to `{o}` needs parentheses: Python would read this as `{python}`, but it '
                         f'is often meant as `{board}`', left, right,
                         ('write the parentheses you mean, as in `(j + 1) mod N` or `j + (1 mod N)`',))

    def mul_e(self, c):
        ops = [t.type for t in c[1::2]]
        if 'AT' in ops and 'KRON' in ops:
            raise self.fail('mixing `@` and `kron` needs parentheses', c[0], c[-1])
        acc, chain_kron = c[0], False
        for k in range(1, len(c), 2):
            op, x = c[k], c[k + 1]
            if op.type == 'KRON':
                factors = acc.factors + (x,) if chain_kron else (acc, x)
                acc = A.Kron(factors, span=self.cover(factors[0], x))
                chain_kron = True
            else:
                acc = A.BinOp(OPS[op.type], acc, x, span=self.cover(acc, x))
                chain_kron = False
        if 'MOD' in ops or 'DIV' in ops:
            self.moddiv[id(acc)] = 'mod' if 'MOD' in ops else 'div'
        return acc

    def neg(self, c):
        return A.Neg(c[1], span=self.cover(c[0], c[1]))

    def power(self, c):
        return A.BinOp('^', c[0], c[2], span=self.cover(c[0], c[2]))

    def adjoint(self, c):
        return A.Adjoint(c[0], span=self.cover(c[0], c[1]))

    def proj(self, c):
        index = int(c[1].value)
        if index < 1:
            raise self.fail('projections count from 1: the components of a tuple are .1, .2, ...', c[1])
        return A.Proj(c[0], index, span=self.cover(c[0], c[1]))

    def lookup(self, c):
        return A.Lookup(c[0].value, tuple(c[2]), span=self.cover(c[0], c[-1]))

    def call(self, c):
        return A.Call(c[0].value, tuple(c[2] or ()), span=self.cover(c[0], c[-1]))

    def grouped_infix_call(self, c):
        """Only the diagnostic grammar produces this node. Each argument is already grouped by the call."""
        op, _, left, _, right, _ = c
        span = self.cover(op, c[-1])
        if op == 'kron':
            return A.Kron((left, right), span=span)
        if op == 'and':
            return A.And(left, right, span=span)
        if op == 'or':
            return A.Or(left, right, span=span)
        return A.BinOp(op.value, left, right, span=span)

    def builtin_call(self, c):
        fn, args = c[0].value, tuple(c[2] or ())
        if len(args) != ARITY[fn]:
            n = ARITY[fn]
            raise self.fail(f'`{fn}` takes {n} argument{"s" if n != 1 else ""}, not {len(args)}', c[0], c[-1])
        return A.Builtin(fn, args, span=self.cover(c[0], c[-1]))

    # atoms
    def name(self, c):
        return A.Name(c[0].value, span=self.sp(c[0]))

    def int_lit(self, c):
        return A.Num(int(c[0].value), span=self.sp(c[0]))

    def dec_lit(self, c):
        span = self.sp(c[0])
        return A.Dec(exact_decimal(c[0].value, span), c[0].value, span=span)

    def im(self, c):
        return A.ImLit(span=self.sp(c[0]))

    def pi(self, c):
        return A.PiLit(span=self.sp(c[0]))

    def paren(self, c):
        self.moddiv.pop(id(c[1]), None)
        return c[1]

    def size_paren(self, c):
        # the size of `Range (n - 1)` keeps its parentheses in its span, so the type's span covers what was written
        return replace(c[1], span=self.cover(c[0], c[2]))

    def tuple(self, c):
        items = (c[1],) + tuple(c[3])
        return A.Tuple(items, span=self.cover(c[0], c[-1]))

    def bracket(self, c):
        return A.Bracket(c[1], span=self.cover(c[0], c[-1]))

    def comprehension(self, c):
        binders = c[3]
        if len(binders) == 1:  # the row alone: a column, as `[| e | i : t, _ : Unit |]` with a variable nobody writes
            end = self.sp(c[-1])
            binders = [binders[0], A.Binder(A.ROW_ALONE, A.TUnit(span=end), span=end)]
        if len(binders) != 2:
            raise self.fail(f'a comprehension binds its row and its column, or its row alone (its column is then '
                            f'`Unit`), not {len(binders)} variables', binders[0], binders[-1])
        return A.Comprehension(c[1], binders[0], binders[1], span=self.cover(c[0], c[-1]))


def _expected(e: UnexpectedToken) -> str:
    names = sorted({DISPLAY.get(t, t) for t in e.expected if t in DISPLAY or t == '$END'})
    if not names:
        return ''
    if len(names) == 1:
        return f'; expected {names[0]}'
    return '; expected one of ' + ', '.join(names)


def _parse_error(e: UnexpectedToken, tokens: list[Token], text: str, file: str, start: str) -> MarbleError:
    tok = e.token
    if tok.type == '$END':
        n = len(text)
        line = text.count('\n', 0, n) + 1
        col = n - (text.rfind('\n', 0, n) + 1) + 1
        span = Span(file, line, col, line, col + 1, n, n)
        what = 'unexpected end of file'
    else:
        span = token_span(tok, file)
        shown = 'the end of the line' if tok.type == 'DECL_END' else f'`{tok.value}`'
        what = f'unexpected {shown}'
    notes = []
    idx = next((k for k, t in enumerate(tokens) if t is tok or (t.start_pos == tok.start_pos and t.type == tok.type)), None)
    if idx is not None:
        from marble_quantum.syntax.parser_advice import spelling_advice
        advice = spelling_advice(tokens, idx, e.expected, start, _lark(True), _Builder(file), ARITY)
        if advice:
            return MarbleError('parse', advice, span)
    prev = tokens[idx - 1] if idx else None
    match tok.type:
        case 'LSQB' if prev is not None and prev.type == 'NAME':
            notes.append(f"a lookup's `[` follows the table name directly: write `{prev.value}[...]`")
        case 'LT' | 'LE' | 'GT' | 'GE' | 'EQEQ' | 'NE':
            if 'AND' in e.expected and 'XOR' not in e.expected:
                notes.append('comparisons do not chain: write `a < b and b < c`')
            if tok.type == 'GE' and prev is not None and prev.type == 'NAME':
                notes.append('a minimum is written on a parameter declared alone, as in `param n >= 2`')
        case 'COMMA' if idx is not None and idx >= 2 and tokens[idx - 2].type == 'DSUM':
            notes.append('`dsum` takes one binder; for several variables, bind one variable at a product type')
        case 'PARAM' | 'CONST' | 'TYPE' | 'TABLE' | 'DEF' | 'USE':
            notes.append("declarations come before the program's result")
        case 'DOT':
            notes.append('a `.` ends the type of a binder; a decimal number is written with a digit before its point')
        case 'SUM' | 'PROD' | 'DSUM' | 'IF':
            notes.append(f'`{tok.value}` cannot be an operand without parentheses, because its body extends as far right '
                         f'as possible: write `(...)` around it')
        case 'EQUAL':
            notes.append('equality in expressions is written `==`; a single `=` appears only in declarations')
        case _:  # The expected tokens already explain the error.
            pass
    return MarbleError('parse', what + _expected(e), span, tuple(notes))


def _parse(text: str, file: str, start: str, decls: bool):
    tokens = tokenize(text, file, decls)
    try:
        tree = _lark().parse(tokens, start=start)
        root = _Builder(file).transform(tree)
    except UnexpectedToken as e:
        raise _parse_error(e, tokens, text, file, start) from None
    except UnexpectedInput as e:  # pragma: no cover - any other lark complaint is still a parse error
        raise MarbleError('parse', str(e).split('\n')[0]) from None
    except VisitError as e:
        if isinstance(e.orig_exc, MarbleError):
            raise e.orig_exc from None
        raise
    if isinstance(root, (A.Program, A.Library)):
        return replace(root, names_written=names_written(tokens))
    return root


def names_written(tokens) -> frozenset[str]:
    """Every name token's text, and each part of a dotted one (`q.T` writes q.T, q and T)."""
    out = set()
    for tok in tokens:
        if tok.type == 'NAME':
            out.add(tok.value)
            out.update(tok.value.split('.'))
    return frozenset(out)


def parse_program(text: str, file: str = '<program>') -> A.Program:
    return _parse(text, file, 'program', True)


def parse_library(text: str, file: str = '<library>') -> A.Library:
    return _parse(text, file, 'library_file', True)


def parse_type(text: str, file: str = '<type>') -> A.Type:
    return _parse(text, file, 'type_only', False)


def parse_expr(text: str, file: str = '<expr>') -> A.Expr:
    return _parse(text, file, 'expr_only', False)
