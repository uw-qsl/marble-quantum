"""The lexer: MARBLE source text to tokens, with source positions.

It is hand-written because several lexical rules depend on context:
- a `.` directly followed by a digit, written directly after an identifier, `)`, `]` or a projection, is a projection;
  a `.` between digits is a decimal point; any other `.` ends a binder's type;
- `[|` and `|]` delimit a comprehension; `[` directly after a name starts a lookup, and anywhere else a bracket;
- a line that starts with a declaration keyword is a declaration, which ends at the end of its line unless a bracket
  is still open (the lexer emits DECL_END there).
Its tokens are lark tokens, which the parser (parser.py) replays into lark's LALR parser.
"""
from __future__ import annotations

from lark import Token

from marble_quantum.diagnostics import MarbleError, Span

KEYWORDS = {
    'param': 'PARAM', 'const': 'CONST', 'type': 'TYPE', 'table': 'TABLE', 'def': 'DEF', 'use': 'USE',
    'library': 'LIBRARY', 'as': 'AS', 'Range': 'RANGE', 'Qubits': 'QUBITS', 'Unit': 'UNIT', 'Index': 'INDEX', 'Value': 'VALUE',
    'sum': 'SUM', 'prod': 'PROD', 'dsum': 'DSUM', 'kron': 'KRON', 'xor': 'XOR', 'and': 'AND', 'or': 'OR',
    'not': 'NOT', 'if': 'IF', 'then': 'THEN', 'else': 'ELSE', 'div': 'DIV', 'mod': 'MOD', 'im': 'IM', 'pi': 'PI',
    'phase': 'PHASE', 'bit': 'BIT', 'parity': 'PARITY', 'sqrt': 'SQRT', 'exp': 'EXP', 'log': 'LOG', 'conj': 'CONJ',
    'transpose': 'TRANSPOSE',
}
DECL_KEYWORDS = ('param', 'const', 'type', 'table', 'def', 'use', 'library')

# How to write, in a program, each mathematical symbol of the notation: the spelling, and an optional explanation
# printed after it as plain text.
NON_ASCII_SPELLING = {
    '⟦': '[|', '⟧': '|]', 'Σ': 'sum', '∑': 'sum', 'Π': 'prod', '∏': 'prod', '⊕': 'dsum', '⊗': 'kron',
    '†': "'", '·': '*', '×': '*', '−': '-', '⊻': 'xor', '≠': '!=', '≤': '<=', '≥': '>=', '∧': 'and',
    '∨': 'or', '¬': 'not', '→': '->', 'π': 'pi', '²': '^2', '³': '^3', '∈': ':', 'ᵀ': 'transpose(A)', '⌊': 'div',
}
SPELLING_NOTES = {'⊕': 'a direct sum; or `xor` for bitwise XOR', '†': 'the adjoint', '×': 'the product type',
                  '∈': 'in a binder', '⌊': 'floor division'}
ASCII_HINTS = {'%': 'write `mod`', '~': 'write `not` for logical negation, or `(-x - 1)` for integer complement',
               '~=': 'write `!=` for inequality', '!': 'write `not`, or `!=` for inequality',
               '_': 'identifiers start with a letter'}

SIMPLE = {',': 'COMMA', ':': 'COLON', "'": 'QUOTE', '+': 'PLUS', '*': 'STAR', '/': 'SLASH', '^': 'CARET',
          '?': 'QUESTION', '@': 'AT', '&': 'AMP', '-': 'MINUS', '=': 'EQUAL', '<': 'LT', '>': 'GT', '|': 'BAR'}
OPENING = {'(': 'LPAR', '{': 'LBRACE'}
CLOSING = {')': 'RPAR', ']': 'RSQB', '}': 'RBRACE'}
PAIRS = {'->': 'ARROW', '==': 'EQEQ', '!=': 'NE', '<=': 'LE', '>=': 'GE', '<<': 'SHL', '>>': 'SHR'}
OPENERS = {'LPAR': '(', 'LSQB': '[', 'LOOKUP': '[', 'LCOMP': '[|', 'LBRACE': '{'}
CLOSES = {'RPAR': ('LPAR',), 'RSQB': ('LSQB', 'LOOKUP'), 'RCOMP': ('LCOMP',), 'RBRACE': ('LBRACE',)}
CLOSER_OF = {opener: closer for closer, openers in CLOSES.items() for opener in openers}
IDENT_TYPES = frozenset(['NAME', *KEYWORDS.values()])
PROJ_AFTER = IDENT_TYPES | {'RPAR', 'RSQB', 'RCOMP', 'PROJ'}

DISPLAY = {
    'NAME': 'a name', 'INT': 'an integer', 'DEC': 'a decimal number', 'PROJ': 'a projection `.r`',
    'DECL_END': 'the end of the declaration line', '$END': 'the end of the file',
    'LPAR': '`(`', 'RPAR': '`)`', 'LSQB': '`[`', 'LOOKUP': '`[` (a lookup)', 'RSQB': '`]`', 'LCOMP': '`[|`',
    'RCOMP': '`|]`', 'LBRACE': '`{`', 'RBRACE': '`}`', 'BAR': '`|`', 'COMMA': '`,`', 'COLON': '`:`', 'DOT': '`.`',
    'EQUAL': '`=`', 'ARROW': '`->`', 'QUOTE': "`'`", 'PLUS': '`+`', 'MINUS': '`-`', 'STAR': '`*`', 'SLASH': '`/`',
    'CARET': '`^`', 'AT': '`@`', 'AMP': '`&`', 'EQEQ': '`==`', 'NE': '`!=`', 'LT': '`<`', 'LE': '`<=`', 'GT': '`>`',
    'GE': '`>=`', 'SHL': '`<<`', 'SHR': '`>>`',
}
for _word, _type in KEYWORDS.items():
    DISPLAY[_type] = f'`{_word}`'


# ---------------------------------------------------------------- lexer

def _ident_char(ch: str) -> bool:
    return (ch.isalnum() or ch == '_') and ord(ch) < 128


def _digit(ch: str) -> bool:
    """An ASCII digit; False for ''. (str.isdigit would also accept other scripts' digits and superscripts.)"""
    return '0' <= ch <= '9'


class _Lexer:
    def __init__(self, text: str, file: str, decls: bool):
        self.text = text
        self.file = file
        self.decls = decls          # whether declaration lines are recognized (not for a lone expression or type)
        self.pos = 0
        self.line = 1
        self.line_start = 0
        self.tokens: list[Token] = []
        self.stack: list[Token] = []
        self.in_decl = False
        self.at_line_start = True

    # ------------------------------------------------------------ helpers

    def error(self, message: str, start: int, end: int, notes=()) -> MarbleError:
        end = max(end, start + 1)
        col = start - self.line_start + 1
        span = Span(self.file, self.line, col, self.line, col + (end - start), start, end)
        return MarbleError('parse', message, span, notes)

    def emit(self, type_: str, start: int, end: int, value: str | None = None) -> Token:
        col = start - self.line_start + 1
        tok = Token(type_, self.text[start:end] if value is None else value, start_pos=start, line=self.line,
                    column=col, end_line=self.line, end_column=col + (end - start), end_pos=end)
        self.tokens.append(tok)
        return tok

    def take(self, type_: str, width: int) -> Token:
        """The token of the next `width` characters."""
        start = self.pos
        self.pos += width
        return self.emit(type_, start, self.pos)

    def scan(self, p: int, pred) -> int:
        """The first position from p whose character fails `pred`, or the end of the text."""
        text, n = self.text, len(self.text)
        while p < n and pred(text[p]):
            p += 1
        return p

    def adjacent_prev(self, start: int) -> Token | None:
        if self.tokens and self.tokens[-1].end_pos == start and self.tokens[-1].type != 'DECL_END':
            return self.tokens[-1]
        return None

    # ------------------------------------------------------------ the tokens

    def run(self) -> list[Token]:
        text, n = self.text, len(self.text)
        while self.pos < n:
            c = text[self.pos]
            match c:
                case '\n':
                    self.newline()
                    continue
                case _ if c in ' \t\r\f':
                    self.pos += 1
                    continue
                case '#':
                    self.pos = self.scan(self.pos, lambda ch: ch != '\n')
                    continue
                case 'ᵀ' if self.tokens:
                    # Rejected by the grammar. The parser can identify the entire transpose operand.
                    self.take('TRANSPOSE_SUFFIX', 1)
                    continue
                case _ if not c.isascii():
                    raise self.non_ascii(c)
                case _:
                    at_line_start, self.at_line_start = self.at_line_start, False
            match c:
                case _ if c.isalpha():
                    self.word(at_line_start)
                case _ if c.isdigit():  # already known to be ASCII
                    self.number()
                case '.':
                    self.dot()
                case _:
                    self.punctuation(c)
        self.finish()
        return self.tokens

    def newline(self) -> None:
        """A newline ends a declaration line unless a bracket is open."""
        if self.in_decl and not self.stack:
            self.emit('DECL_END', self.pos, self.pos + 1, '\n')
            self.in_decl = False
        self.pos += 1
        self.line += 1
        self.line_start = self.pos
        if not self.stack:
            self.at_line_start = True

    def non_ascii(self, c: str) -> MarbleError:
        spelling = NON_ASCII_SPELLING.get(c)
        if spelling:
            why = SPELLING_NOTES.get(c)
            msg = f'the character `{c}` is not ASCII; in programs, `{c}` is written `{spelling}`' + \
                (f' ({why})' if why else '')
        else:
            msg = f'the character `{c}` (U+{ord(c):04X}) is not ASCII'
        return self.error(msg, self.pos, self.pos + 1, ('programs are ASCII; other characters may appear only in comments',))

    def word(self, at_line_start: bool) -> None:
        """A keyword, a name, or a qualified name q.X (a `.` written directly between two identifiers)."""
        text, start = self.text, self.pos
        self.pos = self.scan(start, _ident_char)
        if text[start:self.pos] not in KEYWORDS:
            while text[self.pos:self.pos + 1] == '.' and text[self.pos + 1:self.pos + 2].isascii() and \
                    text[self.pos + 1:self.pos + 2].isalpha():
                self.pos = self.scan(self.pos + 1, _ident_char)
        word = text[start:self.pos]
        if self.decls and at_line_start and not self.stack and word in DECL_KEYWORDS:
            self.in_decl = True
        self.emit(KEYWORDS.get(word, 'NAME'), start, self.pos)

    def number(self) -> None:
        """An integer, or a decimal: digits with a fraction or an exponent."""
        text, start = self.text, self.pos
        p = self.scan(start, _digit)
        is_dec = False
        if text[p:p + 1] == '.' and _digit(text[p + 1:p + 2]):
            p = self.scan(p + 1, _digit)
            is_dec = True
        if text[p:p + 1] in ('e', 'E'):
            q = p + 1
            if text[q:q + 1] in ('+', '-'):
                q += 1
            if _digit(text[q:q + 1]):
                p = self.scan(q, _digit)
                is_dec = True
        self.pos = p
        self.emit('DEC' if is_dec else 'INT', start, p)

    def dot(self) -> None:
        """A projection `.k` right after something that has components; otherwise the `.` that ends a binder's
        type. A `.` before a digit anywhere else is a decimal written without its leading digit."""
        text, start = self.text, self.pos
        if _digit(text[start + 1:start + 2]):
            end = self.scan(start + 1, _digit)
            prev = self.adjacent_prev(start)
            if prev is None or prev.type not in PROJ_AFTER:
                raise self.error(f'numerals start with a digit: write `0{text[start:end]}`, not `{text[start:end]}`',
                                 start, end)
            self.pos = end
            self.emit('PROJ', start, end, text[start + 1:end])
            return
        self.take('DOT', 1)

    def punctuation(self, c: str) -> None:
        two = self.text[self.pos:self.pos + 2]
        match two:
            case '[|':
                self.open(self.take('LCOMP', 2))
            case '|]':
                self.close(self.take('RCOMP', 2))
            case _ if two in PAIRS:
                self.take(PAIRS[two], 2)
            case _:
                match c:
                    case '[':
                        prev = self.adjacent_prev(self.pos)
                        lookup = prev is not None and prev.type == 'NAME'
                        self.open(self.take('LOOKUP' if lookup else 'LSQB', 1))
                    case _ if c in OPENING:
                        self.open(self.take(OPENING[c], 1))
                    case _ if c in CLOSING:
                        self.close(self.take(CLOSING[c], 1))
                    case _ if c in SIMPLE:
                        self.take(SIMPLE[c], 1)
                    case _:
                        written = two if two in ASCII_HINTS else c
                        hint = ASCII_HINTS.get(written)
                        raise self.error(f'unexpected character `{written}`' + (f'; {hint}' if hint else ''),
                                         self.pos, self.pos + len(written))

    def finish(self) -> None:
        """Every bracket must be closed, and a declaration on the last line ends with the text."""
        if self.stack:
            opener = self.stack[-1]
            raise MarbleError('parse', f'this `{OPENERS[opener.type]}` is never closed; expected '
                                       f'{DISPLAY[CLOSER_OF[opener.type]]}', token_span(opener, self.file))
        if self.in_decl:
            n = len(self.text)
            self.emit('DECL_END', n, n, '')

    # ------------------------------------------------------------ brackets

    def open(self, tok: Token) -> None:
        self.stack.append(tok)

    def close(self, tok: Token) -> None:
        wanted = CLOSES[tok.type]
        if not self.stack:
            raise MarbleError('parse', f'`{tok.value}` closes nothing', token_span(tok, self.file))
        opener = self.stack[-1]
        if opener.type not in wanted:
            raise MarbleError('parse', f'`{tok.value}` does not match the `{OPENERS[opener.type]}` opened at '
                                       f'{opener.line}:{opener.column}', token_span(tok, self.file))
        self.stack.pop()


def tokenize(text: str, file: str = '<input>', decls: bool = True) -> list[Token]:
    return _Lexer(text, file, decls).run()


def token_span(tok: Token, file: str) -> Span:
    return Span(file, tok.line, tok.column, tok.end_line, tok.end_column, tok.start_pos, tok.end_pos)
