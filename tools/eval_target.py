"""A target of eval/expected.json at a size, and whether a frontier meets it (tools/eval_runs.py's Table 2).

A target's value is its `decimal` (a number with a decimal point, or a fraction such as 3/2) or else its `alpha` as
arithmetic in the program's parameters and consts: ^ a power, a product written by juxtaposition (2 sigma^2 N^2,
n sqrt(J^2 + h^2)), sqrt, and a condition "for even L" / "for odd L". The text is parsed into a syntax tree and
evaluated over a whitelist of operators (never eval()). A target with no value (a description such as "windows at each
n") is reported as not comparable, with the reason.

A target is as precise as it is written: a decimal with d places is exact to one unit in its last place, 10^-d; a
fraction, an integer or an expression is exact. The report's α is a decimal too, rounded to its own last place.
Comparisons allow the coarser of the two units and no other tolerance."""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction

_FUNCTIONS = {'sqrt': math.sqrt}
_TOKEN = re.compile(r'\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z_0-9]*)|(\*\*|[-+*/^(),]))')
_CONDITION = re.compile(r'(.*?)\s+for\s+(even|odd)\s+([A-Za-z_]\w*)\s*')
_PLACES = re.compile(r'\s*[-+]?\d*\.(\d+)(?:[eE]([-+]?\d+))?\s*')


@dataclass(frozen=True)
class Value:
    """A target's value at a size: `number` (None where it has none, `why` saying why) and `unit`, the precision it
    is written to (0 where it is exact)."""
    number: Fraction | None
    unit: Fraction = Fraction(0)
    why: str = ''


def unit_of(text: str) -> Fraction:
    """One unit in the last written place of a decimal such as 4.3934 (10^-4), or of one with an exponent (the report's
    6.427752177e+60: 10^51); 0 for any other number."""
    places = _PLACES.fullmatch(text or '')
    if not places:
        return Fraction(0)
    return Fraction(10) ** (int(places.group(2) or 0) - len(places.group(1)))


def _python(text: str) -> str | None:
    """The ledger's arithmetic as Python: ^ becomes a power, and a product written by juxtaposition (2 sigma^2 N^2,
    (N - 1) x, n sqrt(J^2 + h^2)) an explicit one."""
    out, previous, at = [], None, 0
    while at < len(text):
        m = _TOKEN.match(text, at)
        if not m or m.end() == at:
            return None
        at = m.end()
        number, name, op = m.groups()
        kind = 'value' if number or name else op
        if kind == 'value' or op == '(':
            if previous in ('value', ')') and not (previous == 'value' and out[-1] in _FUNCTIONS and op == '('):
                out.append('*')
        out.append(number or name or ('**' if op == '^' else op))
        previous = 'value' if kind == 'value' else op
    return ' '.join(out)


def _evaluate(node, names: dict) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, names)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        return float(names[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _evaluate(node.operand, names)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _evaluate(node.left, names), _evaluate(node.right, names)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow):
            power = a ** b
            if isinstance(power, complex):
                raise ValueError('complex power')
            return power
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS \
            and len(node.args) == 1 and not node.keywords:
        return _FUNCTIONS[node.func.id](_evaluate(node.args[0], names))
    raise ValueError('not arithmetic')


def _names_in(python: str) -> set[str]:
    return {n.id for n in ast.walk(ast.parse(python, mode='eval')) if isinstance(n, ast.Name)} - set(_FUNCTIONS)


def _expression(text: str, size: dict, consts: dict) -> Value:
    condition = _CONDITION.fullmatch(text)
    if condition:
        text, parity, name = condition.groups()
        if name not in size:
            return Value(None, why=f'its condition names {name}, which is no parameter')
        if int(size[name]) % 2 != (0 if parity == 'even' else 1):
            return Value(None, why=f'it holds for {parity} {name} only')
    python = _python(text)
    if python is None:
        return Value(None, why='its alpha is a description, not arithmetic')
    try:
        tree = ast.parse(python, mode='eval')
        names = {k: Fraction(str(v)) for k, v in {**consts, **size}.items()}
        unbound = sorted(_names_in(python) - set(names))
        if unbound:
            return Value(None, why='its alpha is a description, not arithmetic (' + ', '.join(unbound) + ' are no '
                         'parameter or const)')
        return Value(Fraction(_evaluate(tree, {k: float(v) for k, v in names.items()})))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return Value(None, why='its alpha is no arithmetic that evaluates')


def read(target: dict, size: dict, consts: dict) -> Value:
    """The target's value at `size` and `consts`: its decimal, else its alpha as arithmetic."""
    text = (target.get('decimal') or '').strip()
    if text:
        try:
            return Value(Fraction(text), unit_of(text))
        except (ValueError, ZeroDivisionError):
            pass
    return _expression((target.get('alpha') or '').strip(), size, consts)


def number(text) -> Fraction | None:
    try:
        return Fraction(text)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _below_threshold(target: dict, size: dict | None) -> str | None:
    """The parameter at which a gate's size is under its threshold (the lo is claimed from the threshold on), if any."""
    for name, least in (target.get('threshold') or {}).items():
        if size and name in size and Fraction(str(size[name])) < Fraction(str(least)):
            return name
    return None


def _gate(target: dict, frontier: list, size: dict | None, consts: dict | None) -> tuple[str, dict | None]:
    """A certificate gate: a "lower bound" with a `rule`. The headline's certified lo must reach the closed form (or
    beat it: a stronger rule is welcome), within the coarser of the target's and the lo's last written place, and must
    not exceed σ₁ (the target's `upper`, else the report's hi; otherwise LO PAST σ₁). Where the target says so, the
    headline's `tight` verdict must match it, its ratio's upper end must be at most `ratio_at_most` (or inside [a, b] of
    `ratio_between`), and its `bounded` verdict must match. The statuses: reached; short (the lo is below the form); lo
    unknown; not tight (the verdict); ratio (the interval); not bounded; and "not comparable" where the size is under
    the threshold or the target has no value there."""
    named = _below_threshold(target, size)
    if named:
        return f'not comparable: below the threshold {named} >= {target["threshold"][named]}', None
    want = read(target, size or {}, consts or {})
    if want.number is None:
        return f'not comparable: {want.why}', None
    head = frontier[0] if frontier else None
    if head is None:
        return 'not comparable: the report has no frontier', None
    lo = number(head.get('lo'))
    if lo is None:
        return 'lo unknown', head
    if lo < want.number - max(want.unit, unit_of(head['lo'])):
        return 'short', head
    # a lo above what σ₁ can be is a bug, not "a stronger rule": the target's `upper` ("same" where the closed form is
    # σ₁ itself, else its own expression), else the report's hi (an upper bound of σ₁), else its α
    upper = target.get('upper')
    if upper == 'same':
        limit, unit = want.number, want.unit
    elif upper:
        bound = read({'alpha': upper}, size or {}, consts or {})
        limit, unit = bound.number, bound.unit
    else:
        text = head.get('hi') if number(head.get('hi')) is not None else head.get('alpha')
        limit, unit = number(text), unit_of(text or '')
    if limit is not None and lo > limit + max(unit, unit_of(head['lo'])):
        return 'LO PAST σ₁', head
    verdicts = head.get('verdicts') or {}
    if target.get('tight') and (verdicts.get('tight') or {}).get('verdict') != target['tight']:
        return f'not tight ({(verdicts.get("tight") or {}).get("verdict", "no verdict")})', head
    if target.get('bounded') and (verdicts.get('bounded') or {}).get('verdict') != target['bounded']:
        return f'not bounded ({(verdicts.get("bounded") or {}).get("verdict", "no verdict")})', head
    ratio = head.get('ratio') or {}
    low, high = number(ratio.get('low')), number(ratio.get('high'))
    if target.get('ratio_at_most') is not None:  # as precise as written: 1.13137 is exact to 10^-5
        most = str(target['ratio_at_most'])
        if high is None or high > Fraction(most) + max(unit_of(most), unit_of(ratio.get('high'))):
            return f'ratio ({ratio.get("high")} above {most})', head
    if target.get('ratio_between') is not None:
        a, b = (str(v) for v in target['ratio_between'])
        if (low is None or high is None or low < Fraction(a) - max(unit_of(a), unit_of(ratio.get('low')))
                or high > Fraction(b) + max(unit_of(b), unit_of(ratio.get('high')))):
            return f'ratio ([{ratio.get("low")}, {ratio.get("high")}] outside [{a}, {b}])', head
    return 'reached', head


def met(target: dict, frontier: list, size: dict | None = None, consts: dict | None = None) -> tuple[str, dict | None]:
    """(status, the member compared). Statuses: met, missed, below (an exact target above every α), sound (a σ₁ lower
    bound no certified lo and no α passes), LO PAST σ₁ and ALPHA BELOW σ₁ (a bug), or "not comparable: <reason>".
    An exact target is met by the member nearest it, "at most" and "at most + tau" by the least α, and a lower bound
    by the certified lo (a lower bound with a `rule` is a certificate gate: _gate, whose statuses are reached, short,
    lo unknown, not tight, not bounded and ratio). The slack is the coarser of the target's and the α's last written
    place (a target of 4.3934 is met by an α up to 4.3935), and no other tolerance."""
    kind = target.get('kind', '')
    if not (kind in ('exact', 'expression') or kind.startswith(('at most', 'lower bound'))):
        return f'not comparable: kind "{kind}" is not one of exact, expression, at most, lower bound', None
    if kind.startswith('lower bound') and target.get('rule'):
        return _gate(target, frontier, size, consts)
    want = read(target, size or {}, consts or {})
    if want.number is None:
        return f'not comparable: {want.why}', None
    alphas = [(number(m['alpha']), m) for m in frontier]
    alphas = [(a, m) for a, m in alphas if a is not None]
    if not alphas:
        return 'not comparable: the report has no numeric alpha', None
    if kind.startswith('lower bound'):
        head = frontier[0]
        lo = number(head['lo'])
        if lo is None:
            return 'not comparable: the report has no certified lo', head
        if lo > want.number + max(want.unit, unit_of(head['lo'])):
            return 'LO PAST σ₁', head
        least = min(alphas, key=lambda a: a[0])
        if least[0] < want.number - max(want.unit, unit_of(least[1]['alpha'])):
            return 'ALPHA BELOW σ₁', least[1]
        return 'sound', head
    least = min(alphas, key=lambda a: a[0])
    if kind.startswith('at most'):
        return ('met' if least[0] <= want.number + max(want.unit, unit_of(least[1]['alpha'])) else 'missed'), least[1]
    near = min(alphas, key=lambda a: abs(a[0] - want.number))
    if abs(near[0] - want.number) <= max(want.unit, unit_of(near[1]['alpha'])):
        return 'met', near[1]
    return ('below' if least[0] < want.number else 'missed'), least[1]
