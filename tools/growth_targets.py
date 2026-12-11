"""The growth targets (tools/growth/targets.json): the cost contracts the compiler does not meet, as data, each read
from a growth run (tools/growth.py) and reported PASS or FAIL with what was measured. A failing target is the work
ahead, not a regression: `tools/growth.py check` reports them beside its flags and never fails on one. A phase that
meets a target moves it into pytest, pinned at the bound it reaches.

Kinds: `cap` (the family compiles every member up to `at_least`), `order` (the log-log slope of `stage`, a stage or
another member count such as `held`, over the members from `from` to `to`, else over the upper half, at most `max`),
`same` (at every member both families compiled, `fields` equal to family `as`'s), `tight` (lo equals alpha at every
member), `flat` (`field` the same at every member), `known` (`field` a nonzero number at every member, not
"unknown" nor missing)."""
from __future__ import annotations

import json
import math
from pathlib import Path

TARGETS = Path(__file__).resolve().parent / 'growth' / 'targets.json'
TIGHT = 1e-8  # lo and alpha agree to this relative error (their decimals carry 10 significant digits)
# The order a growth test calls linear (over the upper half of its ladder): 1, with slack for the low rungs' fixed cost.
LINEAR_ORDER = 1.1


def log10(decimal: str | None) -> float | None:
    """A report decimal's log10, past a double's range too ('3.5e+38159703868160015477'); None where unknown."""
    try:
        mantissa, _, exponent = str(decimal).partition('e')
        return math.log10(abs(float(mantissa))) + (int(exponent) if exponent else 0) if float(mantissa) else None
    except (TypeError, ValueError):
        return None


def scientific(decimal: str | None) -> tuple[float, int] | None:
    """A report decimal as (its mantissa, of modulus in [1, 10), its exponent), the exponent exactly as an integer
    past a double's range too; None where unknown or zero."""
    try:
        mantissa, _, exponent = str(decimal).partition('e')
        value, power = float(mantissa), int(exponent) if exponent else 0
    except (TypeError, ValueError):
        return None
    if not value or not math.isfinite(value):
        return None
    shift = math.floor(math.log10(abs(value)))
    return value / 10.0 ** shift, power + shift


def ok_members(family: dict) -> dict[int, dict]:
    return {m['x']: m for m in family['members'] if 'stop' not in m}


def slope(points: list[tuple[int, float]]) -> float | None:
    """The least-squares slope of log(count) on log(x) (counts below 1 read 1)."""
    pts = [(math.log(x), math.log(max(v, 1))) for x, v in points]
    if len(pts) < 2:
        return None
    mx, my = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return round(sum((p[0] - mx) * (p[1] - my) for p in pts) / den, 3) if den else None


def order(points: list[tuple[int, float]]) -> float | None:
    """A family's growth order: the slope over the members from the geometric middle of x up (else the last two)."""
    if len(points) < 2:
        return None
    middle = math.sqrt(points[0][0] * points[-1][0])
    upper = [p for p in points if p[0] >= middle]
    return slope(upper if len(upper) >= 2 else points[-2:])


def order_of_increments(points: list[tuple[int, float]]) -> float | None:
    """`order` of the points (k, work(2k) - work(k)) of a ladder whose sizes double: the slope over the upper half of the
    increments. It removes a constant offset (a cost a k + c with c < 0 reads above 1 on `order`, and exactly 1 here).
    Not for a ladder that does not double (None), nor for work near its own noise: a flat ladder gives a meaningless
    large order (8575 to 8634 scored 2.77). None too with fewer than three increments or a non-positive one among
    the upper half's, which the order reads."""
    ladder = sorted(points)
    if any(b[0] != 2 * a[0] for a, b in zip(ladder, ladder[1:])):
        return None
    increments = [(a[0], b[1] - a[1]) for a, b in zip(ladder, ladder[1:])]
    if len(increments) < 3:
        return None
    middle = math.sqrt(increments[0][0] * increments[-1][0])
    upper = [p for p in increments if p[0] >= middle]
    if any(v <= 0 for _, v in upper):
        return None
    return slope(upper)


def evaluate(target: dict, families: dict) -> tuple[bool | None, str]:
    """(passed, what was measured); passed is None where the run lacks the family."""
    fam = families.get(target['family'])
    if fam is None:
        return None, 'not measured'
    ok, kind = ok_members(fam), target['kind']
    if kind == 'cap':
        cap = fam['cap'] or 0
        return cap >= target['at_least'], f"cap {fam['cap']} (stopped: {(fam['stopped'] or 'none')[:90]})"
    if kind == 'order':
        lo, hi = target.get('from'), target.get('to')
        if lo is None and hi is None:  # a stage's order as the run has it; another count's (held) the same way
            measured = fam['order'].get(target['stage'],
                                        order([(x, m[target['stage']]) for x, m in sorted(ok.items())]))
        else:
            measured = slope([(x, m[target['stage']]) for x, m in sorted(ok.items())
                              if (lo is None or x >= lo) and (hi is None or x <= hi)])
        return (measured is not None and measured <= target['max']), f"{target['stage']} order {measured}"
    if kind == 'same':
        if target['as'] not in families:
            return None, f"not measured: {target['as']}"
        other = ok_members(families[target['as']])
        common = sorted(set(ok) & set(other))
        differ = [x for x in common if any(ok[x].get(f) != other[x].get(f) for f in target['fields'])]
        first = f"; first at {fam['axis']}={differ[0]}: " + ', '.join(
            f"{f} {ok[differ[0]].get(f)!s:.60} against {other[differ[0]].get(f)!s:.60}" for f in target['fields']) \
            if differ else ''
        return bool(common) and not differ, f'{len(differ)} of {len(common)} members differ{first}'
    if kind == 'tight':
        loose = [x for x, m in sorted(ok.items()) if not tight(m)]
        first = f"; first at {fam['axis']}={loose[0]}: lo {ok[loose[0]].get('lo')} against alpha " \
                f"{ok[loose[0]].get('alpha')}" if loose else ''
        return bool(ok) and not loose, f'{len(loose)} of {len(ok)} members not tight{first}'
    if kind == 'flat':
        values = sorted({str(m.get(target['field'])) for m in ok.values()}, key=lambda v: log10(v) or 0)
        return bool(ok) and len(values) == 1, f"{target['field']} takes {len(values)} values, " \
                                             f"{values[0]} to {values[-1]}" if values else 'no member'
    if kind == 'known':
        unknown = [x for x, m in sorted(ok.items()) if log10(m.get(target['field'])) is None]
        first = f"; first at {fam['axis']}={unknown[0]}: {ok[unknown[0]].get(target['field'])}" if unknown else ''
        return bool(ok) and not unknown, f"{target['field']} unknown at {len(unknown)} of {len(ok)} members{first}"
    raise ValueError(f'growth targets: no kind {kind!r}')


def tight(member: dict) -> bool:
    """Whether lo equals alpha to TIGHT relative error: their exponents exact, their ratio from the mantissas (a
    difference of exponents above 1 is a factor of ten at least, never tight)."""
    a, lo = scientific(member.get('alpha')), scientific(member.get('lo'))
    if a is None or lo is None or abs(a[1] - lo[1]) > 1:
        return False
    return abs(a[0] / lo[0] * 10.0 ** (a[1] - lo[1]) - 1.0) <= TIGHT


def report(run: dict, path: Path = TARGETS) -> list[tuple[str, bool | None, str]]:
    """Each target's name, outcome and measurement, printed."""
    out = []
    for target in json.loads(path.read_text())['targets']:
        passed, measured = evaluate(target, run['families'])
        out.append((target['name'], passed, measured))
        print(f"{'PASS' if passed else 'n/a ' if passed is None else 'FAIL'}  {target['name']}: {measured}")
    print(f'targets: {sum(1 for _, p, _ in out if p)} of {len(out)} met')
    return out
