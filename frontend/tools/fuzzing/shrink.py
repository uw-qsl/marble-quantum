"""Minimizing a finding (task section 4): repro.mb is shrunk while it keeps the finding's signature, within a time
budget, by the oracles run with the finding's choices. The candidates, larger cuts first:
- drop a declaration, or a parameter's minimum;
- replace a subexpression by one of its parts: a term of a sum, a factor of a product or of a kron, a branch of an
  `if`, the operand of a negation or an adjoint, the body of a sum;
- replace a subexpression by a literal (1 or 0);
- lower an integer literal (sizes and constants among them).
A candidate is kept when it is shorter and gives the same signature; the search starts again from it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

from fuzzing.findings import signature
from fuzzing.oracles import Choices
from fuzzing.runone import execute
from marble_quantum.diagnostics import MarbleError
from marble_quantum.syntax import ast as A
from marble_quantum.syntax import printer
from marble_quantum.syntax.parser import parse_program
from marble_quantum.syntax.traversal import Visits


def parts(n) -> list:
    """Subexpressions that may stand in for n."""
    if isinstance(n, A.BinOp):
        return [n.left, n.right]
    if isinstance(n, A.Kron):
        out = list(n.factors)
        if len(n.factors) > 2:
            out += [replace(n, factors=n.factors[:k] + n.factors[k + 1:]) for k in range(len(n.factors))]
        return out
    if isinstance(n, A.If):
        return [n.then, n.else_]
    if isinstance(n, (A.Neg, A.Adjoint)):
        return [n.operand]
    if isinstance(n, (A.SumE, A.ProdE, A.DSumE)):
        return [n.body]
    if isinstance(n, A.Builtin):
        return list(n.args)
    return []


def local(n) -> list:
    """The replacements of n itself."""
    out = parts(n)
    if isinstance(n, A.Num):
        out += [A.Num(v) for v in sorted({n.value // 2, n.value - 1, 1, 0}) if 0 <= v < n.value]
    elif not isinstance(n, (A.Binder, A.Name)) and n.__class__.__name__ not in ('TRange', 'TQubits', 'TProduct'):
        out += [A.Num(1), A.Num(0)]
    return out


def _sites(node, parents):
    """Direct children and the fields needed to replace them."""
    for field in fields(node):
        if field.name in ('span', 'frames'):
            continue
        value = getattr(node, field.name)
        if isinstance(value, A.Node):
            yield value, (parents, node, field.name, None)
        elif isinstance(value, tuple):
            for index, item in enumerate(value):
                if isinstance(item, A.Node):
                    yield item, (parents, node, field.name, index)


def _replace_site(value, parents):
    while parents is not None:
        parents, node, name, index = parents
        if index is not None:
            items = getattr(node, name)
            value = items[:index] + (value,) + items[index + 1:]
        value = replace(node, **{name: value})
    return value


def variants(n):
    """Copies of n with one replacement somewhere in it, in preorder."""
    pending = Visits(((n, None),))
    for node, parents in pending:
        for variant in local(node):
            yield _replace_site(variant, parents)
        pending.visit(_sites(node, parents))


def candidates(prog: A.Program):
    for k, d in enumerate(prog.decls):
        yield replace(prog, decls=prog.decls[:k] + prog.decls[k + 1:])
        if isinstance(d, A.ParamDecl) and d.minimum:
            yield replace(prog, decls=prog.decls[:k] + (replace(d, minimum=None),) + prog.decls[k + 1:])
    for x in variants(prog.result):
        yield replace(prog, result=x)
    for k, d in enumerate(prog.decls):
        if isinstance(d, A.DefDecl):
            for x in variants(d.body):
                yield replace(prog, decls=prog.decls[:k] + (replace(d, body=x),) + prog.decls[k + 1:])


def gets_past_without_fault(text: str, rec: dict, scratch: Path) -> bool:
    """For a fault run: the candidate, replayed with MARBLE_FAULT unset, gets past the stage of the finding
    (replay.verdict), so that its finding is still the fault's."""
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / 'repro.mb').write_text(text)
    (scratch / 'finding.json').write_text(json.dumps(rec))
    env = {k: v for k, v in os.environ.items() if k != 'MARBLE_FAULT'}
    tools = Path(__file__).resolve().parent.parent
    try:
        res = subprocess.run([sys.executable, str(tools / 'fuzz.py'), '--verdict', str(scratch)], env=env,
                             capture_output=True, text=True, timeout=120)
        return json.loads(res.stdout.splitlines()[-1])['past']
    except (subprocess.TimeoutExpired, IndexError, ValueError):
        return False


def shrink(fd: Path, budget: float, timeout: float = 10.0, keep_fault: bool = False) -> str:
    """Shrink fd/repro.mb in place; returns the smallest program found. With `keep_fault` (a fault run), a candidate
    must also get past the finding's stage with the fault off, so that the reproducer's finding is still the fault's."""
    rec = json.loads((fd / 'finding.json').read_text())
    want, choices = rec['signature'], Choices.from_json(rec.get('choices') or {})
    best = (fd / 'repro.mb').read_text()
    deadline = time.time() + budget
    tried = 0
    improved = True
    while improved and time.time() < deadline:
        improved = False
        try:
            prog = parse_program(best, '<shrink>')
        except MarbleError:
            break
        for cand in candidates(prog):
            if time.time() >= deadline:
                break
            try:
                text = printer.program(cand)
            except Exception:  # noqa: BLE001 - a candidate the printer cannot write is skipped
                continue
            if len(text) >= len(best):
                continue
            tried += 1
            _, d = execute(text, choices, min(timeout, max(1.0, deadline - time.time())))
            scratch = fd.parent.parent / 'workers' / 'shrink-check'
            if d is not None and signature(d) == want and \
                    (not keep_fault or gets_past_without_fault(text, rec, scratch)):
                best, improved = text, True
                (fd / 'repro.mb').write_text(best)
                break
    rec.update(minimized=True, repro_size=len(best), original_size=len((fd / 'original.mb').read_text()),
               shrink_candidates=tried)
    (fd / 'finding.json').write_text(json.dumps(rec, indent=1, sort_keys=True))
    return best
