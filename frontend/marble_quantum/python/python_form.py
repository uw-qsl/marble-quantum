"""A MARBLE program as its Python form denotes it: the round trip's canonical form.

MARBLE's text has spellings that one Python spelling stands for, each of the same meaning; the printer writes the
canonical one, and the round trip compares programs in this form (translate(print(p)) and p, both made canonical):
- `Range (2^e)` is `Qubits e` (both are `range(2 ** e)`);
- `param a, b` is `param a` then `param b`, and the inputs come first, in their order (a Python signature);
- a library used without a qualifier is used under one, its names written `q.X` (a Python library is an instance);
- a table is indexed by literal ranges (`range(9)`, not a type named for it), a nested product's axes flat with its
  subscripts (`t[(i, j), k]` and `t[a]` of a whole key are `t[i][j][k]`, `t[a[0][0]][a[0][1]][a[1]]`), and an
  integer in a Value table is a Value literal (Python writes `Fraction(1)` to make a list a Number table);
- a Unit variable no body reads has no name (`[e for i in t]` names none);
- a Kronecker product is one chain;
- a name Python cannot write (`raise`, or one the printed code reads, as `range`) is renamed.
"""
from __future__ import annotations

import keyword
from dataclasses import replace
from fractions import Fraction

from marble_quantum.expand.scope import FreshNames, declared_names
from marble_quantum.python import table_axes
from marble_quantum.python.exact_expressions import value_literal
from marble_quantum.python.substitution import unshadowed
from marble_quantum.syntax import ast as A
from marble_quantum.syntax.traversal import call, iterative

# names the printed Python reads, which a MARBLE name may not shadow
PYTHON_NAMES = frozenset({'range', 'sum', 'math', 'itertools', 'marble', 'Fraction', 'self', 'print', 'len'})


def _unsafe(name: str) -> bool:
    return keyword.iskeyword(name) or keyword.issoftkeyword(name) or name in PYTHON_NAMES


def member_names(members) -> dict:
    """A library's members as its Python class names them: each that Python cannot write renamed, by its members alone,
    so that the class and every use of it (`q.len` is `q.len_1()`) agree."""
    fresh = FreshNames(set(members) | PYTHON_NAMES | set(keyword.kwlist))
    return {n: fresh.fresh(n) for n in sorted(members) if _unsafe(n)}


def canonical(program: A.Program, exposed_by=None) -> A.Program:
    """The program in its Python form's canonical spelling. `exposed_by(name)` gives the names a library exposes (for a
    library used without a qualifier)."""
    decls = list(program.decls)
    # inputs first, one name a declaration
    inputs = [replace(d, names=(n,), minimum=d.minimum if isinstance(d, A.ParamDecl) else None)
              if isinstance(d, A.ParamDecl) else A.ConstDecl((n,), **A.at(d))
              for d in decls if isinstance(d, (A.ParamDecl, A.ConstDecl)) for n in d.names]
    rest = [d for d in decls if not isinstance(d, (A.ParamDecl, A.ConstDecl))]
    taken = set(program.names_written) | set(declared_names(program.decls))
    fresh = FreshNames(taken | PYTHON_NAMES | set(keyword.kwlist))
    renames = {n: fresh.fresh(n) for n in sorted(taken) if _unsafe(n)}
    qualified = {}
    out = []
    for d in rest:
        if isinstance(d, A.UseDecl) and exposed_by is not None:
            members = exposed_by(d.name)
            renamed = member_names(members)
            if d.qualifier is None:
                q = fresh.fresh(d.name)
                qualified.update({name: f'{q}.{renamed.get(name, name)}' for name in members})
                d = replace(d, qualifier=q)
            else:
                q = renames.get(d.qualifier, d.qualifier)
                qualified.update({f'{d.qualifier}.{name}': f'{q}.{new}' for name, new in renamed.items()})
        out.append(d)
    types: dict = {}    # each alias read, from the declarations before the one being read
    keys: dict = {}     # each table's lookups' keys
    for n in A.walk(program):
        if isinstance(n, A.Lookup):
            keys.setdefault(n.table, []).append(n.args)
    mapped, nested = [], {}
    for d in out:
        if isinstance(d, A.TypeDecl):
            types[d.name] = table_axes.alias(d.type, types)
        if isinstance(d, A.TableDecl):
            index = table_axes.alias(d.index_type, types)
            sizes = table_axes.literal_size(index)
            if sizes is not None:
                arities = table_axes.arities(index)
                if any(a is not None for a in arities):
                    if any(table_axes.flat_key(key, arities) is None for key in keys.get(d.name, ())):
                        mapped.append(d)   # a key MARBLE refuses: the table is left as written, refused alike
                        continue
                    nested[d.name] = arities
                span = d.index_type.span
                axes = tuple(A.TRange(A.Num(k, span=span), span=span) for k in sizes)
                d = replace(d, index_type=axes[0] if len(axes) == 1 else A.TProduct(axes, span=span))
            if d.kind == 'Value':
                d = replace(d, entries=tuple(_as_value(e) for e in d.entries))
        mapped.append(d)
    names = {**renames, **qualified}
    result = A.Program(tuple(inputs) + tuple(mapped), program.result, **A.at(program),
                       names_written=program.names_written)
    return _rewritten(result, names, renames, nested)


def _as_value(e):
    """An integer literal of a Value table as the Value literal Python writes for it (`Fraction(1)`)."""
    if isinstance(e, A.Num):
        return value_literal(Fraction(e.value), **A.at(e))
    if isinstance(e, A.Neg) and isinstance(e.operand, A.Num):
        return value_literal(-Fraction(e.operand.value), **A.at(e))
    return e


def _used(name: str, body) -> bool:
    return any(isinstance(n, A.Name) and n.name == name for n in A.walk(body))


def _rewritten(program: A.Program, names: dict, renames: dict, nested: dict | None = None) -> A.Program:
    """Names renamed and qualified, `Range (2^e)` as `Qubits e`, Kronecker chains flat, unread Unit variables
    unnamed, and the subscripts of a table indexed by a nested product flat (`nested`: its arities, by table)."""
    nested = nested or {}
    memo: dict = {}

    def rename(name):
        if name in names:
            return names[name]
        head, dot, tail = name.partition('.')
        return renames.get(head, head) + dot + tail if dot else name

    @iterative
    def go(node):
        hit = memo.get(id(node))
        if hit is not None:
            return hit[1]
        out = yield call(A.map_children, node, go)
        match out:
            case A.Name(name=n) | A.TName(name=n) if rename(n) != n:
                out = replace(out, name=rename(n))
            case A.Call(name=n) if rename(n) != n:
                out = replace(out, name=rename(n))
            case A.Lookup(table=n, args=args) if n in nested or rename(n) != n:
                flat = table_axes.flat_key(args, nested[n]) if n in nested else args
                out = replace(out, table=rename(n), args=flat)
            case A.Binder(name=n) if n in renames:
                out = replace(out, name=renames[n])
            case A.TSubset(var=n) if n in renames:
                out = replace(out, var=renames[n])
            case A.DefDecl(name=n, params=ps):
                out = replace(out, name=renames.get(n, n), params=None if ps is None else
                              tuple(renames.get(p, p) for p in ps))
            case A.TableDecl(name=n) | A.TypeDecl(name=n) if n in renames:
                out = replace(out, name=renames[n])
            case A.ParamDecl(names=ns) | A.ConstDecl(names=ns) if any(x in renames for x in ns):
                out = replace(out, names=tuple(renames.get(x, x) for x in ns))
            case A.UseDecl(qualifier=q) if q in renames:
                out = replace(out, qualifier=renames[q])
            case A.TRange(size=A.BinOp(op='^', left=A.Num(value=2), right=e)):
                out = A.TQubits(e, **A.at(out))
            case A.Kron(factors=fs) if any(isinstance(f, A.Kron) for f in fs):
                out = replace(out, factors=tuple(g for f in fs for g in (f.factors if isinstance(f, A.Kron) else (f,))))
            case A.Comprehension(body=body, row=row, col=col):
                if isinstance(col.type, A.TUnit) and col.name != A.ROW_ALONE and not _used(col.name, body):
                    out = replace(out, col=replace(col, name=A.ROW_ALONE))
                if isinstance(row.type, A.TUnit) and not _used(row.name, body):
                    out = replace(out, row=replace(row, name=A.ROW_ALONE))
        memo[id(node)] = (node, out)
        return out
    return go(program)


def canonical_library(lib: A.Library) -> A.Library:
    """A library in its Python form's spelling (its definitions' names as a Python class writes them): a member Python
    cannot write renamed (member_names), and a parameter or a bound variable named like a member renamed, since in the
    class a member is `self.X` and every other name is a local."""
    members = set(declared_names(lib.decls))
    renamed = member_names(members)
    taken = set(lib.names_written) | members | set(lib.params) | set(renamed.values())
    fresh = FreshNames(taken | PYTHON_NAMES | set(keyword.kwlist))
    hidden = frozenset(members | set(renamed.values()))
    decls = tuple(unshadowed(d, hidden, fresh) for d in lib.decls)
    renames = {**{n: fresh.fresh(n) for n in sorted(taken - members) if _unsafe(n)}, **renamed}
    program = _rewritten(A.Program(decls, A.Num(0)), renames, renames)
    return A.Library(lib.name, tuple(renames.get(p, p) for p in lib.params), program.decls, **A.at(lib),
                     names_written=lib.names_written)
