"""A rectangular module table, read once per list object and slot.

A shared row has one row number. For a dynamic subscript, a table of row numbers selects a row at the next
level; the last table reads the entries. Each lookup reads the previous row number exactly once. A level
with only one possible row needs no selector, so repeated rows keep only their column index.
"""
from dataclasses import dataclass

from marble_quantum.diagnostics import error_at, refusal
from marble_quantum.syntax import ast as A


@dataclass(frozen=True)
class Level:
    width: int
    name: str | None


def levels(rows, budget, text, span):
    """Distinct rows in first-use order at each level, and whether any row occurs more than once."""
    def check_budget(size):
        if size <= budget.value_size:
            return
        from marble_quantum._native.math import budget_advice
        limit = budget.value_size
        advice = budget_advice('value_size', limit, str(size))
        raise refusal('py.table-size', 'value_size', size, limit,
                      f'`{text}` uses at least {size} distinct lists. {advice}', span)

    out, seen, pending = [], set(), [rows]
    charged = 0
    shared = False
    while isinstance(pending[0], (list, tuple)):
        width = len(pending[0])
        if width == 0:
            raise error_at('table-length', 'a table read from an empty list has no entry to read: give the list at '
                           'least one entry on each level', span)
        if any(not isinstance(row, (list, tuple)) or len(row) != width for row in pending):
            raise error_at('table-length', f'the rows of `{text}` have different lengths', span)
        charged += len(pending)
        check_budget(charged)
        seen.update(map(id, pending))
        out.append((width, pending))
        next_rows = {}
        for row in pending:
            for value in row:
                if isinstance(value, (tuple, list)):
                    if id(value) in seen:
                        raise error_at('table-length', f'`{text}` has a list at more than one depth: '
                                       'give the table the same number of axes at every entry', span)
                    if id(value) in next_rows:
                        shared = True
                    else:
                        check_budget(charged + len(next_rows) + 1)
                        next_rows[id(value)] = value
        if not next_rows:
            return out, shared
        if any(not isinstance(value, (tuple, list)) for row in pending for value in row):
            raise error_at('table-length', f'`{text}` mixes rows and entries', span)
        pending = list(next_rows.values())
    raise error_at('type', f'`{text}` is not a list or tuple of numbers', span)


def declarations(graph, name, table_type, fresh, number, span, integer):
    """Write the row selectors and the entries. Row number 0 is reserved for an out-of-range previous lookup."""
    result, path = [], []
    for i, (width, rows) in enumerate(graph):
        last = i == len(graph) - 1
        if not last and len(graph[i + 1][1]) == 1:
            path.append(Level(width, None))
            continue
        shape = (len(rows) + 1, width) if len(rows) > 1 else (width,)
        entries = [A.Num(0, span=span)] * (width if len(rows) > 1 else 0)
        if last:
            entries.extend(number(v) for row in rows for v in row)
        else:
            keys = {id(row): n for n, row in enumerate(graph[i + 1][1], 1)}
            entries.extend(A.Num(keys[id(v)], span=span) for row in rows for v in row)
        table = name if last else fresh('rows')
        result.append(A.TableDecl(table, table_type(shape, span), 'Index' if not last or integer else 'Value',
                                  tuple(entries), span=span))
        path.append(Level(width, table))
    return result, tuple(path)


def lookup(graph, args, in_range, guard_table, span):
    """Follow the selectors. A discarded axis is still checked when its subscript can be out of range."""
    row, guards = None, []
    for level, index, valid in zip(graph, args, in_range):
        if level.name is None:
            if row is not None:
                guards.append(A.Compare('!=', row, A.Num(0, span=span), span=span))
                row = None
            if not valid(level.width):
                one = A.Lookup(guard_table(level.width), (index,), span=span)
                guards.append(A.Compare('==', one, A.Num(1, span=span), span=span))
        else:
            key = (index,) if row is None else (row, index)
            row = A.Lookup(level.name, key, span=span)
    for condition in reversed(guards):
        row = A.If(condition, row, A.Num(0, span=span), span=span)
    return row
