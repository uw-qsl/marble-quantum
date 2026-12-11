"""Capacity refusals cannot be added without registering a selection outcome.

The inventory in tests/ledger/selection_capacity.tsv names the few raw capacity predicates
that are owners themselves or do not decline selection. All other predicates use permits.
The scanner checks conditions, not spellings of empty return values.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
RESOURCE = re.compile(r"budget\(\)|\bbudget_?\b|numeric_limits[^;]*digits|numeric_limits[^;]*max\(\)|\bkMost\w*"
                      r"|as_natural_at_most\(|as_int64_safe_to_(?:add|negate)\(")


def conditions(text):
    text = re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    for match in re.finditer(r'\breturn\s+([^;]+);', text):
        expression = ' '.join(match[1].split())
        if re.search(r'[<>]=?', expression):
            yield 'return ' + expression
    for match in re.finditer(r'\bif\s*\(', text):
        start = match.end()
        depth, end = 1, start
        while depth and end < len(text):
            depth += (text[end] == '(') - (text[end] == ')')
            end += 1
        yield ' '.join(text[start:end-1].split())


def test_capacity_refusals_have_an_owner():
    inventory = ROOT / 'tests/ledger/selection_capacity.tsv'
    allowed = {line.rsplit('\t', 1)[0] for line in inventory.read_text().splitlines() if line and not line.startswith('#')} if inventory.exists() else set()
    found = set()
    for folder in ('Select', 'Construct'):
        for path in sorted((ROOT / 'compiler/lib' / folder).glob('*')):
            if path.suffix not in ('.cpp', '.h'):
                continue
            for condition in conditions(path.read_text()):
                if RESOURCE.search(condition) and not re.search(r'(?:\.|->|::)permits(?:Nodes|Width)?\(', condition):
                    found.add(f'{path.relative_to(ROOT)}\t{condition}')
    assert found == allowed, f'Capacity decisions need an outcome or a reviewed inventory entry: {sorted(found ^ allowed)}'


def test_the_inventory_check_sees_a_new_raw_decline():
    raw = 'if (items.size() > cx.queries.context().budget().nodes) return std::nullopt;'
    [condition] = list(conditions(raw))
    assert RESOURCE.search(condition) and not re.search(r'(?:\.|->|::)permits(?:Nodes|Width)?\(', condition)
