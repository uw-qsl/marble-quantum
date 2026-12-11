"""Every planted fault has a place in the code that reads its switch. A fault point is declared in a Faults.def and
planted by hand where the code it breaks is written, so code that is rewritten can leave its fault declared and never
read: no test can then catch it, and the fault check runs the whole suite to find that out. A fault of a rule (it
names its rule) is planted by the rule framework for that rule, which must exist."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFINITIONS = [ROOT / 'math/include/marble/math/Faults.def', ROOT / 'compiler/include/marble/Transforms/Faults.def']
POINT = re.compile(r'^MARBLE\w*_FAULT\w*\((\w+),\s*"([^"]+)"(?:,\s*"([^"]*)")?', re.M)


def sources() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): path.read_text(errors='ignore')
            for top in ('compiler', 'math', 'bindings') for path in (ROOT / top).rglob('*')
            if path.suffix in ('.cpp', '.h')}


def test_every_fault_point_is_read_somewhere():
    code = sources()
    points = [match.groups() for definition in DEFINITIONS for match in POINT.finditer(definition.read_text())]
    assert len(points) > 50, 'the fault points were not found: has a Faults.def moved?'
    unread = []
    for identifier, name, rule in points:
        if rule:  # the rule framework reads it for the rule it names
            if not any(f'"{rule}"' in text for text in code.values()):
                unread.append(f'{name}: no rule is named "{rule}"')
        elif not any(re.search(rf'Fault::{identifier}\b', text) for text in code.values()):
            unread.append(f'{name}: nothing reads Fault::{identifier}')
    assert not unread, 'fault points that no code reads (plant each where its code is now, or remove it):\n  ' + \
        '\n  '.join(unread)
