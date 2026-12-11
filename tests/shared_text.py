"""A report's formula as a tree's text, whichever way it was written (math's readable_text: a tree, or the spelling
with each shared subexpression written once and named, `root (#1 = ...) (#2 = ...)`, a name reading only earlier
ones): for a test that reads a printed formula as a formula."""
import re

from compare_builds_formula import shared_parts


def as_tree(text: str) -> str:
    """`text` with every named part written out where it is read; a text with no named part as it is."""
    root, parts = shared_parts(text)
    written: dict[str, str] = {}

    def expand(part: str) -> str:
        return re.sub(r'#\d+', lambda name: '(' + written[name.group()] + ')', part)

    for name, definition in parts:
        written[name] = expand(definition)
    return expand(root)
