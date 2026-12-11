"""The four worked extension examples (tutorials/new_rules/*, tutorials/new_constructions/*) stay true to the tree.

Each example's folder holds the files its change adds (the header, its unit test, its programs, a rule's Lean proof)
and edits.diff: every edit the change makes to the compiler's existing files. The tree itself does not have the
change applied, so each hunk of edits.diff must still fit it: the lines the hunk expects (its context and the lines it
removes) stand in the file once, in order, and the lines it adds are not there yet. An edit elsewhere in such a file
moves a hunk's line numbers and nothing more; an edit to the lines a hunk reads fails here, naming the example, the
file and the hunk, so that the example is brought up to date with the change that moved it."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TUTORIALS = ROOT / 'tutorials'
# the example's folder: the files its change adds, as they are named in the folder
EXAMPLES = {
    'new_rules/01_or_split': ('OrSplit.h', 'OrSplitTest.cpp', 'OrSplit.lean', 'path_neighbours.mb',
                              'ring_neighbours.mb'),
    'new_rules/02_shift_interval': ('ShiftInterval.h', 'ShiftIntervalTest.cpp', 'ShiftInterval.lean',
                                    'ring_with_well.mb'),
    'new_constructions/01_shifted_xor': ('ShiftedXor.h', 'ShiftedXorTest.cpp', 'gray_code.mb'),
    'new_constructions/02_reflection': ('Reflection.h', 'ReflectionTest.cpp', 'uniform_reflection.mb'),
}
# what every example's folder also holds: the walk-through, the change as a pull request, the edits
DOCUMENTS = ('README.md', 'PULL_REQUEST.md', 'edits.diff')


def hunks(diff_text):
    """(file, the hunk's header line, the lines it expects, the lines it leaves) for each hunk of a unified diff."""
    found, file, header, old, new = [], None, None, [], []

    def close():
        if header is not None:
            found.append((file, header, old[:], new[:]))

    for line in diff_text.splitlines():
        if line.startswith('diff --git '):
            close()
            header, old, new = None, [], []
        elif header is None and line.startswith('+++ b/'):
            file = line[len('+++ b/'):]
        elif line.startswith('@@'):
            close()
            header, old, new = line, [], []
        elif header is None:
            continue  # the lines that open a file's part: index, ---
        elif line.startswith('-'):
            old.append(line[1:])
        elif line.startswith('+'):
            new.append(line[1:])
        else:
            old.append(line[1:])
            new.append(line[1:])
    close()
    return found


def occurrences(lines, block):
    return sum(lines[at:at + len(block)] == block for at in range(len(lines) - len(block) + 1))


@pytest.mark.parametrize('example', sorted(EXAMPLES))
def test_the_folder_holds_what_its_change_adds(example):
    folder = TUTORIALS / example
    missing = [name for name in EXAMPLES[example] + DOCUMENTS if not (folder / name).is_file()]
    assert not missing, f'{example} lacks {missing}'


@pytest.mark.parametrize('example', sorted(EXAMPLES))
def test_every_edit_of_the_example_still_fits_the_tree(example):
    found = hunks((TUTORIALS / example / 'edits.diff').read_text(encoding='utf-8'))
    assert found, f'{example}/edits.diff has no hunk'
    for file, header, old, new in found:
        target = ROOT / file
        assert target.is_file(), f'{example}/edits.diff edits {file}, which the tree does not have'
        lines = target.read_text(encoding='utf-8').splitlines()
        where = f'{example}/edits.diff, {file}, hunk {header}'
        assert old != new, f'{where}: changes nothing'
        assert occurrences(lines, old) == 1, (
            f'{where}: the lines this hunk expects stand {occurrences(lines, old)} times in the file, not once: '
            f'the file has changed there; bring the example\'s edits up to date')
        assert occurrences(lines, new) == 0, f'{where}: the tree already has this edit'


def test_the_hunk_reader_tells_a_stale_edit_from_a_moved_one():
    """The check on a small file: a hunk whose lines moved still fits; one whose context changed does not."""
    diff = '\n'.join(['diff --git a/f b/f', '--- a/f', '+++ b/f', '@@ -2,3 +2,4 @@ heading', ' b', '+new', ' c', '-d',
                      '+D'])
    (file, header, old, new), = hunks(diff)
    assert (file, header, old, new) == ('f', '@@ -2,3 +2,4 @@ heading', ['b', 'c', 'd'], ['b', 'new', 'c', 'D'])
    assert occurrences(['x', 'y', 'a', 'b', 'c', 'd', 'e'], old) == 1  # moved down by two lines
    assert occurrences(['a', 'b', 'c2', 'd', 'e'], old) == 0  # the context was edited
    assert occurrences(['a', 'b', 'new', 'c', 'D', 'e'], new) == 1  # already applied
