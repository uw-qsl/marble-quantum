"""The extension marble_quantum._native exports its entry point, PyInit__native, and no other symbol
(bindings/CMakeLists.txt). A wheel links MLIR and LLVM into it; another package in the same Python process can carry
an LLVM of its own, and a symbol the extension left open to the outside could be bound to the other copy. Measured on
the wheels built before this test: 23,205 exported symbols on Linux and 11,620 on macOS, about a third of them MLIR's
and LLVM's.

The symbols are read with `nm`, which is there wherever the extension was built."""
import subprocess
import sys

import native_override  # noqa: F401  (MARBLE_NATIVE first)
import marble_quantum._native as native

ENTRY = 'PyInit__native'


def exported(path):
    """The names of the symbols a shared library defines and exports."""
    defined = ['nm', '-gU', path] if sys.platform == 'darwin' else ['nm', '-D', '--defined-only', path]
    lines = subprocess.run(defined, capture_output=True, text=True, check=True).stdout.splitlines()
    names = {line.split()[-1] for line in lines if line.strip()}
    return {name[1:] if sys.platform == 'darwin' and name.startswith('_') else name for name in names}


def test_the_extension_exports_its_entry_point_alone():
    names = exported(native.__file__)
    assert ENTRY in names, sorted(names)[:10]
    others = sorted(names - {ENTRY})
    assert not others, (len(others), others[:10])
